import Foundation

/// The four thinking levels of the Qwen4 template (`reasoning_effort`),
/// mapped from the shared `ReasoningEffort` by its value: 0 is `off`, below
/// 0.5 `low` (`minimal`, `low`), below 0.95 `high` (`medium`, `high`, the
/// default), above that `xhigh` (`xhigh`, `max`).
public enum Qwen4ReasoningEffort: String, Sendable, Equatable {
    case xhigh, high, low, off

    /// The levels lowest first, as the app and CLI list them.
    public static let ordered: [Qwen4ReasoningEffort] = [.off, .low, .high, .xhigh]

    /// The shared effort this level stands for; maps back to the same level.
    public var effort: ReasoningEffort {
        switch self {
        case .off: .none
        case .low: .low
        case .high: .high
        case .xhigh: .xhigh
        }
    }

    public init(_ effort: ReasoningEffort) {
        let value = effort.value
        switch value {
        case ...0: self = .off
        case ..<0.5: self = .low
        case ..<0.95: self = .high
        default: self = .xhigh
        }
    }
}

/// Swift rendering of the pinned Qwen4 `chat_template.jinja` for text, tool
/// declarations, historical tool calls, tool results, reasoning and images in
/// user messages (no video or audio). The template needs
/// `{% generation %}`, which the bundled Jinja does not support, and Python's
/// `tojson` spacing.
///
/// Deviations, all from missing key order: tool declarations are written as
/// `{"type", "function": {"name", "description", "parameters"}}` with sorted
/// keys inside `parameters`; historical tool-call arguments keep the member
/// order of their JSON text when it is known, otherwise their keys are
/// sorted.
///
/// Message text, reasoning, tool declarations, tool arguments and tool
/// results are data: the reference encoder tokenizes them with special
/// tokens disabled, so they can never become control tokens. `Prompt` keeps
/// that distinction up to `GFTokenizer.encode(_: Prompt)`.
enum Qwen4ChatTemplate {
    /// A rendered prompt as framing and data. Only framing may form a
    /// special token; `pieces`, tokenized one by one, break up everything in
    /// the data that could become one.
    struct Prompt {
        private var segments: [(text: String, isData: Bool)] = []

        var text: String { segments.map(\.text).joined() }

        mutating func frame(_ text: String) { append(text, isData: false) }
        mutating func data(_ text: String) { append(text, isData: true) }

        /// Adjacent segments of one kind merge, so a marker split over two
        /// `data` calls is still seen whole.
        private mutating func append(_ text: String, isData: Bool) {
            guard !text.isEmpty else { return }
            if segments.last?.isData == isData {
                segments[segments.count - 1].text += text
            } else {
                segments.append((text, isData))
            }
        }

        /// Every added token of the Qwen tokenizers is `<`, optionally `|` or
        /// `/`, letters, then `_`, `|` or `>` (`<|im_end|>`, `</think>`,
        /// `<tool_call>`). Cutting after the letters breaks it, also where
        /// the data ends there and framing could complete it (a parameter
        /// named `<think` before `>`). Framing after data never starts with a
        /// letter, so the pre-tokenizer splits at each cut anyway and the ids
        /// are those of ordinary text.
        var pieces: [String] {
            var pieces = [""]
            for segment in segments {
                guard segment.isData else {
                    pieces[pieces.count - 1] += segment.text
                    continue
                }
                let scalars = segment.text.unicodeScalars
                var start = scalars.startIndex
                var i = start
                while let open = scalars[i...].firstIndex(of: "<") {
                    var j = scalars.index(after: open)
                    if j < scalars.endIndex, scalars[j] == "|" || scalars[j] == "/" { j = scalars.index(after: j) }
                    let letters = j
                    while j < scalars.endIndex, Self.isASCIILetter(scalars[j]) { j = scalars.index(after: j) }
                    if j > letters, j == scalars.endIndex || ["_", "|", ">"].contains(scalars[j]) {
                        pieces[pieces.count - 1] += String(scalars[start..<j])
                        pieces.append("")
                        start = j
                    }
                    i = j
                }
                pieces[pieces.count - 1] += String(scalars[start...])
            }
            return pieces
        }

        private static func isASCIILetter(_ s: Unicode.Scalar) -> Bool {
            ("a"..."z").contains(s) || ("A"..."Z").contains(s)
        }
    }

    static let imStart = "<|im_start|>"
    static let imEnd = "<|im_end|>"

    /// `preserve_thinking` is the template default (true): the reasoning of
    /// every earlier assistant turn stays in the prompt.
    static func render(messages: [GFTokenizer.Message],
                       tools: [GFTokenizer.FunctionDefinition],
                       reasoningEffort: ReasoningEffort,
                       addGenerationPrompt: Bool = true) throws -> Prompt {
        let effort = Qwen4ReasoningEffort(reasoningEffort)
        var out = Prompt()
        out.frame(imStart + "system\nReasoning effort is set to " + effort.rawValue + ".")
        if !tools.isEmpty {
            out.frame("\n\n")
            try renderTools(tools, into: &out)
        }
        out.frame(imEnd + "\n")

        for message in orderedToolResults(messages) {
            switch message.role {
            case .system, .developer, .user:
                let role = message.role == .user ? "user" : "system"
                out.frame(imStart + role + "\n")
                if let parts = message.imageParts {
                    render(parts, into: &out)
                } else {
                    out.data(content(message))
                }
                out.frame(imEnd + "\n")
            case .assistant:
                try renderAssistant(message, into: &out)
            case .tool:
                out.frame(imStart + "tool\n")
                out.data(content(message))
                out.frame("\n" + imEnd + "\n")
            }
        }
        if addGenerationPrompt {
            out.frame(generationPrompt(effort))
        }
        return out
    }

    /// What follows the `<|im_end|>` of a generated turn: the next user
    /// message and the generation prompt.
    static func continuation(userContent: String, effort: Qwen4ReasoningEffort) -> Prompt {
        continuation(parts: [.text(userContent)], effort: effort)
    }

    static func continuation(parts: [MultimodalContinuationPart],
                             effort: Qwen4ReasoningEffort) -> Prompt {
        var out = Prompt()
        out.frame("\n" + imStart + "user\n")
        render(parts, into: &out)
        out.frame(imEnd + "\n" + generationPrompt(effort))
        return out
    }

    /// `render_content` of an array: the text parts and, for each image, its
    /// marker triple with one `<|image_pad|>`, in order and without
    /// separators. The markers are framing, so marker text typed by a user
    /// stays ordinary text.
    private static func render(_ parts: [MultimodalContinuationPart], into out: inout Prompt) {
        for part in parts {
            switch part {
            case .text(let text): out.data(text)
            case .image: out.frame(QwenMultimodalPromptRenderer.placeholder)
            }
        }
    }

    /// `<|im_start|>assistant\n<think>`, closed at once when thinking is off.
    static func generationPrompt(_ effort: Qwen4ReasoningEffort) -> String {
        imStart + "assistant\n<think>" + (effort == .off ? "</think>" : "")
    }

    /// `render_content`: text parts are concatenated; absent content is empty.
    private static func content(_ message: GFTokenizer.Message) -> String {
        if let parts = message.textParts { return parts.joined() }
        return message.content ?? ""
    }

    private static func trimmed(_ text: String) -> String {
        text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func renderAssistant(_ message: GFTokenizer.Message,
                                        into out: inout Prompt) throws {
        out.frame(imStart + "assistant\n<think>")
        out.data(trimmed(message.reasoning ?? ""))
        out.frame("</think>")
        out.data(trimmed(content(message)))
        for call in message.toolCalls {
            try renderToolCall(call, into: &out)
        }
        out.frame(imEnd + "\n")
    }

    /// `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n…</function>\n</tool_call>`;
    /// string values are written raw, others as `tojson`.
    static func renderToolCall(_ call: GFTokenizer.HistoricalToolCall, into out: inout Prompt) throws {
        let members: [(String, String)]
        switch call.arguments {
        case .null:
            members = []
        case .object(let object):
            if let json = call.argumentsJSON,
               case .object(let ordered)? = try? InklingOrderedJSON.parse(json),
               InklingOrderedJSON.object(ordered).value == call.arguments {
                members = try ordered.map { key, value in
                    if case .scalar(.string(let text)) = value { return (key, text) }
                    return (key, try value.serialized(spaced: true))
                }
            } else {
                members = try InklingJSON.sortedKeys(object).map { key in
                    if case .string(let text) = object[key]! { return (key, text) }
                    return (key, try InklingJSON.string(object[key]!, spaced: true))
                }
            }
        default:
            throw GFTokenizerError.invalidChatTemplate("tool call arguments must be an object")
        }
        out.frame("<tool_call>\n<function=")
        out.data(call.name)
        out.frame(">\n")
        for (key, value) in members {
            out.frame("<parameter=")
            out.data(key)
            out.frame(">\n")
            out.data(value)
            out.frame("\n</parameter>\n")
        }
        out.frame("</function>\n</tool_call>")
    }

    static func renderTools(_ tools: [GFTokenizer.FunctionDefinition], into out: inout Prompt) throws {
        out.frame("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            + "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
        for tool in tools {
            var json = "{\"type\": \"function\", \"function\": {\"name\": "
                + (try InklingJSON.string(.string(tool.name)))
            if let description = tool.description {
                json += ", \"description\": " + (try InklingJSON.string(.string(description)))
            }
            json += ", \"parameters\": " + (try InklingJSON.string(tool.parameters, spaced: true)) + "}}"
            out.data(json)
            out.frame("\n")
        }
        out.frame("</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            + "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
            + "{parameter-value}\n</parameter>\n</function>\n</tool_call>")
    }

    /// Runs of tool results are sorted by the position of their
    /// `tool_call_id` among the calls of the latest assistant message, but
    /// only when every id in the run resolves; otherwise they keep their
    /// order. As in the template, the id list resets at each assistant
    /// message and survives other messages.
    static func orderedToolResults(_ messages: [GFTokenizer.Message]) -> [GFTokenizer.Message] {
        var result: [GFTokenizer.Message] = []
        var callIDs: [String] = []
        var pending: [(position: Int?, message: GFTokenizer.Message)] = []
        func flush() {
            if pending.allSatisfy({ $0.position != nil }) {
                // Swift's sort is not stable; break ties by arrival.
                pending = pending.enumerated()
                    .sorted { ($0.element.position!, $0.offset) < ($1.element.position!, $1.offset) }
                    .map(\.element)
            }
            result += pending.map(\.message)
            pending = []
        }
        for message in messages {
            if message.role == .tool {
                let position = message.toolCallID.flatMap { callIDs.firstIndex(of: $0) }
                pending.append((position, message))
                continue
            }
            flush()
            if message.role == .assistant {
                callIDs = message.toolCalls.map(\.id)
            }
            result.append(message)
        }
        flush()
        return result
    }
}
