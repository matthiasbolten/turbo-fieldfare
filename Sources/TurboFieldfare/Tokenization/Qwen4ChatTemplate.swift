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
/// declarations, historical tool calls, tool results and reasoning (no
/// media). The template needs `{% generation %}`, which the bundled Jinja
/// does not support, and Python's `tojson` spacing.
///
/// Deviations, all from missing key order: tool declarations are written as
/// `{"type", "function": {"name", "description", "parameters"}}` with sorted
/// keys inside `parameters`; historical tool-call arguments keep the member
/// order of their JSON text when it is known, otherwise their keys are
/// sorted.
enum Qwen4ChatTemplate {
    static let imStart = "<|im_start|>"
    static let imEnd = "<|im_end|>"

    /// `preserve_thinking` is the template default (true): the reasoning of
    /// every earlier assistant turn stays in the prompt.
    static func render(messages: [GFTokenizer.Message],
                       tools: [GFTokenizer.FunctionDefinition],
                       reasoningEffort: ReasoningEffort,
                       addGenerationPrompt: Bool = true) throws -> String {
        let effort = Qwen4ReasoningEffort(reasoningEffort)
        var out = imStart + "system\nReasoning effort is set to " + effort.rawValue + "."
        if !tools.isEmpty {
            out += "\n\n" + (try renderTools(tools))
        }
        out += imEnd + "\n"

        for message in orderedToolResults(messages) {
            switch message.role {
            case .system, .developer, .user:
                let role = message.role == .user ? "user" : "system"
                out += imStart + role + "\n" + content(message) + imEnd + "\n"
            case .assistant:
                out += try renderAssistant(message, effort: effort)
            case .tool:
                out += imStart + "tool\n" + content(message) + "\n" + imEnd + "\n"
            }
        }
        if addGenerationPrompt {
            out += generationPrompt(effort)
        }
        return out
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
                                        effort: Qwen4ReasoningEffort) throws -> String {
        let reasoning = trimmed(message.reasoning ?? "")
        var out = imStart + "assistant\n<think>"
        if effort == .off && reasoning.isEmpty {
            out += "</think>"
        } else {
            out += reasoning + "</think>"
        }
        out += trimmed(content(message))
        for call in message.toolCalls {
            out += try renderToolCall(call)
        }
        return out + imEnd + "\n"
    }

    /// `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n…</function>\n</tool_call>`;
    /// string values are written raw, others as `tojson`.
    static func renderToolCall(_ call: GFTokenizer.HistoricalToolCall) throws -> String {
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
        var out = "<tool_call>\n<function=" + call.name + ">\n"
        for (key, value) in members {
            out += "<parameter=" + key + ">\n" + value + "\n</parameter>\n"
        }
        return out + "</function>\n</tool_call>"
    }

    static func renderTools(_ tools: [GFTokenizer.FunctionDefinition]) throws -> String {
        var out = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            + "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        for tool in tools {
            out += "{\"type\": \"function\", \"function\": {\"name\": "
                + (try InklingJSON.string(.string(tool.name)))
                + ", \"description\": " + (try InklingJSON.string(.string(tool.description)))
                + ", \"parameters\": " + (try InklingJSON.string(tool.parameters, spaced: true))
                + "}}\n"
        }
        out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            + "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
            + "{parameter-value}\n</parameter>\n</function>\n</tool_call>"
        return out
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
