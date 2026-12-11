import Foundation

/// Special-token IDs of the Inkling 2 tokenizer.
///
/// A turn is `<|message_ROLE|>[name]<|content_KIND|>…<|end_message|>`; an
/// assistant turn may hold several such sections (thinking, text, tool calls)
/// and ends with `<|content_model_end_sampling|>`, the EOS token.
public struct InklingSpecialTokens: Sendable, Equatable {
    public let messageUser: Int32
    public let messageModel: Int32
    public let messageSystem: Int32
    public let messageTool: Int32
    public let contentText: Int32
    public let contentThinking: Int32
    public let contentImage: Int32
    public let contentToolError: Int32
    public let contentXML: Int32
    public let contentInvokeToolJSON: Int32
    public let contentInvokeToolText: Int32
    public let endMessage: Int32
    public let endSampling: Int32
    public let endOfText: Int32

    static let messageUserMark = "<|message_user|>"
    static let messageModelMark = "<|message_model|>"
    static let messageSystemMark = "<|message_system|>"
    static let messageToolMark = "<|message_tool|>"
    static let contentTextMark = "<|content_text|>"
    static let contentThinkingMark = "<|content_thinking|>"
    static let contentImageMark = "<|content_image|>"
    static let contentToolErrorMark = "<|content_tool_error|>"
    static let contentXMLMark = "<|content_xml|>"
    static let contentInvokeToolJSONMark = "<|content_invoke_tool_json|>"
    static let contentInvokeToolTextMark = "<|content_invoke_tool_text|>"
    static let endMessageMark = "<|end_message|>"
    static let endSamplingMark = "<|content_model_end_sampling|>"
    static let endOfTextMark = "<|endoftext|>"
}

/// Inkling 2's "Thinking effort level" system entry. Mirrors the
/// `effort_map` of the model's `chat_template.jinja`; the template default
/// (no `reasoning_effort` given) is 0.9, i.e. `.high`. The lowest setting
/// reduces but does not switch off thinking.
public enum ReasoningEffort: Sendable, Equatable {
    case none, minimal, low, medium, high, xhigh, max
    /// Explicit level in `0.0...0.99`.
    case level(Double)

    public static let `default` = ReasoningEffort.high

    public static let namedLevels: [(name: String, effort: ReasoningEffort)] = [
        ("none", .none), ("minimal", .minimal), ("low", .low), ("medium", .medium),
        ("high", .high), ("xhigh", .xhigh), ("max", .max),
    ]

    /// Accepts the template's names or a number in `0.0...0.99`.
    public init?(parsing text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        if let named = Self.namedLevels.first(where: { $0.name == trimmed }) {
            self = named.effort
        } else if let value = Double(trimmed), (0...0.99).contains(value) {
            self = .level(value)
        } else {
            return nil
        }
    }

    public var value: Double {
        switch self {
        case .none: 0.0
        case .minimal: 0.1
        case .low: 0.2
        case .medium: 0.7
        case .high: 0.9
        case .xhigh, .max: 0.99
        case .level(let value): value
        }
    }

    /// The number as the Jinja template prints it: `0` for zero, otherwise
    /// Python's shortest float repr (which Swift's `description` matches).
    func renderedValue() throws -> String {
        let value = self.value
        guard value.isFinite, (0...0.99).contains(value) else {
            throw GFTokenizerError.invalidChatTemplate("reasoning effort must be in [0.0, 0.99]")
        }
        return value == 0 ? "0" : String(value)
    }
}

/// Swift rendering of the pinned Inkling 2 `chat_template.jinja` for text,
/// tool declarations, historical tool calls, tool results and, with
/// `imageParts`, images in user messages.
/// The template ends right after the last message: it has no generation
/// prompt, and the model opens its own `<|message_model|>` turn.
enum InklingChatTemplate {
    typealias Marks = InklingSpecialTokens

    /// The image token as text (`IMAGE_TOKEN` of the reference processor).
    static let imagePlaceholder = "<|unused_200054|>"

    /// With `imageParts`, a user text part that is exactly `imagePlaceholder`
    /// renders as the template's image section
    /// `<|message_user|><|content_image|><|unused_200054|><|end_message|>`.
    /// Only the multimodal renderer sets it, after refusing text that
    /// contains the placeholder, so typed text never becomes an image.
    static func render(messages: [GFTokenizer.Message],
                       tools: [GFTokenizer.FunctionDefinition],
                       reasoningEffort: ReasoningEffort,
                       imageParts: Bool = false) throws -> String {
        var out = ""
        if !tools.isEmpty {
            let specs: [JSONValue] = tools.map { tool in
                .object([
                    "description": .string(tool.description ?? ""),
                    "name": .string(tool.name),
                    "parameters": tool.parameters == .null ? .object([:]) : tool.parameters,
                    "type": .string("function"),
                ])
            }
            out += Marks.messageSystemMark + "tool_declare" + Marks.contentXMLMark
            out += try InklingJSON.string(.array(specs))
            out += Marks.endMessageMark
        }

        let effort = Marks.messageSystemMark + Marks.contentTextMark
            + "Thinking effort level: " + (try reasoningEffort.renderedValue())
            + Marks.endMessageMark
        // As the template: the effort entry precedes the first non-system
        // message; later system messages render in place. Role-order policy
        // belongs to the API boundary (the server rejects it there).
        var effortEmitted = false
        for message in messages {
            let isSystem = message.role == .system || message.role == .developer
            if !isSystem && !effortEmitted {
                out += effort
                effortEmitted = true
            }
            out += try renderMessage(message, history: messages, imageParts: imageParts)
        }
        if !effortEmitted { out += effort }
        return out
    }

    private static func renderMessage(_ message: GFTokenizer.Message,
                                      history: [GFTokenizer.Message],
                                      imageParts: Bool) throws -> String {
        switch message.role {
        case .system, .developer:
            return try textSections(header: Marks.messageSystemMark, message)
        case .user:
            return try textSections(header: Marks.messageUserMark, message, imageParts: imageParts)
        case .tool:
            var header = Marks.messageToolMark
            if let name = message.name, !name.isEmpty {
                header += name
            } else if let id = message.toolCallID, !id.isEmpty {
                // As the template: the name of the earlier call with this id.
                for previous in history where previous.role == .assistant {
                    for call in previous.toolCalls where call.id == id {
                        header += call.name
                    }
                }
            }
            return try textSections(header: header, message)
        case .assistant:
            return try renderAssistant(message)
        }
    }

    /// `header<|content_text|>text<|end_message|>` once per text part (array
    /// content) or once for string content.
    private static func textSections(header: String, _ message: GFTokenizer.Message,
                                     imageParts: Bool = false) throws -> String {
        if let parts = message.textParts {
            return parts.map { part in
                let kind = imageParts && part == imagePlaceholder
                    ? Marks.contentImageMark : Marks.contentTextMark
                return header + kind + part + Marks.endMessageMark
            }.joined()
        }
        guard let content = message.content else {
            throw GFTokenizerError.invalidChatTemplate("\(message.role.rawValue) messages require content")
        }
        return header + Marks.contentTextMark + content + Marks.endMessageMark
    }

    private static func renderAssistant(_ message: GFTokenizer.Message) throws -> String {
        let header = Marks.messageModelMark + (message.name ?? "")
        var out = ""
        if let parts = message.textParts {
            out += parts.map { header + Marks.contentTextMark + $0 + Marks.endMessageMark }.joined()
        } else if let content = message.content, !content.isEmpty || message.toolCalls.isEmpty {
            out += header + Marks.contentTextMark + content + Marks.endMessageMark
        }
        for call in message.toolCalls {
            if let name = message.name, !name.isEmpty, name != call.name {
                throw GFTokenizerError.invalidChatTemplate(
                    "assistant name \(name) does not match its tool call \(call.name)")
            }
            out += try renderToolCall(name: call.name, arguments: call.arguments,
                                      argumentsJSON: call.argumentsJSON)
        }
        return out + Marks.endSamplingMark
    }

    /// `<|message_model|>NAME<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|>`,
    /// with argument keys in case-sensitive sorted order (`dictsort`). Values
    /// are serialized like `tojson` without `sort_keys`: nested objects keep
    /// their member order from `argumentsJSON` when it encodes `arguments`;
    /// otherwise their keys are sorted.
    static func renderToolCall(name: String, arguments: JSONValue,
                               argumentsJSON: String? = nil) throws -> String {
        let args: [String: JSONValue]
        switch arguments {
        case .object(let object): args = object
        case .null: args = [:]
        default:
            throw GFTokenizerError.invalidChatTemplate("tool call arguments must be an object")
        }
        var ordered: [String: InklingOrderedJSON] = [:]
        if let argumentsJSON,
           case .object(let members)? = try? InklingOrderedJSON.parse(argumentsJSON),
           InklingOrderedJSON.object(members).value == arguments {
            ordered = Dictionary(uniqueKeysWithValues: members)
        }
        let body = try InklingJSON.sortedKeys(args).map { key in
            try InklingJSON.string(.string(key)) + ":"
                + (ordered[key].map { try $0.serialized() } ?? InklingJSON.string(args[key]!))
        }.joined(separator: ",")
        return Marks.messageModelMark + name + Marks.contentInvokeToolJSONMark
            + "{\"name\":" + (try InklingJSON.string(.string(name))) + ",\"args\":{" + body + "}}"
            + Marks.endMessageMark
    }
}

/// Compact JSON as the template's `tojson` filter writes it in Hugging Face
/// chat templating: Python `json.dumps(ensure_ascii=False,
/// separators=(",", ":"), sort_keys=True)`. Non-ASCII text stays literal;
/// control characters use Python's escapes. Keys are always sorted: the tool
/// declaration sorts them, and for nested call arguments (unsorted in the
/// template) a Swift dictionary has no insertion order to preserve.
enum InklingJSON {
    /// `spaced` uses Python's default separators `", "` and `": "` (plain
    /// `tojson`, as in the Qwen4 template) instead of the compact ones.
    static func string(_ value: JSONValue, spaced: Bool = false) throws -> String {
        var out = ""
        try write(value, spaced: spaced, into: &out)
        return out
    }

    /// Python sorts keys by code point.
    static func sortedKeys(_ object: [String: JSONValue]) -> [String] {
        object.keys.sorted { $0.unicodeScalars.lexicographicallyPrecedes($1.unicodeScalars) }
    }

    private static func write(_ value: JSONValue, spaced: Bool, into out: inout String) throws {
        switch value {
        case .object(let object):
            out += "{"
            for (index, key) in sortedKeys(object).enumerated() {
                if index > 0 { out += spaced ? ", " : "," }
                writeString(key, into: &out)
                out += spaced ? ": " : ":"
                try write(object[key]!, spaced: spaced, into: &out)
            }
            out += "}"
        case .array(let values):
            out += "["
            for (index, element) in values.enumerated() {
                if index > 0 { out += spaced ? ", " : "," }
                try write(element, spaced: spaced, into: &out)
            }
            out += "]"
        case .string(let text):
            writeString(text, into: &out)
        case .integer(let value):
            out += String(value)
        case .unsignedInteger(let value):
            out += String(value)
        case .decimal(let value):
            out += NSDecimalNumber(decimal: value).stringValue
        case .number(let value):
            guard value.isFinite else { throw ToolCallParserError.malformed }
            out += String(value)
        case .bool(let value):
            out += value ? "true" : "false"
        case .null:
            out += "null"
        }
    }

    private static func writeString(_ text: String, into out: inout String) {
        out += "\""
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{08}": out += "\\b"
            case "\u{0C}": out += "\\f"
            default:
                if scalar.value < 0x20 {
                    out += String(format: "\\u%04x", scalar.value)
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        out += "\""
    }
}

/// JSON text parsed with object member order kept, for `tojson` without
/// `sort_keys` (Python dicts preserve insertion order). Scalars decode as
/// `JSONValue` and serialize through `InklingJSON`; duplicate keys are
/// rejected, so the caller falls back to sorted keys.
indirect enum InklingOrderedJSON: Equatable {
    case object([(String, InklingOrderedJSON)])
    case array([InklingOrderedJSON])
    case scalar(JSONValue)
    /// A number as Python's `json.loads` + `tojson` writes it: a lexeme with
    /// a fraction or exponent is a float (`1.0` stays `1.0`, shortest
    /// round-trip repr), anything else an exact integer.
    case number(python: String, value: JSONValue)

    static func == (lhs: Self, rhs: Self) -> Bool { lhs.value == rhs.value }

    var value: JSONValue {
        switch self {
        case .object(let members):
            return .object(Dictionary(members.map { ($0.0, $0.1.value) }, uniquingKeysWith: { _, last in last }))
        case .array(let values): return .array(values.map(\.value))
        case .scalar(let value): return value
        case .number(_, let value): return value
        }
    }

    func serialized(spaced: Bool = false) throws -> String {
        let item = spaced ? ", " : ",", key = spaced ? ": " : ":"
        switch self {
        case .object(let members):
            return "{" + (try members.map {
                try InklingJSON.string(.string($0.0)) + key + $0.1.serialized(spaced: spaced)
            }.joined(separator: item)) + "}"
        case .array(let values):
            return "[" + (try values.map { try $0.serialized(spaced: spaced) }.joined(separator: item)) + "]"
        case .scalar(let value):
            return try InklingJSON.string(value, spaced: spaced)
        case .number(let python, _):
            return python
        }
    }

    struct Malformed: Error {}

    static func parse(_ text: String) throws -> InklingOrderedJSON {
        let bytes = Array(text.utf8)
        var index = 0
        let value = try parseValue(bytes, &index, depth: 0)
        skipSpace(bytes, &index)
        guard index == bytes.count else { throw Malformed() }
        return value
    }

    private static func skipSpace(_ b: [UInt8], _ i: inout Int) {
        while i < b.count, [0x20, 0x09, 0x0A, 0x0D].contains(b[i]) { i += 1 }
    }

    private static func parseValue(_ b: [UInt8], _ i: inout Int, depth: Int) throws -> InklingOrderedJSON {
        guard depth < 256 else { throw Malformed() }
        skipSpace(b, &i)
        guard i < b.count else { throw Malformed() }
        switch b[i] {
        case UInt8(ascii: "{"):
            i += 1
            var members: [(String, InklingOrderedJSON)] = []
            var keys = Set<String>()
            skipSpace(b, &i)
            if i < b.count, b[i] == UInt8(ascii: "}") { i += 1; return .object([]) }
            while true {
                skipSpace(b, &i)
                guard case .scalar(.string(let key)) = try parseScalar(b, &i), keys.insert(key).inserted else {
                    throw Malformed()
                }
                skipSpace(b, &i)
                guard i < b.count, b[i] == UInt8(ascii: ":") else { throw Malformed() }
                i += 1
                members.append((key, try parseValue(b, &i, depth: depth + 1)))
                skipSpace(b, &i)
                guard i < b.count else { throw Malformed() }
                if b[i] == UInt8(ascii: ",") { i += 1; continue }
                guard b[i] == UInt8(ascii: "}") else { throw Malformed() }
                i += 1
                return .object(members)
            }
        case UInt8(ascii: "["):
            i += 1
            var values: [InklingOrderedJSON] = []
            skipSpace(b, &i)
            if i < b.count, b[i] == UInt8(ascii: "]") { i += 1; return .array([]) }
            while true {
                values.append(try parseValue(b, &i, depth: depth + 1))
                skipSpace(b, &i)
                guard i < b.count else { throw Malformed() }
                if b[i] == UInt8(ascii: ",") { i += 1; continue }
                guard b[i] == UInt8(ascii: "]") else { throw Malformed() }
                i += 1
                return .array(values)
            }
        default:
            return try parseScalar(b, &i)
        }
    }

    /// A string, number or literal token, decoded by `JSONDecoder`.
    private static func parseScalar(_ b: [UInt8], _ i: inout Int) throws -> InklingOrderedJSON {
        guard i < b.count else { throw Malformed() }
        let start = i
        if b[i] == UInt8(ascii: "\"") {
            i += 1
            while i < b.count, b[i] != UInt8(ascii: "\"") {
                i += b[i] == UInt8(ascii: "\\") ? 2 : 1
            }
            guard i < b.count else { throw Malformed() }
            i += 1
        } else {
            let delimiters: Set<UInt8> = [0x20, 0x09, 0x0A, 0x0D, UInt8(ascii: ","),
                                          UInt8(ascii: "}"), UInt8(ascii: "]"), UInt8(ascii: ":")]
            while i < b.count, !delimiters.contains(b[i]) { i += 1 }
            guard i > start else { throw Malformed() }
        }
        let lexeme = Data(b[start..<i])
        let value = try JSONDecoder().decode(JSONValue.self, from: lexeme)
        guard b[start] == UInt8(ascii: "-") || (UInt8(ascii: "0")...UInt8(ascii: "9")).contains(b[start]),
              let text = String(data: lexeme, encoding: .utf8) else {
            return .scalar(value)
        }
        if text.contains(where: { $0 == "." || $0 == "e" || $0 == "E" }) {
            // Swift's Double description matches Python's float repr
            // (shortest round trip, `.0` for integral values, exponent from 1e16
            // and below 1e-4).
            guard let double = Double(text), double.isFinite else { throw Malformed() }
            return .number(python: double.description, value: value)
        }
        return .number(python: text == "-0" ? "0" : text, value: value)
    }
}
