import Foundation

/// Parses the body of an Inkling 2 tool call — the JSON between
/// `<|content_invoke_tool_json|>` and `<|end_message|>`:
///
///     {"name":"get_weather","args":{"city":"Paris"}}
///
/// The object must have exactly `name` (a valid function name) and `args`
/// (an object, absent meaning `{}`).
public struct InklingToolCallParser: Sendable {
    public static let maximumBytes = 256 * 1024

    public init() {}

    public func parse(_ text: String,
                      allowedTools: Set<String>,
                      id: String,
                      headerName: String? = nil) throws -> ParsedToolCall {
        guard text.utf8.count <= Self.maximumBytes else {
            throw ToolCallParserError.oversized
        }
        guard let value = try? JSONDecoder().decode(
                JSONValue.self,
                from: Data(text.trimmingCharacters(in: .whitespacesAndNewlines).utf8)),
              case .object(let object) = value,
              Set(object.keys).isSubset(of: ["name", "args"]),
              case .string(let name)? = object["name"] else {
            throw ToolCallParserError.malformed
        }
        guard name.range(of: "^[A-Za-z0-9_-]{1,64}$", options: .regularExpression) != nil else {
            throw ToolCallParserError.malformed
        }
        // The header after `<|message_model|>` repeats the function name.
        if let headerName, !headerName.isEmpty, headerName != name {
            throw ToolCallParserError.malformed
        }
        guard allowedTools.contains(name) else {
            throw ToolCallParserError.unknownTool(name)
        }
        let arguments: JSONValue
        switch object["args"] {
        case nil: arguments = .object([:])
        case .object(let args)?: arguments = .object(args)
        default: throw ToolCallParserError.malformed
        }
        return ParsedToolCall(id: id,
                              name: name,
                              arguments: arguments,
                              argumentsJSON: try arguments.encoded())
    }
}
