import Foundation

/// Streaming answer text of an assistant turn: the detokenizer, fed only
/// with the tokens a reader should see. For Inkling that excludes thinking,
/// section headers and tool-call JSON; other dialects pass every token.
struct AssistantTextStream {
    private var detok: GFDetokenizer
    private var channels: InklingChannelTracker?

    init(tokenizer: GFTokenizer) {
        self.detok = GFDetokenizer(tokenizer: tokenizer)
        self.channels = tokenizer.makeChannelTracker()
    }

    /// Visible text delta for `tokenID` (empty for hidden tokens).
    mutating func push(_ tokenID: Int32) -> String {
        let visible = channels?.classify(tokenID).isVisibleText ?? true
        return visible ? detok.push(tokenID) : ""
    }

    mutating func flush() -> String {
        detok.flush()
    }
}

/// Follows the section structure of an Inkling 2 assistant turn token by
/// token, e.g.
///
///     <|message_model|><|content_thinking|>…<|end_message|>
///     <|message_model|><|content_text|>answer<|end_message|>
///     <|message_model|>NAME<|content_invoke_tool_json|>{…}<|end_message|>
///     <|content_model_end_sampling|>
///
/// so generation loops can show only answer text: thinking, the header name
/// after `<|message_model|>`, and tool-call JSON are separate channels.
public struct InklingChannelTracker: Sendable {
    public enum Channel: Equatable, Sendable {
        /// A structural special token; it carries no text.
        case control
        /// Text between `<|message_model|>` and its content marker.
        case header
        case reasoning
        /// `<|content_text|>`, `<|content_tool_error|>`, `<|content_invoke_tool_text|>`.
        case content
        case toolCall
        /// Text outside any section. Shown, so malformed output is not lost.
        case unframed

        public var isVisibleText: Bool { self == .content || self == .unframed }
    }

    public let tokens: InklingSpecialTokens
    public private(set) var current: Channel = .unframed

    public init(tokens: InklingSpecialTokens) {
        self.tokens = tokens
    }

    /// Channel of `tokenID`; updates the state for structural tokens.
    public mutating func classify(_ tokenID: Int32) -> Channel {
        switch tokenID {
        case tokens.messageModel:
            current = .header
        case tokens.contentThinking:
            current = .reasoning
        case tokens.contentText, tokens.contentToolError, tokens.contentInvokeToolText:
            current = .content
        case tokens.contentInvokeToolJSON:
            current = .toolCall
        case tokens.endMessage, tokens.endSampling, tokens.endOfText,
             tokens.messageUser, tokens.messageSystem, tokens.messageTool:
            current = .unframed
        case tokens.contentImage, tokens.contentXML:
            break
        default:
            return current
        }
        return .control
    }
}
