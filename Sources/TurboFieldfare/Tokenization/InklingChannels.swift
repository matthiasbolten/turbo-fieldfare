import Foundation

/// Streaming answer text of an assistant turn: the detokenizer, fed only
/// with the tokens a reader should see. For Inkling that excludes thinking,
/// section headers and tool-call JSON; for Qwen4 the text between `<think>`
/// and `</think>`; other dialects pass every token.
struct AssistantTextStream {
    private var detok: GFDetokenizer
    private var reasoningDetok: GFDetokenizer
    private var channels: InklingChannelTracker?
    private var pendingReasoning = ""
    /// Qwen4 think markers, nil for other dialects.
    private let thinkMarks: (start: Int32, end: Int32)?
    /// Qwen4 tool-call markers: think markers inside a call are argument
    /// text, as `StructuredAssistantDecoder` treats them.
    private let toolMarks: (start: Int32, end: Int32)?
    private var inThought = false
    private var inToolCall = false

    /// `promptIDs` tells whether the turn starts inside `<think>`: the
    /// Qwen4 generation prompt ends with it unless thinking is off.
    init(tokenizer: GFTokenizer, promptIDs: [Int32] = []) {
        self.detok = GFDetokenizer(tokenizer: tokenizer,
                                   barrierTokenIDs: tokenizer.structuralMarkerIDs)
        self.reasoningDetok = GFDetokenizer(tokenizer: tokenizer)
        self.channels = tokenizer.makeChannelTracker()
        if tokenizer.dialect == .qwen4, let start = tokenizer.thinkStartID,
           let end = tokenizer.thinkEndID {
            self.thinkMarks = (start, end)
            self.inThought = promptIDs.last == start
            self.toolMarks = (tokenizer.toolCallStartID, tokenizer.toolCallEndID)
        } else {
            self.thinkMarks = nil
            self.toolMarks = nil
        }
    }

    /// Visible text delta for `tokenID` (empty for hidden tokens). Thinking
    /// text goes to its own detokenizer; `takeReasoning()` returns it.
    mutating func push(_ tokenID: Int32) -> String {
        if let marks = thinkMarks {
            if inToolCall {
                if tokenID == toolMarks?.end { inToolCall = false }
                return detok.push(tokenID)
            }
            if tokenID == marks.start { inThought = true; return "" }
            if tokenID == marks.end { inThought = false; return "" }
            if inThought {
                pendingReasoning += reasoningDetok.push(tokenID)
                return ""
            }
            if tokenID == toolMarks?.start { inToolCall = true }
            return detok.push(tokenID)
        }
        guard let channel = channels?.classify(tokenID) else { return detok.push(tokenID) }
        if channel == .reasoning {
            pendingReasoning += reasoningDetok.push(tokenID)
            return ""
        }
        return channel.isVisibleText ? detok.push(tokenID) : ""
    }

    /// Thinking text decoded since the last call (Inkling and Qwen4).
    mutating func takeReasoning() -> String {
        defer { pendingReasoning = "" }
        return pendingReasoning
    }

    mutating func flush() -> String {
        pendingReasoning += reasoningDetok.flush()
        return detok.flush()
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
