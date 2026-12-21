import Foundation

public enum StructuredAssistantEvent: Equatable, Sendable {
    case content(String)
    case toolCall(ParsedToolCall)
}

public final class StructuredAssistantDecoder: @unchecked Sendable {
    private enum Channel {
        case thought
        case visible
        case label
    }

    private let tokenizer: GFTokenizer
    private let allowedTools: Set<String>
    private let idGenerator: @Sendable () -> String
    private var channel: Channel = .visible
    private var label = ""
    private var toolTokens: [Int32]?
    private var emittedCalls = 0
    private var failed = false
    private var inklingChannels: InklingChannelTracker?
    private var headerTokens: [Int32] = []
    private var toolHeader: String?

    /// `promptIDs` tells whether a ChatML or Qwen4 turn starts inside
    /// `<think>`: the Qwen4 generation prompt ends with it unless thinking
    /// is off.
    public init(tokenizer: GFTokenizer,
                allowedTools: Set<String>,
                promptIDs: [Int32] = [],
                idGenerator: @escaping @Sendable () -> String = {
                    "call_" + (0..<24).map { _ in String(format: "%x", UInt8.random(in: 0...15)) }.joined()
                }) {
        self.tokenizer = tokenizer
        self.allowedTools = allowedTools
        self.idGenerator = idGenerator
        self.inklingChannels = tokenizer.makeChannelTracker()
        if tokenizer.dialect == .chatml || tokenizer.dialect == .qwen4,
           let start = tokenizer.thinkStartID, promptIDs.last == start {
            channel = .thought
        }
    }

    public func consume(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        guard !failed else { throw ToolCallParserError.malformed }
        // Qwen4 shares ChatML's markers; its thinking text arrives already
        // routed away from `delta` by the generation loop, and the decoder
        // tracks the think span itself so tool markers there stay inert.
        if tokenizer.dialect == .chatml || tokenizer.dialect == .qwen4 {
            return try consumeChatML(tokenID: tokenID, delta: delta)
        }
        if tokenizer.dialect == .inkling {
            return try consumeInkling(tokenID: tokenID, delta: delta)
        }

        // A non-empty delta on a control token is text the detokenizer held
        // back from BEFORE the token (a skipped special contributes nothing of
        // its own), so it belongs to the channel state in effect now — route
        // it before the token changes that state. Inside a tool call the held
        // bytes are part of the payload, which is re-decoded from its IDs at
        // toolCallEnd, so nothing is lost by not routing there.
        let isControl = tokenID == tokenizer.channelStartID
            || tokenID == tokenizer.channelEndID
            || tokenID == tokenizer.toolCallStartID
            || tokenID == tokenizer.toolCallEndID
            || tokenID == tokenizer.toolResponseID
            || tokenID == tokenizer.toolResponseEndID
        var events: [StructuredAssistantEvent] = []
        if isControl, !delta.isEmpty, toolTokens == nil {
            events = routeText(delta)
        }

        if tokenID == tokenizer.channelStartID {
            label = ""
            channel = .label
            return events
        }
        if tokenID == tokenizer.channelEndID {
            channel = .visible
            return events
        }
        if tokenID == tokenizer.toolCallStartID {
            guard toolTokens == nil else {
                failed = true
                throw ToolCallParserError.malformed
            }
            toolTokens = []
            return events
        }
        if tokenID == tokenizer.toolCallEndID {
            guard let tokens = toolTokens else {
                failed = true
                throw ToolCallParserError.malformed
            }
            toolTokens = nil
            let text = tokenizer.decode(tokens, skipSpecialTokens: false)
            do {
                let call = try GemmaToolCallParser().parse(
                    text, allowedTools: allowedTools, id: idGenerator())
                emittedCalls += 1
                return events + [.toolCall(call)]
            } catch {
                failed = true
                throw error
            }
        }
        if tokenID == tokenizer.toolResponseID || tokenID == tokenizer.toolResponseEndID {
            guard emittedCalls > 0, toolTokens == nil else {
                failed = true
                throw ToolCallParserError.malformed
            }
            return events
        }
        if var tokens = toolTokens {
            tokens.append(tokenID)
            guard tokens.count * MemoryLayout<Int32>.size <= GemmaToolCallParser.maximumBytes else {
                failed = true
                throw ToolCallParserError.oversized
            }
            toolTokens = tokens
            return []
        }
        return routeText(delta)
    }

    /// Route text flushed at a stop boundary through the current channel
    /// state. The flush tail is not tied to a token ID, so it cannot go
    /// through `consume`; without this a generation cut off inside the
    /// thought channel would leak its held-back bytes into visible content.
    public func consumeTail(_ text: String) throws -> [StructuredAssistantEvent] {
        guard !failed else { throw ToolCallParserError.malformed }
        guard !text.isEmpty else { return [] }
        // Inkling's text stream already holds only answer text.
        if tokenizer.dialect == .inkling { return [.content(text)] }
        guard toolTokens == nil else { return [] }
        return routeText(text)
    }

    private func routeText(_ delta: String) -> [StructuredAssistantEvent] {
        switch channel {
        case .thought:
            return []
        case .visible:
            return delta.isEmpty ? [] : [.content(delta)]
        case .label:
            label += delta
            guard let newline = label.firstIndex(of: "\n") else { return [] }
            let name = label[..<newline].trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            let contentStart = label.index(after: newline)
            let content = String(label[contentStart...])
            channel = name == "final" || name == "answer" ? .visible : .thought
            label = ""
            if channel == .visible, !content.isEmpty {
                return [.content(content)]
            }
            return []
        }
    }

    /// ChatML transitions: `<think>`…`</think>` suppress thought text, and
    /// `<tool_call>`…`</tool_call>` buffer tokens for the Qwen parser; a call
    /// with an image marker (248053–248057) inside fails. Everything else
    /// streams as visible content. Tool markers inside a think span are part
    /// of the reasoning and never become calls.
    private func consumeChatML(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        if toolTokens == nil {
            if tokenID == tokenizer.thinkStartID {
                channel = .thought
                return []
            }
            if tokenID == tokenizer.thinkEndID {
                channel = .visible
                return []
            }
            if channel == .thought { return [] }
        }
        if tokenID == tokenizer.toolCallStartID {
            guard toolTokens == nil else {
                failed = true
                throw ToolCallParserError.malformed
            }
            toolTokens = []
            return []
        }
        if tokenID == tokenizer.toolCallEndID {
            guard let tokens = toolTokens else {
                failed = true
                throw ToolCallParserError.malformed
            }
            toolTokens = nil
            let text = tokenizer.decode(tokens, skipSpecialTokens: false)
            do {
                let call = try QwenToolCallParser().parse(
                    text, allowedTools: allowedTools, id: idGenerator())
                emittedCalls += 1
                return [.toolCall(call)]
            } catch {
                failed = true
                throw error
            }
        }
        if var tokens = toolTokens {
            // Image markers belong to the prompt; a call that holds one is
            // refused before its text could reach the parser.
            guard !QwenMultimodalPromptRenderer.markerIDs.contains(tokenID) else {
                failed = true
                throw ToolCallParserError.malformed
            }
            tokens.append(tokenID)
            guard tokens.count * MemoryLayout<Int32>.size <= QwenToolCallParser.maximumBytes else {
                failed = true
                throw ToolCallParserError.oversized
            }
            toolTokens = tokens
            return []
        }
        return delta.isEmpty ? [] : [.content(delta)]
    }

    /// Inkling sections: `<|content_invoke_tool_json|>` … `<|end_message|>`
    /// buffers tool-call JSON, whose header name (after `<|message_model|>`)
    /// must match; thinking and headers are dropped. `delta` arrives already
    /// filtered to answer text by the generation loop.
    private func consumeInkling(tokenID: Int32, delta: String) throws -> [StructuredAssistantEvent] {
        guard var channels = inklingChannels, let marks = tokenizer.inklingTokens else {
            failed = true
            throw ToolCallParserError.malformed
        }
        let previous = channels.current
        let channel = channels.classify(tokenID)
        inklingChannels = channels

        // An open tool call ends only with `<|end_message|>`; any other
        // structural token (a new section included) fails before the next
        // section could emit text.
        if channel == .control, let tokens = toolTokens {
            toolTokens = nil
            guard tokenID == marks.endMessage, previous == .toolCall else {
                failed = true
                throw ToolCallParserError.malformed
            }
            do {
                let call = try InklingToolCallParser().parse(
                    tokenizer.decode(tokens, skipSpecialTokens: false),
                    allowedTools: allowedTools,
                    id: idGenerator(),
                    headerName: toolHeader)
                emittedCalls += 1
                return [.toolCall(call)]
            } catch {
                failed = true
                throw error
            }
        }
        if tokenID == marks.messageModel {
            headerTokens = []
            return []
        }
        if tokenID == marks.contentInvokeToolJSON {
            toolHeader = tokenizer.decode(headerTokens, skipSpecialTokens: true)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            toolTokens = []
            return []
        }
        if channel == .control { return [] }
        switch channel {
        case .header:
            headerTokens.append(tokenID)
            return []
        case .toolCall:
            guard var tokens = toolTokens else { return [] }
            tokens.append(tokenID)
            guard tokens.count * MemoryLayout<Int32>.size <= InklingToolCallParser.maximumBytes else {
                failed = true
                throw ToolCallParserError.oversized
            }
            toolTokens = tokens
            return []
        case .content, .unframed:
            return delta.isEmpty ? [] : [.content(delta)]
        case .reasoning, .control:
            return []
        }
    }

    public func finish() throws {
        guard !failed, toolTokens == nil else {
            throw ToolCallParserError.malformed
        }
    }

    public var hasToolCalls: Bool { emittedCalls > 0 }
}
