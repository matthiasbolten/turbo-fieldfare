import Foundation
import Testing
@testable import TurboFieldfare

/// StructuredAssistantDecoder in ChatML mode: `<think>` suppression and
/// `<tool_call>` buffering driven by the fixture tokenizer's special-token IDs.
@Suite("ChatML decoder")
struct ChatMLDecoderTests {
    let tok: GFTokenizer

    init() async throws {
        self.tok = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder())
    }

    private func decoder(allowedTools: Set<String> = ["get_weather"]) -> StructuredAssistantDecoder {
        StructuredAssistantDecoder(tokenizer: tok,
                                   allowedTools: allowedTools,
                                   idGenerator: { "call_fixed" })
    }

    /// Feeds text through the streaming detokenizer so each token carries the
    /// same delta the generation loop would produce.
    private func feed(_ text: String,
                      into decoder: StructuredAssistantDecoder) throws -> [StructuredAssistantEvent] {
        var events: [StructuredAssistantEvent] = []
        var detok = GFDetokenizer(tokenizer: tok)
        for id in tok.encode(text, addBOS: false) {
            events += try decoder.consume(tokenID: id, delta: detok.push(id))
        }
        return events
    }

    private func visibleText(_ events: [StructuredAssistantEvent]) -> String {
        events.reduce(into: "") { result, event in
            if case .content(let delta) = event { result += delta }
        }
    }

    /// The detokenizer tail of a turn cut off inside `<think>` stays hidden;
    /// after `</think>` it is answer text.
    @Test("A tail held inside a think span stays hidden")
    func hiddenTail() throws {
        let thinking = decoder()
        _ = try feed("<think>still thinking", into: thinking)
        #expect(try thinking.consumeTail("é").isEmpty)

        let answering = decoder()
        _ = try feed("<think>done</think>Answer", into: answering)
        #expect(try answering.consumeTail("é") == [.content("é")])
    }

    @Test("Visible text streams through unchanged")
    func plainText() throws {
        let d = decoder()
        let events = try feed("Hello there!", into: d)
        #expect(visibleText(events) == "Hello there!")
        try d.finish()
        #expect(!d.hasToolCalls)
    }

    @Test("Think spans are suppressed, text after them is visible")
    func thinkSuppression() throws {
        let d = decoder()
        let events = try feed("<think>\nhidden reasoning\n</think>\n\nvisible answer", into: d)
        let text = visibleText(events)
        #expect(!text.contains("hidden reasoning"))
        #expect(text.contains("visible answer"))
        try d.finish()
    }

    @Test("Tool call markup inside a think span is not a call")
    func toolCallInsideThinkIsInert() throws {
        let d = decoder()
        let events = try feed(
            "<think><tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n"
                + "</function>\n</tool_call></think>Done.", into: d)
        try d.finish()
        #expect(!d.hasToolCalls)
        #expect(visibleText(events) == "Done.")
    }

    @Test("Tool call spans buffer and emit a parsed call")
    func toolCallBuffering() throws {
        let d = decoder()
        let events = try feed(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
            into: d)
        #expect(events == [.toolCall(ParsedToolCall(
            id: "call_fixed",
            name: "get_weather",
            arguments: .object(["city": .string("Paris")]),
            argumentsJSON: #"{"city":"Paris"}"#))])
        #expect(d.hasToolCalls)
        try d.finish()
    }

    @Test("Preamble text before the tool call stays visible")
    func preambleThenToolCall() throws {
        let d = decoder()
        let events = try feed(
            "Checking the weather now.\n\n<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
            into: d)
        #expect(visibleText(events) == "Checking the weather now.\n\n")
        #expect(d.hasToolCalls)
        try d.finish()
    }

    @Test("Unknown tool inside a call fails closed")
    func unknownToolFails() {
        let d = decoder(allowedTools: [])
        #expect(throws: ToolCallParserError.unknownTool("get_weather")) {
            _ = try feed(
                "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
                into: d)
        }
    }

    @Test("Nested tool-call start is malformed")
    func nestedToolCallStart() throws {
        let d = decoder()
        _ = try d.consume(tokenID: tok.toolCallStartID, delta: "")
        #expect(throws: ToolCallParserError.malformed) {
            _ = try d.consume(tokenID: tok.toolCallStartID, delta: "")
        }
    }

    @Test("Tool-call end without a start is malformed")
    func endWithoutStart() {
        let d = decoder()
        #expect(throws: ToolCallParserError.malformed) {
            _ = try d.consume(tokenID: tok.toolCallEndID, delta: "")
        }
    }

    /// Image markers belong to the prompt. A generated call that holds one
    /// fails before its text reaches the parser; outside a call the decoder
    /// is unchanged.
    @Test("A vision marker inside a tool call is malformed", arguments: Array(248_053...248_057))
    func visionMarkerInsideToolCall(_ marker: Int32) throws {
        let d = decoder()
        _ = try d.consume(tokenID: tok.toolCallStartID, delta: "")
        for id in tok.encode("<function=get_weather>", addBOS: false) {
            _ = try d.consume(tokenID: id, delta: "")
        }
        #expect(throws: ToolCallParserError.malformed) {
            _ = try d.consume(tokenID: marker, delta: "")
        }
    }

    /// Outside a tool call a generated image marker is not refused; the
    /// streaming detokenizer drops it like any special token, so the visible
    /// text has no marker. ChatML and Qwen4 share this path.
    @Test("A vision marker outside a tool call adds no visible text", arguments: [false, true])
    func visionMarkerOutsideToolCall(_ qwen4: Bool) throws {
        let tokenizer = qwen4 ? tok.adapted(to: .qwen4) : tok
        let d = StructuredAssistantDecoder(tokenizer: tokenizer, allowedTools: ["get_weather"],
                                           idGenerator: { "call_fixed" })
        var detok = GFDetokenizer(tokenizer: tokenizer)
        var events: [StructuredAssistantEvent] = []
        let ids = tokenizer.encode("Hello", addBOS: false) + [QwenMultimodalPromptRenderer.imageTokenID]
            + tokenizer.encode(" world", addBOS: false)
        for id in ids { events += try d.consume(tokenID: id, delta: detok.push(id)) }
        try d.finish()
        #expect(visibleText(events) == "Hello world")
    }

    @Test("Finish with an unterminated tool call is malformed")
    func unterminatedToolCall() throws {
        let d = decoder()
        _ = try d.consume(tokenID: tok.toolCallStartID, delta: "")
        #expect(throws: ToolCallParserError.malformed) {
            try d.finish()
        }
    }
}
