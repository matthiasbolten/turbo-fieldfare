import Foundation
import Testing
@testable import TurboFieldfare

/// Inkling 2 output handling: section tracking, the answer-only text stream
/// used by the generation loop, and tool-call decoding.
@Suite("Inkling decoder")
struct InklingDecoderTests {
    let tok: GFTokenizer

    init() async throws {
        self.tok = try await GFTokenizer.load(from: InklingTemplateTests.fixtureFolder())
    }

    private static let thinkingThenAnswer =
        "<|message_model|><|content_thinking|>secret plan<|end_message|>"
        + "<|message_model|><|content_text|>The answer is 4.<|end_message|>"

    private static let toolCall =
        "<|message_model|>get_weather<|content_invoke_tool_json|>"
        + #"{"name":"get_weather","args":{"city":"Paris"}}"#
        + "<|end_message|>"

    /// The generation loop's visible text for `text` (as model output).
    private func streamedText(_ text: String) -> String {
        var stream = AssistantTextStream(tokenizer: tok)
        var out = ""
        for id in tok.encode(text, addBOS: false) { out += stream.push(id) }
        return out + stream.flush()
    }

    /// Feeds model output through the loop's text stream and the decoder, as
    /// the server does.
    private func decode(_ text: String,
                        allowedTools: Set<String> = ["get_weather"]) throws
        -> (events: [StructuredAssistantEvent], decoder: StructuredAssistantDecoder) {
        let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: allowedTools,
                                                 idGenerator: { "call_fixed" })
        var stream = AssistantTextStream(tokenizer: tok)
        var events: [StructuredAssistantEvent] = []
        for id in tok.encode(text, addBOS: false) {
            events += try decoder.consume(tokenID: id, delta: stream.push(id))
        }
        return (events, decoder)
    }

    private func visible(_ events: [StructuredAssistantEvent]) -> String {
        events.reduce(into: "") { if case .content(let text) = $1 { $0 += text } }
    }

    @Test("Tracker classifies every section")
    func trackerSections() throws {
        var tracker = try #require(tok.makeChannelTracker())
        let marks = tracker.tokens
        let a = tok.encode("a", addBOS: false)[0]
        let sequence: [(Int32, InklingChannelTracker.Channel)] = [
            (a, .unframed),
            (marks.messageModel, .control), (a, .header),
            (marks.contentThinking, .control), (a, .reasoning),
            (marks.endMessage, .control), (a, .unframed),
            (marks.messageModel, .control), (marks.contentText, .control), (a, .content),
            (marks.endMessage, .control),
            (marks.messageModel, .control), (marks.contentInvokeToolJSON, .control), (a, .toolCall),
            (marks.endMessage, .control),
            (marks.messageModel, .control), (marks.contentToolError, .control), (a, .content),
            (marks.endSampling, .control), (a, .unframed),
        ]
        for (id, expected) in sequence {
            #expect(tracker.classify(id) == expected)
        }
    }

    @Test("The text stream shows only answer text")
    func answerOnly() {
        #expect(streamedText(Self.thinkingThenAnswer) == "The answer is 4.")
        #expect(streamedText(Self.toolCall) == "")
        #expect(streamedText("<|message_model|><|content_text|>Hi<|end_message|>"
                             + "<|message_model|><|content_text|> there<|end_message|>") == "Hi there")
    }

    @Test("Thinking text streams apart from the answer")
    func reasoningStreamsSeparately() throws {
        var stream = AssistantTextStream(tokenizer: tok)
        var answer = "", reasoning = ""
        for id in tok.encode(Self.thinkingThenAnswer, addBOS: false) {
            answer += stream.push(id)
            reasoning += stream.takeReasoning()
        }
        answer += stream.flush()
        reasoning += stream.takeReasoning()
        #expect(reasoning == "secret plan")
        #expect(answer == "The answer is 4.")
    }

    @Test("Decoder streams answer text and drops thinking")
    func decoderText() throws {
        let (events, decoder) = try decode(Self.thinkingThenAnswer)
        #expect(visible(events) == "The answer is 4.")
        try decoder.finish()
        #expect(!decoder.hasToolCalls)
    }

    @Test("Decoder emits a tool call with parsed arguments")
    func decoderToolCall() throws {
        let (events, decoder) = try decode(
            "<|message_model|><|content_thinking|>need weather<|end_message|>" + Self.toolCall)
        #expect(events == [.toolCall(ParsedToolCall(
            id: "call_fixed", name: "get_weather",
            arguments: .object(["city": .string("Paris")]),
            argumentsJSON: #"{"city":"Paris"}"#))])
        try decoder.finish()
        #expect(decoder.hasToolCalls)
    }

    @Test("Text before a tool call stays visible")
    func textThenToolCall() throws {
        let (events, _) = try decode(
            "<|message_model|><|content_text|>Checking.<|end_message|>" + Self.toolCall)
        #expect(visible(events) == "Checking.")
        #expect(events.contains { if case .toolCall = $0 { true } else { false } })
    }

    @Test("A header that disagrees with the JSON name is rejected")
    func headerMismatch() {
        #expect(throws: ToolCallParserError.malformed) {
            _ = try decode("<|message_model|>other<|content_invoke_tool_json|>"
                           + #"{"name":"get_weather","args":{}}"# + "<|end_message|>")
        }
    }

    @Test("Unknown tools are rejected")
    func unknownTool() {
        #expect(throws: ToolCallParserError.unknownTool("get_weather")) {
            _ = try decode(Self.toolCall, allowedTools: ["search"])
        }
    }

    /// A new section inside an open tool call fails at once; the answer text
    /// that follows never reaches a streaming client.
    @Test(arguments: ["<|message_model|><|content_text|>leaked<|end_message|>",
                      "<|content_text|>leaked<|end_message|>",
                      "<|content_invoke_tool_json|>{}<|end_message|>"])
    func sectionInsideAToolCallFailsBeforeText(_ tail: String) throws {
        let text = "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":" + tail
        let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: ["get_weather"],
                                                 idGenerator: { "call_fixed" })
        var stream = AssistantTextStream(tokenizer: tok)
        var events: [StructuredAssistantEvent] = []
        var thrown = false
        for id in tok.encode(text, addBOS: false) {
            do {
                events += try decoder.consume(tokenID: id, delta: stream.push(id))
            } catch {
                thrown = true
                break
            }
        }
        #expect(thrown)
        #expect(visible(events).isEmpty, "leaked \(visible(events))")
        #expect(throws: ToolCallParserError.malformed) { try decoder.finish() }
    }

    @Test("An unterminated tool call fails at finish")
    func unterminatedToolCall() throws {
        let (_, decoder) = try decode("<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":")
        #expect(throws: ToolCallParserError.malformed) { try decoder.finish() }
    }

    @Test("Parser accepts name + args and rejects other shapes")
    func parser() throws {
        let parser = InklingToolCallParser()
        let call = try parser.parse(#"{"name":"f","args":{"n":1,"tags":["x"]}}"#,
                                    allowedTools: ["f"], id: "i")
        #expect(call.arguments == .object(["n": .integer(1), "tags": .array([.string("x")])]))
        #expect(try parser.parse(#"{"name":"f"}"#, allowedTools: ["f"], id: "i").arguments
                == .object([:]))
        for bad in [#"{"name":"f","args":[1]}"#, #"{"name":"f","args":{},"x":1}"#,
                    #"{"name":"bad name","args":{}}"#, #"["f"]"#, "not json"] {
            #expect(throws: ToolCallParserError.malformed) {
                _ = try parser.parse(bad, allowedTools: ["f", "bad name"], id: "i")
            }
        }
    }
}
