import Foundation
import Testing
@testable import TurboFieldfare

/// Inkling 2 dialect against a synthetic tokenizer fixture: a byte-level BPE
/// vocab plus Inkling's named special tokens at their real IDs, with the
/// pinned `chat_template.jinja` alongside. Expected strings are derived from
/// that template by hand.
@Suite("Inkling template")
struct InklingTemplateTests {
    let tok: GFTokenizer

    init() async throws {
        self.tok = try await GFTokenizer.load(from: Self.fixtureFolder())
    }

    static func fixtureFolder() throws -> URL {
        try #require(Bundle.module.url(
            forResource: "InklingTokenizer",
            withExtension: nil,
            subdirectory: "Fixtures"))
    }

    private typealias Message = GFTokenizer.Message
    private static let effort = "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"

    @Test("Fixture resolves to the inkling dialect with the real IDs")
    func dialectAndSpecialTokens() throws {
        #expect(tok.dialect == .inkling)
        let marks = try #require(tok.inklingTokens)
        #expect(marks.messageUser == 200_000)
        #expect(marks.messageModel == 200_001)
        #expect(marks.messageSystem == 200_002)
        #expect(marks.messageTool == 200_003)
        #expect(marks.contentText == 200_004)
        #expect(marks.endSampling == 200_006)
        #expect(marks.contentThinking == 200_008)
        #expect(marks.endMessage == 200_010)
        #expect(marks.messageUser == InklingMultimodalPromptRenderer.messageUserID)
        #expect(marks.contentImage == InklingMultimodalPromptRenderer.contentImageID)
        #expect(marks.endMessage == InklingMultimodalPromptRenderer.endMessageID)
        #expect(marks.contentXML == 200_024)
        #expect(marks.contentInvokeToolJSON == 200_049)
        #expect(tok.eosID == 200_006)
        #expect(tok.endOfTurnID == 200_006)
        #expect(tok.padID == 199_999)
        #expect(tok.vocabSize == 201_024)
        #expect(tok.stopTokenIDs == [200_006, 199_999, 200_000, 200_002, 200_003])
    }

    @Test("Inkling has no BOS prefix")
    func noBOS() {
        #expect(tok.encode("Hi", addBOS: true) == tok.encode("Hi", addBOS: false))
    }

    @Test("A user turn follows the default effort entry; no generation prompt")
    func singleUserTurn() throws {
        let rendered = try tok.applyChatTemplate([Message(role: .user, content: "Hi")])
        #expect(rendered == Self.effort + "<|message_user|><|content_text|>Hi<|end_message|>")
    }

    @Test("System messages precede the effort entry; content is not trimmed")
    func systemThenEffort() throws {
        let rendered = try tok.applyChatTemplate([
            Message(role: .system, content: "Be brief."),
            Message(role: .developer, content: "Use German."),
            Message(role: .user, content: " Hi\n"),
        ])
        #expect(rendered
            == "<|message_system|><|content_text|>Be brief.<|end_message|>"
            + "<|message_system|><|content_text|>Use German.<|end_message|>"
            + Self.effort
            + "<|message_user|><|content_text|> Hi\n<|end_message|>")
    }

    @Test("Assistant turns end with end-sampling")
    func multiTurn() throws {
        let rendered = try tok.applyChatTemplate([
            Message(role: .user, content: "Hi"),
            Message(role: .assistant, content: "Hello"),
            Message(role: .user, content: "Again"),
        ])
        #expect(rendered
            == Self.effort
            + "<|message_user|><|content_text|>Hi<|end_message|>"
            + "<|message_model|><|content_text|>Hello<|end_message|><|content_model_end_sampling|>"
            + "<|message_user|><|content_text|>Again<|end_message|>")
    }

    @Test("Only system messages: the effort entry comes last")
    func onlySystem() throws {
        let rendered = try tok.applyChatTemplate([Message(role: .system, content: "S")])
        #expect(rendered == "<|message_system|><|content_text|>S<|end_message|>" + Self.effort)
    }

    @Test("A system message after the conversation renders in place, as the template does")
    func lateSystemRendersInPlace() throws {
        let rendered = try tok.applyChatTemplate([
            Message(role: .user, content: "Hi"),
            Message(role: .system, content: "late"),
        ])
        #expect(rendered == Self.effort
            + "<|message_user|><|content_text|>Hi<|end_message|>"
            + "<|message_system|><|content_text|>late<|end_message|>")
    }

    @Test("Array content renders one section per text part")
    func textPartsRenderSeparately() throws {
        let rendered = try tok.applyChatTemplate([
            Message(role: .user, content: "onetwo", textParts: ["one", "two"]),
            Message(role: .assistant, content: "ab", textParts: ["a", "b"]),
        ])
        #expect(rendered == Self.effort
            + "<|message_user|><|content_text|>one<|end_message|>"
            + "<|message_user|><|content_text|>two<|end_message|>"
            + "<|message_model|><|content_text|>a<|end_message|>"
            + "<|message_model|><|content_text|>b<|end_message|><|content_model_end_sampling|>")
    }

    @Test("Effort levels render like the template", arguments: [
        (ReasoningEffort.none, "0"),
        (.minimal, "0.1"),
        (.low, "0.2"),
        (.medium, "0.7"),
        (.high, "0.9"),
        (.xhigh, "0.99"),
        (.max, "0.99"),
        (.level(0.5), "0.5"),
        (.level(0), "0"),
    ])
    func effortRendering(effort: ReasoningEffort, text: String) throws {
        let rendered = try tok.applyChatTemplate([Message(role: .user, content: "x")],
                                                 reasoningEffort: effort)
        #expect(rendered.hasPrefix(
            "<|message_system|><|content_text|>Thinking effort level: \(text)<|end_message|>"))
    }

    @Test("Effort outside 0...0.99 is rejected")
    func effortRange() {
        #expect(throws: GFTokenizerError.self) {
            _ = try tok.applyChatTemplate([Message(role: .user, content: "x")],
                                          reasoningEffort: .level(1.0))
        }
        #expect(ReasoningEffort(parsing: "xhigh") == .xhigh)
        #expect(ReasoningEffort(parsing: "0.3") == .level(0.3))
        #expect(ReasoningEffort(parsing: "1.5") == nil)
        #expect(ReasoningEffort(parsing: "huge") == nil)
    }

    @Test("Tools, historical calls and tool results render like the template")
    func toolConversation() throws {
        let tools = [GFTokenizer.FunctionDefinition(
            name: "get_weather",
            description: "Get weather",
            parameters: .object([
                "type": .string("object"),
                "properties": .object(["city": .object(["type": .string("string")])]),
                "required": .array([.string("city")]),
            ]))]
        let messages = [
            Message(role: .user, content: "Weather in Paris?"),
            Message(role: .assistant, content: nil, toolCalls: [
                .init(id: "c1", name: "get_weather",
                      arguments: .object(["units": .string("metric"), "city": .string("Paris")])),
            ]),
            Message(role: .tool, content: "{\"temp\":20}", toolCallID: "c1"),
        ]
        let rendered = try InklingChatTemplate.render(messages: messages, tools: tools,
                                                      reasoningEffort: .default)
        #expect(rendered
            == "<|message_system|>tool_declare<|content_xml|>"
            + #"[{"description":"Get weather","name":"get_weather","parameters":{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"},"type":"function"}]"#
            + "<|end_message|>"
            + Self.effort
            + "<|message_user|><|content_text|>Weather in Paris?<|end_message|>"
            + "<|message_model|>get_weather<|content_invoke_tool_json|>"
            + #"{"name":"get_weather","args":{"city":"Paris","units":"metric"}}"#
            + "<|end_message|><|content_model_end_sampling|>"
            + "<|message_tool|>get_weather<|content_text|>{\"temp\":20}<|end_message|>")

        // encodeToolChat encodes the same text, markers as single tokens.
        let ids = try tok.encodeToolChat(messages: messages, tools: tools)
        #expect(ids == tok.encode(rendered, addBOS: false))
        #expect(ids.first == 200_002)
        #expect(ids.contains(200_024))
        #expect(ids.filter { $0 == 200_049 }.count == 1)
        #expect(ids.last == 200_010)
    }

    @Test("Assistant text plus tool call; empty text is omitted")
    func assistantTextAndCall() throws {
        let call = GFTokenizer.HistoricalToolCall(id: "c", name: "f", arguments: .object([:]))
        let withText = try InklingChatTemplate.render(
            messages: [Message(role: .user, content: "u"),
                       Message(role: .assistant, content: "Let me check.", toolCalls: [call])],
            tools: [], reasoningEffort: .default)
        #expect(withText.hasSuffix(
            "<|message_model|><|content_text|>Let me check.<|end_message|>"
            + #"<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{}}<|end_message|>"#
            + "<|content_model_end_sampling|>"))
        let emptyText = try InklingChatTemplate.render(
            messages: [Message(role: .user, content: "u"),
                       Message(role: .assistant, content: "", toolCalls: [call])],
            tools: [], reasoningEffort: .default)
        #expect(!emptyText.contains("<|message_model|><|content_text|>"))
    }

    /// The template sorts only top-level argument keys (`dictsort`); nested
    /// values go through `tojson` without `sort_keys`, keeping the member
    /// order of the JSON the client sent.
    @Test("Nested tool arguments keep their member order")
    func nestedArgumentOrder() throws {
        let raw = #"{"z": 1, "opts": {"z": true, "a": [{"y": 1, "b": 2}]}, "a": "x"}"#
        let arguments = try JSONDecoder().decode(JSONValue.self, from: Data(raw.utf8))
        let ordered = try InklingChatTemplate.renderToolCall(name: "f", arguments: arguments, argumentsJSON: raw)
        #expect(ordered.contains(#"{"name":"f","args":{"a":"x","opts":{"z":true,"a":[{"y":1,"b":2}]},"z":1}}"#),
                "\(ordered)")

        // Without JSON text, or with text that encodes other arguments, keys are sorted.
        let sorted = #"{"name":"f","args":{"a":"x","opts":{"a":[{"b":2,"y":1}],"z":true},"z":1}}"#
        #expect(try InklingChatTemplate.renderToolCall(name: "f", arguments: arguments).contains(sorted))
        #expect(try InklingChatTemplate.renderToolCall(name: "f", arguments: arguments,
                                                       argumentsJSON: #"{"a":"other"}"#).contains(sorted))
        #expect(try InklingChatTemplate.renderToolCall(name: "f", arguments: arguments,
                                                       argumentsJSON: #"{"a":"x","a":"x"}"#).contains(sorted))

        // Numbers render as Python's json.loads + tojson does.
        let numbers = #"{"n": {"f": 1.0, "e": 1E5, "small": 0.00001, "big": 1e16, "i": -0, "x": 12345678901234567890, "d": 2.50}}"#
        let parsedNumbers = try JSONDecoder().decode(JSONValue.self, from: Data(numbers.utf8))
        #expect(try InklingChatTemplate.renderToolCall(name: "f", arguments: parsedNumbers, argumentsJSON: numbers)
            .contains(#""args":{"n":{"f":1.0,"e":100000.0,"small":1e-05,"big":1e+16,"i":0,"x":12345678901234567890,"d":2.5}}}"#))

        // The text's formatting is not part of the call's identity.
        #expect(GFTokenizer.HistoricalToolCall(id: "c", name: "f", arguments: arguments, argumentsJSON: raw)
                == GFTokenizer.HistoricalToolCall(id: "c", name: "f", arguments: arguments))
    }

    @Test("JSON follows Python json.dumps(ensure_ascii=False, compact)")
    func canonicalJSON() throws {
        #expect(try InklingJSON.string(.string("a\"b\\c\nd\u{01}é/")) == "\"a\\\"b\\\\c\\nd\\u0001é/\"")
        #expect(try InklingJSON.string(.object([
            "b": .integer(2), "B": .bool(true), "a": .array([.null, .number(1.5)]),
        ])) == #"{"B":true,"a":[null,1.5],"b":2}"#)
    }

    /// The template closes the message, so this text has every mark an image
    /// has around its token, except the start of an image section.
    @Test("Text ending in image marks is not an image")
    func textEndingInImageMarks() throws {
        let text = "What is <|content_image|><|unused_200054|>"
        let first = tok.encode(try tok.applyChatTemplate([Message(role: .user, content: text)]),
                               addBOS: false)
        for tokens in [first, tok.encodeTextContinuation(userContent: text)] {
            #expect(Array(tokens.suffix(3)) == [200_005, 200_054, 200_010])
            // A stored chat tells typed markers by their spelling.
            for marker in InklingMultimodalPromptRenderer.imageMarkers {
                #expect(text.contains(marker.text) && tokens.count { $0 == marker.id } == 1)
            }
            #expect(InklingMultimodalPromptRenderer.imageRuns(in: tokens).isEmpty)
        }
    }

    @Test("Text continuation bridges end-sampling to a new user section")
    func textContinuation() {
        let bridge = tok.encodeTextContinuation(userContent: "More")
        #expect(bridge.first == 200_006)
        #expect(Array(bridge.dropFirst()) == tok.encode(
            "<|message_user|><|content_text|>More<|end_message|>", addBOS: false))
        #expect(bridge[1] == 200_000)
        #expect(bridge.last == 200_010)
    }
}

extension InklingTemplateTests {
    /// A conversation that returns to its prompt snapshot prefills the
    /// previous answer as these tokens. They have to be exactly what a full
    /// render of the transcript puts there, or the live chat and a fresh
    /// render (history replay, the server) would show the model different
    /// contexts.
    @Test("The rendered assistant turn bridges two prompts", arguments: [
        "Paris.", "", "  spaced \n answer\n", "Zürich – 東京 🚀",
    ])
    func assistantTurnBridgesTwoPrompts(answer: String) throws {
        for effort in [ReasoningEffort.default, .low, .level(0.5)] {
            let first = [Message(role: .user, content: "Capital of France?")]
            let opening = try tok.encodeChat(first, reasoningEffort: effort)
            let turn = try #require(tok.encodeAssistantTurn(content: answer))
            let follow = tok.encodeTextContinuation(userContent: "And of Italy?",
                                                    reasoningEffort: effort)
            let full = try tok.encodeChat(
                first + [Message(role: .assistant, content: answer),
                         Message(role: .user, content: "And of Italy?")],
                reasoningEffort: effort)
            #expect(opening + turn + follow == full)
        }
    }
}
