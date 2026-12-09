import Foundation
import Testing
@testable import TurboFieldfare

/// The Swift rendering of the Qwen4 chat template against prompts rendered
/// by Transformers from the pinned `chat_template.jinja`
/// (`Scripts/qwen4/chat_template_golden.py`), plus the Qwen4 dialect's
/// tokenizer behavior on the ChatML fixture tokenizer.
@Suite("Qwen4 template")
struct Qwen4TemplateTests {

    struct Golden: Decodable {
        struct Call: Decodable {
            let id: String
            let name: String
            let arguments_json: String
        }
        struct Message: Decodable {
            let role: String
            let content: String?
            let reasoning: String?
            let tool_call_id: String?
            let tool_calls: [Call]?
        }
        struct Tool: Decodable {
            let name: String
            let description: String
            let parameters: JSONValue
        }
        struct Case: Decodable {
            let name: String
            let effort: String
            let qwen4Effort: String
            let messages: [Message]
            let tools: [Tool]
            let rendered: String
        }
        let cases: [Case]
    }

    static let golden: Golden = {
        let url = Bundle.module.url(forResource: "chat-template-golden", withExtension: "json",
                                    subdirectory: "Fixtures/Qwen4")!
        return try! JSONDecoder().decode(Golden.self, from: Data(contentsOf: url))
    }()

    static func messages(_ input: [Golden.Message]) throws -> [GFTokenizer.Message] {
        try input.map { m in
            GFTokenizer.Message(
                role: try #require(GFTokenizer.Role(rawValue: m.role)),
                content: m.content,
                toolCalls: try (m.tool_calls ?? []).map { call in
                    GFTokenizer.HistoricalToolCall(
                        id: call.id, name: call.name,
                        arguments: try JSONDecoder().decode(JSONValue.self,
                                                            from: Data(call.arguments_json.utf8)),
                        argumentsJSON: call.arguments_json)
                },
                toolCallID: m.tool_call_id,
                reasoning: m.reasoning)
        }
    }

    @Test("Golden prompts render byte for byte",
          arguments: Qwen4TemplateTests.golden.cases.map(\.name))
    func goldenPrompt(_ name: String) throws {
        let golden = try #require(Self.golden.cases.first { $0.name == name })
        let effort = try #require(ReasoningEffort(parsing: golden.effort))
        #expect(Qwen4ReasoningEffort(effort).rawValue == golden.qwen4Effort)
        let rendered = try Qwen4ChatTemplate.render(
            messages: try Self.messages(golden.messages),
            tools: golden.tools.map {
                GFTokenizer.FunctionDefinition(name: $0.name, description: $0.description,
                                               parameters: $0.parameters)
            },
            reasoningEffort: effort)
        #expect(rendered == golden.rendered)
    }

    @Test func goldenCoversEveryLevelAndToolPath() {
        let cases = Self.golden.cases
        #expect(Set(cases.map(\.qwen4Effort)) == ["off", "low", "high", "xhigh"])
        #expect(cases.contains { $0.messages.contains { $0.role == "tool" } })
        #expect(cases.contains { !$0.tools.isEmpty })
    }

    @Test func effortLevelsMapByValue() {
        #expect(Qwen4ReasoningEffort(.none) == .off)
        #expect(Qwen4ReasoningEffort(.level(0)) == .off)
        #expect(Qwen4ReasoningEffort(.level(0.3)) == .low)
        #expect(Qwen4ReasoningEffort(.medium) == .high)
        #expect(Qwen4ReasoningEffort(.default) == .high)
        #expect(Qwen4ReasoningEffort(.level(0.95)) == .xhigh)
    }

    /// Each dialect lists its own levels; a Qwen4 level maps back to itself.
    @Test func levelsAreTheDialectsOwn() {
        #expect(ReasoningEffort.levelNames(for: .qwen4) == ["off", "low", "high", "xhigh"])
        #expect(ReasoningEffort.levelNames(for: .inkling)
                == ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
        #expect(ReasoningEffort.levelNames(for: .gemma).isEmpty)
        #expect(ReasoningEffort.levelNames(for: .chatml).isEmpty)
        #expect(ReasoningEffort.defaultLevelName(for: .qwen4) == "high")
        #expect(ReasoningEffort.defaultLevelName(for: .inkling) == "high")
        for level in Qwen4ReasoningEffort.ordered {
            let effort = ReasoningEffort(parsing: level.rawValue, dialect: .qwen4)
            #expect(effort.map(Qwen4ReasoningEffort.init) == level)
        }
        // Qwen4 accepts only its own names; Inkling's names and numbers.
        #expect(ReasoningEffort(parsing: "medium", dialect: .qwen4) == nil)
        #expect(ReasoningEffort(parsing: "0.5", dialect: .qwen4) == nil)
        #expect(ReasoningEffort(parsing: "off", dialect: .inkling) == nil)
        #expect(ReasoningEffort(parsing: "0.5", dialect: .inkling) == .level(0.5))
        #expect(ReasoningEffort(parsing: "high", dialect: .gemma) == nil)
        // A request may also use the shared names, mapped onto the levels.
        #expect(ReasoningEffort(parsingRequest: "off", dialect: .qwen4) == ReasoningEffort.none)
        #expect(ReasoningEffort(parsingRequest: "medium", dialect: .qwen4)
                .map(Qwen4ReasoningEffort.init) == .high)
        #expect(ReasoningEffort(parsingRequest: "off", dialect: .inkling) == nil)
    }

    @Test func argumentsWithoutJSONTextUseSortedKeys() throws {
        let call = GFTokenizer.HistoricalToolCall(
            id: "c", name: "f",
            arguments: .object(["b": .array([.integer(1), .bool(false)]), "a": .string("x")]))
        #expect(try Qwen4ChatTemplate.renderToolCall(call) == """
            <tool_call>
            <function=f>
            <parameter=a>
            x
            </parameter>
            <parameter=b>
            [1, false]
            </parameter>
            </function>
            </tool_call>
            """)
    }

    // MARK: - Dialect on the fixture tokenizer

    func qwen4Tokenizer() async throws -> GFTokenizer {
        try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder()).adapted(to: .qwen4)
    }

    @Test func qwen4FamilyAdoptsTheChatMLTokenizer() async throws {
        let chatml = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder())
        #expect(chatml.dialect == .chatml)
        #expect(chatml.adapted(to: .qwen36).dialect == .chatml)
        let qwen4 = chatml.adapted(to: .qwen4)
        #expect(qwen4.dialect == .qwen4)
        #expect(GFTokenizer.dialect(of: .qwen4) == .qwen4)
        try qwen4.requireDialect(of: .qwen4)
        #expect(throws: GFTokenizerError.self) { try chatml.requireDialect(of: .qwen4) }
        #expect(qwen4.stopTokenIDs == chatml.stopTokenIDs)
        #expect(qwen4.thinkStartID == chatml.thinkStartID)
    }

    @Test func applyChatTemplateUsesTheQwen4Format() async throws {
        let tok = try await qwen4Tokenizer()
        let text = try tok.applyChatTemplate([.init(role: .user, content: "Hi")],
                                             reasoningEffort: .none)
        #expect(text == "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                + "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>")
        let tools = try tok.encodeToolChat(
            messages: [.init(role: .user, content: "Hi")],
            tools: [.init(name: "f", description: "d", parameters: .object([:]))])
        #expect(tok.decode(tools, skipSpecialTokens: false).hasSuffix("<|im_start|>assistant\n<think>"))
        #expect(tools.last == tok.thinkStartID)
    }

    @Test func textContinuationOpensThinking() async throws {
        let tok = try await qwen4Tokenizer()
        let ids = tok.encodeTextContinuation(userContent: " Next ")
        #expect(ids.first == tok.endOfTurnID)
        #expect(tok.decode(Array(ids.dropFirst()), skipSpecialTokens: false)
                == "\n<|im_start|>user\n Next <|im_end|>\n<|im_start|>assistant\n<think>")
    }

    @Test func thinkingGoesToTheReasoningStream() async throws {
        let tok = try await qwen4Tokenizer()
        let prompt = tok.encode("<|im_start|>assistant\n<think>", addBOS: false)
        var stream = AssistantTextStream(tokenizer: tok, promptIDs: prompt)
        var visible = "", reasoning = ""
        for id in tok.encode("plan it</think>Hello there!", addBOS: false) {
            visible += stream.push(id)
            reasoning += stream.takeReasoning()
        }
        visible += stream.flush()
        reasoning += stream.takeReasoning()
        #expect(visible == "Hello there!")
        #expect(reasoning == "plan it")

        // Thinking off: the prompt closes `</think>`, the turn is visible.
        let closed = tok.encode("<|im_start|>assistant\n<think></think>", addBOS: false)
        var plain = AssistantTextStream(tokenizer: tok, promptIDs: closed)
        var text = ""
        for id in tok.encode("Hello there!", addBOS: false) { text += plain.push(id) }
        #expect(text + plain.flush() == "Hello there!")
        #expect(plain.takeReasoning().isEmpty)
    }

    @Test func toolCallsDecodeAfterThinking() async throws {
        let tok = try await qwen4Tokenizer()
        let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: ["get_weather"],
                                                 idGenerator: { "call_fixed" })
        var stream = AssistantTextStream(
            tokenizer: tok, promptIDs: tok.encode("<think>", addBOS: false))
        var events: [StructuredAssistantEvent] = []
        let output = "plan</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n"
            + "</parameter>\n</function>\n</tool_call>"
        for id in tok.encode(output, addBOS: false) {
            events += try decoder.consume(tokenID: id, delta: stream.push(id))
        }
        try decoder.finish()
        #expect(decoder.hasToolCalls)
        #expect(events.count == 1)
        guard case .toolCall(let call)? = events.first else {
            Issue.record("expected a tool call")
            return
        }
        #expect(call.name == "get_weather")
    }

    /// The generation prompt opens `<think>`; a well-formed tool call the
    /// model writes while reasoning is part of the thought and must not
    /// run. Only the call after `</think>` becomes an event, and a
    /// `<think>` inside the answer hides a later call too.
    @Test func toolCallsInsideReasoningStayInert() async throws {
        let tok = try await qwen4Tokenizer()
        let call = { (city: String) in
            "<tool_call>\n<function=get_weather>\n<parameter=city>\n\(city)\n"
                + "</parameter>\n</function>\n</tool_call>"
        }
        let promptIDs = tok.encode("<|im_start|>assistant\n<think>", addBOS: false)
        let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: ["get_weather"],
                                                 promptIDs: promptIDs, idGenerator: { "call_fixed" })
        var stream = AssistantTextStream(tokenizer: tok, promptIDs: promptIDs)
        var events: [StructuredAssistantEvent] = []
        let output = "I could call " + call("Rome") + " but</think>Sure." + call("Paris")
            + "<think>" + call("Oslo") + "</think>"
        for id in tok.encode(output, addBOS: false) {
            events += try decoder.consume(tokenID: id, delta: stream.push(id))
        }
        try decoder.finish()
        let calls = events.compactMap { if case .toolCall(let c) = $0 { c } else { nil } }
        #expect(calls.map(\.name) == ["get_weather"])
        #expect(calls.first?.argumentsJSON.contains("Paris") == true)
        #expect(!events.contains { if case .content(let t) = $0 { t.contains("Rome") } else { false } })
    }

    /// A literal `<think>` in a tool argument is argument text for both the
    /// text stream and the decoder: the answer after the call stays visible
    /// and nothing leaks into reasoning, with thinking on or off.
    @Test(arguments: ["<|im_start|>assistant\n<think>plan</think>", "<|im_start|>assistant\n<think>"])
    func thinkMarkersInsideToolArgumentsStayArgumentText(_ prompt: String) async throws {
        let tok = try await qwen4Tokenizer()
        let promptIDs = tok.encode(prompt, addBOS: false)
        let decoder = StructuredAssistantDecoder(tokenizer: tok, allowedTools: ["search"],
                                                 promptIDs: promptIDs, idGenerator: { "call_fixed" })
        var stream = AssistantTextStream(tokenizer: tok, promptIDs: promptIDs)
        let lead = promptIDs.last == tok.thinkStartID ? "ok</think>" : ""
        let output = lead + "<tool_call>\n<function=search>\n<parameter=query>\n<think>\n"
            + "</parameter>\n</function>\n</tool_call>Answer text."
        var events: [StructuredAssistantEvent] = []
        var reasoning = ""
        for id in tok.encode(output, addBOS: false) {
            events += try decoder.consume(tokenID: id, delta: stream.push(id))
            reasoning += stream.takeReasoning()
        }
        try decoder.finish()
        let calls = events.compactMap { if case .toolCall(let c) = $0 { c } else { nil } }
        let content = events.reduce(into: "") { if case .content(let t) = $1 { $0 += t } }
        #expect(calls.count == 1)
        #expect(calls.first?.argumentsJSON.contains("<think>") == true)
        #expect(content.contains("Answer text."))
        #expect(!reasoning.contains("Answer"))
    }
}
