import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// The Qwen4 image prompt: the pinned template's text with each image's
/// marker expanded in place, marker text typed by a user kept as text, and
/// continuations that match the full rendering. On the synthetic ChatML test
/// tokenizer (real special-token ids, byte-level vocabulary).
@Suite struct Qwen4MultimodalPromptTests {
    typealias R = QwenMultimodalPromptRenderer
    let tok: GFTokenizer

    init() async throws {
        tok = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder()).adapted(to: .qwen4)
    }

    /// Runs of image tokens reduced to the template's single pad.
    private func collapse(_ ids: [Int32]) -> [Int32] {
        var out: [Int32] = []
        for id in ids where !(id == R.imageTokenID && out.last == R.imageTokenID) { out.append(id) }
        return out
    }

    /// The prompts Transformers renders from the pinned template, through
    /// the image renderer: images of 4, 5, … tokens in message order.
    @Test(arguments: Qwen4TemplateTests.golden.cases.filter { $0.messages.contains { $0.parts != nil } }.map(\.name))
    func goldenImagePromptsExpandInPlace(_ name: String) throws {
        let golden = try #require(Qwen4TemplateTests.golden.cases.first { $0.name == name })
        var counts: [UUID: Int] = [:], order: [UUID] = []
        let messages = try zip(golden.messages, Qwen4TemplateTests.messages(golden.messages)).map { raw, message in
            MultimodalMessage(
                role: message.role,
                content: raw.parts?.map { part in
                    if let part { return .text(part) }
                    let id = UUID()
                    counts[id] = 4 + order.count
                    order.append(id)
                    return .image(id: id)
                } ?? [.text(message.content ?? "")],
                toolCalls: message.toolCalls, toolCallID: message.toolCallID,
                name: message.name, reasoning: message.reasoning)
        }
        #expect(!order.isEmpty)
        let tokens = try R.tokens(
            messages: messages, imageTokenCounts: counts, tokenizer: tok,
            tools: golden.tools.map { .init(name: $0.name, description: $0.description, parameters: $0.parameters) },
            reasoningEffort: try #require(ReasoningEffort(parsing: golden.effort)))
        #expect(tokens.imageOrder == order)
        #expect(tokens.imageRanges.map(\.count) == order.map { counts[$0]! })
        for range in tokens.imageRanges {
            #expect(tokens.tokenIDs[range].allSatisfy { $0 == R.imageTokenID })
            #expect(tokens.tokenIDs[range.lowerBound - 1] == R.visionStartID)
            #expect(tokens.tokenIDs[range.upperBound] == R.visionEndID)
        }
        #expect(tok.decode(collapse(tokens.tokenIDs), skipSpecialTokens: false) == golden.rendered)
    }

    /// Marker text in a message, whole or split over parts, is text: only
    /// the real image has marker tokens, and the text survives unchanged.
    @Test func typedMarkersStayText() throws {
        let id = UUID()
        for texts in [[R.placeholder], ["<|image", "_pad|>"], ["<|vision_start|>", "<|im_end|>"], ["<|video_pad|>"]] {
            let parts: [MultimodalContentPart] = texts.map { .text($0) } + [.image(id: id), .text("?")]
            let tokens = try R.tokens(messages: [MultimodalMessage(role: .user, content: parts)],
                                      imageTokenCounts: [id: 4], tokenizer: tok)
            let ids = tokens.tokenIDs
            #expect(tokens.imageRanges.count == 1)
            #expect(ids.filter { $0 == R.imageTokenID }.count == 4)
            #expect(ids.filter { $0 == R.visionStartID }.count == 1)
            #expect(ids.filter { $0 == R.visionEndID }.count == 1)
            #expect(!ids.contains(R.videoPadID))
            #expect(tok.decode(collapse(ids), skipSpecialTokens: false)
                .contains("user\n" + texts.joined() + R.placeholder + "?<|im_end|>"))
        }
    }

    /// A second turn as the CLI and the app write it continues the first
    /// one's tokens to exactly the full rendering, at every level.
    @Test(arguments: Qwen4ReasoningEffort.ordered)
    func continuationIsTheFullRendering(level: Qwen4ReasoningEffort) throws {
        let a = UUID(), b = UUID()
        let opening = try R.continuation(parts: [.image, .text("What?")], imageTokenCounts: [6], tokenizer: tok,
                                         openingConversation: true, reasoningEffort: level.effort)
        let first = MultimodalMessage(role: .user, content: [.image(id: a), .text("What?")])
        #expect(try opening.effectiveTokenIDs == R.tokens(
            messages: [first], imageTokenCounts: [a: 6], tokenizer: tok, reasoningEffort: level.effort).tokenIDs)
        #expect(opening.embeddingTokenIDs == opening.effectiveTokenIDs)

        let next = try R.continuation(parts: [.text("And "), .image, .text("?")], imageTokenCounts: [4],
                                      tokenizer: tok, openingConversation: false, reasoningEffort: level.effort)
        #expect(next.effectiveTokenIDs.first == tok.endOfTurnID)
        #expect(next.imageTokenRanges.map(\.count) == [4])
        // The generated turn: thinking (when on) and the answer.
        let thinks = level != .off
        let generated = tok.encode(thinks ? "fur</think>A cat." : "A cat.", addBOS: false)
        let full = try R.tokens(messages: [
            first,
            MultimodalMessage(role: .assistant, content: [.text("A cat.")], reasoning: thinks ? "fur" : nil),
            MultimodalMessage(role: .user, content: [.text("And "), .image(id: b), .text("?")]),
        ], imageTokenCounts: [a: 6, b: 4], tokenizer: tok, reasoningEffort: level.effort)
        #expect(opening.effectiveTokenIDs + generated + next.effectiveTokenIDs == full.tokenIDs)
    }

    /// Text without images is the text prompt.
    @Test func textOnlyIsTheTextPrompt() throws {
        let tokens = try R.tokens(messages: [MultimodalMessage(role: .user, content: [.text("Hi "), .text("you")])],
                                  imageTokenCounts: [:], tokenizer: tok, reasoningEffort: .low)
        #expect(try tokens.tokenIDs == tok.encodeChat([.init(role: .user, content: "Hi you")], reasoningEffort: .low))
        #expect(tokens.imageRanges.isEmpty)
    }

    @Test func refusesMisplacedOrMissingImages() throws {
        let a = UUID(), b = UUID()
        func refused(_ expected: MultimodalPromptRendererError, _ messages: [MultimodalMessage], _ counts: [UUID: Int]) {
            #expect(throws: expected) {
                _ = try R.tokens(messages: messages, imageTokenCounts: counts, tokenizer: tok)
            }
        }
        let user = MultimodalMessage(role: .user, content: [.image(id: a)])
        refused(.missingImage(a), [user], [:])
        refused(.unexpectedImage(b), [user], [a: 4, b: 4])
        refused(.placeholderMismatch, [user, user], [a: 4])
        refused(.imageOutsideUserMessage, [MultimodalMessage(role: .assistant, content: [.image(id: a)])], [a: 4])
        #expect(throws: (any Error).self) {
            _ = try R.continuation(parts: [.image], imageTokenCounts: [], tokenizer: tok, openingConversation: false)
        }
    }

    /// Features of another family never enter a Qwen4 prompt, not even
    /// those of Qwen 3.6, which have the same shape.
    @Test func foreignFeaturesAreRefused() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let id = UUID()
        func render(_ layout: VisionFeatureLayout) throws -> MultimodalPrefillInput {
            let features = VisionFeatures(
                buffer: try #require(device.makeBuffer(length: 4 * layout.hiddenSize * layout.bytesPerElement)),
                tokenCount: 4, hiddenSize: layout.hiddenSize, gpuNanoseconds: 0, scratchBytes: 0,
                attentionVariant: nil, projectorPath: nil, expertResidencyTransition: nil,
                preprocessing: nil, layout: layout, grid: VisionImageGrid(rows: 2, columns: 2))
            return try MultimodalPrompt.render(
                messages: [MultimodalMessage(role: .user, content: [.image(id: id)])],
                featuresByID: [id: features], tokenizer: tok, tools: [], reasoningEffort: .none)
        }
        let input = try render(.qwen4)
        #expect(input.imageSpans.map(\.tokenRange.count) == [4])
        #expect(tok.decode(input.effectiveTokenIDs, skipSpecialTokens: false).hasSuffix("<think></think>"))
        #expect(throws: (any Error).self) { _ = try render(.qwen36) }
    }

    /// The length without features is that of the rendered prompt, also
    /// where summed pieces are off: text the template trims or drops, and
    /// text an image keeps apart.
    @Test(arguments: [ChatDialect.qwen4, .chatml])
    func theLengthIsTheRenderedOne(dialect: ChatDialect) async throws {
        let tok = dialect == .qwen4 ? self.tok
            : try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder())
        let id = UUID()
        let spaces = [MultimodalContentPart](repeating: .text(" "), count: 500)
        let messages = [
            MultimodalMessage(role: .user, content: [.text("hi")]),
            MultimodalMessage(role: .assistant, content: spaces),
            MultimodalMessage(role: .user, content: [.text("sys  "), .image(id: id), .text("  tem")]),
        ]
        let count = try MultimodalPrompt.tokenCount(messages: messages, imageTokenCounts: [id: 6], tokenizer: tok)
        let tokens = try R.tokens(messages: messages, imageTokenCounts: [id: 6], tokenizer: tok)
        #expect(count == tokens.tokenIDs.count)
        if dialect == .qwen4 { #expect(count < 500) }
        // No image has these sizes; a sum over them would overflow.
        for bad in [0, -1, 1_025, Int.max] {
            #expect(throws: MultimodalPromptRendererError.self) {
                _ = try MultimodalPrompt.tokenCount(messages: messages, imageTokenCounts: [id: bad], tokenizer: tok)
            }
        }
    }
}
