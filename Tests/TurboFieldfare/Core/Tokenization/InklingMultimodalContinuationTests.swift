import Foundation
import Testing
@testable import TurboFieldfare

/// The Inkling image continuation is what a follow-up turn prefills onto the
/// KV of the previous one. Its tokens must be exactly the tail a full render
/// of the whole conversation would have; otherwise a resumed conversation and
/// a replayed one would see different prompts.
@Suite("Inkling image continuation")
struct InklingMultimodalContinuationTests {
    let tok: GFTokenizer

    init() async throws {
        self.tok = try await GFTokenizer.load(from: InklingTemplateTests.fixtureFolder())
    }

    @Test("A follow-up with images is the tail of the full render", arguments: [
        [MultimodalContinuationPart.text("And this one?"), .image],
        [.image, .image, .text("Compare them.")],
        [.image],
    ])
    func continuationIsTheTailOfTheFullRender(parts: [MultimodalContinuationPart]) throws {
        let first = UUID()
        var counts: [UUID: Int] = [first: 5]
        let opening = MultimodalMessage(role: .user, content: [.image(id: first), .text("Describe it.")])
        let answer = "A red square."
        var followContent: [MultimodalContentPart] = []
        var followCounts: [Int] = []
        for (index, part) in parts.enumerated() {
            switch part {
            case .text(let text): followContent.append(.text(text))
            case .image:
                let id = UUID()
                counts[id] = 3 + index
                followCounts.append(3 + index)
                followContent.append(.image(id: id))
            }
        }
        let full = try InklingMultimodalPromptRenderer.tokens(
            messages: [opening,
                       MultimodalMessage(role: .assistant, content: [.text(answer)]),
                       MultimodalMessage(role: .user, content: followContent)],
            imageTokenCounts: counts, tokenizer: tok)

        let openingTokens = try InklingMultimodalPromptRenderer.continuation(
            parts: [.image, .text("Describe it.")], imageTokenCounts: [5], tokenizer: tok,
            openingConversation: true, reasoningEffort: .default)
        // The answer as a conversation records it after returning to its
        // prompt snapshot; the end-sampling token that closes it is where the
        // continuation starts.
        let generated = try #require(tok.encodeAssistantTurn(content: answer))
        #expect(generated == tok.encode(
            "<|message_model|><|content_text|>\(answer)<|end_message|>", addBOS: false))
        let follow = try InklingMultimodalPromptRenderer.continuation(
            parts: parts, imageTokenCounts: followCounts, tokenizer: tok,
            openingConversation: false, reasoningEffort: .default)

        let kv = openingTokens.effectiveTokenIDs + generated
        #expect(kv + follow.effectiveTokenIDs == full.tokenIDs)
        #expect(follow.embeddingTokenIDs == follow.effectiveTokenIDs)
        let shifted = follow.imageTokenRanges.map {
            ($0.lowerBound + kv.count)..<($0.upperBound + kv.count)
        }
        #expect(openingTokens.imageTokenRanges + shifted == full.imageRanges)
    }

    @Test("The opening turn carries the effort entry the full render has")
    func openingTurnCarriesTheEffort() throws {
        let id = UUID()
        let full = try InklingMultimodalPromptRenderer.tokens(
            messages: [MultimodalMessage(role: .user, content: [.image(id: id)])],
            imageTokenCounts: [id: 4], tokenizer: tok, reasoningEffort: .level(0.5))
        let opening = try InklingMultimodalPromptRenderer.continuation(
            parts: [.image], imageTokenCounts: [4], tokenizer: tok,
            openingConversation: true, reasoningEffort: .level(0.5))
        #expect(opening.effectiveTokenIDs == full.tokenIDs)
        #expect(opening.imageTokenRanges == full.imageRanges)
    }

    @Test("Image markers typed as text are refused")
    func refusesTypedMarkers() {
        #expect(throws: MultimodalPromptRendererError.self) {
            try InklingMultimodalPromptRenderer.continuation(
                parts: [.text(InklingMultimodalPromptRenderer.placeholder), .image],
                imageTokenCounts: [3], tokenizer: tok,
                openingConversation: false, reasoningEffort: .default)
        }
    }
}
