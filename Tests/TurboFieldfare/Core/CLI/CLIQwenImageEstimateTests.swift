import Foundation
import Metal
import Testing
import TurboFieldfare
@testable import TurboFieldfareCLICore

/// The CLI sizes `auto` chunks from the prompt before the model loads. A
/// Qwen 3.6 image counts its own geometry (one token per 32×32 block) and
/// its two markers, not Gemma's soft-token count.
@Suite struct CLIQwenImageEstimateTests {
    @Test func aQwenImageCountsItsGridAndMarkers() async throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let tokenizer = try await GFTokenizer.load(from: try ChatMLTemplateTests.fixtureFolder())
        let images = try #require(Bundle.module.url(forResource: "images", withExtension: nil))
        // Shown upright 321×193, resized to 352×224: 7×11 = 77 tokens.
        let url = images.appendingPathComponent("natural-exif-6.jpg")
        let id = UUID()
        let input = PromptInput.multimodal(
            messages: [MultimodalMessage(role: .user, content: [.image(id: id), .text("what")])],
            images: [id: url])
        let text = tokenizer.encode("what", addBOS: false).count
        let qwen = try estimatedPromptTokens(input: input, tokenizer: tokenizer, device: device,
                                             family: .qwen36)
        #expect(qwen == text + 77 + 2)
        let gemma = try estimatedPromptTokens(input: input, tokenizer: tokenizer, device: device,
                                              family: .gemma4)
        #expect(gemma != qwen)
    }
}
