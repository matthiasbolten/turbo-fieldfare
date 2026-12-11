import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// Opt-in end to end run on the installed model: preprocessing, the tower
/// from the pack, the prompt, the spliced prefill and a short greedy answer.
/// Loads the full text model, so it runs only with
/// `TURBO_FIELDFARE_INKLING_IMAGE_SMOKE=1` and the installed files.
enum InklingImageSmoke {
    static let textModel = "scratch/inkling2.gturbo"
    static var enabled: Bool {
        ProcessInfo.processInfo.environment["TURBO_FIELDFARE_INKLING_IMAGE_SMOKE"] == "1"
            && FileManager.default.fileExists(atPath: textModel + "/manifest.json")
            && FileManager.default.fileExists(atPath: "scratch/inkling2.vision.gturbo/manifest.json")
    }
}

@Suite(.serialized, .enabled(if: InklingImageSmoke.enabled))
struct InklingImageSmokeTests {
    @Test func describesAnImage() async throws {
        let ctx = try MetalContext()
        let textURL = URL(fileURLWithPath: InklingImageSmoke.textModel, isDirectory: true)
        let images = try #require(Bundle.module.url(forResource: "images", withExtension: nil))

        let pack = try InklingVisionPack.open(textModelURL: textURL, context: ctx)
        let image = try InklingImagePreprocessor(device: ctx.device)
            .preprocess(fileURL: images.appendingPathComponent("natural-square.png"))
        let output = try InklingVisionEncoder(context: ctx).encode(
            pixels: image.pixels, height: image.geometry.paddedHeight,
            width: image.geometry.paddedWidth, weights: pack)
        let features = VisionFeatures(inkling: output)
        #expect(features.tokenCount == image.geometry.tokenCount)

        let tokenizer = try await GFTokenizer.load(from: textURL.appendingPathComponent("tokenizer"))
        let id = UUID()
        let input = try InklingMultimodalPromptRenderer.render(
            messages: [MultimodalMessage(role: .user, content: [
                .image(id: id), .text("Describe this image in one sentence."),
            ])],
            featuresByID: [id: features], tokenizer: tokenizer, reasoningEffort: .none)

        let model = try Model.load(directoryURL: textURL, device: ctx.device)
        let runner = try #require(try makeForwardRunner(model: model, context: ctx, maxContext: 1_024)
            as? InklingForwardRunner)
        let vocab = model.config.vocabSize
        let logits = try #require(ctx.device.makeBuffer(length: vocab * 2, options: .storageModeShared))
        let started = Date()
        _ = try await runner.prefillMultimodal(input: input, startPosition: 0, outputMode: .logits,
                                               config: .defaultChunked, into: logits) { _ in }
        let prefillSeconds = Date().timeIntervalSince(started)

        let end = try #require(tokenizer.inklingTokens).endSampling
        var generated: [Int32] = []
        var position = input.embeddingTokenIDs.count
        for _ in 0..<160 {
            let p = logits.contents().bindMemory(to: Float16.self, capacity: vocab)
            var best = 0
            for i in 1..<vocab where p[i] > p[best] { best = i }
            let token = Int32(best)
            generated.append(token)
            if token == end { break }
            try await runner.produce(token: token, position: position, into: logits)
            position += 1
        }
        let text = tokenizer.decode(generated, skipSpecialTokens: false)
        print("image tokens \(features.tokenCount), prompt \(input.embeddingTokenIDs.count) tokens, "
              + "tower \(Double(output.gpuNanoseconds) / 1e6) ms, prefill \(prefillSeconds) s")
        print("answer: \(text)")
        #expect(!generated.isEmpty)
    }
}
