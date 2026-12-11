import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// Image rows in the Inkling 2 prefill, on the repacked toy model against
/// the CPU pass: rows after `embed_norm` are replaced (mlx-lm `splice`), the
/// attention stays causal, and an image may cross a chunk boundary.
@Suite(.serialized) struct InklingRunnerImageTests {
    typealias T = InklingToy
    static let prompt: [Int32] = [3, 17, 99, 42, 7, 200, 128]
    static let imageRange = 2..<5

    static func imageRows() -> [[Float]] {
        var rng = SeededRandom(seed: 0x1A4C_1111)
        return imageRange.map { _ in (0..<T.d).map { _ in Float.random(in: -1.5...1.5, using: &rng) } }
    }

    func halves(_ buffer: MTLBuffer) -> [Float] {
        let p = buffer.contents().bindMemory(to: Float16.self, capacity: T.vocab)
        return (0..<T.vocab).map { Float(p[$0]) }
    }

    func expectClose(_ got: [Float], _ want: [Float], _ label: String,
                     sourceLocation: SourceLocation = #_sourceLocation) {
        let finite = 0..<T.unpaddedVocab
        let scale = finite.map { abs(want[$0]) }.max()!
        let worst = finite.map { abs(got[$0] - want[$0]) }.max()!
        #expect(worst <= 0.01 * scale + 0.01, "\(label): max |gpu - cpu| \(worst) at scale \(scale)",
                sourceLocation: sourceLocation)
        let top = { (v: [Float]) in finite.max { v[$0] < v[$1] }! }
        #expect(top(got) == top(want), "\(label)", sourceLocation: sourceLocation)
    }

    /// Chunk 3 splits the image over two chunks; chunk 7 holds it in one.
    @Test(arguments: [3, 7])
    func imageRowsReplaceTheEmbeddings(chunk: Int) async throws {
        let toy = try T.build(seed: 0x1A4C_7017)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: T.arch)
        let runner = try InklingForwardRunner(model: model, context: ctx, maxContext: 32, chunkTokens: chunk)
        let logits = try #require(ctx.device.makeBuffer(length: T.vocab * 2, options: .storageModeShared))
        let rows = Self.imageRows()
        // Two rows of padding in front: the splice must honour the offset.
        let flat = [Float](repeating: .nan, count: 2 * T.d) + rows.flatMap { $0 }
        let features = try #require(flat.withUnsafeBytes {
            ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
        })

        let reference = InklingReference(weights: toy.weights)
        var expected: [Float] = []
        for (position, token) in Self.prompt.enumerated() {
            let row = Self.imageRange.contains(position) ? rows[position - Self.imageRange.lowerBound] : nil
            expected = reference.step(token: Int(token), position: position, embedding: row)
        }
        var progress: [Int] = []
        let result = try await runner.prefillSpliced(
            tokens: Self.prompt, imageRows: [(Self.imageRange, features, 2 * T.d * 4)],
            startPosition: 0, chunkTokens: chunk, into: logits) { progress.append($0) }
        #expect(result == PrefillResult(newPosition: Self.prompt.count, seed: .logitsWritten))
        #expect(progress.last == Self.prompt.count)
        expectClose(halves(logits), expected, "prefill with image rows, chunk \(chunk)")

        // The image changes the answer: the text-only pass differs.
        let textOnly = InklingReference(weights: toy.weights)
        var plain: [Float] = []
        for (position, token) in Self.prompt.enumerated() {
            plain = textOnly.step(token: Int(token), position: position)
        }
        #expect(zip(plain, expected).prefix(T.unpaddedVocab).contains { abs($0 - $1) > 0.05 })

        // Decode continues from the spliced KV.
        try runner.prepareForContinuation(expectedPosition: Self.prompt.count)
        try await runner.produce(token: 11, position: Self.prompt.count, into: logits)
        expectClose(halves(logits), reference.step(token: 11, position: Self.prompt.count),
                    "decode after the image")
    }

    /// Without images the spliced path is the text prefill, bit for bit.
    @Test func withoutImagesTheLogitsAreBitIdentical() async throws {
        let toy = try T.build(seed: 0x1A4C_7017)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: T.arch)
        let runner = try InklingForwardRunner(model: model, context: ctx, maxContext: 32, chunkTokens: 3)
        let a = try #require(ctx.device.makeBuffer(length: T.vocab * 2, options: .storageModeShared))
        let b = try #require(ctx.device.makeBuffer(length: T.vocab * 2, options: .storageModeShared))
        _ = try await runner.prefillChunked(tokens: Self.prompt[...], startPosition: 0, outputMode: .logits,
                                            config: .defaultChunked, into: a) { _ in }
        runner.reset()
        _ = try await runner.prefillSpliced(tokens: Self.prompt, imageRows: [], startPosition: 0,
                                            chunkTokens: 3, into: b) { _ in }
        #expect(memcmp(a.contents(), b.contents(), T.vocab * 2) == 0)
    }

    /// Features of another family or width are refused before any step.
    @Test func foreignFeaturesAreRefused() async throws {
        let toy = try T.build(seed: 0x1A4C_7017)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: T.arch)
        let runner = try InklingForwardRunner(model: model, context: ctx, maxContext: 64, chunkTokens: 7)
        let logits = try #require(ctx.device.makeBuffer(length: T.vocab * 2, options: .storageModeShared))
        func input(_ layout: VisionFeatureLayout) throws -> MultimodalPrefillInput {
            let rows = 3
            let buffer = try #require(ctx.device.makeBuffer(
                length: rows * layout.hiddenSize * layout.bytesPerElement, options: .storageModeShared))
            let features = VisionFeatures(buffer: buffer, tokenCount: rows, hiddenSize: layout.hiddenSize,
                                          gpuNanoseconds: 0, scratchBytes: 0, attentionVariant: nil,
                                          projectorPath: nil, expertResidencyTransition: nil,
                                          preprocessing: nil, layout: layout)
            let ids: [Int32] = [3, 9, 9, 9, 7]
            return try MultimodalPrefillInput(effectiveTokenIDs: ids, embeddingTokenIDs: ids,
                                              imageTokenRange: 1..<4, imageFeatures: features)
        }
        // Gemma's layout, and Inkling's real width on the 128-wide toy.
        for layout in [VisionFeatureLayout.gemma4, .inkling2] {
            await #expect(throws: PrefillError.self) {
                _ = try await runner.prefillMultimodal(input: try input(layout), startPosition: 0,
                                                       outputMode: .logits, config: .defaultChunked,
                                                       into: logits) { _ in }
            }
        }
        #expect(runner.continuationPosition == 0)
    }
}
