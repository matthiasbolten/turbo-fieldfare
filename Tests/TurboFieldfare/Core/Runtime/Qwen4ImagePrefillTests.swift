import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// Image prefill of `Qwen4ForwardRunner` (docs/QWEN4_VISION_PLAN.md) on the
/// toy model against the CPU reference: (t, h, w) positions in the
/// attention and in the indexer (queries, and block keys at the position of
/// a block's first token), Δ over chunks, continuations, decode and the
/// prompt snapshot, and the refusals.
@Suite(.serialized) struct Qwen4ImagePrefillTests {
    /// The id under the image rows. The embedding is replaced, the n-gram
    /// hash sees it.
    static let pad: Int32 = 250

    struct Picture: Sendable {
        let range: Range<Int>
        let grid: VisionImageGrid
        let features: [Float]

        init(_ range: Range<Int>, rows: Int, columns: Int, seed: UInt64) {
            self.range = range
            grid = VisionImageGrid(rows: rows, columns: columns)
            var rng = SeededRandom(seed: seed)
            features = (0..<(range.count * Qwen4Toy.hidden)).map { _ in Float.random(in: -1...1, using: &rng) }
        }

        func row(_ index: Int) -> [Float] {
            Array(features[(index * Qwen4Toy.hidden)..<((index + 1) * Qwen4Toy.hidden)])
        }
    }

    /// 18 text, 48 image rows [18, 66), 4 text, 8 image rows [70, 78), text
    /// to 110. Neither image starts on an indexer block (ratio 4), so blocks
    /// start inside both; the budget (64) ends inside the first one, so the
    /// second runs in sparse rows. Δ = (8 − 48) + (4 − 8) = −44.
    static let pictures = [Picture(18..<66, rows: 6, columns: 8, seed: 11),
                           Picture(70..<78, rows: 2, columns: 4, seed: 12)]
    static let tokens: [Int32] = Qwen4RunnerTests.longSequence.enumerated().map { index, token in
        pictures.contains { $0.range.contains(index) } ? pad : token
    }

    final class Fixture: @unchecked Sendable {
        let toy: Qwen4Toy
        let ctx: MetalContext
        let model: Model
        let runner: Qwen4ForwardRunner
        let logits: MTLBuffer

        init(chunk: Int) throws {
            toy = try Qwen4Toy.build(seed: 0x0A4E_0001)
            ctx = try MetalContext()
            model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch)
            runner = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: 256, chunkTokens: chunk)
            logits = try #require(ctx.device.makeBuffer(length: Qwen4Toy.vocab * 2, options: .storageModeShared))
        }

        deinit { try? FileManager.default.removeItem(at: toy.root) }

        var values: [Float] {
            let p = logits.contents().bindMemory(to: Float16.self, capacity: Qwen4Toy.vocab)
            return (0..<Qwen4Toy.vocab).map { Float(p[$0]) }
        }

        func image(_ picture: Picture, shift: Int = 0) throws -> QwenPrefillImage {
            QwenPrefillImage(
                range: (picture.range.lowerBound - shift)..<(picture.range.upperBound - shift),
                grid: picture.grid,
                features: try #require(ctx.device.makeBuffer(
                    bytes: picture.features, length: picture.features.count * 4, options: .storageModeShared)))
        }

        /// Prefills `tokens[range]` with the pictures inside it at the cursor.
        @discardableResult
        func prefill(on other: Qwen4ForwardRunner? = nil, _ tokens: [Int32], _ range: Range<Int>,
                     _ pictures: [Picture], stopAt: Int? = nil) async throws -> [Int] {
            var progress: [Int] = []
            let runner = other ?? self.runner
            let result = try await runner.prefillImages(
                tokens: Array(tokens[range]),
                images: try pictures.filter { range.contains($0.range.lowerBound) }
                    .map { try image($0, shift: range.lowerBound) },
                startPosition: range.lowerBound, config: .defaultChunked, into: logits,
                onProgress: { done in
                    progress.append(done)
                    if done == stopAt { withUnsafeCurrentTask { $0?.cancel() } }
                })
            #expect(result == PrefillResult(newPosition: range.upperBound, seed: .logitsWritten))
            return progress
        }
    }

    struct Step: Sendable {
        let logits: [Float]
        let selections: [[Int]]
        let indexerMargin: Float
    }

    static func reference(_ toy: Qwen4Toy, _ tokens: [Int32], _ pictures: [Picture],
                          flat: Bool = false) throws -> [Step] {
        let positions = try QwenMRoPE.positions(
            tokenCount: tokens.count, startIndex: 0, delta: 0,
            images: pictures.map { QwenMRoPE.Image(range: $0.range, grid: $0.grid) })
        let reference = Qwen4Reference(toy: toy)
        return tokens.enumerated().map { index, token in
            let picture = pictures.first { $0.range.contains(index) }
            let p = positions.position(index)
            let logits = reference.step(token: token, at: flat ? nil : [p.t, p.h, p.w],
                                        feature: picture.map { $0.row(index - $0.range.lowerBound) })
            return Step(logits: logits, selections: reference.lastSelections,
                        indexerMargin: reference.lastStepIndexerMargin)
        }
    }

    /// The reference over `tokens` and `pictures`, computed once (fixed toy).
    nonisolated(unsafe) private static var cached: [Step]?
    static func trace(_ toy: Qwen4Toy) throws -> [Step] {
        if let cached { return cached }
        let steps = try reference(toy, tokens, pictures)
        cached = steps
        return steps
    }

    static func distance(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, a.allSatisfy(\.isFinite), b.allSatisfy(\.isFinite) else { return .infinity }
        return zip(a, b).map { abs($0 - $1) }.max() ?? 0
    }

    /// Measured: at most 0.0007 of the largest logit, and 0.005 where the
    /// indexer's cut is so close that rounding decides which block it takes.
    static func tolerance(_ want: Step) -> Float {
        (want.indexerMargin > 2e-3 ? 0.002 : 0.01) * (want.logits.map(abs).max() ?? 0)
    }

    private func expectClose(_ got: [Float], _ want: Step, _ label: String) {
        let worst = Self.distance(got, want.logits)
        #expect(worst <= Self.tolerance(want), "\(label): max |gpu - cpu| \(worst), margin \(want.indexerMargin)")
    }

    /// Prefill up to 100, then decode to 110. One-row chunks (an image row
    /// as a step of its own), chunks that cut both images, and one chunk.
    @Test(arguments: [1, 16, 128])
    func imagePromptMatchesTheReference(chunk: Int) async throws {
        let f = try Fixture(chunk: chunk)
        let trace = try Self.trace(f.toy)
        let progress = try await f.prefill(Self.tokens, 0..<100, Self.pictures)
        #expect(progress == Array(stride(from: chunk, to: 100, by: chunk)) + [100])
        #expect(f.runner.ropeDelta == -44)
        expectClose(f.values, trace[99], "chunk \(chunk): prefill")
        for position in 100..<110 {
            try await f.runner.produce(token: Self.tokens[position], position: position, into: f.logits)
            expectClose(f.values, trace[position], "chunk \(chunk): decode \(position)")
            if trace[position].indexerMargin > 2e-3 {
                #expect(f.runner.lastSelectedPositions == trace[position].selections, "position \(position)")
            }
        }
        // Sparse from 67 on in two attention layers.
        #expect(f.runner.sparseAttentionRows == 2 * (110 - 67))
    }

    /// The comparison can tell positions, features and pad ids apart: each
    /// change alone moves the reference's logits past the tolerance at a row
    /// the tests above and below compare.
    @Test func theReferenceReactsToEveryInput() async throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0001)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let trace = try Self.trace(toy)
        // Another shape of the same rows, another second image, plain KV
        // positions, and other ids under the image rows.
        let strip = [Self.Picture(18..<66, rows: 2, columns: 24, seed: 11), Self.pictures[1]]
        let other = [Self.pictures[0], Self.Picture(70..<78, rows: 2, columns: 4, seed: 99)]
        let ids = Self.tokens.map { $0 == Self.pad ? 0 : $0 }
        let cases: [(String, [Int32], [Picture], Bool)] = [
            ("KV index as position", Self.tokens, Self.pictures, true), ("another grid", Self.tokens, strip, false),
            ("another image", Self.tokens, other, false), ("other ids under the image", ids, Self.pictures, false),
        ]
        // Independent CPU runs, at the same time.
        try await withThrowingTaskGroup(of: (String, Float).self) { group in
            for (label, tokens, pictures, flat) in cases {
                group.addTask {
                    let steps = try Self.reference(toy, Array(tokens[..<101]), pictures, flat: flat)
                    let worst = [66, 67, 68, 99, 100].map {
                        Self.distance(steps[$0].logits, trace[$0].logits) / Self.tolerance(trace[$0])
                    }.max()!
                    return (label, worst)
                }
            }
            for try await (label, worst) in group {
                #expect(worst > 2, "\(label): \(worst) tolerances")
            }
        }
    }

    /// Image, two decoded tokens, then a second turn with the other image:
    /// Δ carries over and block keys completed later keep the position of
    /// their first token (the turn ends at 68, the block 64..<68 starts in
    /// the image).
    @Test(arguments: [16, 128])
    func continuationsMatchTheReference(chunk: Int) async throws {
        let f = try Fixture(chunk: chunk)
        let trace = try Self.trace(f.toy)
        try await f.prefill(Self.tokens, 0..<67, Self.pictures)
        #expect(f.runner.ropeDelta == -40)
        expectClose(f.values, trace[66], "first turn")
        for position in 67..<69 {
            try await f.runner.produce(token: Self.tokens[position], position: position, into: f.logits)
            expectClose(f.values, trace[position], "decode \(position)")
        }
        try await f.prefill(Self.tokens, 69..<90, Self.pictures)
        #expect(f.runner.ropeDelta == -44)
        expectClose(f.values, trace[89], "second turn")
        // A text continuation through the text entry.
        _ = try await f.runner.prefillChunked(tokens: Self.tokens[90...], startPosition: 90, outputMode: .logits,
                                              config: .defaultChunked, into: f.logits, onProgress: { _ in })
        #expect(f.runner.ropeDelta == -44)
        expectClose(f.values, trace[109], "text turn")
    }

    /// The snapshot at the end of an image prompt, inside an indexer block
    /// that started in the image: a detour with another image moves Δ and
    /// writes block positions, and the return undoes both.
    @Test(arguments: [16, 128])
    func snapshotReturnsBehindTheImage(chunk: Int) async throws {
        let f = try Fixture(chunk: chunk)
        let trace = try Self.trace(f.toy)
        try await f.prefill(Self.tokens, 0..<67, Self.pictures)
        let snapshot = try f.runner.capturePromptSnapshot()
        #expect(snapshot.position == 67)

        let detour = Self.Picture(68..<84, rows: 1, columns: 16, seed: 21)
        let detourTokens = Self.tokens[..<67] + [7] + [Int32](repeating: Self.pad, count: 16) + [9, 9, 31]
        try await f.prefill(Array(detourTokens), 67..<87, [detour])
        #expect(f.runner.ropeDelta == -40)   // 1×16 keeps Δ; the tall one below does not.
        try f.runner.restorePromptSnapshot(snapshot)
        let tall = Self.Picture(68..<84, rows: 4, columns: 4, seed: 22)
        try await f.prefill(Array(detourTokens), 67..<87, [tall])
        #expect(f.runner.ropeDelta == -52)

        try f.runner.restorePromptSnapshot(snapshot)
        #expect(f.runner.ropeDelta == -40)
        #expect(f.runner.continuationPosition == 67)
        try await f.prefill(Self.tokens, 67..<110, Self.pictures)
        let returned = f.values
        expectClose(returned, trace[109], "after the return")

        let fresh = try Qwen4ForwardRunner(model: f.model, context: f.ctx, maxContext: 256, chunkTokens: chunk)
        try await f.prefill(on: fresh, Self.tokens, 0..<67, Self.pictures)
        try await f.prefill(on: fresh, Self.tokens, 67..<110, Self.pictures)
        #expect(f.values.map(\.bitPattern) == returned.map(\.bitPattern))

        f.runner.reset()
        #expect(f.runner.ropeDelta == 0)
    }

    /// A stop at a chunk boundary inside an image leaves a lineage nothing
    /// can continue: it is refused until `reset()`. A stop between images
    /// keeps it.
    @Test func stopInsideAnImageNeedsAReset() async throws {
        let f = try Fixture(chunk: 16)
        let trace = try Self.trace(f.toy)
        let stopped = Task { try await f.prefill(Self.tokens, 0..<100, Self.pictures, stopAt: 32) }
        await #expect(throws: CancellationError.self) { _ = try await stopped.value }
        #expect(throws: PrefillError.self) { try f.runner.prepareForContinuation(expectedPosition: 32) }
        await #expect(throws: PrefillError.self) {
            try await f.runner.produce(token: 1, position: 32, into: f.logits)
        }
        f.runner.reset()

        // Chunks from 2 on end at 66, between the images.
        try await f.prefill(Self.tokens, 0..<2, Self.pictures)
        let between = Task { try await f.prefill(Self.tokens, 2..<100, Self.pictures, stopAt: 64) }
        await #expect(throws: CancellationError.self) { _ = try await between.value }
        #expect(f.runner.continuationPosition == 66)
        #expect(f.runner.ropeDelta == -40)
        try await f.prefill(Self.tokens, 66..<100, Self.pictures)
        expectClose(f.values, trace[99], "after the stop")
    }

    /// Rows that do not fit are refused before any state changes.
    @Test func unfitImagesAreRefused() async throws {
        let f = try Fixture(chunk: 16)
        let good = try f.image(Self.pictures[0])
        func attempt(_ images: [QwenPrefillImage], tokens: [Int32] = Self.tokens) async {
            await #expect(throws: PrefillError.self) {
                _ = try await f.runner.prefillImages(tokens: tokens, images: images, startPosition: 0,
                                                     config: .defaultChunked, into: f.logits, onProgress: { _ in })
            }
            #expect(f.runner.continuationPosition == 0)
        }
        let grid = VisionImageGrid(rows: 6, columns: 8)
        await attempt([QwenPrefillImage(range: 18..<66, grid: nil, features: good.features)])
        await attempt([QwenPrefillImage(range: 18..<66, grid: VisionImageGrid(rows: 6, columns: 7),
                                        features: good.features)])
        await attempt([QwenPrefillImage(range: 70..<118, grid: grid, features: good.features)])
        await attempt([QwenPrefillImage(range: 18..<66, grid: grid,
                                        features: try f.image(Self.pictures[1]).features)])
        await attempt([good, good])
        await attempt([good], tokens: [])
        try await f.runner.produce(token: 1, position: 0, into: f.logits)
    }

    /// A bad token is refused before anything runs. A layer that fails in the
    /// first chunk moves no cursor, one that fails between two chunks of an
    /// image leaves half of it; both need a reset.
    @Test func failuresNeverLeaveHalfAnImage() async throws {
        let f = try Fixture(chunk: 16)
        var bad = Self.tokens
        bad[68] = Int32(Qwen4Toy.vocab)
        let rejected = bad
        await #expect(throws: PrefillError.self) {
            try await f.prefill(rejected, 0..<100, Self.pictures)
        }
        #expect(f.runner.continuationPosition == 0)
        try await f.prefill(Self.tokens, 0..<2, Self.pictures)

        // Fails in the chunk 2..<18, before the image, with nothing advanced.
        f.runner.failingLayerForTesting = 0
        await #expect(throws: PrefillError.self) {
            try await f.prefill(Self.tokens, 2..<100, Self.pictures)
        }
        f.runner.failingLayerForTesting = nil
        #expect(f.runner.continuationPosition == 2)
        // The cursor did not move, and still nothing can continue: the
        // conversation has to see that and replay.
        #expect(throws: PrefillError.self) { try f.runner.prepareForContinuation(expectedPosition: 2) }
        #expect(MultimodalConversationKVRecovery.needsReplay(f.runner, positionBefore: 2))
        f.runner.reset()
        let trace = try Self.trace(f.toy)
        try await f.prefill(Self.tokens, 0..<100, Self.pictures)
        expectClose(f.values, trace[99], "after the replay")
        #expect(!MultimodalConversationKVRecovery.needsReplay(f.runner, positionBefore: 100))
        #expect(MultimodalConversationKVRecovery.needsReplay(f.runner, positionBefore: 99))
        f.runner.reset()

        // The chunk 32..<48 fails, inside the image 18..<66.
        await #expect(throws: PrefillError.self) {
            _ = try await f.runner.prefillImages(
                tokens: Self.tokens, images: try Self.pictures.map { try f.image($0) },
                startPosition: 0, config: .defaultChunked, into: f.logits,
                onProgress: { if $0 == 32 { f.runner.failingLayerForTesting = 0 } })
        }
        f.runner.failingLayerForTesting = nil
        #expect(f.runner.continuationPosition == 32)
        #expect(throws: PrefillError.self) { try f.runner.prepareForContinuation(expectedPosition: 32) }
        #expect(throws: PrefillError.self) { _ = try f.runner.capturePromptSnapshot() }
    }

    /// The public entry takes only features of Qwen4's own layout. Those of
    /// Qwen 3.6 are 2,048 wide as well, so the width is the real one here and
    /// only the layout can refuse them. What it passes on are the effective
    /// ids: a replay has zeros in the embedding ids of the image rows.
    @Test(arguments: [VisionFeatureLayout.qwen4, .qwen36, .gemma4, .inkling2])
    func onlyQwen4FeaturesPass(layout: VisionFeatureLayout) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let buffer = try #require(device.makeBuffer(
            length: 4 * layout.hiddenSize * layout.bytesPerElement, options: .storageModeShared))
        let grid = layout.needsImageGrid ? VisionImageGrid(rows: 2, columns: 2) : nil
        let features = VisionFeatures(
            buffer: buffer, tokenCount: 4, hiddenSize: layout.hiddenSize, gpuNanoseconds: 0,
            scratchBytes: 0, attentionVariant: nil, projectorPath: nil,
            expertResidencyTransition: nil, preprocessing: nil, layout: layout, grid: grid)
        let effective: [Int32] = [5, 6, Self.pad, Self.pad, Self.pad, Self.pad, 7, 8]
        let input = try MultimodalPrefillInput(
            effectiveTokenIDs: effective, embeddingTokenIDs: [5, 6, 0, 0, 0, 0, 7, 8],
            imageSpans: [MultimodalImageSpan(tokenRange: 2..<6, features: features)])
        guard layout == .qwen4 else {
            #expect(throws: PrefillError.self) {
                _ = try Qwen4ForwardRunner.imageRows(of: input, hiddenSize: layout.hiddenSize)
            }
            return
        }
        let rows = try Qwen4ForwardRunner.imageRows(of: input, hiddenSize: 2_048)
        #expect(rows.tokens == effective)
        #expect(rows.images.map(\.range) == [2..<6])
        #expect(rows.images.map(\.grid) == [grid])
        #expect(rows.images[0].features === buffer)
        #expect(throws: PrefillError.self) {
            _ = try Qwen4ForwardRunner.imageRows(of: input, hiddenSize: Qwen4Toy.hidden)
        }
    }

    /// Text through the image entry is the text path bit for bit.
    @Test func textThroughTheImageEntryIsTheTextPath() async throws {
        let f = try Fixture(chunk: 16)
        let tokens = Qwen4RunnerTests.longSequence
        try await f.prefill(tokens, 0..<80, [])
        let viaImages = f.values
        #expect(f.runner.ropeDelta == 0)
        f.runner.reset()
        _ = try await f.runner.prefillChunked(tokens: tokens[..<80], startPosition: 0, outputMode: .logits,
                                              config: .defaultChunked, into: f.logits, onProgress: { _ in })
        #expect(f.values.map(\.bitPattern) == viaImages.map(\.bitPattern))
    }
}
