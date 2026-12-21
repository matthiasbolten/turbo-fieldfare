import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// Phase 4 of docs/QWEN36_VISION_PLAN.md on the Qwen 3.6 toy model
/// (`QwenToySynthetic`, vocab 1024, width 64): image prefill with images
/// crossing chunk boundaries, MRoPE positions and Δ across chunks,
/// continuations and decode, and recovery from a failure inside a chunk.
/// Token IDs and width-64 FP32 features are synthetic; the image layouts
/// and positions are the production ones (`QwenMRoPE`).
///
/// The toy runs with hashed weights and a RoPE base of 100: its logits
/// react to positions only at the level of FP16 rounding, so positions are
/// checked where they act. The keys of full-attention layer 1 come from the
/// embeddings through one position-free Gated-DeltaNet layer, so with the
/// rotation undone at the positions a run should have used, every run of
/// the same tokens and features must give the same keys — whatever its
/// grids, chunking or continuation — and a wrong position shows as a
/// rotation of up to a radian per row step.
@Suite struct QwenImagePrefillTests {

    struct Injected: Error {}

    /// Used from one task at a time; the cancellation tests hand it to a
    /// child task and await it before touching it again.
    final class Fixture: @unchecked Sendable {
        let dir: URL
        let ctx: MetalContext
        let runner: RealForwardRunner
        let logits: MTLBuffer

        let theta: Double

        init(maxContext: Int = 256, theta: Double = 100) throws {
            self.theta = theta
            dir = try QwenToySynthetic.write(variedWeights: true, fullRopeTheta: theta)
            ctx = try MetalContext()
            let model = try Model.load(directoryURL: dir, device: ctx.device,
                                       expecting: .qwen36Toy(fullRopeTheta: theta))
            runner = try RealForwardRunner(model: model, context: ctx, maxContext: maxContext)
            logits = try #require(ctx.device.makeBuffer(length: 1024 * MemoryLayout<Float16>.stride,
                                                        options: .storageModeShared))
        }

        deinit { try? FileManager.default.removeItem(at: dir) }

        var logitValues: [Float] {
            let p = logits.contents().bindMemory(to: Float16.self, capacity: 1024)
            return (0..<1024).map { Float(p[$0]) }
        }

        func features(_ name: String, rows: Int) throws -> MTLBuffer {
            let values = InklingHashedTensor.values(name: name, count: rows * 64,
                                                    offset: 0, scale: 1)
            return try #require(ctx.device.makeBuffer(bytes: values, length: values.count * 4,
                                                      options: .storageModeShared))
        }

        /// Image prefill of `tokens` at the cursor; returns the progress
        /// reports (one per chunk).
        @discardableResult
        /// `stopAt` cancels the task when progress reaches it, so the next
        /// chunk boundary stops the prefill.
        func prefill(_ tokens: [Int32], images: [QwenPrefillImage], chunk: Int,
                     mode: PrefillOutputMode = .logits,
                     stopAt: Int? = nil) async throws -> (PrefillResult, [Int]) {
            var progress: [Int] = []
            let result = try await runner.prefillQwenImages(
                tokens: tokens[...], images: images,
                startPosition: runner.continuationPosition,
                outputMode: mode, config: .production(chunkTokens: chunk),
                into: logits, onProgress: { done in
                    progress.append(done)
                    if done == stopAt { withUnsafeCurrentTask { $0?.cancel() } }
                })
            return (result, progress)
        }

        /// Keys of full-attention layer 1 for KV rows `0..<count`, with the
        /// rotation undone at `positions` (t, h, w per row): two KV heads of
        /// 32, rotary 8, pair i on dims i and i + 4, axis by i mod 3.
        func unrotatedKeys(count: Int, positions: [Int]) throws -> [Float] {
            let kv = try #require(runner.kvCacheForTesting)
            let (buffer, offset, stride) = kv.kRange(layer: 1, start: 0, count: count)
            let heads = 2, headDim = 32, half = 4
            var out = [Float](repeating: 0, count: count * heads * headDim)
            for row in 0..<count {
                let p = buffer.contents().advanced(by: offset + row * stride)
                    .bindMemory(to: Float16.self, capacity: heads * headDim)
                for h in 0..<heads {
                    let base = h * headDim
                    for d in 0..<headDim { out[row * heads * headDim + base + d] = Float(p[base + d]) }
                    for i in 0..<half {
                        let axis = i % 3 == 1 ? 1 : (i % 3 == 2 ? 2 : 0)
                        let angle = Double(positions[3 * row + axis])
                            * pow(theta, -Double(2 * i) / Double(2 * half))
                        let (c, sn) = (Float(cos(angle)), Float(sin(angle)))
                        let x0 = Float(p[base + i]), x1 = Float(p[base + i + half])
                        out[row * heads * headDim + base + i] = x0 * c + x1 * sn
                        out[row * heads * headDim + base + i + half] = -x0 * sn + x1 * c
                    }
                }
            }
            return out
        }

        func prefillText(_ tokens: [Int32], chunk: Int,
                         mode: PrefillOutputMode = .logits) async throws -> PrefillResult {
            try await runner.prefillChunked(
                tokens: tokens[...], startPosition: runner.continuationPosition,
                outputMode: mode, config: .production(chunkTokens: chunk),
                into: logits, onProgress: { _ in })
        }
    }

    /// Synthetic token IDs: distinct, inside the toy vocabulary.
    static func tokens(_ count: Int, seed: Int) -> [Int32] {
        (0..<count).map { Int32((seed * 131 + $0 * 37) % 1000 + 1) }
    }

    /// Largest absolute difference; NaN when the lengths differ or a value
    /// is not finite. Every comparison with NaN is false, so a non-finite
    /// result fails both a tolerance (`<=`) and a negative control (`>`).
    static func maxDifference(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, a.allSatisfy(\.isFinite), b.allSatisfy(\.isFinite) else {
            return .nan
        }
        return zip(a, b).map { abs($0 - $1) }.max() ?? 0
    }

    /// Largest magnitude of a reference; NaN unless every value is finite,
    /// so a bound derived from a broken reference fails as well.
    static func scale(_ values: [Float]) -> Float {
        guard values.allSatisfy(\.isFinite) else { return .nan }
        return values.map(abs).max() ?? 0
    }

    /// 20 text, a 6×8 image (48 rows, [20, 68)), 4 text, a 4×4 image
    /// ([72, 88)), 10 text: 98 tokens, Δ = (8 − 48) + (4 − 16) = −52.
    func layout(_ f: Fixture, firstGrid: VisionImageGrid = VisionImageGrid(rows: 6, columns: 8))
        throws -> ([Int32], [QwenPrefillImage]) {
        let tokens = Self.tokens(98, seed: 1)
        let images = [
            QwenPrefillImage(range: 20..<68, grid: firstGrid,
                             features: try f.features("first", rows: 48)),
            QwenPrefillImage(range: 72..<88, grid: VisionImageGrid(rows: 4, columns: 4),
                             features: try f.features("second", rows: 16)),
        ]
        return (tokens, images)
    }

    /// Chunks of 32 (boundaries at 32 and 64 inside the first image) and of
    /// 64 (boundary at 64 inside it; the second image starts and ends in one
    /// chunk) against one 128-token chunk that holds the whole prompt. The
    /// split differs, so do the GEMM paths, so the logits agree to FP16
    /// accumulation; the positions and Δ are the same.
    @Test func splitImagesMatchTheUnsplitRun() async throws {
        let f = try Fixture()
        let (tokens, images) = try layout(f)

        let (reference, referenceProgress) = try await f.prefill(tokens, images: images, chunk: 128)
        #expect(referenceProgress == [98])
        #expect(reference.newPosition == 98)
        #expect(f.runner.ropeDelta == -52)
        let unsplit = f.logitValues
        let scale = Self.scale(unsplit)
        #expect(scale > 0)
        try await f.runner.produce(token: 7, position: 98, into: f.logits)
        let unsplitNext = f.runner.lastGreedyToken

        for (chunk, expectedProgress) in [(32, [32, 64, 96, 98]), (64, [64, 98])] {
            f.runner.reset()
            #expect(f.runner.ropeDelta == 0)
            let (result, progress) = try await f.prefill(tokens, images: images, chunk: chunk)
            #expect(progress == expectedProgress, "chunk \(chunk)")
            #expect(result.newPosition == 98)
            #expect(f.runner.ropeDelta == -52)
            let difference = Self.maxDifference(f.logitValues, unsplit)
            #expect(difference <= 0.004 * scale, "chunk \(chunk): \(difference) of \(scale)")
            // Decode after the image rotates at its KV index + Δ.
            try await f.runner.produce(token: 7, position: 98, into: f.logits)
            #expect(f.runner.lastGreedyToken == unsplitNext, "chunk \(chunk)")
            #expect(f.runner.continuationPosition == 99)
        }
    }

    /// Decode after an image prompt continues the positions the prefill
    /// would have given: prefilling the prompt and decoding one token picks
    /// the token that prefilling prompt + token picks.
    @Test func decodeContinuesWithDelta() async throws {
        let f = try Fixture()
        let (tokens, images) = try layout(f)
        try await f.prefill(tokens, images: images, chunk: 64)
        try await f.runner.produce(token: 11, position: 98, into: f.logits)
        let decoded = f.runner.lastGreedyToken
        f.runner.reset()
        let (result, _) = try await f.prefill(tokens + [11], images: images, chunk: 64,
                                              mode: .greedyIfAvailable)
        #expect(result.seed == .greedyToken(decoded))
        #expect(f.runner.ropeDelta == -52)
    }

    /// Both continuations of the goldens (`continuation-text`,
    /// `continuation-image`): the first turn, then the rest on top of the KV
    /// (as text, or as another image prompt), against one run over the
    /// whole sequence, as a replay does it. Δ matches `get_rope_index`.
    @Test(arguments: ["continuation-text", "continuation-image"])
    func continuationsMatchAReplay(name: String) async throws {
        let c = try #require(try QwenMRoPETests.cases().first { $0.name == name })
        let kv = try #require(c.kvTokens)
        let golden = try #require(c.raw["token_ids"] as? [Int])
        let tokens = golden.map { Int32($0 % 1000 + 1) }
        let f = try Fixture()
        let images = try c.images.enumerated().map { index, image in
            QwenPrefillImage(range: image.range, grid: image.grid,
                             features: try f.features("\(name)-\(index)", rows: image.range.count))
        }
        func local(_ image: QwenPrefillImage, shift: Int) -> QwenPrefillImage {
            QwenPrefillImage(range: (image.range.lowerBound - shift)..<(image.range.upperBound - shift),
                             grid: image.grid, features: image.features)
        }

        try await f.prefill(Array(tokens[..<kv]),
                            images: images.filter { $0.range.upperBound <= kv }, chunk: 32)
        let later = images.filter { $0.range.lowerBound >= kv }.map { local($0, shift: kv) }
        if later.isEmpty {
            _ = try await f.prefillText(Array(tokens[kv...]), chunk: 32)
        } else {
            try await f.prefill(Array(tokens[kv...]), images: later, chunk: 32)
        }
        #expect(f.runner.continuationPosition == tokens.count)
        #expect(f.runner.ropeDelta == c.delta)
        let continued = f.logitValues

        // Undone at the golden positions of get_rope_index.
        let golden3 = (0..<tokens.count).flatMap { r in (0..<3).map { c.positions[$0][r] } }
        let continuedKeys = try f.unrotatedKeys(count: tokens.count, positions: golden3)

        f.runner.reset()
        try await f.prefill(tokens, images: images, chunk: 32)
        #expect(f.runner.ropeDelta == c.delta)
        let replayed = f.logitValues
        let scale = Self.scale(replayed)
        let difference = Self.maxDifference(continued, replayed)
        #expect(difference <= 0.004 * scale, "\(name): \(difference) of \(scale)")
        let replayedKeys = try f.unrotatedKeys(count: tokens.count, positions: golden3)
        let keyScale = Self.scale(replayedKeys)
        #expect(Self.maxDifference(continuedKeys, replayedKeys) <= 0.01 * keyScale, "\(name)")

        // The same tokens with every grid transposed, at their own positions:
        // the keys the golden positions gave are position-free.
        let transposed = images.map {
            QwenPrefillImage(range: $0.range,
                             grid: $0.grid.map { VisionImageGrid(rows: $0.columns, columns: $0.rows) },
                             features: $0.features)
        }
        f.runner.reset()
        try await f.prefill(tokens, images: transposed, chunk: 32)
        let transposedKeys = try f.unrotatedKeys(count: tokens.count,
                                                 positions: try Self.positions(tokens.count, transposed))
        #expect(Self.maxDifference(transposedKeys, replayedKeys) <= 0.01 * keyScale, "\(name)")
    }

    static func positions(_ tokens: Int, _ images: [QwenPrefillImage]) throws -> [Int] {
        try QwenMRoPE.positions(
            tokenCount: tokens, startIndex: 0, delta: 0,
            images: images.map { QwenMRoPE.Image(range: $0.range, grid: try #require($0.grid)) }).thw
    }

    /// Every row of every chunk rotates at its own (t, h, w): the keys of
    /// three grids of the first image (6×8, 8×6 and 1×48, which also moves
    /// Δ by 40) under three chunk sizes come back to the same keys. Undoing
    /// one grid's run at another grid's positions does not.
    @Test func keysRotateAtTheirGridPositions() async throws {
        let f = try Fixture()
        let (tokens, wide) = try layout(f)
        try await f.prefill(tokens, images: wide, chunk: 128)
        let reference = try f.unrotatedKeys(count: 98, positions: try Self.positions(98, wide))
        let scale = Self.scale(reference)
        #expect(scale > 0.5)
        for grid in [VisionImageGrid(rows: 6, columns: 8), VisionImageGrid(rows: 8, columns: 6),
                     VisionImageGrid(rows: 1, columns: 48)] {
            let (_, images) = try layout(f, firstGrid: grid)
            for chunk in [32, 64, 128] {
                f.runner.reset()
                try await f.prefill(tokens, images: images, chunk: chunk)
                let keys = try f.unrotatedKeys(count: 98, positions: try Self.positions(98, images))
                let difference = Self.maxDifference(keys, reference)
                #expect(difference <= 0.01 * scale,
                        "\(grid.rows)×\(grid.columns), chunk \(chunk): \(difference)")
            }
        }
        // The control: the 8×6 run undone at 6×8 positions.
        let (_, tall) = try layout(f, firstGrid: VisionImageGrid(rows: 8, columns: 6))
        f.runner.reset()
        try await f.prefill(tokens, images: tall, chunk: 32)
        let wrong = try f.unrotatedKeys(count: 98, positions: try Self.positions(98, wide))
        #expect(Self.maxDifference(wrong, reference) > 0.1 * scale)
    }

    /// Decode rotates at KV index + Δ: the key decode writes for the token
    /// after the prompt, undone at 98 − 52, is the key the prefill of prompt
    /// + token writes for it. Undone at 98 (Δ forgotten) it is not.
    @Test func decodeKeysRotateWithDelta() async throws {
        let f = try Fixture()
        let (tokens, images) = try layout(f)
        try await f.prefill(tokens + [11], images: images, chunk: 64)
        let prefilled = try f.unrotatedKeys(count: 99, positions: try Self.positions(99, images))
        let row = Array(prefilled[(98 * 64)...])
        let scale = Self.scale(row)

        f.runner.reset()
        try await f.prefill(tokens, images: images, chunk: 32)
        try await f.runner.produce(token: 11, position: 98, into: f.logits)
        var positions = try Self.positions(98, images)
        positions += [46, 46, 46]
        let decoded = Array(try f.unrotatedKeys(count: 99, positions: positions)[(98 * 64)...])
        #expect(Self.maxDifference(decoded, row) <= 0.02 * scale)
        positions.replaceSubrange((3 * 98)..., with: [98, 98, 98])
        let forgotten = Array(try f.unrotatedKeys(count: 99, positions: positions)[(98 * 64)...])
        #expect(Self.maxDifference(forgotten, row) > 0.1 * scale)
    }

    /// A text continuation keeps the lineage's Δ: the text chunk rotates at
    /// KV index + Δ, which is what the image prompt's own text rows did.
    @Test func textContinuationKeepsDelta() async throws {
        let f = try Fixture()
        let (tokens, images) = try layout(f)
        try await f.prefill(Array(tokens[..<90]),
                            images: images, chunk: 64)
        #expect(f.runner.ropeDelta == -52)
        try f.runner.prepareForContinuation(expectedPosition: 90)
        #expect(f.runner.ropeDelta == -52)
        _ = try await f.prefillText(Array(tokens[90...]), chunk: 64)
        #expect(f.runner.ropeDelta == -52)
        let continued = f.logitValues

        f.runner.reset()
        try await f.prefill(tokens, images: images, chunk: 64)
        let whole = f.logitValues
        let scale = Self.scale(whole)
        #expect(Self.maxDifference(continued, whole) <= 0.004 * scale)
    }

    /// A failure after the first Gated-DeltaNet update of a chunk and before
    /// it commits resets the runner, though the cursor never moved: the
    /// recurrent state cannot drop the half-applied chunk. Continuing is
    /// refused; a replay gives exactly what a clean run gives.
    @Test func failureInsideAChunkForcesReplay() async throws {
        let f = try Fixture()
        let (tokens, images) = try layout(f)
        let prefix = Array(tokens[..<16])
        let rest = Array(tokens[16...])
        let shifted = images.map {
            QwenPrefillImage(range: ($0.range.lowerBound - 16)..<($0.range.upperBound - 16),
                             grid: $0.grid, features: $0.features)
        }

        try await f.prefill(tokens, images: images, chunk: 32)
        let clean = f.logitValues

        f.runner.reset()
        _ = try await f.prefillText(prefix, chunk: 32)
        #expect(f.runner.continuationPosition == 16)
        var calls: [Int] = []
        f.runner.layerFault = { layer, submitted in
            guard submitted else { return }
            calls.append(layer)
            throw Injected()
        }
        await #expect(throws: Injected.self) {
            try await f.prefill(rest, images: shifted, chunk: 32)
        }
        // Layer 0 is a linear-attention layer: its state was written.
        #expect(calls == [0])
        #expect(f.runner.continuationPosition == 0)
        #expect(f.runner.ropeDelta == 0)
        #expect(throws: PrefillError.self) {
            try f.runner.prepareForContinuation(expectedPosition: 16)
        }

        f.runner.layerFault = nil
        try await f.prefill(tokens, images: images, chunk: 32)
        #expect(f.runner.ropeDelta == -52)
        #expect(f.logitValues.map(\.bitPattern) == clean.map(\.bitPattern))
    }

    /// The same failure on the text path of a Qwen lineage after an image.
    @Test func textFailureInsideAChunkAlsoResets() async throws {
        let f = try Fixture()
        let (tokens, images) = try layout(f)
        try await f.prefill(Array(tokens[..<90]), images: images, chunk: 64)
        f.runner.layerFault = { _, submitted in if submitted { throw Injected() } }
        await #expect(throws: Injected.self) {
            _ = try await f.prefillText(Array(tokens[90...]), chunk: 64)
        }
        #expect(f.runner.continuationPosition == 0)
        #expect(f.runner.ropeDelta == 0)
    }

    /// Failures before the chunk touches any state keep the lineage: a
    /// rejected input and a cancellation before the first chunk.
    @Test func earlyFailuresKeepTheLineage() async throws {
        let f = try Fixture()
        let (tokens, images) = try layout(f)
        try await f.prefill(Array(tokens[..<90]), images: images, chunk: 64)
        let afterPrefix = f.runner.ropeDelta

        // Grid and range disagree.
        let wrong = [QwenPrefillImage(range: 0..<4, grid: VisionImageGrid(rows: 2, columns: 3),
                                      features: try f.features("wrong", rows: 6))]
        await #expect(throws: PrefillError.self) {
            try await f.prefill(Array(tokens[90...]), images: wrong, chunk: 64)
        }
        // Features shorter than the span.
        let short = [QwenPrefillImage(range: 0..<4, grid: VisionImageGrid(rows: 2, columns: 2),
                                      features: try f.features("short", rows: 3))]
        await #expect(throws: PrefillError.self) {
            try await f.prefill(Array(tokens[90...]), images: short, chunk: 64)
        }
        #expect(f.runner.continuationPosition == 90)
        #expect(f.runner.ropeDelta == afterPrefix)

        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try await f.prefill(Array(tokens[90...]), images: [], chunk: 64)
        }
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(f.runner.continuationPosition == 90)
        #expect(f.runner.ropeDelta == afterPrefix)
        try f.runner.prepareForContinuation(expectedPosition: 90)
    }

    /// The features reach the image rows: other features for both images
    /// change the keys of every image row and leave the text rows before the
    /// first image alone,
    /// while other placeholder IDs under the image change nothing at all.
    @Test func featuresReplaceThePlaceholderRows() async throws {
        let f = try Fixture()
        let (tokens, images) = try layout(f)
        let positions = try Self.positions(98, images)
        try await f.prefill(tokens, images: images, chunk: 32)
        let keys = try f.unrotatedKeys(count: 98, positions: positions)
        let logits = f.logitValues
        let row = 64  // two heads of 32

        let other = [
            QwenPrefillImage(range: images[0].range, grid: images[0].grid,
                             features: try f.features("first-other", rows: 48)),
            QwenPrefillImage(range: images[1].range, grid: images[1].grid,
                             features: try f.features("second-other", rows: 16)),
        ]
        f.runner.reset()
        try await f.prefill(tokens, images: other, chunk: 32)
        let otherKeys = try f.unrotatedKeys(count: 98, positions: positions)
        #expect(otherKeys[..<(20 * row)].map(\.bitPattern) == keys[..<(20 * row)].map(\.bitPattern))
        let scale = Self.scale(keys)
        #expect(scale > 0.5)
        for r in Array(images[0].range) + Array(images[1].range) {
            let a = Array(keys[(r * row)..<((r + 1) * row)])
            let b = Array(otherKeys[(r * row)..<((r + 1) * row)])
            #expect(Self.maxDifference(a, b) > 0.05 * scale, "image row \(r)")
        }

        var placeholders = tokens
        for image in images { for i in image.range { placeholders[i] = Int32(900 + i % 50) } }
        f.runner.reset()
        try await f.prefill(placeholders, images: images, chunk: 32)
        let sameKeys = try f.unrotatedKeys(count: 98, positions: positions)
        #expect(sameKeys.map(\.bitPattern) == keys.map(\.bitPattern))
        #expect(f.logitValues.map(\.bitPattern) == logits.map(\.bitPattern))
    }

    /// A stop between two chunks of one image leaves the cursor inside it,
    /// where nothing can continue, so the runner resets. A stop after the
    /// last image is an ordinary boundary: cursor, Δ and continuation stay.
    @Test(arguments: [(32, 32), (32, 64), (64, 64)])
    func stopInsideAnImageResets(chunk: Int, stopAt: Int) async throws {
        let f = try Fixture()
        _ = try await f.prefillText(Self.tokens(8, seed: 9), chunk: 32)
        // Built inside the task: the images hold Metal buffers.
        let task = Task {
            let (tokens, images) = try layout(f)
            _ = try await f.prefill(tokens, images: images, chunk: chunk, stopAt: stopAt)
        }
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(f.runner.continuationPosition == 0)
        #expect(f.runner.ropeDelta == 0)
        #expect(throws: PrefillError.self) {
            try f.runner.prepareForContinuation(expectedPosition: 8 + stopAt)
        }
    }

    @Test func stopAfterTheImagesKeepsTheLineage() async throws {
        let f = try Fixture()
        let (tokens, images) = try layout(f)
        let task = Task {
            let (tokens, images) = try layout(f)
            _ = try await f.prefill(tokens, images: images, chunk: 32, stopAt: 96)
        }
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(f.runner.continuationPosition == 96)
        #expect(f.runner.ropeDelta == -52)
        try f.runner.prepareForContinuation(expectedPosition: 96)
        _ = try await f.prefillText(Array(tokens[96...]), chunk: 32)
        let continued = f.logitValues
        f.runner.reset()
        try await f.prefill(tokens, images: images, chunk: 32)
        #expect(f.logitValues.map(\.bitPattern) == continued.map(\.bitPattern))
    }

    /// A decode step that fails after the first Gated-DeltaNet update resets
    /// the runner like a failed chunk; a completed step stays continuable.
    @Test func failureInsideADecodeStepForcesReplay() async throws {
        let f = try Fixture()
        let (tokens, images) = try layout(f)
        try await f.prefill(tokens, images: images, chunk: 64)
        try await f.runner.produce(token: 11, position: 98, into: f.logits)
        try f.runner.prepareForContinuation(expectedPosition: 99)
        #expect(f.runner.ropeDelta == -52)

        var calls: [Int] = []
        f.runner.layerFault = { layer, submitted in
            guard submitted else { return }
            calls.append(layer)
            throw Injected()
        }
        await #expect(throws: Injected.self) {
            try await f.runner.produce(token: 12, position: 99, into: f.logits)
        }
        #expect(calls == [0])
        #expect(f.runner.continuationPosition == 0)
        #expect(f.runner.ropeDelta == 0)
        #expect(throws: PrefillError.self) {
            try f.runner.prepareForContinuation(expectedPosition: 99)
        }
        f.runner.layerFault = nil
        try await f.runner.produce(token: 1, position: 0, into: f.logits)
        #expect(f.runner.continuationPosition == 1)
    }

    /// A failure before the first command buffer of a chunk or step is
    /// committed has written nothing: cursor, Δ and the recurrent state
    /// stay, and continuing gives exactly what an undisturbed run gives.
    /// Covers an image chunk, a text chunk and a decode step, each at a
    /// nonzero cursor with Δ already negative where an image came before.
    @Test func failureBeforeTheFirstCommitKeepsTheLineage() async throws {
        let f = try Fixture()
        let (tokens, images) = try layout(f)
        let shifted = images.map {
            QwenPrefillImage(range: ($0.range.lowerBound - 16)..<($0.range.upperBound - 16),
                             grid: $0.grid, features: $0.features)
        }
        var faults = 0
        /// Fails once, before layer 0 encodes anything, when `fault` is set.
        func attempt(_ fault: Bool, _ body: () async throws -> Void) async throws {
            guard fault else { return }
            f.runner.layerFault = { layer, submitted in
                guard layer == 0, !submitted else { return }
                f.runner.layerFault = nil
                faults += 1
                throw Injected()
            }
            await #expect(throws: Injected.self) { try await body() }
        }
        /// Image chunk at cursor 16 (Δ = 0), text chunk at 90 (Δ = −52),
        /// decode step at 98: each retried after a fault when `fault` is set.
        func run(fault: Bool) async throws -> ([Float], UInt32) {
            f.runner.reset()
            _ = try await f.prefillText(Array(tokens[..<16]), chunk: 32)

            try await attempt(fault) {
                try await f.prefill(Array(tokens[16..<90]), images: shifted, chunk: 32)
            }
            #expect(f.runner.continuationPosition == 16)
            #expect(f.runner.ropeDelta == 0)
            try await f.prefill(Array(tokens[16..<90]), images: shifted, chunk: 32)
            #expect(f.runner.ropeDelta == -52)

            try await attempt(fault) {
                _ = try await f.prefillText(Array(tokens[90...]), chunk: 32)
            }
            #expect(f.runner.continuationPosition == 90)
            #expect(f.runner.ropeDelta == -52)
            try f.runner.prepareForContinuation(expectedPosition: 90)
            _ = try await f.prefillText(Array(tokens[90...]), chunk: 32)

            try await attempt(fault) {
                try await f.runner.produce(token: 11, position: 98, into: f.logits)
            }
            #expect(f.runner.continuationPosition == 98)
            #expect(f.runner.ropeDelta == -52)
            try f.runner.prepareForContinuation(expectedPosition: 98)
            try await f.runner.produce(token: 11, position: 98, into: f.logits)
            #expect(f.runner.continuationPosition == 99)
            return (f.logitValues, f.runner.lastGreedyToken)
        }

        let (clean, cleanToken) = try await run(fault: false)
        let (retried, retriedToken) = try await run(fault: true)
        #expect(faults == 3)
        #expect(retriedToken == cleanToken)
        #expect(retried.map(\.bitPattern) == clean.map(\.bitPattern))
    }

    /// Images need rows to land in: an empty prompt with an image is refused
    /// rather than reported as done.
    @Test func imagesWithoutTokensAreRefused() async throws {
        let f = try Fixture()
        let image = QwenPrefillImage(range: 0..<4, grid: VisionImageGrid(rows: 2, columns: 2),
                                     features: try f.features("empty", rows: 4))
        await #expect(throws: PrefillError.self) {
            try await f.prefill([], images: [image], chunk: 32)
        }
        #expect(f.runner.continuationPosition == 0)
        let (result, progress) = try await f.prefill([], images: [], chunk: 32)
        #expect(result.newPosition == 0)
        #expect(progress.isEmpty)
    }

    /// Every row is gathered from the embedding table first, so an ID
    /// outside it is refused before anything is touched.
    @Test(arguments: [Int32(-1), 1024])
    func idsOutsideTheTableAreRefused(bad: Int32) async throws {
        let f = try Fixture()
        let (tokens, images) = try layout(f)
        _ = try await f.prefillText(Self.tokens(8, seed: 2), chunk: 32)
        var broken = tokens
        broken[30] = bad  // inside the first image
        await #expect(throws: PrefillError.self) {
            try await f.prefill(broken, images: images, chunk: 32)
        }
        #expect(f.runner.continuationPosition == 8)
        try f.runner.prepareForContinuation(expectedPosition: 8)
    }

    /// Text through the image entry (no images) is the text path, bit for
    /// bit: same kernels, same positions.
    @Test func textThroughTheImageEntryIsTheTextPath() async throws {
        let f = try Fixture()
        let tokens = Self.tokens(150, seed: 6)
        _ = try await f.prefillText(tokens, chunk: 64)
        let text = f.logitValues
        let textKeys = try f.unrotatedKeys(count: 150, positions: try Self.positions(150, []))
        f.runner.reset()
        try await f.prefill(tokens, images: [], chunk: 64)
        #expect(f.logitValues.map(\.bitPattern) == text.map(\.bitPattern))
        let keys = try f.unrotatedKeys(count: 150, positions: try Self.positions(150, []))
        #expect(keys.map(\.bitPattern) == textKeys.map(\.bitPattern))
    }

    /// Text-only Qwen prompts never leave Δ = 0, so they rotate exactly as
    /// before images existed.
    @Test func textPromptsKeepDeltaZero() async throws {
        let f = try Fixture()
        _ = try await f.prefillText(Self.tokens(40, seed: 3), chunk: 32)
        #expect(f.runner.ropeDelta == 0)
        try await f.runner.produce(token: 5, position: 40, into: f.logits)
        #expect(f.runner.ropeDelta == 0)
    }

    /// The public entry takes only Qwen 3.6 features as wide as the model:
    /// the 2,048-wide production features do not fit the 64-wide toy, and
    /// Gemma's and Inkling's are another family. Nothing is touched.
    @Test(arguments: [VisionFeatureLayout.qwen36, .gemma4, .inkling2])
    func foreignFeaturesAreRefused(layout: VisionFeatureLayout) async throws {
        let f = try Fixture()
        let rows = 4
        let buffer = try #require(f.ctx.device.makeBuffer(
            length: rows * layout.hiddenSize * layout.bytesPerElement, options: .storageModeShared))
        let features = VisionFeatures(
            buffer: buffer, tokenCount: rows, hiddenSize: layout.hiddenSize, gpuNanoseconds: 0,
            scratchBytes: 0, attentionVariant: nil, projectorPath: nil,
            expertResidencyTransition: nil, preprocessing: nil, layout: layout,
            grid: layout.needsImageGrid ? VisionImageGrid(rows: 2, columns: 2) : nil)
        let tokens = Self.tokens(8, seed: 4)
        let input = try MultimodalPrefillInput(
            effectiveTokenIDs: tokens, embeddingTokenIDs: tokens,
            imageSpans: [MultimodalImageSpan(tokenRange: 2..<6, features: features)])
        await #expect(throws: PrefillError.self) {
            _ = try await f.runner.prefillMultimodal(
                input: input, startPosition: 0, outputMode: .logits,
                config: .production(chunkTokens: 32), into: f.logits, onProgress: { _ in })
        }
        #expect(f.runner.continuationPosition == 0)
        try await f.runner.produce(token: 1, position: 0, into: f.logits)
    }
}
