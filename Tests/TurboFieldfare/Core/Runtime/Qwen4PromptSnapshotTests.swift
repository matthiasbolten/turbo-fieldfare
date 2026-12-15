import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// The prompt snapshot of `Qwen4ForwardRunner` on the toy model (two
/// gated-DeltaNet layers, two attention layers with the QSA indexer, PLE at
/// layer 1): prefill a prompt, save, run past it, return, and continue with
/// other tokens. The result must be the state of the prompt followed by those
/// tokens: bit for bit what a fresh runner computes with the same chunks, and
/// within tolerance of the CPU reference.
@Suite(.serialized) struct Qwen4PromptSnapshotTests {
    /// Nine tokens, so the snapshot sits inside an indexer block (ratio 4),
    /// with repeats that make the n-gram hashes depend on history.
    static let prompt: [Int32] = [3, 17, 99, 42, 17, 99, 200, 1, 128]
    /// The detour repeats the prompt's tail and the continuation's head in
    /// another order, so a hasher or PLE conv state left at the detour's end
    /// gives other n-grams than the continuation needs.
    static let detour: [Int32] = [17, 99, 64, 3, 250, 17, 31, 7, 7, 99, 42, 11]

    @Test(arguments: [(3, 1), (3, 5), (16, 11), (1, 4)])
    func returningToThePromptMatchesAFreshRun(chunk: Int, detourCount: Int) async throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0001)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch)
        let runner = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: 64, chunkTokens: chunk)
        let fresh = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: 64, chunkTokens: chunk)
        let logits = try #require(ctx.device.makeBuffer(length: Qwen4Toy.vocab * 2, options: .storageModeShared))

        try await prefill(runner, Self.prompt, from: 0, into: logits)
        let snapshot = try runner.capturePromptSnapshot()
        #expect(snapshot.position == Self.prompt.count)
        let bytes = runner.promptSnapshotBytes
        #expect(bytes == Self.expectedSnapshotBytes(model.config))

        // Two turns to the same snapshot, the detour alternating between
        // prefill and decode, each continued by scoring every row of the
        // continuation in chunks and two decodes.
        let continuations: [[Int32]] = [[17, 99, 42, 5, 250], [64, 64, 3]]
        for (turn, continuation) in continuations.enumerated() {
            let detour = Array(Self.detour.prefix(detourCount + turn))
            if turn == 0 {
                try await prefill(runner, detour, from: Self.prompt.count, into: logits)
            } else {
                for token in detour {
                    try await runner.produce(token: token, position: runner.continuationPosition, into: logits)
                }
            }
            try runner.restorePromptSnapshot(snapshot)
            #expect(runner.continuationPosition == Self.prompt.count)
            #expect(runner.promptSnapshotBytes == bytes)

            fresh.reset()
            try await prefill(fresh, Self.prompt, from: 0, into: logits)
            let reference = Qwen4Reference(toy: toy)
            for token in Self.prompt { _ = reference.step(token: token) }
            let wants = continuation.map { reference.step(token: $0) }

            let label = "chunk \(chunk), detour \(detour.count), turn \(turn)"
            let got = try await score(runner, continuation, from: Self.prompt.count, chunk: chunk)
            let freshRows = try await score(fresh, continuation, from: Self.prompt.count, chunk: chunk)
            try #require(got.count == continuation.count)
            expectSameBits(got, freshRows, "\(label): the continuation differs from a fresh run")
            for (offset, row) in got.enumerated() {
                expectClose(row, wants[offset], "\(label): row \(Self.prompt.count + offset)")
            }

            for token in [Int32(9), 61] {
                let position = runner.continuationPosition
                try await runner.produce(token: token, position: position, into: logits)
                let decoded = readHalf(logits, count: Qwen4Toy.vocab)
                try await fresh.produce(token: token, position: position, into: logits)
                expectSameBits([decoded], [readHalf(logits, count: Qwen4Toy.vocab)],
                               "\(label): decode at \(position) differs from a fresh run")
                expectClose(decoded, reference.step(token: token), "\(label): decode at \(position)")
            }
        }

        runner.discardPromptSnapshot()
        #expect(runner.promptSnapshotBytes == 0)
        #expect(throws: PrefillError.self) { try runner.restorePromptSnapshot(snapshot) }
    }

    /// Past the indexer budget (64 tokens): the snapshot at 61 sits inside a
    /// block, the detour runs into the sparse rows (from 67), and the
    /// continuation after the return does too. Every continuation row against
    /// the CPU reference and bit for bit against a fresh run.
    @Test(arguments: [16, 128])
    func returningPastTheIndexerBudgetMatchesTheReference(chunk: Int) async throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0001)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch)
        let runner = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: 256, chunkTokens: chunk)
        let logits = try #require(ctx.device.makeBuffer(length: Qwen4Toy.vocab * 2, options: .storageModeShared))
        let tokens = Qwen4RunnerTests.longSequence
        let promptCount = 61
        let prompt = Array(tokens[..<promptCount]), continuation = Array(tokens[promptCount...])

        try await prefill(runner, prompt, from: 0, into: logits)
        let snapshot = try runner.capturePromptSnapshot()
        let detour = (0..<20).map { Int32(($0 * 37 + 11) % 256) }
        try await prefill(runner, detour, from: promptCount, into: logits)
        let sparseAfterDetour = runner.sparseAttentionRows
        #expect(sparseAfterDetour > 0, "the detour reaches the sparse rows")
        try runner.restorePromptSnapshot(snapshot)

        let rows = try await score(runner, continuation, from: promptCount, chunk: chunk)
        #expect(runner.sparseAttentionRows > sparseAfterDetour, "the continuation reaches the sparse rows")
        let reference = Qwen4Reference(toy: toy)
        for token in prompt { _ = reference.step(token: token) }
        try #require(rows.count == continuation.count)
        for (offset, token) in continuation.enumerated() {
            expectClose(rows[offset], reference.step(token: token), "chunk \(chunk), row \(promptCount + offset)")
        }

        let fresh = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: 256, chunkTokens: chunk)
        try await prefill(fresh, prompt, from: 0, into: logits)
        let freshRows = try await score(fresh, continuation, from: promptCount, chunk: chunk)
        expectSameBits(rows, freshRows, "chunk \(chunk): the continuation differs from a fresh run")
    }

    /// Returning puts the KV cursor back too: turns that each run close to
    /// the context end, returning in between, never pass `maxContext`.
    @Test func returningRepeatedlyStaysInsideTheContext() async throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0001)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch)
        let runner = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: 24, chunkTokens: 4)
        let logits = try #require(ctx.device.makeBuffer(length: Qwen4Toy.vocab * 2, options: .storageModeShared))
        try await prefill(runner, Self.prompt, from: 0, into: logits)
        let snapshot = try runner.capturePromptSnapshot()
        for _ in 0..<4 {
            try await prefill(runner, Self.detour, from: Self.prompt.count, into: logits)
            #expect(runner.continuationPosition == Self.prompt.count + Self.detour.count)
            try runner.restorePromptSnapshot(snapshot)
        }
        #expect(runner.continuationPosition == Self.prompt.count)
    }

    /// Two runners that save after prompts of the same length still hold
    /// different snapshots; neither takes the other's.
    @Test func aRunnerRefusesAnotherRunnersSnapshot() async throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0001)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch)
        let logits = try #require(ctx.device.makeBuffer(length: Qwen4Toy.vocab * 2, options: .storageModeShared))
        var snapshots: [PromptStateSnapshot] = []
        var runners: [Qwen4ForwardRunner] = []
        for prompt in [Self.prompt, Self.prompt.reversed()] {
            let runner = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: 32, chunkTokens: 3)
            try await prefill(runner, prompt, from: 0, into: logits)
            snapshots.append(try runner.capturePromptSnapshot())
            runners.append(runner)
        }
        #expect(snapshots[0].position == snapshots[1].position)
        #expect(snapshots[0] != snapshots[1])
        #expect(throws: PrefillError.self) { try runners[1].restorePromptSnapshot(snapshots[0]) }
        #expect(throws: PrefillError.self) { try runners[0].restorePromptSnapshot(snapshots[1]) }
        try runners[0].restorePromptSnapshot(snapshots[0])
        try runners[1].restorePromptSnapshot(snapshots[1])
    }

    /// Only the current snapshot of a usable runner restores; a reset drops
    /// it but keeps the storage for the next one.
    @Test func onlyTheCurrentSnapshotRestores() async throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0001)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch)
        let runner = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: 32, chunkTokens: 3)
        let logits = try #require(ctx.device.makeBuffer(length: Qwen4Toy.vocab * 2, options: .storageModeShared))

        // Nothing to save before the first token.
        #expect(throws: PrefillError.self) { try runner.capturePromptSnapshot() }

        try await prefill(runner, Self.prompt, from: 0, into: logits)
        let first = try runner.capturePromptSnapshot()
        try await runner.produce(token: 11, position: Self.prompt.count, into: logits)
        let second = try runner.capturePromptSnapshot()
        #expect(second.position == Self.prompt.count + 1)
        #expect(throws: PrefillError.self) { try runner.restorePromptSnapshot(first) }
        try runner.restorePromptSnapshot(second)

        let bytes = runner.promptSnapshotBytes
        runner.reset()
        #expect(throws: PrefillError.self) { try runner.restorePromptSnapshot(second) }
        #expect(runner.continuationPosition == 0)
        #expect(runner.promptSnapshotBytes == bytes)
    }

    /// A step that fails halfway leaves the runner unusable: no capture, no
    /// return to the earlier snapshot, no continuation, until a reset. After
    /// the reset the runner computes the prompt and continuation as before.
    @Test func aFailedStepRefusesTheSnapshotUntilReset() async throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0001)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch)
        let runner = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: 64, chunkTokens: 4)
        let logits = try #require(ctx.device.makeBuffer(length: Qwen4Toy.vocab * 2, options: .storageModeShared))
        try await prefill(runner, Self.prompt, from: 0, into: logits)

        // The last layer fails, after every earlier layer and the PLE have
        // written their part of the step; once as prefill, once as decode.
        // Each round saves its own snapshot, so only the failed step can
        // make the return throw.
        for detour in [Array(Self.detour.prefix(6)), [Self.detour[0]]] {
            let snapshot = try runner.capturePromptSnapshot()
            runner.failingLayerForTesting = model.config.numLayers - 1
            await #expect(throws: PrefillError.self) {
                try await prefill(runner, detour, from: Self.prompt.count, into: logits)
            }
            runner.failingLayerForTesting = nil
            #expect(throws: PrefillError.self) { try runner.restorePromptSnapshot(snapshot) }
            #expect(throws: PrefillError.self) { try runner.capturePromptSnapshot() }
            await #expect(throws: PrefillError.self) {
                try await runner.produce(token: 5, position: Self.prompt.count, into: logits)
            }
            #expect(throws: PrefillError.self) {
                try runner.prepareForContinuation(expectedPosition: Self.prompt.count)
            }
            runner.reset()
            #expect(throws: PrefillError.self) { try runner.restorePromptSnapshot(snapshot) }
            try await prefill(runner, Self.prompt, from: 0, into: logits)
        }

        let again = try runner.capturePromptSnapshot()
        try await prefill(runner, Self.detour, from: Self.prompt.count, into: logits)
        try runner.restorePromptSnapshot(again)
        let continuation: [Int32] = [17, 99, 42, 5]
        let rows = try await score(runner, continuation, from: Self.prompt.count, chunk: 4)
        try #require(rows.count == continuation.count)
        let reference = Qwen4Reference(toy: toy)
        for token in Self.prompt { _ = reference.step(token: token) }
        for (offset, token) in continuation.enumerated() {
            expectClose(rows[offset], reference.step(token: token), "after reset, row \(Self.prompt.count + offset)")
        }
    }

    /// GDN state and conv tail of each linear layer, plus the PLE conv state.
    static func expectedSnapshotBytes(_ config: ArchConfig) -> Int {
        let la = config.linearAttention
        let linear = (0..<config.numLayers).filter(config.layerIsLinear).count
        let perLayer = la.numVHeads * la.valueHeadDim * la.keyHeadDim * 4
            + (la.convKernelSize - 1) * la.qkvDim * 2
        let q4 = config.qwen4!
        let ple = (q4.pleConvKernelSize - 1) * q4.pleConvDilation * q4.hcCount * config.hiddenSize * 4
        return linear * perLayer + ple
    }

    private func prefill(_ runner: Qwen4ForwardRunner, _ tokens: [Int32], from start: Int,
                         into logits: MTLBuffer) async throws {
        _ = try await runner.prefillChunked(tokens: tokens[...], startPosition: start, outputMode: .logits,
                                            config: .defaultChunked, into: logits) { _ in }
    }

    /// The logits of every row of `tokens`, scored in chunks of `chunk`.
    private func score(_ runner: Qwen4ForwardRunner, _ tokens: [Int32], from start: Int,
                       chunk: Int) async throws -> [[Float16]] {
        var rows: [[Float16]] = []
        try await runner.scoreChunked(tokens: tokens, startPosition: start,
                                      chunkTokens: min(chunk, tokens.count)) { bytes in
            let values = bytes.bindMemory(to: Float16.self)
            for start in stride(from: 0, to: values.count, by: Qwen4Toy.vocab) {
                rows.append(Array(values[start..<(start + Qwen4Toy.vocab)]))
            }
        }
        return rows
    }

    /// Equal FP16 bit patterns, row for row (+0 and -0 differ here).
    private func expectSameBits(_ got: [[Float16]], _ want: [[Float16]], _ label: String,
                                sourceLocation: SourceLocation = #_sourceLocation) {
        #expect(got.map { $0.map(\.bitPattern) } == want.map { $0.map(\.bitPattern) }, "\(label)",
                sourceLocation: sourceLocation)
    }

    private func expectClose(_ half: [Float16], _ want: [Float], _ label: String,
                             sourceLocation: SourceLocation = #_sourceLocation) {
        let got = half.map(Float.init)
        let scale = want.map(abs).max()!
        let worst = zip(got, want).map { abs($0 - $1) }.max()!
        #expect(worst <= 0.01 * scale + 0.01, "\(label): max |gpu - cpu| \(worst) at scale \(scale)",
                sourceLocation: sourceLocation)
        #expect(got.indices.max { got[$0] < got[$1] } == want.indices.max { want[$0] < want[$1] }, "\(label)",
                sourceLocation: sourceLocation)
    }

    private func readHalf(_ buffer: MTLBuffer, count: Int) -> [Float16] {
        let p = buffer.contents().bindMemory(to: Float16.self, capacity: count)
        return Array(UnsafeBufferPointer(start: p, count: count))
    }
}
