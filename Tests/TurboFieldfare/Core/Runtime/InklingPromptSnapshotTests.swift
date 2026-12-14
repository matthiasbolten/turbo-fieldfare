import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// The prompt snapshot of `InklingForwardRunner` on the toy model (sliding
/// window 4): prefill a prompt, save, decode past it, return, and continue
/// with other tokens. The result must be the state of the prompt followed by
/// those tokens, as the CPU reference computes it without the detour.
@Suite(.serialized) struct InklingPromptSnapshotTests {
    static let prompt: [Int32] = [3, 17, 99, 42, 7, 200, 128]
    static let detour: [Int32] = [11, 50, 77, 120, 5, 33, 90, 140]

    /// Ring capacity is `window + chunk - 1`, and a query at q reads keys
    /// q - 3 ... q. After seven prompt tokens the next query needs positions
    /// 4...6, so the first write that destroys one is at `4 + capacity`:
    /// position 10 for chunk 3, 14 for chunk 7. Up to there the rings stay
    /// live and are not copied; the cases sit on both sides of that edge.
    @Test(arguments: [(3, 1, false), (3, 3, false), (3, 4, true), (3, 5, true),
                      (7, 7, false), (7, 8, true)])
    func returningToThePromptMatchesTheReference(chunk: Int, decoded: Int, copiesRings: Bool) async throws {
        let toy = try InklingToy.build(seed: 0x1A4C_7017)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: InklingToy.arch)
        let runner = try InklingForwardRunner(model: model, context: ctx, maxContext: 32, chunkTokens: chunk)
        let logits = try #require(ctx.device.makeBuffer(length: InklingToy.vocab * 2, options: .storageModeShared))

        _ = try await runner.prefillChunked(tokens: Self.prompt[...], startPosition: 0, outputMode: .logits,
                                            config: .defaultChunked, into: logits) { _ in }
        let snapshot = try runner.capturePromptSnapshot()
        #expect(snapshot.position == Self.prompt.count)
        let convOnly = runner.promptSnapshotBytes
        #expect(convOnly > 0)

        // Two turns, each returning to the prompt after decoding past it. The
        // second decodes after the first turn's tokens, so it reaches further.
        for (turn, continuation) in [[9, 61, 180, 44] as [Int32], [23, 101, 7]].enumerated() {
            for token in Self.detour.prefix(decoded) {
                try await runner.produce(token: token, position: runner.continuationPosition, into: logits)
            }
            if turn == 0 {
                #expect((runner.promptSnapshotBytes > convOnly) == copiesRings,
                        "rings copied: \(runner.promptSnapshotBytes > convOnly), expected \(copiesRings)")
            }
            try runner.restorePromptSnapshot(snapshot)
            #expect(runner.continuationPosition == Self.prompt.count)
            try runner.prepareForContinuation(expectedPosition: Self.prompt.count)
            _ = try await runner.prefillChunked(tokens: continuation[...], startPosition: Self.prompt.count,
                                                outputMode: .logits, config: .defaultChunked,
                                                into: logits) { _ in }

            let reference = InklingReference(weights: toy.weights)
            var expected: [Float] = []
            for (position, token) in (Self.prompt + continuation).enumerated() {
                expected = reference.step(token: Int(token), position: position)
            }
            expectClose(readHalf(logits, count: InklingToy.vocab), expected,
                        "chunk \(chunk), \(decoded) decoded, then \(continuation)")
        }
        // By the end the second turn's detour has run past the safe end.
        #expect(runner.promptSnapshotBytes > convOnly)

        runner.discardPromptSnapshot()
        #expect(runner.promptSnapshotBytes == 0)
        #expect(throws: PrefillError.self) { try runner.restorePromptSnapshot(snapshot) }
    }

    /// Two runners that save after prompts of the same length still hold
    /// different snapshots; neither takes the other's.
    @Test func aRunnerRefusesAnotherRunnersSnapshot() async throws {
        let toy = try InklingToy.build(seed: 0x1A4C_7017)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: InklingToy.arch)
        let logits = try #require(ctx.device.makeBuffer(length: InklingToy.vocab * 2, options: .storageModeShared))
        var snapshots: [PromptStateSnapshot] = []
        var runners: [InklingForwardRunner] = []
        for prompt in [Self.prompt, Self.prompt.reversed()] {
            let runner = try InklingForwardRunner(model: model, context: ctx, maxContext: 32, chunkTokens: 3)
            _ = try await runner.prefillChunked(tokens: prompt[...], startPosition: 0, outputMode: .logits,
                                                config: .defaultChunked, into: logits) { _ in }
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

    /// Only the current snapshot of a usable runner restores.
    @Test func onlyTheCurrentSnapshotRestores() async throws {
        let toy = try InklingToy.build(seed: 0x1A4C_7017)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: InklingToy.arch)
        let runner = try InklingForwardRunner(model: model, context: ctx, maxContext: 32, chunkTokens: 3)
        let logits = try #require(ctx.device.makeBuffer(length: InklingToy.vocab * 2, options: .storageModeShared))

        // Nothing to save before the first token.
        #expect(throws: PrefillError.self) { try runner.capturePromptSnapshot() }

        _ = try await runner.prefillChunked(tokens: Self.prompt[...], startPosition: 0, outputMode: .logits,
                                            config: .defaultChunked, into: logits) { _ in }
        let first = try runner.capturePromptSnapshot()
        try await runner.produce(token: 11, position: Self.prompt.count, into: logits)
        let second = try runner.capturePromptSnapshot()
        #expect(second.position == Self.prompt.count + 1)
        #expect(throws: PrefillError.self) { try runner.restorePromptSnapshot(first) }
        try runner.restorePromptSnapshot(second)

        runner.reset()
        #expect(throws: PrefillError.self) { try runner.restorePromptSnapshot(second) }
        #expect(runner.continuationPosition == 0)
    }

    private func expectClose(_ got: [Float], _ want: [Float], _ label: String,
                             sourceLocation: SourceLocation = #_sourceLocation) {
        let finite = 0..<InklingToy.unpaddedVocab
        let scale = finite.map { abs(want[$0]) }.max()!
        let worst = finite.map { abs(got[$0] - want[$0]) }.max()!
        #expect(worst <= 0.01 * scale + 0.01, "\(label): max |gpu - cpu| \(worst) at scale \(scale)",
                sourceLocation: sourceLocation)
        #expect(finite.max { got[$0] < got[$1] } == finite.max { want[$0] < want[$1] }, "\(label)",
                sourceLocation: sourceLocation)
    }

    private func readHalf(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let p = buffer.contents().bindMemory(to: Float16.self, capacity: count)
        return (0..<count).map { Float(p[$0]) }
    }
}
