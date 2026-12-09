import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// End-to-end check of `Qwen4ForwardRunner` (phase 4, M1: decode with dense
/// attention) on the repacked toy model against the token-by-token CPU pass.
@Suite(.serialized) struct Qwen4RunnerTests {

    @Test(arguments: [UInt64(0x0A4E_0001), 0x0A4E_0002])
    func decodeMatchesCPUReference(seed: UInt64) async throws {
        let toy = try Qwen4Toy.build(seed: seed)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch)
        let runner = try makeForwardRunner(model: model, context: ctx, maxContext: 4096)
        let gpu = try #require(runner as? Qwen4ForwardRunner)
        // Dense attention is exact only within the indexer budget.
        #expect((runner as? any ContextWindowReporting)?.maxContext == Qwen4Toy.budget)
        let logits = try #require(ctx.device.makeBuffer(length: Qwen4Toy.vocab * 2,
                                                        options: .storageModeShared))
        let reference = Qwen4Reference(toy: toy)
        // Repeated tokens make the n-gram hashes and the PLE conv history
        // (dilation 3) matter; eight positions fill the conv state.
        let tokens: [Int32] = [3, 17, 99, 42, 17, 99, 200, 1, 128]
        var worstRatio: Float = 0
        for (position, token) in tokens.enumerated() {
            try await runner.produce(token: token, position: position, into: logits)
            let got = readHalf(logits, count: Qwen4Toy.vocab)
            let want = reference.step(token: token)
            #expect(gpu.lastRoutedExperts.map(Set.init) == reference.lastRoutedExperts.map(Set.init),
                    "position \(position) experts gpu \(gpu.lastRoutedExperts) cpu \(reference.lastRoutedExperts)")
            let scale = want.map(abs).max()!
            let worst = zip(got, want).map { abs($0 - $1) }.max()!
            #expect(worst <= 0.01 * scale + 0.01,
                    "position \(position): max |gpu - cpu| \(worst) at logit scale \(scale)")
            #expect(argmax(got) == argmax(want), "position \(position)")
            worstRatio = max(worstRatio, worst / scale)
        }
        #expect(runner.continuationPosition == tokens.count)
        try dumpForMLX(toy: toy, seed: seed, tokens: tokens)
        #expect(reference.smallestRouterMargin > 5e-4,
                "router margin \(reference.smallestRouterMargin) too small for a stable comparison")
        print("qwen4 seed \(seed): worst |gpu - cpu| / logit scale \(worstRatio), "
              + "router margin \(reference.smallestRouterMargin)")
    }

    /// Chunked prefill (QMM projections, GDN and attention prefill kernels,
    /// grouped routed experts, multi-row PLE conv) then decode, against the
    /// token-by-token CPU pass. Chunk 3 splits the 9-token prompt into three
    /// chunks, 4 leaves a one-row chunk (the decode kernels) at the end, 16
    /// runs it as one chunk. Eight cache slots (the minimum, top-8) split the
    /// chunk's experts into several tiles.
    @Test(arguments: [(3, 16), (4, 16), (16, 16), (16, 8)])
    func chunkedPrefillThenDecodeMatchesCPUReference(chunk: Int, slots: Int) async throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0001)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch,
                                   streamingMode: .pread(slotCount: slots))
        let runner = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: 64, chunkTokens: chunk)
        let logits = try #require(ctx.device.makeBuffer(length: Qwen4Toy.vocab * 2,
                                                        options: .storageModeShared))
        let reference = Qwen4Reference(toy: toy)
        let prompt: [Int32] = [3, 17, 99, 42, 17, 99, 200, 1, 128]
        var want: [Float] = []
        for token in prompt { want = reference.step(token: token) }
        var chunks: [Int] = []
        let result = try await runner.prefillChunked(tokens: prompt[...], startPosition: 0, outputMode: .logits,
                                                     config: .defaultChunked, into: logits,
                                                     onProgress: { chunks.append($0) })
        #expect(result.newPosition == prompt.count)
        #expect(chunks == Array(stride(from: chunk, to: prompt.count, by: chunk)) + [prompt.count])
        try check(readHalf(logits, count: Qwen4Toy.vocab), want, "prefill")
        #expect(runner.lastRoutedExperts.map(Set.init) == reference.lastRoutedExperts.map(Set.init),
                "prefill experts gpu \(runner.lastRoutedExperts) cpu \(reference.lastRoutedExperts)")

        for (i, token) in [Int32(64), 3, 250].enumerated() {
            try await runner.produce(token: token, position: prompt.count + i, into: logits)
            try check(readHalf(logits, count: Qwen4Toy.vocab), reference.step(token: token), "decode \(i)")
            #expect(runner.lastRoutedExperts.map(Set.init) == reference.lastRoutedExperts.map(Set.init))
        }
        #expect(reference.smallestRouterMargin > 5e-4)
    }

    private func check(_ got: [Float], _ want: [Float], _ label: String) throws {
        let scale = want.map(abs).max()!
        let worst = zip(got, want).map { abs($0 - $1) }.max()!
        #expect(worst <= 0.01 * scale + 0.01, "\(label): max |gpu - cpu| \(worst) at logit scale \(scale)")
        #expect(argmax(got) == argmax(want), "\(label)")
        print("qwen4 \(label): |gpu - cpu| / scale \(worst / scale)")
    }

    @Test func resetReplaysTheSameLogits() async throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0001)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch)
        let runner = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: 32)
        let logits = try #require(ctx.device.makeBuffer(length: Qwen4Toy.vocab * 2,
                                                        options: .storageModeShared))
        let tokens: [Int32] = [5, 6, 7, 5]
        var first: [[Float]] = []
        for (p, t) in tokens.enumerated() {
            try await runner.produce(token: t, position: p, into: logits)
            first.append(readHalf(logits, count: Qwen4Toy.vocab))
        }
        runner.reset()
        for (p, t) in tokens.enumerated() {
            try await runner.produce(token: t, position: p, into: logits)
            #expect(readHalf(logits, count: Qwen4Toy.vocab) == first[p], "position \(p)")
        }
        // Wrong positions and positions past the dense context are refused.
        await #expect(throws: (any Error).self) {
            try await runner.produce(token: 5, position: 0, into: logits)
        }
    }

    /// With `QWEN4_TOY_DUMP=<dir>`, copies the MLX snapshot and the CPU
    /// reference logits to `<dir>/<seed>` for a check against mlx-lm's
    /// `qwen4_exp` (Scripts/qwen4/compare_toy_mlx.py).
    private func dumpForMLX(toy: Qwen4Toy, seed: UInt64, tokens: [Int32]) throws {
        guard let dir = ProcessInfo.processInfo.environment["QWEN4_TOY_DUMP"] else { return }
        let out = URL(fileURLWithPath: dir).appendingPathComponent(String(seed), isDirectory: true)
        try? FileManager.default.removeItem(at: out)
        try FileManager.default.createDirectory(at: out.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: toy.root.appendingPathComponent("snapshot"), to: out)
        let reference = Qwen4Reference(toy: toy)
        let logits = tokens.map { reference.step(token: $0) }
        try JSONSerialization.data(withJSONObject: ["tokens": tokens.map(Int.init), "logits": logits])
            .write(to: out.appendingPathComponent("cpu_reference.json"))
    }

    private func readHalf(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let p = buffer.contents().bindMemory(to: Float16.self, capacity: count)
        return (0..<count).map { Float(p[$0]) }
    }

    private func argmax(_ v: [Float]) -> Int { v.indices.max { v[$0] < v[$1] }! }
}
