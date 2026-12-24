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
        #expect((runner as? any ContextWindowReporting)?.maxContext == 4096)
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
        try dumpForMLX(toy: toy, name: String(seed), tokens: tokens)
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
        try check(readHalf(logits, count: Qwen4Toy.vocab), want, "prefill", quiet: false)
        #expect(runner.lastRoutedExperts.map(Set.init) == reference.lastRoutedExperts.map(Set.init),
                "prefill experts gpu \(runner.lastRoutedExperts) cpu \(reference.lastRoutedExperts)")

        for (i, token) in [Int32(64), 3, 250].enumerated() {
            try await runner.produce(token: token, position: prompt.count + i, into: logits)
            try check(readHalf(logits, count: Qwen4Toy.vocab), reference.step(token: token), "decode \(i)",
                      quiet: false)
            #expect(runner.lastRoutedExperts.map(Set.init) == reference.lastRoutedExperts.map(Set.init))
        }
        #expect(reference.smallestRouterMargin > 5e-4)
    }

    /// Past the indexer budget (64 tokens, ratio 4, 16 blocks): from
    /// position 67 on each attention row sees more complete blocks than the
    /// budget keeps and attends over its selection. Decode token by token,
    /// or prefill in chunks (16 crosses the budget inside chunks, 128 runs
    /// the whole prompt as one chunk with dense and sparse rows), then decode.
    @Test(arguments: [0, 16, 128])
    func indexerPastTheBudgetMatchesCPUReference(chunk: Int) async throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0001)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch)
        let runner = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: 256,
                                            chunkTokens: max(chunk, 1))
        let logits = try #require(ctx.device.makeBuffer(length: Qwen4Toy.vocab * 2,
                                                        options: .storageModeShared))
        let trace = Self.referenceTrace(toy)
        let tokens = Self.longSequence
        let promptCount = chunk == 0 ? 0 : 90
        if promptCount > 0 {
            _ = try await runner.prefillChunked(tokens: tokens[..<promptCount], startPosition: 0,
                                                outputMode: .logits, config: .defaultChunked,
                                                into: logits, onProgress: { _ in })
            try check(readHalf(logits, count: Qwen4Toy.vocab), trace.steps[promptCount - 1].logits,
                      "prefill \(promptCount)", quiet: false)
        }
        var worst: Float = 0
        for position in promptCount..<tokens.count {
            let want = trace.steps[position]
            try await runner.produce(token: tokens[position], position: position, into: logits)
            worst = max(worst, try check(readHalf(logits, count: Qwen4Toy.vocab), want.logits, "position \(position)"))
            // The selection itself; a near tie may flip between FP paths.
            if want.indexerMargin > 1e-5 {
                #expect(runner.lastSelectedPositions == want.selections, "position \(position) selection")
            }
            // Near-tied routing may flip between FP paths; compare clear ones.
            if want.routerMargin > 1e-3 {
                #expect(runner.lastRoutedExperts.map(Set.init) == want.experts.map(Set.init),
                        "position \(position) experts")
            }
        }
        // Two attention layers, sparse from position 67 on.
        #expect(runner.sparseAttentionRows == 2 * (tokens.count - 67))
        #expect(trace.steps[67...].allSatisfy { !$0.selections.allSatisfy(\.isEmpty) })
        #expect(trace.steps[..<67].allSatisfy { $0.selections.allSatisfy(\.isEmpty) })
        if chunk == 0 {
            try dumpForMLX(toy: toy, name: "indexer", tokens: tokens, logits: trace.steps.map(\.logits))
        }
        print("qwen4 indexer chunk \(chunk): worst |gpu - cpu| / scale \(worst), "
              + "indexer margin \(trace.indexerMargin), router margin \(trace.routerMargin)")
    }

    /// `ple.bin` is verified like the expert files: by hash under the default
    /// policy, by size under the trusted receipt.
    @Test func damagedPLEFileIsRejected() throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0001)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let url = toy.model.appendingPathComponent("ple.bin")
        let manifestData = try Data(contentsOf: toy.model.appendingPathComponent("manifest.json"))
        let manifest = try JSONDecoder().decode(Manifest.self, from: manifestData)
        let manifestSha = try Sha256Verifier.hashFile(at: toy.model.appendingPathComponent("manifest.json"))
        var files = manifest.files.mapValues {
            VerifiedInstallReceipt.FileEntry(size: $0.size, sha256: $0.sha256)
        }
        files["manifest.json"] = .init(size: UInt64(manifestData.count), sha256: manifestSha)
        let receipt = VerifiedInstallReceipt(
            manifestSha256: manifestSha, modelDirectoryPath: toy.model.standardizedFileURL.path,
            verificationTimestamp: "2026-01-01T00:00:00Z", toolVersion: "test", files: files)
        try JSONEncoder().encode(receipt)
            .write(to: toy.model.appendingPathComponent(VerifiedInstallReceiptReader.fileName))
        func start(_ policy: ModelIntegrityPolicy) throws {
            let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch,
                                       integrityPolicy: policy)
            _ = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: 16, chunkTokens: 1)
        }
        try start(.fullSha256)
        try start(.sizeCheckTrustedReceipt)

        let intact = try Data(contentsOf: url)
        var flipped = intact
        flipped[0] ^= 1
        try flipped.write(to: url)
        #expect { try start(.fullSha256) } throws: {
            if case ModelError.checksumMismatch(file: "ple.bin") = $0 { true } else { false }
        }
        try intact.dropLast(16_384).write(to: url)
        #expect { try start(.sizeCheckTrustedReceipt) } throws: {
            if case ModelError.tensorSizeMismatch(name: "ple.bin", _, _) = $0 { true } else { false }
        }
    }

    /// A second runner on the model, the local server's, must not pick up a
    /// file that nobody verified.
    @Test func everyRunnerReadsTheVerifiedPLEFile() throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0001)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let url = toy.model.appendingPathComponent("ple.bin")
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch)
        let intact = try Data(contentsOf: url)
        do {
            _ = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: 16, chunkTokens: 1)
        }
        var other = intact
        other[0] ^= 1
        try other.write(to: url, options: .atomic)
        // The first runner has closed its own; the model's is still open.
        let file = try model.openPLEFile()
        var bytes = [UInt8](repeating: 0, count: 16)
        #expect(pread(file.fileDescriptor, &bytes, 16, 0) == 16)
        #expect(bytes == Array(intact.prefix(16)))
    }

    /// A failed read keeps its errno; only the end of the file is corruption.
    @Test func pleReadErrorsAreToldApart() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("ple-read-\(UUID().uuidString)")
        try Data([1, 2, 3, 4]).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        var bytes = [UInt8](repeating: 0, count: 4)
        try bytes.withUnsafeMutableBytes { buffer in
            let out = buffer.baseAddress!
            try Qwen4ForwardRunner.readFull(file.fileDescriptor, into: out, count: 2, offset: 1)
            #expect(buffer[0] == 2 && buffer[1] == 3)
            #expect { try Qwen4ForwardRunner.readFull(file.fileDescriptor, into: out, count: 4, offset: 2) } throws: {
                if case ModelError.indexCorrupt = $0 { true } else { false }
            }
            #expect { try Qwen4ForwardRunner.readFull(-1, into: out, count: 4, offset: 0) } throws: {
                if case ModelError.posixFailed(_, EBADF) = $0 { true } else { false }
            }
        }
    }

    /// `scoreChunked` gives the logits of every prefill row, dense and sparse.
    @Test(arguments: [16, 128])
    func everyPrefillRowMatchesCPUReference(chunk: Int) async throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0001)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch)
        let runner = try Qwen4ForwardRunner(model: model, context: ctx, maxContext: 256, chunkTokens: chunk)
        let trace = Self.referenceTrace(toy)
        var rows: [[Float]] = []
        try await runner.scoreChunked(tokens: Self.longSequence, startPosition: 0, chunkTokens: chunk) { bytes in
            let values = bytes.bindMemory(to: Float16.self)
            for start in stride(from: 0, to: values.count, by: Qwen4Toy.vocab) {
                rows.append(values[start..<(start + Qwen4Toy.vocab)].map(Float.init))
            }
        }
        try #require(rows.count == trace.steps.count)
        for (position, row) in rows.enumerated() {
            try check(row, trace.steps[position].logits, "prefill row \(position)")
        }
    }

    struct ReferenceStep {
        let logits: [Float]
        let experts: [[Int]]
        let routerMargin: Float
        let selections: [[Int]]
        let indexerMargin: Float
    }

    struct ReferenceTrace {
        let steps: [ReferenceStep]
        let routerMargin: Float
        let indexerMargin: Float
    }

    /// The CPU pass over `longSequence`, computed once: the toy is the same
    /// for every argument (fixed seed).
    nonisolated(unsafe) private static var cachedTrace: ReferenceTrace?

    private static func referenceTrace(_ toy: Qwen4Toy) -> ReferenceTrace {
        if let cachedTrace { return cachedTrace }
        let reference = Qwen4Reference(toy: toy)
        let steps = longSequence.map { token in
            let logits = reference.step(token: token)
            return ReferenceStep(logits: logits, experts: reference.lastRoutedExperts,
                                 routerMargin: reference.lastStepRouterMargin,
                                 selections: reference.lastSelections,
                                 indexerMargin: reference.lastStepIndexerMargin)
        }
        let trace = ReferenceTrace(steps: steps, routerMargin: reference.smallestRouterMargin,
                                   indexerMargin: reference.smallestIndexerMargin)
        cachedTrace = trace
        return trace
    }

    /// 110 tokens with repeats (n-gram hashes) from a fixed LCG.
    static let longSequence: [Int32] = {
        var state: UInt32 = 12_345
        return (0..<110).map { i in
            state = state &* 1_103_515_245 &+ 12_345
            return i % 7 == 6 ? 17 : Int32((state >> 16) % 256)
        }
    }()

    @discardableResult
    private func check(_ got: [Float], _ want: [Float], _ label: String, quiet: Bool = true) throws -> Float {
        let scale = want.map(abs).max()!
        let worst = zip(got, want).map { abs($0 - $1) }.max()!
        #expect(worst <= 0.01 * scale + 0.01, "\(label): max |gpu - cpu| \(worst) at logit scale \(scale)")
        #expect(argmax(got) == argmax(want), "\(label)")
        if !quiet { print("qwen4 \(label): |gpu - cpu| / scale \(worst / scale)") }
        return worst / scale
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
    /// reference logits to `<dir>/<name>` for a check against mlx-lm's
    /// `qwen4_exp` (Scripts/qwen4/compare_toy_mlx.py).
    private func dumpForMLX(toy: Qwen4Toy, name: String, tokens: [Int32], logits known: [[Float]]? = nil) throws {
        guard let dir = ProcessInfo.processInfo.environment["QWEN4_TOY_DUMP"] else { return }
        let out = URL(fileURLWithPath: dir).appendingPathComponent(name, isDirectory: true)
        try? FileManager.default.removeItem(at: out)
        try FileManager.default.createDirectory(at: out.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: toy.root.appendingPathComponent("snapshot"), to: out)
        let reference = Qwen4Reference(toy: toy)
        let logits = known ?? tokens.map { reference.step(token: $0) }
        try JSONSerialization.data(withJSONObject: ["tokens": tokens.map(Int.init), "logits": logits])
            .write(to: out.appendingPathComponent("cpu_reference.json"))
    }

    private func readHalf(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let p = buffer.contents().bindMemory(to: Float16.self, capacity: count)
        return (0..<count).map { Float(p[$0]) }
    }

    private func argmax(_ v: [Float]) -> Int { v.indices.max { v[$0] < v[$1] }! }
}
