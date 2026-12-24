import CryptoKit
import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// Opt-in probe for docs/APP_SERVER_PLAN.md, 4.0: two runners on one loaded
/// model, taking turns at token and prefill-chunk boundaries, compute exactly
/// what each computes alone. They share the model's expert slots and nothing
/// else. Nothing else may use a model meanwhile; run with
/// `TURBO_FIELDFARE_TWO_STREAM_PROBE=1`.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo
    .environment["TURBO_FIELDFARE_TWO_STREAM_PROBE"] == "1"))
struct TwoStreamRealModelTests {
    private static let models = ["gemma4", "qwen36", "inkling2", "qwen4"]
        .map { "scratch/\($0).gturbo" }
        .filter { FileManager.default.fileExists(atPath: $0 + "/manifest.json") }

    private final class Stream {
        private let runner: any ForwardRunner
        private let prompt: [Int32]
        private let logits: MTLBuffer
        private let vocab: Int
        private var prefilled = 0
        private var next: Int32 = 0
        /// One digest of the whole logits buffer per token, so a difference
        /// too small to change the token counts too.
        private(set) var steps: [SHA256.Digest] = []

        init(_ prompt: [Int32], model: Model, context: MetalContext,
             earlyRead: RuntimeEarlyExpertRead) throws {
            self.prompt = prompt
            vocab = model.config.samplingVocabSize
            runner = try makeForwardRunner(
                model: model, context: context, maxContext: 4_096,
                runtimeConfiguration: RuntimeConfiguration(
                    forceLogitsHead: true, earlyExpertRead: earlyRead))
            logits = try #require(context.device.makeBuffer(
                length: model.config.vocabSize * MemoryLayout<Float16>.size,
                options: .storageModeShared))
        }

        func reset() { runner.reset(); prefilled = 0; steps = [] }

        /// One turn: a prefill chunk or one token.
        func turn() async throws {
            if prefilled < prompt.count {
                let end = min(prompt.count, prefilled + 128)
                let prefilling = try #require(runner as? any ChunkedPrefillRunner)
                _ = try await prefilling.prefillChunked(
                    tokens: prompt[prefilled..<end], startPosition: prefilled,
                    outputMode: .logits, config: .production(chunkTokens: 128),
                    into: logits, onProgress: { _ in })
                prefilled = end
                guard prefilled == prompt.count else { return }
            } else {
                try await runner.produce(
                    token: next, position: prompt.count + steps.count - 1, into: logits)
            }
            steps.append(SHA256.hash(data: UnsafeRawBufferPointer(
                start: logits.contents(), count: logits.length)))
            let values = UnsafeBufferPointer(
                start: logits.contents().assumingMemoryBound(to: Float16.self), count: vocab)
            var best = 0
            for index in 1..<vocab where values[index] > values[best] { best = index }
            next = Int32(best)
        }

        func run(to count: Int) async throws { while steps.count < count { try await turn() } }
    }

    @Test(.timeLimit(.minutes(5)), arguments: models, [RuntimeEarlyExpertRead.off, .router])
    func streamsTakingTurnsMatchTheirSoloRuns(
        path: String, earlyRead: RuntimeEarlyExpertRead
    ) async throws {
        let url = URL(fileURLWithPath: path)
        guard try earlyRead == .off
                || ManifestReader.peekFamily(directoryURL: url).supportsEarlyExpertRead else { return }
        let context = try MetalContext()
        let model = try Model.load(directoryURL: url, device: context.device,
                                   integrityPolicy: .sizeCheckTrustedReceipt)
        let tokenizer = try await GFTokenizer.load(forModelDirectory: url)
        func stream(_ text: String) throws -> Stream {
            try Stream(tokenizer.encodeChat([.init(role: .user, content: text)]),
                       model: model, context: context, earlyRead: earlyRead)
        }
        let short = try stream("Write a detailed essay about lighthouses.")
        let long = try stream(String(repeating: "The crew logged wind, tide and cargo. ", count: 40)
            + "Write a Python program that analyses such notes.")
        let count = 32
        short.reset(); try await short.run(to: count)
        long.reset(); try await long.run(to: count)
        let (shortAlone, longAlone) = (short.steps, long.steps)
        #expect(shortAlone != longAlone)

        // The long prompt arrives at once, then while the other one decodes.
        for head in [0, 12] {
            short.reset(); long.reset()
            try await short.run(to: head)
            while short.steps.count < count || long.steps.count < count {
                if short.steps.count < count { try await short.turn() }
                if long.steps.count < count { try await long.turn() }
            }
            #expect(short.steps == shortAlone)
            #expect(long.steps == longAlone)
        }
    }
}
