import Foundation
import Metal
import Synchronization
import Testing
import TurboFieldfareValidationSupport
@testable import TurboFieldfare

@Suite struct ModelTurnSchedulerTests {
    /// Runs `work` holding the model while another session waits for it, and
    /// returns how often that one got it in between.
    static func handovers(tokensPerTurn: Int = 1,
                          onTurn: @escaping @Sendable () -> Void = {},
                          during work: @Sendable () async throws -> Void) async throws -> Int {
        let scheduler = ModelTurnScheduler(tokensPerTurn: tokensPerTurn)
        let isDone = Mutex(false)
        let turns = Mutex(0)
        let other = Mutex<Task<Void, Never>?>(nil)
        try await scheduler.run {
            other.withLock { $0 = Task.detached {
                try? await scheduler.run {
                    while !isDone.withLock({ $0 }) {
                        turns.withLock { $0 += 1 }
                        onTurn()
                        await ModelTurn.current?.didPrefillChunk()
                    }
                }
            } }
            while scheduler.waitingCount == 0 { await Task.yield() }
            defer { isDone.withLock { $0 = true } }
            try await work()
        }
        await other.withLock { $0 }?.value
        return turns.withLock { $0 }
    }

    @Test func tokensAreCountedAndAChunkIsATurn() async throws {
        #expect(try await Self.handovers(tokensPerTurn: 3) {
            for _ in 0..<7 { await ModelTurn.current?.didProduceToken() }
        } == 2)
        #expect(try await Self.handovers(tokensPerTurn: 3) {
            for _ in 0..<2 { await ModelTurn.current?.didProduceToken() }
            await ModelTurn.current?.didPrefillChunk()
            for _ in 0..<2 { await ModelTurn.current?.didProduceToken() }
        } == 1)
    }

    /// Never two at once, whatever the timing, and nobody is left out.
    @Test func onlyOneSessionHoldsTheModel() async throws {
        let scheduler = ModelTurnScheduler(tokensPerTurn: 1)
        let inside = Mutex(0)
        let steps = try await withThrowingTaskGroup(of: Int.self) { group in
            for _ in 0..<4 {
                group.addTask {
                    try await scheduler.run {
                        for _ in 0..<200 {
                            #expect(inside.withLock { $0 += 1; return $0 } == 1)
                            await Task.yield()
                            inside.withLock { $0 -= 1 }
                            await ModelTurn.current?.didProduceToken()
                        }
                        return 200
                    }
                }
            }
            return try await group.reduce(0, +)
        }
        #expect(steps == 800)
        #expect(scheduler.waitingCount == 0)
        // The model is free again.
        try await scheduler.run {}
    }

    @Test func aFailureGivesTheModelBack() async throws {
        struct Failure: Error {}
        let scheduler = ModelTurnScheduler()
        await #expect(throws: Failure.self) { try await scheduler.run { throw Failure() } }
        try await scheduler.run {}
    }

    /// The other session may keep the model for long, so a stop ends the first
    /// wait. One that has begun gets the model back all the same.
    @Test func onlyTheFirstWaitCanBeCancelled() async throws {
        let scheduler = ModelTurnScheduler(tokensPerTurn: 1)
        let waits = Mutex(0)
        let hasBegun = Mutex(false), finished = Mutex(false)
        let begun = Task {
            try await scheduler.run(onWait: { waits.withLock { $0 += 1 } }) {
                hasBegun.withLock { $0 = true }
                while scheduler.waitingCount == 0 { await Task.yield() }
                await ModelTurn.current?.didProduceToken()
                #expect(Task.isCancelled)
                finished.withLock { $0 = true }
            }
        }
        while !hasBegun.withLock({ $0 }) { await Task.yield() }
        try await scheduler.run(onWait: { waits.withLock { $0 += 1 } }) {
            // `begun` handed over and waits to go on.
            begun.cancel()
            let new = Task {
                try await scheduler.run(onWait: { waits.withLock { $0 += 1 } }) {
                    Issue.record("cancelled while it waited")
                }
            }
            while scheduler.waitingCount != 2 { await Task.yield() }
            new.cancel()
            await #expect(throws: CancellationError.self) { try await new.value }
            #expect(scheduler.waitingCount == 1)
            #expect(!finished.withLock { $0 })
        }
        try await begun.value
        #expect(finished.withLock { $0 })
        #expect(waits.withLock { $0 } == 2)
        try await scheduler.run {}
    }

    /// Before the generation starts, so a request whose client has left does not
    /// cost the previous one its KV.
    @Test func aStopDuringTheHandoverAfterAnImageIsNoticed() async throws {
        let scheduler = ModelTurnScheduler()
        let isHeld = Mutex(false)
        let images = Task {
            try await scheduler.run {
                isHeld.withLock { $0 = true }
                while scheduler.waitingCount == 0 { await Task.yield() }
                try await ModelTurn.current?.didEncodeImage()
                Issue.record("went on after the stop")
            }
        }
        while !isHeld.withLock({ $0 }) { await Task.yield() }
        try await scheduler.run { images.cancel() }
        await #expect(throws: CancellationError.self) { try await images.value }
        try await scheduler.run {}
    }

    /// Switching the server on must not wait for the chat without end.
    @Test func aLimitedWaitEndsAndDoesNotCutTheWorkShort() async throws {
        let scheduler = ModelTurnScheduler()
        try await scheduler.run {
            await #expect(throws: CancellationError.self) {
                try await scheduler.run(waitingAtMost: .milliseconds(20)) {
                    Issue.record("ran without the model")
                }
            }
            #expect(scheduler.waitingCount == 0)
        }
        let value = try await scheduler.run(waitingAtMost: .milliseconds(20)) {
            try await Task.sleep(for: .milliseconds(100))
            return 1
        }
        #expect(value == 1)
    }

    /// A task that outlives its session must not hand over a model that is not
    /// its own any more.
    @Test func aTurnThatEndedHandsNothingOver() async throws {
        let scheduler = ModelTurnScheduler(tokensPerTurn: 1)
        let late = try await scheduler.run { ModelTurn.current }
        #expect(ModelTurn.current == nil)
        try await scheduler.run {
            let waiting = Task.detached { try await scheduler.run {} }
            while scheduler.waitingCount == 0 { await Task.yield() }
            await late?.didProduceToken()
            await late?.didPrefillChunk()
            #expect(scheduler.waitingCount == 1)
            _ = waiting
        }
    }

    /// As the app's client starts a turn: in a task made inside the operation.
    @Test func theDecodeLoopHandsOver() async throws {
        let context = try MetalContext()
        let tokenizer = try await GFTokenizer.load()
        let token = tokenizer.encode("a", addBOS: false).first!
        let prompt = tokenizer.encode("go", addBOS: true)
        let count = try await Self.handovers {
            try await Task {
                let scratch = try RawCompletionScratch(context: context, vocab: tokenizer.vocabSize)
                let result = try await runRawCompletion(
                    producer: ScriptedLogitProducer(vocabSize: tokenizer.vocabSize) { _, _ in .argmax(token) },
                    tokenizer: tokenizer, promptIds: prompt,
                    config: GenerationConfig(maxNewTokens: 6, temperature: 0),
                    context: context, scratch: scratch, prefillConfig: .off) { _ in }
                #expect(result.newTokens == 6)
            }.value
        }
        // One per prompt token, and one per step; the last token has none.
        #expect(count == prompt.count + 5)
    }
}

/// Every prefill loop lets the other session in after each chunk.
@Suite(.serialized) struct PrefillHandoverTests {
    @Test func qwen36() async throws {
        let f = try QwenImagePrefillTests.Fixture()
        let tokens = QwenImagePrefillTests.tokens(98, seed: 1)
        #expect(try await ModelTurnSchedulerTests.handovers {
            _ = try await f.prefillText(tokens, chunk: 32)
        } == 4)
        f.runner.reset()
        nonisolated(unsafe) let images = try QwenImagePrefillTests().layout(f).1
        let split = try await ModelTurnSchedulerTests.handovers {
            let progress = try await f.prefill(tokens, images: images, chunk: 32).1
            #expect(progress.count == 4)
        }
        #expect(split == 4)
    }

    @Test func qwen4() async throws {
        typealias T = Qwen4ImagePrefillTests
        let f = try T.Fixture(chunk: 16)
        let split = try await ModelTurnSchedulerTests.handovers {
            let progress = try await f.prefill(T.tokens, 0..<67, T.pictures)
            #expect(progress.count == 5)
        }
        #expect(split == 5)
        f.runner.reset()
        // The last report starts the clock for the first token, so the other
        // session's turn must be over by then.
        let order = Mutex<[String]>([])
        #expect(try await ModelTurnSchedulerTests.handovers(
            onTurn: { order.withLock { $0.append("other") } }
        ) {
            _ = try await f.runner.prefillChunked(
                tokens: T.tokens[..<40], startPosition: 0, outputMode: .logits,
                config: .defaultChunked, into: f.logits,
                onProgress: { _ in order.withLock { $0.append("chunk") } })
        } == 3)
        #expect(order.withLock { $0 } == ["other", "chunk", "other", "chunk", "other", "chunk"])
    }

    @Test func inkling() async throws {
        typealias T = InklingToy
        let toy = try T.build(seed: 0x1A4C_7017)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let context = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: context.device, expecting: T.arch)
        let runner = try InklingForwardRunner(
            model: model, context: context, maxContext: 32, chunkTokens: 3)
        // Twelve visits of eight layers. The global layer is in the loop, so
        // its two passes have a cache each; the others are rings of 4 + 2 rows.
        #expect(runner.contextBytes == UInt64((2 * 32 + 10 * 6) * T.headDim * T.kvHeads * 2 * 2))
        nonisolated(unsafe) let logits = try #require(
            context.device.makeBuffer(length: T.vocab * 2, options: .storageModeShared))
        let prompt = InklingRunnerImageTests.prompt
        #expect(try await ModelTurnSchedulerTests.handovers {
            _ = try await runner.prefillChunked(
                tokens: prompt[...], startPosition: 0, outputMode: .logits,
                config: .defaultChunked, into: logits, onProgress: { _ in })
        } == 3)
        runner.reset()
        nonisolated(unsafe) let features = try #require(
            context.device.makeBuffer(length: 3 * T.d * 4, options: .storageModeShared))
        #expect(try await ModelTurnSchedulerTests.handovers {
            _ = try await runner.prefillSpliced(
                tokens: prompt, imageRows: [(InklingRunnerImageTests.imageRange, features, 0)],
                startPosition: 0, chunkTokens: 3, into: logits) { _ in }
        } == 3)
    }
}
