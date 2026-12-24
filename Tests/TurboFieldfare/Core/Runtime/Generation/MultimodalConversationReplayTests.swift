import Foundation
import Metal
import Synchronization
import Testing
@testable import TurboFieldfare

/// A chat whose runner fails without moving its cursor: the runner then
/// refuses every continuation until a reset, so the conversation has to
/// replay its record instead of failing each retry.
@Suite struct MultimodalConversationReplayTests {
    /// Answers every prompt with an end of turn. `failNext` makes the next
    /// step fail as a real runner's does after its first command buffer.
    final class StubRunner: ForwardRunner, Sendable {
        struct State {
            var position = 0
            var inconsistent = false
            var failNext = false
            var tokens: [Int32] = []
            var resets = 0
        }
        struct Failure: Error {}
        let state = Mutex(State())
        let maxContext = 4_096
        var contextBytes: UInt64 { 0 }
        let counters = ForwardRunnerCounters()
        let answer: Int
        let vocab: Int
        init(answer: Int32, vocab: Int) { self.answer = Int(answer); self.vocab = vocab }

        var continuationPosition: Int { state.withLock { $0.position } }
        func prepareForContinuation(expectedPosition: Int) throws {
            try state.withLock {
                guard !$0.inconsistent, $0.position == expectedPosition else { throw Failure() }
            }
        }
        func reset() {
            state.withLock {
                $0.position = 0; $0.inconsistent = false; $0.tokens = []; $0.resets += 1
            }
        }
        func produce(token: Int32, position: Int, into logits: MTLBuffer) async throws {
            try prepareForContinuation(expectedPosition: position)
            try state.withLock {
                if $0.failNext {
                    $0.failNext = false
                    $0.inconsistent = true
                    throw Failure()
                }
                $0.tokens.append(token)
                $0.position += 1
            }
            memset(logits.contents(), 0, vocab * 2)
            logits.contents().assumingMemoryBound(to: Float16.self)[answer] = 10
        }
    }

    /// The same, able to prefill in chunks.
    final class ChunkedStubRunner: ForwardRunner, ChunkedPrefillRunner, Sendable {
        let base: StubRunner
        init(_ base: StubRunner) { self.base = base }
        var maxContext: Int { base.maxContext }
        var contextBytes: UInt64 { 0 }
        var counters: ForwardRunnerCounters { base.counters }
        var continuationPosition: Int { base.continuationPosition }
        func prepareForContinuation(expectedPosition: Int) throws {
            try base.prepareForContinuation(expectedPosition: expectedPosition)
        }
        func reset() { base.reset() }
        func produce(token: Int32, position: Int, into logits: MTLBuffer) async throws {
            try await base.produce(token: token, position: position, into: logits)
        }
        func prefillChunked(tokens: ArraySlice<Int32>, startPosition: Int,
                            outputMode: PrefillOutputMode, config: PrefillRuntimeConfig,
                            into logits: MTLBuffer,
                            onProgress: (Int) -> Void) async throws -> PrefillResult {
            for (offset, token) in tokens.enumerated() {
                try await produce(token: token, position: startPosition + offset, into: logits)
            }
            onProgress(tokens.count)
            return PrefillResult(newPosition: startPosition + tokens.count, seed: .logitsWritten)
        }
    }

    /// With prefill off, only the replay after an HTTP request runs in chunks,
    /// and the result says so.
    @Test func theResultNamesThePrefillThatRan() async throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0003)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        nonisolated(unsafe) let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch)
        let tokenizer = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder()).adapted(to: .qwen4)
        let vocab = 248_320
        let conversation = MultimodalConversation(
            model: model, context: ctx, tokenizer: tokenizer,
            runner: ChunkedStubRunner(StubRunner(answer: tokenizer.endOfTurnID, vocab: vocab)),
            scratch: try RawCompletionScratch(context: ctx, vocab: vocab, logitSoftcap: 0),
            maxContext: 4_096)
        var modes: [PrefillRuntimeConfig.Mode] = []
        for text in ["one", "two", "three"] {
            if text == "two" { await conversation.surrenderKV() }
            modes.append(try await conversation.send(
                parts: [.text(text)], config: GenerationConfig(maxNewTokens: 4, temperature: 0),
                prefillConfig: .off).prefillMode)
        }
        #expect(modes == [.off, .chunked, .off])
    }

    @Test(arguments: [0, 1]) func aFailedFirstStepIsReplayed(turnsBefore: Int) async throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0001)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        nonisolated(unsafe) let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch)
        let tokenizer = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder()).adapted(to: .qwen4)
        let vocab = 248_320
        let runner = StubRunner(answer: tokenizer.endOfTurnID, vocab: vocab)
        let conversation = MultimodalConversation(
            model: model, context: ctx, tokenizer: tokenizer, runner: runner,
            scratch: try RawCompletionScratch(context: ctx, vocab: vocab, logitSoftcap: 0),
            maxContext: 4_096)
        func send(_ text: String) async throws -> MultimodalTurnResult {
            try await conversation.send(parts: [.text(text)], config: GenerationConfig(maxNewTokens: 4, temperature: 0),
                                        prefillConfig: .off)
        }
        for _ in 0..<turnsBefore { _ = try await send("one") }
        let before = runner.state.withLock { $0 }

        runner.state.withLock { $0.failNext = true }
        await #expect(throws: StubRunner.Failure.self) { _ = try await send("two") }
        #expect(await conversation.isUsable)
        let retried = try await send("two")
        #expect(retried.cachedTokens == 0)
        let after = runner.state.withLock { $0 }
        #expect(after.resets > before.resets)
        #expect(!after.inconsistent)
        // The whole record again, then the new turn.
        #expect(after.tokens.starts(with: before.tokens))
        #expect(after.tokens.count > before.tokens.count)
        // The chat goes on without another replay.
        #expect(try await send("three").cachedTokens > 0)
    }

    /// The local server borrows the runner between two chat turns and leaves
    /// its own tokens in the KV. The chat replays its record and must not
    /// continue from the borrower's position, also when its first try fails.
    @Test(arguments: [false, true]) func aSurrenderedKVIsReplayed(firstTryFails: Bool) async throws {
        let toy = try Qwen4Toy.build(seed: 0x0A4E_0002)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        nonisolated(unsafe) let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: toy.arch)
        let tokenizer = try await GFTokenizer.load(from: ChatMLTemplateTests.fixtureFolder()).adapted(to: .qwen4)
        let vocab = 248_320
        func makeConversation(_ runner: StubRunner) throws -> MultimodalConversation {
            MultimodalConversation(
                model: model, context: ctx, tokenizer: tokenizer, runner: runner,
                scratch: try RawCompletionScratch(context: ctx, vocab: vocab, logitSoftcap: 0),
                maxContext: 4_096)
        }
        func send(_ text: String, to conversation: MultimodalConversation) async throws -> MultimodalTurnResult {
            try await conversation.send(
                parts: [.text(text)], config: GenerationConfig(maxNewTokens: 4, temperature: 0),
                prefillConfig: .off)
        }
        // The same chat with nobody in between.
        let undisturbed = StubRunner(answer: tokenizer.endOfTurnID, vocab: vocab)
        let reference = try makeConversation(undisturbed)
        for text in ["one", "two", "three"] { _ = try await send(text, to: reference) }

        let runner = StubRunner(answer: tokenizer.endOfTurnID, vocab: vocab)
        let conversation = try makeConversation(runner)
        _ = try await send("one", to: conversation)
        await conversation.surrenderKV()
        // Twice, as two requests in a row do.
        await conversation.surrenderKV()
        runner.state.withLock { $0.tokens = [7, 8, 9]; $0.position = 3 }
        if firstTryFails {
            runner.state.withLock { $0.failNext = true }
            await #expect(throws: (any Error).self) { _ = try await send("two", to: conversation) }
            #expect(await conversation.isUsable)
        }
        #expect(try await send("two", to: conversation).cachedTokens == 0)
        #expect(try await send("three", to: conversation).cachedTokens > 0)
        #expect(runner.state.withLock { $0.tokens } == undisturbed.state.withLock { $0.tokens })
    }
}
