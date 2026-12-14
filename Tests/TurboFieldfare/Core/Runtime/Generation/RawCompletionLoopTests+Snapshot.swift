import Metal
import Testing

@testable import TurboFieldfare

extension RawCompletionLoopTests {
    /// Records what the loop asks of a snapshotting producer. Decodes
    /// `fillerCount` filler tokens after each prefill, then the terminal token.
    final class SnapshotProducer: ChunkedPrefillRunner, PromptStateSnapshotting, @unchecked Sendable {
        let vocabSize: Int
        private let filler: Int32
        private let terminal: Int32
        private let fillerCount: Int
        private(set) var continuationPosition = 0
        private(set) var events: [String] = []
        private var saved: PromptStateSnapshot?
        private var emitted = 0

        init(vocabSize: Int, filler: Int32, terminal: Int32, fillerCount: Int) {
            self.vocabSize = vocabSize
            self.filler = filler
            self.terminal = terminal
            self.fillerCount = fillerCount
        }

        func reset() {
            events.append("reset")
            continuationPosition = 0
            saved = nil
        }

        func prepareForContinuation(expectedPosition: Int) throws {
            guard continuationPosition == expectedPosition else {
                throw PrefillError.prefillCursorMismatch("test cursor mismatch")
            }
            events.append("prepare \(expectedPosition)")
        }

        func produce(token: Int32, position: Int, into logits: MTLBuffer) async throws {
            guard continuationPosition == position else {
                throw PrefillError.prefillCursorMismatch("test scalar cursor mismatch")
            }
            events.append("produce \(position)")
            continuationPosition += 1
            write(to: logits)
        }

        func prefillChunked(tokens: ArraySlice<Int32>,
                            startPosition: Int,
                            outputMode: PrefillOutputMode,
                            config: PrefillRuntimeConfig,
                            into logits: MTLBuffer,
                            onProgress: (Int) -> Void) async throws -> PrefillResult {
            guard continuationPosition == startPosition else {
                throw PrefillError.prefillCursorMismatch("test prefill cursor mismatch")
            }
            events.append("prefill \(startPosition)..<\(startPosition + tokens.count)")
            continuationPosition += tokens.count
            emitted = 0
            onProgress(tokens.count)
            write(to: logits)
            return PrefillResult(newPosition: continuationPosition, seed: .logitsWritten)
        }

        func capturePromptSnapshot() throws -> PromptStateSnapshot {
            let snapshot = PromptStateSnapshot(position: continuationPosition)
            saved = snapshot
            events.append("capture \(continuationPosition)")
            return snapshot
        }

        func restorePromptSnapshot(_ snapshot: PromptStateSnapshot) throws {
            guard saved == snapshot else {
                throw PrefillError.prefillCursorMismatch("test snapshot is not current")
            }
            events.append("restore \(snapshot.position)")
            continuationPosition = snapshot.position
        }

        func discardPromptSnapshot() { saved = nil }
        var promptSnapshotBytes: Int { 0 }

        private func write(to logits: MTLBuffer) {
            let token = emitted < fillerCount ? filler : terminal
            emitted += 1
            let pointer = logits.contents().bindMemory(to: Float16.self, capacity: vocabSize)
            for index in 0..<vocabSize { pointer[index] = -30 }
            pointer[Int(token)] = 30
        }
    }

    /// The snapshot is taken after the prefill and before the first decode
    /// step; the next turn returns to it and prefills only its own tokens.
    @Test func aPromptSnapshotCarriesTheNextTurn() async throws {
        let context = try MetalContext()
        let tokenizer = try await GFTokenizer.load()
        let filler = try #require(tokenizer.encode("a", addBOS: false).first)
        let first = tokenizer.encode("one two three", addBOS: true)
        let second = first + tokenizer.encode(" four five", addBOS: false)
        let producer = SnapshotProducer(vocabSize: tokenizer.vocabSize, filler: filler,
                                        terminal: tokenizer.eosID, fillerCount: 2)
        let scratch = try RawCompletionScratch(context: context, vocab: tokenizer.vocabSize)
        func run(_ prompt: [Int32], _ start: RawCompletionStart) async throws -> RawDecodeResult {
            try await runRawCompletion(
                producer: producer, tokenizer: tokenizer, promptIds: prompt,
                config: GenerationConfig(maxNewTokens: 8, temperature: 0),
                context: context, scratch: scratch, prefillConfig: .defaultChunked,
                start: start, capturePromptSnapshot: true) { _ in }
        }

        let opening = try await run(first, .reset)
        let n = first.count
        #expect(producer.events == ["reset", "prefill 0..<\(n)", "capture \(n)",
                                    "produce \(n)", "produce \(n + 1)"])
        let snapshot = try #require(opening.promptSnapshot)
        #expect(snapshot.state.position == n)
        #expect(snapshot.promptTokenIDs == first)
        #expect(opening.kvPosition == n + 2)

        let before = producer.events.count
        let follow = try await run(second, .restore(snapshot))
        let m = second.count
        #expect(Array(producer.events.dropFirst(before))
                == ["restore \(n)", "prepare \(n)", "prefill \(n)..<\(m)", "capture \(m)",
                    "produce \(m)", "produce \(m + 1)"])
        #expect(follow.cachedPromptTokens == n)
        #expect(follow.computedPrefillTokens == m - n)
        #expect(follow.kvBackedTokenIDs.prefix(m).elementsEqual(second))
        #expect(follow.promptSnapshot?.state.position == m)
        #expect(follow.promptSnapshot?.promptTokenIDs == second)

        // The first snapshot was replaced by the second.
        await #expect(throws: PrefillError.self) { _ = try await run(second, .restore(snapshot)) }
    }

    /// A prompt that does not continue the snapshot's, or adds nothing to it,
    /// is refused before the producer is touched; so is a producer that
    /// cannot restore.
    @Test func restoreRejectsPromptsThatDoNotContinueTheSnapshot() async throws {
        let context = try MetalContext()
        let tokenizer = try await GFTokenizer.load()
        let filler = try #require(tokenizer.encode("a", addBOS: false).first)
        let prompt = tokenizer.encode("one two three", addBOS: true)
        let producer = SnapshotProducer(vocabSize: tokenizer.vocabSize, filler: filler,
                                        terminal: tokenizer.eosID, fillerCount: 0)
        let scratch = try RawCompletionScratch(context: context, vocab: tokenizer.vocabSize)
        func run(_ prompt: [Int32], _ start: RawCompletionStart,
                 on target: any LogitProducer) async throws -> RawDecodeResult {
            try await runRawCompletion(
                producer: target, tokenizer: tokenizer, promptIds: prompt,
                config: GenerationConfig(maxNewTokens: 4, temperature: 0),
                context: context, scratch: scratch, prefillConfig: .defaultChunked,
                start: start, capturePromptSnapshot: true) { _ in }
        }
        let snapshot = try #require(try await run(prompt, .reset, on: producer).promptSnapshot)
        let before = producer.events

        var changed = prompt
        changed[1] = filler
        let longer = tokenizer.encode(" four", addBOS: false)
        for candidate in [changed + longer, prompt, Array(prompt.prefix(2))] {
            await #expect(throws: GeneratorError.self) {
                _ = try await run(candidate, .restore(snapshot), on: producer)
            }
        }
        #expect(producer.events == before)

        let plain = ContinuationProducer(vocabSize: tokenizer.vocabSize,
                                         terminalToken: tokenizer.eosID,
                                         position: prompt.count)
        await #expect(throws: GeneratorError.self) {
            _ = try await run(prompt + longer, .restore(snapshot), on: plain)
        }
        #expect(plain.prepareCalls.isEmpty)
        #expect(plain.prefillRanges.isEmpty)
    }

    /// A producer that cannot save its state still runs; it just returns no
    /// snapshot.
    @Test func producersWithoutSnapshotsReturnNone() async throws {
        let context = try MetalContext()
        let tokenizer = try await GFTokenizer.load()
        let prompt = tokenizer.encode("one two", addBOS: true)
        let producer = ContinuationProducer(vocabSize: tokenizer.vocabSize,
                                            terminalToken: tokenizer.eosID, position: 0)
        let scratch = try RawCompletionScratch(context: context, vocab: tokenizer.vocabSize)
        let result = try await runRawCompletion(
            producer: producer, tokenizer: tokenizer, promptIds: prompt,
            config: GenerationConfig(maxNewTokens: 1, temperature: 0),
            context: context, scratch: scratch, prefillConfig: .defaultChunked,
            capturePromptSnapshot: true) { _ in }
        #expect(result.promptSnapshot == nil)
        #expect(result.kvPosition == prompt.count)
    }
}
