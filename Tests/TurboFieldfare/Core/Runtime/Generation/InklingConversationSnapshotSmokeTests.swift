import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// Opt-in run on the installed Inkling model: a live conversation returns to
/// its prompt snapshot each turn, so its context is the template's rendering
/// of the transcript, and a replay of its record answers the next message
/// exactly as the live chat does. Loads the full text model, so it runs only
/// with `TURBO_FIELDFARE_INKLING_CONVERSATION_SMOKE=1` and the installed model.
enum InklingConversationSmoke {
    static let textModel = "scratch/inkling2.gturbo"
    static var enabled: Bool {
        ProcessInfo.processInfo.environment["TURBO_FIELDFARE_INKLING_CONVERSATION_SMOKE"] == "1"
            && FileManager.default.fileExists(atPath: textModel + "/manifest.json")
    }
    /// The image case also needs the optional companion pack.
    static var visionEnabled: Bool {
        enabled && FileManager.default.fileExists(
            atPath: "scratch/inkling2.vision.gturbo/manifest.json")
    }
}

@Suite(.serialized, .enabled(if: InklingConversationSmoke.enabled))
struct InklingConversationSnapshotSmokeTests {
    @Test func liveChatAndReplaySeeTheRenderedTranscript() async throws {
        let ctx = try MetalContext()
        let textURL = URL(fileURLWithPath: InklingConversationSmoke.textModel, isDirectory: true)
        let tokenizer = try await GFTokenizer.load(from: textURL.appendingPathComponent("tokenizer"))
        let model = try Model.load(directoryURL: textURL, device: ctx.device)
        let runner = try makeForwardRunner(model: model, context: ctx, maxContext: 4_096)
        #expect(runner is InklingForwardRunner)
        let scratch = try RawCompletionScratch(
            context: ctx, vocab: model.config.vocabSize,
            samplingVocab: model.config.samplingVocabSize,
            logitSoftcap: Float(model.config.finalLogitSoftcap))
        nonisolated(unsafe) let sharedModel = model
        func conversation() -> MultimodalConversation {
            MultimodalConversation(model: sharedModel, context: ctx, tokenizer: tokenizer,
                                   runner: runner, scratch: scratch, maxContext: 4_096)
        }
        let config = GenerationConfig(maxNewTokens: 400, temperature: 0)
        let questions = [
            "Name three rivers in Europe. Answer with just the names.",
            "Which of them is the longest? One sentence.",
            "Name a city on that river. One word.",
        ]
        let last = "Which country is that city in? One word."

        let live = conversation()
        var messages: [GFTokenizer.Message] = []
        var lineage: [Int32] = []
        var previousPrompt = 0
        for (index, question) in questions.enumerated() {
            let turn = try await live.send(parts: [.text(question)], config: config,
                                           reasoningEffort: .low)
            print("turn \(index + 1): prompt \(turn.promptTokens) cached \(turn.cachedTokens) "
                  + "completion \(turn.completionTokens) kv \(turn.kvTokens) "
                  + "prefill \(turn.prefillSeconds) s: \(turn.text)")
            messages.append(GFTokenizer.Message(role: .user, content: question))
            // The context this turn ran on is the fresh rendering of the
            // transcript: no earlier thinking in it.
            let rendered = try tokenizer.encodeChat(messages, reasoningEffort: .low)
            #expect(Array((lineage + turn.promptTokenIDs)) == rendered)
            // Everything up to the previous prompt came from the snapshot.
            #expect(turn.cachedTokens == previousPrompt)
            lineage += turn.promptTokenIDs + turn.generatedTokenIDs
            #expect(turn.kvTokens == lineage.count)
            #expect(!turn.text.isEmpty)
            messages.append(GFTokenizer.Message(role: .assistant, content: turn.text))
            previousPrompt = turn.promptTokens
        }
        let liveAnswer = try await live.send(parts: [.text(last)], config: config,
                                             reasoningEffort: .low)
        await live.close()

        let replay = conversation()
        try await replay.restore(lineage: MultimodalConversationLineage(tokenIDs: lineage))
        let replayAnswer = try await replay.send(parts: [.text(last)], config: config,
                                                 reasoningEffort: .low)
        await replay.close()
        print("live: cached \(liveAnswer.cachedTokens) prefill \(liveAnswer.prefillSeconds) s: "
              + liveAnswer.text)
        print("replay: cached \(replayAnswer.cachedTokens) prefill \(replayAnswer.prefillSeconds) s: "
              + replayAnswer.text)
        #expect(liveAnswer.cachedTokens == previousPrompt)
        #expect(replayAnswer.cachedTokens == lineage.count)
        #expect(liveAnswer.promptTokens == replayAnswer.promptTokens)
        #expect(liveAnswer.text == replayAnswer.text)
        #expect(liveAnswer.generatedTokenIDs == replayAnswer.generatedTokenIDs)
    }

    /// A snapshot the runner no longer holds fails the turn once; the
    /// conversation then rebuilds its KV from the record and the retry runs,
    /// instead of failing every retry on the same snapshot.
    @Test func aLostSnapshotFallsBackToReplay() async throws {
        let ctx = try MetalContext()
        let textURL = URL(fileURLWithPath: InklingConversationSmoke.textModel, isDirectory: true)
        let tokenizer = try await GFTokenizer.load(from: textURL.appendingPathComponent("tokenizer"))
        let model = try Model.load(directoryURL: textURL, device: ctx.device)
        let runner = try makeForwardRunner(model: model, context: ctx, maxContext: 4_096)
        let scratch = try RawCompletionScratch(
            context: ctx, vocab: model.config.vocabSize,
            samplingVocab: model.config.samplingVocabSize,
            logitSoftcap: Float(model.config.finalLogitSoftcap))
        nonisolated(unsafe) let sharedModel = model
        let live = MultimodalConversation(model: sharedModel, context: ctx, tokenizer: tokenizer,
                                          runner: runner, scratch: scratch, maxContext: 4_096)
        let config = GenerationConfig(maxNewTokens: 300, temperature: 0)
        let first = try await live.send(parts: [.text("Name one river in Europe. One word.")],
                                        config: config, reasoningEffort: .low)
        // Something outside the conversation drops the runner's state.
        runner.reset()
        let question = "Which country does it flow through first? One word."
        await #expect(throws: (any Error).self) {
            _ = try await live.send(parts: [.text(question)], config: config,
                                    reasoningEffort: .low)
        }
        #expect(await live.isUsable)
        #expect(await live.hasStagedTurn)
        let retry = try await live.generate(config: config, reasoningEffort: .low)
        print("lost snapshot: retry prompt \(retry.promptTokens) cached \(retry.cachedTokens) "
              + "prefill \(retry.prefillSeconds) s: \(retry.text)")
        let rendered = try tokenizer.encodeChat([
            GFTokenizer.Message(role: .user, content: "Name one river in Europe. One word."),
            GFTokenizer.Message(role: .assistant, content: first.text),
            GFTokenizer.Message(role: .user, content: question),
        ], reasoningEffort: .low)
        #expect(retry.cachedTokens == 0)
        #expect(first.promptTokenIDs + first.generatedTokenIDs + retry.promptTokenIDs == rendered)
        #expect(!retry.text.isEmpty)
        await live.close()
    }

    /// Image turns return to the snapshot too: the earlier images stay in the
    /// restored state, only the new image is encoded, and the last answer is
    /// the one a single prefill of the whole rendered transcript gives.
    @Test(.enabled(if: InklingConversationSmoke.visionEnabled))
    func imageTurnsMatchAFreshRenderOfTheTranscript() async throws {
        let ctx = try MetalContext()
        let textURL = URL(fileURLWithPath: InklingConversationSmoke.textModel, isDirectory: true)
        let images = try #require(Bundle.module.url(forResource: "images", withExtension: nil))
        let tokenizer = try await GFTokenizer.load(from: textURL.appendingPathComponent("tokenizer"))
        let model = try Model.load(directoryURL: textURL, device: ctx.device)
        let runner = try makeForwardRunner(model: model, context: ctx, maxContext: 4_096)
        let tower = try openVisionTower(textModelURL: textURL, context: ctx)
        let scratch = try RawCompletionScratch(
            context: ctx, vocab: model.config.vocabSize,
            samplingVocab: model.config.samplingVocabSize,
            logitSoftcap: Float(model.config.finalLogitSoftcap))
        nonisolated(unsafe) let sharedModel = model
        let sharedTower = UncheckedTower(tower: tower)
        let live = MultimodalConversation(model: sharedModel, context: ctx, tokenizer: tokenizer,
                                          runner: runner, scratch: scratch,
                                          visionRuntime: sharedTower.tower, maxContext: 4_096)
        let config = GenerationConfig(maxNewTokens: 400, temperature: 0)
        let first = images.appendingPathComponent("natural-square.png")
        let second = images.appendingPathComponent("natural-portrait.jpg")
        let firstID = UUID(), secondID = UUID()
        let turns: [(parts: [MultimodalContinuationPart], urls: [URL], content: [MultimodalContentPart])] = [
            ([.image, .text("Describe this image in one sentence.")], [first],
             [.image(id: firstID), .text("Describe this image in one sentence.")]),
            ([.text("What is its main colour? One word.")], [],
             [.text("What is its main colour? One word.")]),
            ([.image, .text("Describe this one in one sentence.")], [second],
             [.image(id: secondID), .text("Describe this one in one sentence.")]),
        ]
        let allCounts = [firstID: try tower.plan(fileURL: first).tokenCount,
                         secondID: try tower.plan(fileURL: second).tokenCount]
        // The renderer refuses counts for images no message holds yet.
        var counts: [UUID: Int] = [:]
        var messages: [MultimodalMessage] = []
        var lineage: [Int32] = []
        var previousPrompt = 0
        var lastAnswer = ""
        for (index, turn) in turns.enumerated() {
            let result = try await live.send(parts: turn.parts, images: turn.urls,
                                             config: config, reasoningEffort: .low)
            print("image turn \(index + 1): prompt \(result.promptTokens) cached \(result.cachedTokens) "
                  + "completion \(result.completionTokens) kv \(result.kvTokens) "
                  + "prefill \(result.prefillSeconds) s: \(result.text)")
            messages.append(MultimodalMessage(role: .user, content: turn.content))
            for case .image(let id) in turn.content { counts[id] = allCounts[id] }
            let rendered = try InklingMultimodalPromptRenderer.tokens(
                messages: messages, imageTokenCounts: counts, tokenizer: tokenizer,
                reasoningEffort: .low)
            #expect(lineage + result.promptTokenIDs == rendered.tokenIDs)
            #expect(result.cachedTokens == previousPrompt)
            lineage += result.promptTokenIDs + result.generatedTokenIDs
            #expect(result.kvTokens == lineage.count)
            messages.append(MultimodalMessage(role: .assistant, content: [.text(result.text)]))
            previousPrompt = result.promptTokens
            lastAnswer = result.text
        }
        await live.close()

        // The baseline: one prefill of the transcript as the template renders
        // it, from an empty KV, then the same greedy decode.
        messages.removeLast()
        var features: [UUID: VisionFeatures] = [:]
        for (id, url) in [(firstID, first), (secondID, second)] {
            features[id] = try tower.encode(try tower.plan(fileURL: url), languageModel: model,
                                            residencyPolicy: .defaultPolicy,
                                            checkCancellation: {})
        }
        let input = try InklingMultimodalPromptRenderer.render(
            messages: messages, featuresByID: features, tokenizer: tokenizer,
            reasoningEffort: .low)
        nonisolated(unsafe) var baseline = ""
        let fresh = try await runRawCompletion(
            producer: runner, tokenizer: tokenizer, promptIds: input.effectiveTokenIDs,
            multimodalInput: input, config: config, context: ctx, scratch: scratch,
            start: .reset) { progress in
                switch progress {
                case .token(_, _, let delta): baseline += delta
                case .tail(let tail): baseline += tail
                default: break
                }
            }
        runner.reset()
        print("fresh render: prompt \(input.effectiveTokenIDs.count) prefill "
              + "\(fresh.prefillSeconds) s: \(baseline)")
        #expect(input.effectiveTokenIDs.count == previousPrompt)
        #expect(baseline == lastAnswer)
    }
}

/// The test drives one conversation at a time, as the app does.
private struct UncheckedTower: @unchecked Sendable {
    let tower: any VisionTower
}
