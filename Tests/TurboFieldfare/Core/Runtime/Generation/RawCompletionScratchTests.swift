import Metal
import Testing
@testable import TurboFieldfare

/// The sampler of `RawCompletionScratch` never picks an id at or above
/// `samplingVocab`, even when the padded LM-head rows hold the largest logits.
@Suite struct RawCompletionScratchTests {
    @Test(arguments: [
        GenerationConfig(temperature: 0),
        GenerationConfig(temperature: 1, topK: 64, topP: 0.95),
        GenerationConfig(temperature: 2),
    ])
    func paddedIdsAreNeverSampled(config: GenerationConfig) throws {
        let vocab = 1024, sampled = 1000
        let context = try MetalContext()
        let scratch = try RawCompletionScratch(context: context, vocab: vocab, samplingVocab: sampled)
        let logits = scratch.logits.contents().bindMemory(to: Float16.self, capacity: vocab)
        for i in 0..<vocab { logits[i] = i >= sampled ? 20 : (i == 3 ? 1 : 0) }

        var drawn: Set<Int32> = []
        for seed in UInt64(0)..<32 {
            var seeded = config
            seeded.seed = seed
            let cb = try #require(context.queue.makeCommandBuffer())
            _ = scratch.sampler.sample(commandBuffer: cb, logits: scratch.logits, probs: scratch.probs,
                                       history: [], config: seeded, position: 0,
                                       outToken: scratch.outToken)
            cb.commit()
            cb.waitUntilCompleted()
            drawn.insert(Int32(bitPattern: scratch.outToken.contents().load(as: UInt32.self)))
        }
        #expect(drawn.allSatisfy { $0 >= 0 && $0 < sampled }, "drawn \(drawn.sorted())")
        if config.temperature == 0 { #expect(drawn == [3]) }
    }
}
