import Testing
@testable import TurboFieldfare

@Suite struct RuntimeConfigurationTests {
    @Test func productionDefaultsAreStable() {
        let runtime = RuntimeConfiguration.production
        #expect(runtime.fp16RingEnabled)
        #expect(runtime.expertCacheSlots == 16)
        #expect(runtime.expertCachePolicy == .lfu)
        #expect(runtime.rdadvisePolicy == .off)
        #expect(!runtime.rdadviseEnabled)
        #expect(runtime.prefillPolicy == .chunked)
        #expect(runtime.prefillChunkTokens == 128)
        #expect(runtime.prefillAttentionPath == .fullTensorOps2DPreferred)
        #expect(runtime.headPath == .fusedRows)
        #expect(runtime.earlyExpertRead == .off)
        #expect(RuntimeConfiguration().earlyExpertRead == .off)
        #expect(RuntimeConfiguration(earlyExpertRead: .router).earlyExpertRead == .router)
    }

    @Test func retainedControlsReachTypedRuntime() {
        let runtime = RuntimeConfiguration(
            expertCacheSlots: 32,
            expertCachePolicy: .lru,
            rdadvisePolicy: .adaptive,
            prefillEnabled: false,
            prefillChunkTokens: 64,
            prefillAttentionPath: .causalTiled,
            forceLogitsHead: true,
            earlyExpertRead: .off)
        #expect(runtime.expertCacheSlots == 32)
        #expect(runtime.modelExpertCachePolicy == .lru)
        #expect(runtime.rdadviseEnabled)
        #expect(runtime.prefillConfig == .off)
        #expect(runtime.prefillAttentionPath == .causalTiled)
        #expect(runtime.headPath == .logits)
        #expect(runtime.earlyExpertRead == .off)
    }

    @Test(arguments: [32, 64, 128])
    func productionPrefillSupportsPublicChunkSizes(_ chunkTokens: Int) {
        let runtime = RuntimeConfiguration(prefillChunkTokens: chunkTokens)
        #expect(runtime.prefillConfig.mode == .chunked)
        #expect(runtime.prefillConfig.chunkTokens == chunkTokens)
    }

    @Test func onlyPrefillChangesAndOnlyWithEnoughSlots() {
        func make(slots: Int, prefill: Bool) -> RuntimeConfiguration {
            RuntimeConfiguration(
                expertCacheSlots: slots, expertCachePolicy: .lru, rdadvisePolicy: .adaptive,
                prefillEnabled: prefill, prefillChunkTokens: 64,
                prefillAttentionPath: .causalTiled, forceLogitsHead: true,
                earlyExpertRead: .router)
        }
        #expect(make(slots: 16, prefill: false).withPrefill(true) == make(slots: 16, prefill: true))
        #expect(make(slots: 16, prefill: true).withPrefill(false) == make(slots: 16, prefill: false))
        #expect(make(slots: 8, prefill: false).withPrefill(true) == make(slots: 8, prefill: false))
    }
}
