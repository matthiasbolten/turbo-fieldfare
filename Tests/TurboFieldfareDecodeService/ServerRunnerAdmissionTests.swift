import Testing
import TurboFieldfare
@testable import TurboFieldfareDecodeService

@Suite struct ServerRunnerAdmissionTests {
    /// Gemma 4 unless the bytes are given.
    private func allows(_ context: Int, gigabytes: UInt64, slots: Int = 16,
                        contextBytes: UInt64? = nil, expertStride: Int = 3_358_720,
                        layers: Int = 30, override: String? = nil) -> Bool {
        ServerRunnerAdmission.allowsOwnRunner(
            contextBytes: contextBytes ?? ContextAdmission.fp16KVBytes(
                config: .gemma4_26B_A4B, maxContext: context),
            expertCacheBytes: UInt64(slots * layers * expertStride),
            hostMemoryBytes: gigabytes << 30,
            environment: override.map { [ServerRunnerAdmission.overrideEnvironmentKey: $0] } ?? [:])
    }

    /// 8 GB would hold two small caches, but not the pages the experts need.
    @Test func smallMacsTakeTurns() {
        #expect(!allows(4_096, gigabytes: 8))
        #expect(allows(4_096, gigabytes: 16))
        #expect(allows(131_072, gigabytes: 16))
    }

    /// The second cache counts, and so do extra expert slots.
    @Test func bothCachesHaveToFit() {
        #expect(allows(262_144, gigabytes: 16))
        #expect(!allows(262_144, gigabytes: 16, slots: 32))
        #expect(allows(131_072, gigabytes: 16, slots: 32))
        #expect(allows(262_144, gigabytes: 24, slots: 32))
    }

    /// Inkling 2: eight full caches of 4 KiB a token and forty rings, and
    /// experts that are more than twice as large as Gemma 4's.
    @Test func inklingNeedsMore() {
        func inkling(_ context: Int, gigabytes: UInt64, slots: Int = 16) -> Bool {
            allows(context, gigabytes: gigabytes, slots: slots,
                   contextBytes: UInt64(4_096 * (8 * context + 40 * 1_151)),
                   expertStride: 8_224_768, layers: 24)
        }
        #expect(!inkling(262_144, gigabytes: 16))
        #expect(inkling(262_144, gigabytes: 24))
        #expect(inkling(131_072, gigabytes: 16))
        #expect(!inkling(131_072, gigabytes: 16, slots: 32))
    }

    @Test func aRunnerThatDoesNotSayItsSizeStaysAlone() {
        #expect(!ServerRunnerAdmission.allowsOwnRunner(
            contextBytes: nil, expertCacheBytes: 0, hostMemoryBytes: 64 << 30, environment: [:]))
    }

    @Test func theOverrideDecides() {
        #expect(allows(262_144, gigabytes: 8, override: "own"))
        #expect(!allows(4_096, gigabytes: 64, override: "shared"))
        #expect(allows(4_096, gigabytes: 64, override: "anything else"))
    }
}
