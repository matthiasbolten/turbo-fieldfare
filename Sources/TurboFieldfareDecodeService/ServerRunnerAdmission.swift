import Foundation
import TurboFieldfare
import TurboFieldfareAppCore

/// Whether the HTTP server gets a runner, and so a KV cache, of its own beside
/// the chat's.
///
/// With one, both generate at the same time and keep their context. Without
/// one they use the chat's in turn, which costs no memory.
enum ServerRunnerAdmission {
    /// Diagnostics only: `own` or `shared` decides instead of the rule.
    static let overrideEnvironmentKey = "TURBO_FIELDFARE_SERVER_RUNNER"

    /// Two sessions evict each other's experts, and the reads that follow are
    /// only cheap from the page cache. Below this it has not been measured.
    static let minimumHostMemoryBytes: UInt64 = 16 << 30

    /// `contextBytes` is what the chat's runner has allocated, because the
    /// second one allocates the same. `ContextAdmission` only knows the geometry
    /// of Gemma 4; Inkling 2, for one, keeps a cache per pass of its loop.
    /// Nil, for a runner that does not say, allows none.
    static func allowsOwnRunner(contextBytes: UInt64?, expertCacheBytes: UInt64,
                                hostMemoryBytes: UInt64,
                                environment: [String: String]) -> Bool {
        switch environment[overrideEnvironmentKey] {
        case "own": return true
        case "shared": return false
        default: break
        }
        guard let contextBytes else { return false }
        let measured = ContextAdmission.measuredExpertCacheBytes
        let needed = ContextAdmission.nonKVRuntimeFootprintBytes
            + (max(expertCacheBytes, measured) - measured)
            + ContextAdmission.hostReserveBytes
            + 2 * contextBytes
        return hostMemoryBytes >= max(needed, minimumHostMemoryBytes)
    }
}

/// `@unchecked`: used by the HTTP side only, under the coordinator's turns.
struct ServerRunner: @unchecked Sendable {
    let runner: any ForwardRunner
    let scratch: RawCompletionScratch

    /// Built like the chat's, for the same model and context length.
    init(beside shared: AppSharedRuntime) throws {
        let config = shared.model.config
        runner = try makeForwardRunner(
            model: shared.model, context: shared.context,
            maxContext: shared.runner.maxContext,
            runtimeConfiguration: shared.configuration)
        scratch = try RawCompletionScratch(
            context: shared.context, vocab: config.vocabSize,
            samplingVocab: config.samplingVocabSize,
            logitSoftcap: Float(config.finalLogitSoftcap))
    }
}
