import Metal
import Synchronization

/// Produces next-token logits for the `Generator`. The production
/// implementation is `RealForwardRunner`; tests use scripted logits so decode
/// behavior stays independent of the kernel stack.
public protocol LogitProducer: AnyObject, Sendable {
    /// Clear any per-generation state, such as KV cache.
    func reset()
    /// Run one token at `position`, leaving FP16 logits in `logits`.
    func produce(token: Int32, position: Int, into logits: MTLBuffer) async throws
}

public protocol ContinuableLogitProducer: LogitProducer {
    var continuationPosition: Int { get }
    func prepareForContinuation(expectedPosition: Int) throws
}

/// A saved producer state at one position, valid only for the producer that
/// took it and only until that producer takes another, resets, or fails.
public struct PromptStateSnapshot: Hashable, Sendable {
    /// Unique in the process, not per producer, so a producer can never take
    /// another one's snapshot for its own.
    let id: UInt64
    /// Tokens the state holds; a restore returns the producer here.
    public let position: Int

    private static let lastID = Atomic<UInt64>(0)

    /// A snapshot with an id no other snapshot in the process has.
    init(position: Int) {
        id = Self.lastID.add(1, ordering: .relaxed).newValue
        self.position = position
    }
}

/// Producers whose state cannot drop its newest tokens, but which can save it
/// at the end of a prompt and return there after decoding past it. A
/// conversation then continues from the prompt rather than from the
/// generated turn, whose hidden sections a re-rendered history leaves out.
public protocol PromptStateSnapshotting: ContinuableLogitProducer {
    /// Saves the state at `continuationPosition`, replacing any earlier
    /// snapshot. Must follow a completed step.
    func capturePromptSnapshot() throws -> PromptStateSnapshot
    /// Returns to `snapshot`. Throws when it is not the current snapshot, or
    /// the producer failed or was reset since. The snapshot stays valid, so a
    /// later turn can return to it again.
    func restorePromptSnapshot(_ snapshot: PromptStateSnapshot) throws
    /// Drops the snapshot and frees its memory.
    func discardPromptSnapshot()
    /// Bytes held for the snapshot.
    var promptSnapshotBytes: Int { get }
}

protocol ContextWindowReporting: Sendable {
    var maxContext: Int { get }
}

public enum PrefillOutputMode: Sendable, Equatable {
    case logits
    case greedyIfAvailable
}

public enum PrefillSeed: Sendable, Equatable {
    case logitsWritten
    case greedyToken(UInt32)
}

public struct PrefillResult: Sendable, Equatable {
    public let newPosition: Int
    public let seed: PrefillSeed

    public init(newPosition: Int, seed: PrefillSeed) {
        self.newPosition = newPosition
        self.seed = seed
    }
}

protocol ChunkedPrefillRunner: LogitProducer {
    /// Prefill a prompt slice using the chunked production runtime.
    func prefillChunked(tokens: ArraySlice<Int32>,
                        startPosition: Int,
                        outputMode: PrefillOutputMode,
                        config: PrefillRuntimeConfig,
                        into logits: MTLBuffer,
                        onProgress: (Int) -> Void) async throws -> PrefillResult
}

protocol MultimodalPrefillRunner: LogitProducer {
    func prefillMultimodal(input: MultimodalPrefillInput,
                           startPosition: Int,
                           outputMode: PrefillOutputMode,
                           config: PrefillRuntimeConfig,
                           into logits: MTLBuffer,
                           onProgress: (Int) -> Void) async throws -> PrefillResult
}
