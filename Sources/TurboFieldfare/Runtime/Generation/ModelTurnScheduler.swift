import Foundation
import Synchronization

/// Lets several sessions on one loaded model take turns on it.
///
/// Each session has a runner, and so a KV cache, of its own. They share the
/// model's expert slots, which one step fills and reads until its GPU work is
/// done. So exactly one session holds the model at any time, and it hands the
/// model over only where no step is open: after a decoded token, a prefill
/// chunk or an encoded image. Everything else in `run` is exclusive, so it must
/// not add up to more than seconds: the other session waits for it, and so does
/// switching the server on or off. Without a second session waiting, a handover
/// does nothing.
public final class ModelTurnScheduler: Sendable {
    /// Every switch makes the sessions evict each other's experts; at eight
    /// tokens two of them together were about as fast as one alone
    /// (docs/APP_SERVER_PLAN.md, 4.0.1).
    public static let defaultTokensPerTurn = 8

    private struct State {
        var isHeld = false
        var waiters: [Waiter] = []
    }
    private struct Waiter {
        /// Nil for a session that handed the model over and needs it back.
        let id: UUID?
        let resume: @Sendable (Result<Void, any Error>) -> Void
    }
    private let state = Mutex(State())
    private let tokensPerTurn: Int

    public init(tokensPerTurn: Int = defaultTokensPerTurn) {
        precondition(tokensPerTurn > 0)
        self.tokensPerTurn = tokensPerTurn
    }

    /// Runs `operation` holding the model. The runtime's loops inside it, also
    /// in tasks it creates with `Task {}`, hand over through `ModelTurn.current`.
    ///
    /// `onWait` is called if another session has the model, before the wait. A
    /// cancellation ends the wait. Once `operation` runs, a cancellation does not
    /// keep it from getting the model back: it needs the model to clean up.
    public func run<Value: Sendable>(
        onWait: @Sendable () -> Void = {},
        _ operation: @Sendable () async throws -> Value
    ) async throws -> Value {
        try await acquire(onWait: onWait)
        let turn = ModelTurn(scheduler: self, tokensPerTurn: tokensPerTurn)
        defer {
            turn.end()
            release()
        }
        return try await ModelTurn.local.withValue(turn, operation: operation)
    }

    /// As `run`, but throws `CancellationError` if another session still has the
    /// model after `limit`. An operation that has begun is not cut short.
    package func run<Value: Sendable>(
        waitingAtMost limit: Duration,
        _ operation: @escaping @Sendable () async throws -> Value
    ) async throws -> Value {
        // Cancelled only while it waits: `operation` must not see the deadline.
        let hasBegun = Mutex(false)
        let work = Task {
            try await run {
                try hasBegun.withLock {
                    try Task.checkCancellation()
                    $0 = true
                }
                return try await operation()
            }
        }
        let deadline = Task {
            try await Task.sleep(for: limit)
            hasBegun.withLock { if !$0 { work.cancel() } }
        }
        defer { deadline.cancel() }
        return try await withTaskCancellationHandler {
            try await work.value
        } onCancel: {
            work.cancel()
        }
    }

    private func acquire(onWait: @Sendable () -> Void) async throws {
        try Task.checkCancellation()
        let isMine = state.withLock { state in
            guard !state.isHeld else { return false }
            state.isHeld = true
            return true
        }
        if isMine { return }
        onWait()
        let id = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let result = state.withLock { state -> Result<Void, any Error>? in
                    // A cancellation from here on finds the waiter in the list.
                    if Task.isCancelled { return .failure(CancellationError()) }
                    guard state.isHeld else { state.isHeld = true; return .success(()) }
                    state.waiters.append(Waiter(id: id) { continuation.resume(with: $0) })
                    return nil
                }
                if let result { continuation.resume(with: result) }
            }
        } onCancel: {
            state.withLock { state -> Waiter? in
                state.waiters.firstIndex { $0.id == id }.map { state.waiters.remove(at: $0) }
            }?.resume(.failure(CancellationError()))
        }
    }

    private func release() {
        state.withLock { state -> Waiter? in
            guard !state.waiters.isEmpty else { state.isHeld = false; return nil }
            return state.waiters.removeFirst()
        }?.resume(.success(()))
    }

    /// To the one that has waited longest, and behind the others.
    fileprivate func handOver() async {
        await withCheckedContinuation { continuation in
            let next = state.withLock { state -> Waiter? in
                // The one that waited may have been cancelled.
                guard !state.waiters.isEmpty else { return nil }
                state.waiters.append(Waiter(id: nil) { _ in continuation.resume() })
                return state.waiters.removeFirst()
            }
            if let next { next.resume(.success(())) } else { continuation.resume() }
        }
    }

    /// For tests.
    var waitingCount: Int { state.withLock { $0.waiters.count } }
}

/// A session's hold on the model, for the loops that can hand it over.
package final class ModelTurn: Sendable {
    /// Without the `@TaskLocal` macro, for the same toolchains as `@StoredState`.
    fileprivate static let local = TaskLocal<ModelTurn?>(wrappedValue: nil)
    /// Nil when nothing schedules the model, as in the CLI.
    package static var current: ModelTurn? { local.get() }

    private struct State {
        var tokens = 0
        var hasEnded = false
    }
    private let state = Mutex(State())
    private let scheduler: ModelTurnScheduler
    private let tokensPerTurn: Int

    fileprivate init(scheduler: ModelTurnScheduler, tokensPerTurn: Int) {
        self.scheduler = scheduler
        self.tokensPerTurn = tokensPerTurn
    }

    /// The caller's step is complete, and no other is open.
    func didProduceToken() async {
        let isOver = state.withLock { state in
            state.tokens += 1
            guard state.tokens >= tokensPerTurn, !state.hasEnded else { return false }
            state.tokens = 0
            return true
        }
        if isOver { await scheduler.handOver() }
    }

    /// As `didProduceToken`; a chunk takes about as long as a turn of tokens.
    /// Before the chunk is reported as progress: the last report starts the
    /// clock for the first token, and the wait here belongs to the prefill.
    func didPrefillChunk() async {
        let isOver = state.withLock { state in
            state.tokens = 0
            return !state.hasEnded
        }
        if isOver { await scheduler.handOver() }
    }

    /// The tower's work for the image is done; its features are the caller's.
    /// Throws if the task was cancelled while the other session had the model:
    /// no KV has been touched yet, so there is nothing to clean up.
    package func didEncodeImage() async throws {
        await didPrefillChunk()
        try Task.checkCancellation()
    }

    fileprivate func end() { state.withLock { $0.hasEnded = true } }
}
