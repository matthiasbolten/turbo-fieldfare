/// FIFO async lock for request/response exchanges on the decode-service
/// pipe. Frames carry no interleaving protection, so two readers (a cancelled
/// load still waiting for its reply and the unload issued after it) must
/// never read the pipe at the same time.
actor PipeExchangeLock {
    private var busy = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func acquire() async {
        guard busy else {
            busy = true
            return
        }
        await withCheckedContinuation { waiters.append($0) }
    }

    func release() {
        if waiters.isEmpty {
            busy = false
        } else {
            waiters.removeFirst().resume()
        }
    }

    /// Runs `body` while holding the lock. Not cancellable while waiting:
    /// the reply of an exchange must be consumed even if its caller left.
    func withExchange<T: Sendable>(_ body: @Sendable () async throws -> T) async rethrows -> T {
        await acquire()
        do {
            let value = try await body()
            release()
            return value
        } catch {
            release()
            throw error
        }
    }
}
