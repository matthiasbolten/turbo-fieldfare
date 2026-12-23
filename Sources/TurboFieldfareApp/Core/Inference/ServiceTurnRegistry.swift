import Foundation

/// The chat turns and restores the decode service is working on, by the ID a
/// stop has to name.
///
/// A stop can come from another thread at any moment, also between the
/// decision to send a command and the write. The service ignores a stop for an
/// ID it has not seen, so such a stop is kept here and goes out behind the
/// command.
final class ServiceTurnRegistry: @unchecked Sendable {
    private struct Turn {
        var isSent = false
        var isStopped = false
    }

    private let lock = NSLock()
    private var turns: [UUID: Turn] = [:]

    func begin(_ id: UUID) {
        lock.withLock { turns[id] = Turn() }
    }

    /// The command is written. True when a stop came first and must follow it.
    func didSend(_ id: UUID) -> Bool {
        lock.withLock {
            turns[id]?.isSent = true
            return turns[id]?.isStopped == true
        }
    }

    func end(_ id: UUID) {
        lock.withLock { turns[id] = nil }
    }

    /// Stops the turn, or every turn when `id` is nil. `isKnown` is false when
    /// there was nothing to stop; `toCancel` are those to tell the service now.
    func stop(_ id: UUID? = nil) -> (isKnown: Bool, toCancel: [UUID]) {
        lock.withLock {
            var isKnown = false
            var toCancel: [UUID] = []
            for (key, turn) in turns where id == nil || key == id {
                isKnown = true
                turns[key]?.isStopped = true
                if turn.isSent { toCancel.append(key) }
            }
            return (isKnown, toCancel)
        }
    }
}
