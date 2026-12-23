import Foundation

/// Lets the input thread stop one chat turn by its ID.
///
/// A turn is queued by the input thread, may wait behind an HTTP request, and
/// then runs. A stop that arrives before it runs withdraws it, so nothing
/// reaches the model. A stop while it runs is left to the runtime, which ends
/// the turn at a token boundary and keeps what it produced. A stop for a turn
/// that is over does nothing, whatever else is running by then.
final class ChatTurnCancellation: @unchecked Sendable {
    private enum Phase {
        case waiting(Task<Void, Never>?)
        case withdrawn
        case running
    }

    private let lock = NSLock()
    private var turns: [UUID: Phase] = [:]

    /// The input thread has read the turn's command.
    func enqueue(_ id: UUID) {
        lock.withLock { turns[id] = .waiting(nil) }
    }

    /// The task that waits for the model on the turn's behalf.
    func attach(_ task: Task<Void, Never>, to id: UUID) {
        let isWithdrawn = lock.withLock { () -> Bool in
            switch turns[id] {
            case .waiting:
                turns[id] = .waiting(task)
                return false
            case .withdrawn: return true
            case .running, nil: return false
            }
        }
        if isWithdrawn { task.cancel() }
    }

    /// The turn has the model. False when it was withdrawn before.
    func start(_ id: UUID) -> Bool {
        lock.withLock {
            if case .withdrawn = turns[id] { return false }
            turns[id] = .running
            return true
        }
    }

    func finish(_ id: UUID) {
        lock.withLock { turns[id] = nil }
    }

    /// Stops the turn, or every turn when `id` is nil. Returns true when one of
    /// them is running, which only the runtime can stop.
    func cancel(_ id: UUID? = nil) -> Bool {
        let (tasks, isRunning) = lock.withLock { () -> ([Task<Void, Never>], Bool) in
            var tasks: [Task<Void, Never>] = []
            var isRunning = false
            for (key, phase) in turns where id == nil || key == id {
                switch phase {
                case .waiting(let task):
                    if let task { tasks.append(task) }
                    turns[key] = .withdrawn
                case .withdrawn: break
                case .running: isRunning = true
                }
            }
            return (tasks, isRunning)
        }
        for task in tasks { task.cancel() }
        return isRunning
    }
}
