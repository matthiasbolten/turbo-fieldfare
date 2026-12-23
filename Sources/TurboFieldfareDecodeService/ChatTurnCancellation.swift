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

    /// The turn has the model. Nil when it was withdrawn before. `run` hands
    /// it to the runtime under the lock, so there is no moment in which a stop
    /// finds the turn neither waiting here nor known to the runtime.
    func start<T>(_ id: UUID, _ run: () -> T) -> T? {
        lock.withLock {
            if case .withdrawn = turns[id] { return nil }
            let started = run()
            turns[id] = .running
            return started
        }
    }

    func finish(_ id: UUID) {
        lock.withLock { turns[id] = nil }
    }

    /// Stops the turn, or every turn when `id` is nil. `stopRunning` is called
    /// when one of them is running, which only the runtime can stop. Under the
    /// lock, so it cannot reach a turn that starts after this one.
    func cancel(_ id: UUID? = nil, stopRunning: () -> Void) {
        let tasks = lock.withLock { () -> [Task<Void, Never>] in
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
            if isRunning { stopRunning() }
            return tasks
        }
        for task in tasks { task.cancel() }
    }
}
