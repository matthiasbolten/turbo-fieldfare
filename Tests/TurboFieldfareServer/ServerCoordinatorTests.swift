import Synchronization
import Testing
@testable import TurboFieldfareServerCore

private actor TestGate {
    private var continuation: CheckedContinuation<Void, Never>?

    func wait() async {
        await withCheckedContinuation { continuation = $0 }
    }

    func open() {
        continuation?.resume()
        continuation = nil
    }
}

@Suite("Server coordinator")
struct ServerCoordinatorTests {
    @Test func boundsFIFOAndRecoversAfterCancellation() async throws {
        let coordinator = ServerCoordinator(queueLimit: 1)
        let gate = TestGate()
        let active = Task {
            try await coordinator.run {
                await gate.wait()
                return 1
            }
        }
        while await !coordinator.isActive {
            await Task.yield()
        }
        let queued = Task {
            try await coordinator.run { 2 }
        }
        while await coordinator.queuedCount != 1 {
            await Task.yield()
        }
        await #expect(throws: ServerRequestError.queueFull) {
            try await coordinator.run { 3 }
        }
        queued.cancel()
        _ = try? await queued.value
        await gate.open()
        #expect(try await active.value == 1)
        #expect(await coordinator.queuedCount == 0)
    }

    /// The Mac app's chat and HTTP requests in one queue: the chat gets in with
    /// the queue full, runs next, and does not take a request's place.
    @Test func chatIsAdmittedWithAFullQueueAndRunsNext() async throws {
        let coordinator = ServerCoordinator(queueLimit: 2)
        let gate = TestGate()
        let order = Mutex<[String]>([])
        @Sendable func note(_ name: String) { order.withLock { $0.append(name) } }

        let active = Task { try await coordinator.run { note("http 1"); await gate.wait() } }
        while await !coordinator.activity.isGenerating { await Task.yield() }
        let second = Task { try await coordinator.run { note("http 2") } }
        while await coordinator.activity.queued != 1 { await Task.yield() }
        let third = Task { try await coordinator.run { note("http 3") } }
        while await coordinator.activity.queued != 2 { await Task.yield() }

        let chat = Task { try await coordinator.run(priority: .interactive) { note("chat") } }
        while await coordinator.queuedCount != 3 { await Task.yield() }
        #expect(await coordinator.activity == ServerActivity(isGenerating: true, queued: 2))
        await #expect(throws: ServerRequestError.queueFull) {
            try await coordinator.run { note("http 4") }
        }

        await gate.open()
        for task in [active, second, third, chat] { try await task.value }
        #expect(order.withLock { $0 } == ["http 1", "chat", "http 2", "http 3"])
    }

    @Test func chatsKeepTheirOrderAndAStoppedOneLeavesTheQueue() async throws {
        let coordinator = ServerCoordinator(queueLimit: 0)
        let gate = TestGate()
        let order = Mutex<[Int]>([])
        let active = Task { try await coordinator.run { await gate.wait() } }
        while await !coordinator.isActive { await Task.yield() }
        var chats: [Task<Void, any Error>] = []
        for index in 1...3 {
            chats.append(Task {
                try await coordinator.run(priority: .interactive) {
                    order.withLock { $0.append(index) }
                }
            })
            while await coordinator.queuedCount != index { await Task.yield() }
        }
        chats[1].cancel()
        await #expect(throws: CancellationError.self) { try await chats[1].value }
        await gate.open()
        try await active.value
        try await chats[0].value
        try await chats[2].value
        #expect(order.withLock { $0 } == [1, 3])
    }

    /// A chat turn holds the model but is not HTTP work, and with a queue of
    /// zero a request finds no place behind it.
    @Test func reportsOnlyTheHTTPSide() async throws {
        let seen = Mutex<[ServerActivity]>([])
        let coordinator = ServerCoordinator(queueLimit: 1) { value in
            seen.withLock { $0.append(value) }
        }
        let gate = TestGate()
        let chat = Task { try await coordinator.run(priority: .interactive) { await gate.wait() } }
        while await !coordinator.isActive { await Task.yield() }
        #expect(seen.withLock { $0 }.isEmpty)
        let request = Task { try await coordinator.run {} }
        while await coordinator.activity.queued != 1 { await Task.yield() }
        await coordinator.setQueueLimit(0)
        await #expect(throws: ServerRequestError.queueFull) { try await coordinator.run {} }
        await gate.open()
        try await chat.value
        try await request.value
        #expect(seen.withLock { $0 } == [
            ServerActivity(queued: 1), ServerActivity(isGenerating: true), ServerActivity(),
        ])
    }
}
