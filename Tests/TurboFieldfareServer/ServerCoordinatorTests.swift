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

    /// Restoring a chat and sending to it are two turns. A request that waits
    /// must not run between them.
    @Test func aHoldKeepsTheModelForTheNextChatTurn() async throws {
        let coordinator = ServerCoordinator(queueLimit: 1)
        let gate = TestGate()
        let order = Mutex<[String]>([])
        @Sendable func note(_ name: String) { order.withLock { $0.append(name) } }
        let restore = Task {
            try await coordinator.run(priority: .interactive) {
                note("restore")
                await gate.wait()
                await coordinator.holdForInteractive(limit: .seconds(60))
            }
        }
        while await !coordinator.isActive { await Task.yield() }
        let request = Task { try await coordinator.run { note("http") } }
        while await coordinator.queuedCount != 1 { await Task.yield() }
        await gate.open()
        try await restore.value
        #expect(await !coordinator.isActive)
        #expect(await coordinator.queuedCount == 1)
        // The queue is full, although nothing runs.
        await #expect(throws: ServerRequestError.queueFull) { try await coordinator.run {} }
        try await coordinator.run(priority: .interactive) { note("chat") }
        try await request.value
        #expect(order.withLock { $0 } == ["restore", "chat", "http"])
        // Used up: the next request does not wait.
        try await coordinator.run { note("after") }
    }

    @Test(arguments: [false, true]) func aHoldWithoutATurnEnds(byItself: Bool) async throws {
        let coordinator = ServerCoordinator(queueLimit: 1)
        await coordinator.holdForInteractive(limit: byItself ? .milliseconds(50) : .seconds(60))
        let request = Task { try await coordinator.run {} }
        while await coordinator.queuedCount != 1 {
            if byItself, await !coordinator.isActive { break }
            await Task.yield()
        }
        if !byItself { await coordinator.endHold() }
        try await request.value
    }

    /// Preparing a prompt costs memory, so a request with no place is refused
    /// before that, also while the chat has the model.
    @Test func aFullQueueRefusesBeforePreparing() async throws {
        let coordinator = ServerCoordinator(queueLimit: 1)
        let gate = TestGate()
        let chat = Task { try await coordinator.run(priority: .interactive) { await gate.wait() } }
        while await !coordinator.isActive { await Task.yield() }
        let queued = Task { try await coordinator.run {} }
        while await coordinator.queuedCount != 1 { await Task.yield() }
        let prepared = Mutex(false)
        await #expect(throws: ServerRequestError.queueFull) {
            try await coordinator.runPreparing(
                prepare: { prepared.withLock { $0 = true } }, operation: { _ in })
        }
        #expect(!prepared.withLock { $0 })
        await gate.open()
        try await chat.value
        try await queued.value
    }

    /// The runner takes images from 16 slots on; fewer must not say `ready`.
    @Test func imagesNeedEnoughCacheSlots() {
        func capability(_ state: String, _ slots: Int?, _ needs: Bool = true) -> String {
            ServerModelSession.slotCheckedCapability(
                state, slots: slots, runnerNeedsMinimum: needs)
        }
        #expect(capability("ready", 8) == "too-few-cache-slots")
        #expect(capability("ready", 16) == "ready")
        #expect(capability("ready", nil) == "ready")
        #expect(capability("ready", 8, false) == "ready")
        #expect(capability("missing", 8) == "missing")
    }

    @Test func theLargestQueueLimitIsUsable() async throws {
        #expect(try await ServerCoordinator(queueLimit: .max).run { 1 } == 1)
    }
}
