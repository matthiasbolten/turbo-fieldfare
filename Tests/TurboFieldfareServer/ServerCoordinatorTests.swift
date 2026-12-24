import Synchronization
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareServerCore

private actor TestGate {
    private var continuation: CheckedContinuation<Void, Never>?
    private var isOpen = false

    func wait() async {
        // It may have been opened before anyone waited.
        guard !isOpen else { return }
        await withCheckedContinuation { continuation = $0 }
    }

    func open() {
        isOpen = true
        continuation?.resume()
        continuation = nil
    }
}

/// A state that never comes fails the test instead of hanging the suite.
private func until(sourceLocation: SourceLocation = #_sourceLocation,
                   _ condition: () async -> Bool) async throws {
    let end = ContinuousClock.now + .seconds(30)
    while await !condition() {
        try #require(ContinuousClock.now < end, "waited too long", sourceLocation: sourceLocation)
        await Task.yield()
    }
}

private extension ServerCoordinator {
    /// An operation that lets the other side have the model while it waits.
    nonisolated func runInParts(_ gate: TestGate, priority: ServerTurnPriority = .request,
                                _ start: @escaping @Sendable () -> Void) async throws {
        try await run(priority: priority) {
            start()
            let isOpen = Mutex(false)
            let waiting = Task { await gate.wait(); isOpen.withLock { $0 = true } }
            while !isOpen.withLock({ $0 }) {
                await ModelTurn.current?.didPrefillChunk()
                await Task.yield()
            }
            await waiting.value
        }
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
        try await until { await coordinator.isActive }
        let queued = Task {
            try await coordinator.run { 2 }
        }
        try await until { await coordinator.queuedCount == 1 }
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
        try await until { await coordinator.activity.isGenerating }
        let second = Task { try await coordinator.run { note("http 2") } }
        try await until { await coordinator.activity.queued == 1 }
        let third = Task { try await coordinator.run { note("http 3") } }
        try await until { await coordinator.activity.queued == 2 }

        let chat = Task { try await coordinator.run(priority: .interactive) { note("chat") } }
        try await until { await coordinator.queuedCount == 3 }
        #expect(await coordinator.activity
            == ServerActivity(isGenerating: true, queued: 2, chatIsWaiting: true))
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
        try await until { await coordinator.isActive }
        var chats: [Task<Void, any Error>] = []
        for index in 1...3 {
            chats.append(Task {
                try await coordinator.run(priority: .interactive) {
                    order.withLock { $0.append(index) }
                }
            })
            try await until { await coordinator.queuedCount == index }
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
        try await until { await coordinator.isActive }
        #expect(seen.withLock { $0 }.isEmpty)
        let request = Task { try await coordinator.run {} }
        try await until { await coordinator.activity.queued == 1 }
        await coordinator.setQueueLimit(0)
        await #expect(throws: ServerRequestError.queueFull) { try await coordinator.run {} }
        await gate.open()
        try await chat.value
        try await request.value
        #expect(seen.withLock { $0 } == [
            ServerActivity(queued: 1), ServerActivity(isGenerating: true), ServerActivity(),
        ])
    }

    /// Each side has a runner of its own: one request and one chat turn at the
    /// same time, and the queue limit is the requests' alone.
    @Test func interleavingRunsOneOfEachSide() async throws {
        let coordinator = ServerCoordinator(queueLimit: 1)
        await coordinator.setInterleaves(true)
        let requestGate = TestGate(), chatGate = TestGate()
        let order = Mutex<[String]>([])
        @Sendable func note(_ name: String) { order.withLock { $0.append(name) } }
        // The gates stand for a step that hands the model over.
        let request = Task { try await coordinator.runInParts(requestGate) { note("http 1") } }
        // Admitted is not enough: the chat could still get the model first.
        try await until { order.withLock { $0.count } == 1 }
        let chat = Task {
            try await coordinator.runInParts(chatGate, priority: .interactive) { note("chat 1") }
        }
        try await until { order.withLock({ $0.count }) == 2 }
        #expect(await coordinator.activity == ServerActivity(isGenerating: true))
        // Of the same side, the next one waits.
        let secondChat = Task {
            try await coordinator.run(priority: .interactive) { note("chat 2") }
        }
        try await until { await coordinator.queuedCount == 1 }
        #expect(await coordinator.activity.chatIsWaiting)
        let secondRequest = Task { try await coordinator.run { note("http 2") } }
        try await until { await coordinator.activity.queued == 1 }
        await #expect(throws: ServerRequestError.queueFull) { try await coordinator.run {} }
        // A hold is for sides that share the KV.
        await coordinator.holdForInteractive(limit: .seconds(60))
        await requestGate.open()
        try await request.value
        try await secondRequest.value
        #expect(order.withLock { $0 } == ["http 1", "chat 1", "http 2"])
        await chatGate.open()
        try await chat.value
        try await secondChat.value
        #expect(await !coordinator.isActive)
    }

    /// Admitted beside a request that keeps the model, the chat has not begun
    /// yet either, and can still be taken back.
    @Test(arguments: [false, true]) func aChatWaitingForTheModelIsReported(isStopped: Bool) async throws {
        let coordinator = ServerCoordinator(queueLimit: 1, chatWaitNotice: .milliseconds(20))
        await coordinator.setInterleaves(true)
        let gate = TestGate()
        let hasModel = Mutex(false)
        let request = Task {
            try await coordinator.run { hasModel.withLock { $0 = true }; await gate.wait() }
        }
        try await until { hasModel.withLock { $0 } }
        let hasBegun = Mutex(false)
        let chat = Task {
            try await coordinator.run(priority: .interactive) { hasBegun.withLock { $0 = true } }
        }
        try await until { await coordinator.activity.chatIsWaiting }
        #expect(!hasBegun.withLock { $0 })
        if isStopped {
            chat.cancel()
            await #expect(throws: CancellationError.self) { try await chat.value }
            #expect(await coordinator.activity == ServerActivity(isGenerating: true))
        }
        await gate.open()
        try await request.value
        if !isStopped { try await chat.value }
        #expect(hasBegun.withLock { $0 } == !isStopped)
        #expect(await coordinator.activity == ServerActivity())
    }

    /// A server that ends up on the chat's runner while a chat turn runs.
    @Test func withoutInterleavingARunningChatIsWaitedFor() async throws {
        let coordinator = ServerCoordinator(queueLimit: 1)
        await coordinator.setInterleaves(true)
        let gate = TestGate()
        let chat = Task { try await coordinator.runInParts(gate, priority: .interactive) {} }
        try await until { await coordinator.isActive }
        await coordinator.setInterleaves(false)
        let request = Task { try await coordinator.run {} }
        try await until { await coordinator.activity.queued == 1 }
        // And the other way round it may start at once.
        await coordinator.setInterleaves(true)
        try await request.value
        await gate.open()
        try await chat.value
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
        try await until { await coordinator.isActive }
        let request = Task { try await coordinator.run { note("http") } }
        try await until { await coordinator.queuedCount == 1 }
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
        try await until { await coordinator.isActive }
        let queued = Task { try await coordinator.run {} }
        try await until { await coordinator.queuedCount == 1 }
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
