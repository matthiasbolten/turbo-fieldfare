import Darwin
import Foundation
import Synchronization
import Testing
import TurboFieldfareAppCore
import TurboFieldfareDecodeProtocol
@testable import TurboFieldfareDecodeService

@Suite struct ChatTurnCancellationTests {
    @Test func aWaitingTurnIsWithdrawnAndNeverStarts() async {
        let turns = ChatTurnCancellation()
        let id = UUID()
        turns.enqueue(id)
        let task = Task { while !Task.isCancelled { await Task.yield() } }
        turns.attach(task, to: id)
        turns.cancel(id) { Issue.record("nothing runs yet") }
        await task.value
        #expect(turns.start(id) { true } == nil)
    }

    @Test func aStopBeforeTheTurnHasATaskStillCounts() async {
        let turns = ChatTurnCancellation()
        let id = UUID()
        turns.enqueue(id)
        turns.cancel(id) { Issue.record("nothing runs yet") }
        let task = Task { while !Task.isCancelled { await Task.yield() } }
        turns.attach(task, to: id)
        await task.value
        #expect(turns.start(id) { true } == nil)
    }

    @Test func aRunningTurnIsLeftToTheRuntimeAndOnlyByItsOwnID() {
        let turns = ChatTurnCancellation()
        let id = UUID()
        turns.enqueue(id)
        var stops = 0
        #expect(turns.start(id) { true } == true)
        turns.cancel(UUID()) { stops += 1 }
        #expect(stops == 0)
        turns.cancel(id) { stops += 1 }
        turns.cancel { stops += 1 }
        #expect(stops == 2)
        turns.finish(id)
        turns.cancel(id) { stops += 1 }
        turns.cancel { stops += 1 }
        #expect(stops == 2)
    }

    /// A stop that comes while the turn is handed over waits, and then finds
    /// it with the runtime.
    @Test func aStopDuringTheHandoverReachesTheRuntime() async {
        let turns = ChatTurnCancellation()
        let id = UUID()
        turns.enqueue(id)
        let handedOver = Mutex(false)
        let stopped = DispatchSemaphore(value: 0)
        let seen = Mutex<Bool?>(nil)
        _ = turns.start(id) {
            Thread {
                turns.cancel(id) { seen.withLock { $0 = handedOver.withLock { $0 } } }
                stopped.signal()
            }.start()
            Thread.sleep(forTimeInterval: 0.05)
            handedOver.withLock { $0 = true }
        }
        await withCheckedContinuation { continuation in
            DispatchQueue.global().async { stopped.wait(); continuation.resume() }
        }
        #expect(seen.withLock { $0 } == true)
    }
}

@Suite struct LocalServerHostTests {
    @Test func framesFromSeveralThreadsStayWhole() throws {
        let pipe = Pipe()
        let writer = DecodeEventWriter(pipe.fileHandleForWriting)
        let writers = 4, each = 200
        for index in 0..<writers {
            Thread {
                // Longer than a pipe's atomic write, so frames could mix.
                let text = String(repeating: "\(index)", count: 9_000)
                for _ in 0..<each {
                    try? writer.write(DecodeServiceEvent(
                        kind: .snapshot, generationID: UUID(), textDelta: text))
                }
            }.start()
        }
        for _ in 0..<(writers * each) {
            let event = try DecodeFrameCodec.read(
                DecodeServiceEvent.self, from: pipe.fileHandleForReading)
            #expect(event.textDelta.count == 9_000)
            #expect(Set(event.textDelta).count == 1)
        }
    }

    @Test func withoutAModelTheServerIsRefusedAndAStopIsAnswered() throws {
        let pipe = Pipe()
        let host = LocalServerHost(client: RealInferenceClient(),
                                   writer: DecodeEventWriter(pipe.fileHandleForWriting))
        let request = DecodeStartServerRequest(port: 18_080, queueLimit: 1)
        let stop = UUID()
        host.start(request)
        host.stop(stop)
        let refused = try DecodeFrameCodec.read(
            DecodeServiceEvent.self, from: pipe.fileHandleForReading)
        #expect(refused.kind == .serverFailed)
        #expect(refused.generationID == request.requestID)
        #expect(refused.error?.isEmpty == false)
        let stopped = try DecodeFrameCodec.read(
            DecodeServiceEvent.self, from: pipe.fileHandleForReading)
        #expect(stopped.kind == .serverStopped)
        #expect(stopped.generationID == stop)
    }

    @Test func aChangedPrefillReachesTheRunningServer() async throws {
        let pipe = Pipe()
        let host = LocalServerHost(client: RealInferenceClient(),
                                   writer: DecodeEventWriter(pipe.fileHandleForWriting))
        let seen = Mutex<[Bool]>([])
        await host.adopt(LocalServerHost.Running(
            id: UUID(), modelID: "m", releaseKV: {},
            setPrefill: { value in seen.withLock { $0.append(value) } }, shutdown: {}))
        host.setPrefill(true)
        host.setPrefill(false)
        host.stop(UUID())
        host.setPrefill(true)
        _ = try DecodeFrameCodec.read(DecodeServiceEvent.self, from: pipe.fileHandleForReading)
        #expect(seen.withLock { $0 } == [true, false])
    }

    @Test func failuresNameWhatTheUserCanDo() {
        #expect(LocalServerHost.message(for: AppInferenceError.reloadRequired, port: 8_080)
            == "Reload the model to use the local server.")
    }

    /// Its port may still be open, so "stopped" would be a guess.
    @Test(arguments: [false, true]) func onlyAClosedServerIsReportedAsStopped(fails: Bool) async throws {
        struct Failure: Error {}
        let pipe = Pipe()
        let host = LocalServerHost(client: RealInferenceClient(),
                                   writer: DecodeEventWriter(pipe.fileHandleForWriting))
        await host.adopt(LocalServerHost.Running(
            id: UUID(), modelID: "m", releaseKV: {}, setPrefill: { _ in },
            shutdown: { if fails { throw Failure() } }))
        // The failure stays known: the first stop is not the user's.
        host.stop(nil)
        let id = UUID()
        host.stop(id)
        let event = try DecodeFrameCodec.read(
            DecodeServiceEvent.self, from: pipe.fileHandleForReading)
        #expect(event.generationID == id)
        #expect(event.kind == (fails ? .serverFailed : .serverStopped))
        #expect((event.error != nil) == fails)
        #expect((event.currentMemoryBytes ?? 0) > 0)
    }

    /// A request may need minutes to notice. The app ends a silent service, and
    /// the chat with it.
    @Test func aSlowStopShowsSignsOfLifeUntilItsAnswer() async throws {
        let pipe = Pipe()
        let host = LocalServerHost(client: RealInferenceClient(),
                                   writer: DecodeEventWriter(pipe.fileHandleForWriting),
                                   signOfLifeInterval: .milliseconds(10))
        let (hold, letGo) = AsyncStream.makeStream(of: Void.self)
        await host.adopt(LocalServerHost.Running(
            id: UUID(), modelID: "m", releaseKV: {}, setPrefill: { _ in },
            shutdown: { for await _ in hold {} }))
        let id = UUID()
        host.stop(id)
        func next() throws -> DecodeServiceEvent {
            try DecodeFrameCodec.read(DecodeServiceEvent.self, from: pipe.fileHandleForReading)
        }
        for _ in 0..<3 {
            let sign = try next()
            #expect(sign.kind == .memory)
            #expect(sign.generationID == id)
        }
        letGo.finish()
        var answer = try next()
        while answer.kind == .memory { answer = try next() }
        #expect(answer.kind == .serverStopped)
        // And none after it.
        try await Task.sleep(for: .milliseconds(100))
        host.stop(nil)
        let last = UUID()
        host.stop(last)
        #expect(try next().generationID == last)
    }

    /// A load that finds its model already there keeps the image tower, so the
    /// tower's files stay the ones it is compared with.
    @Test func thePackBelongsToTheLoadThatOpenedIt() async {
        let host = LocalServerHost(client: RealInferenceClient(),
                                   writer: DecodeEventWriter(Pipe().fileHandleForWriting))
        func load(_ name: String, count: Int) async -> String? {
            await host.modelWillChange(loading: URL(fileURLWithPath: "/nonexistent/\(name).gturbo"))
            await host.modelDidLoad(loadCount: count)
            return await host.visionPackInUse.url?.lastPathComponent
        }
        #expect(await load("a", count: 1) == "a.vision.gturbo")
        #expect(await load("b", count: 1) == "a.vision.gturbo")
        #expect(await load("b", count: 2) == "b.vision.gturbo")
    }
}
