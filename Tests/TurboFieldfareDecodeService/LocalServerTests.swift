import Darwin
import Foundation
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
        #expect(!turns.cancel(id))
        await task.value
        #expect(!turns.start(id))
    }

    @Test func aStopBeforeTheTurnHasATaskStillCounts() async {
        let turns = ChatTurnCancellation()
        let id = UUID()
        turns.enqueue(id)
        #expect(!turns.cancel(id))
        let task = Task { while !Task.isCancelled { await Task.yield() } }
        turns.attach(task, to: id)
        await task.value
        #expect(!turns.start(id))
    }

    @Test func aRunningTurnIsLeftToTheRuntimeAndOnlyByItsOwnID() {
        let turns = ChatTurnCancellation()
        let id = UUID()
        turns.enqueue(id)
        #expect(turns.start(id))
        #expect(!turns.cancel(UUID()))
        #expect(turns.cancel(id))
        #expect(turns.cancel())
        turns.finish(id)
        #expect(!turns.cancel(id))
        #expect(!turns.cancel())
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

    @Test func failuresNameWhatTheUserCanDo() {
        #expect(LocalServerHost.message(for: AppInferenceError.reloadRequired, port: 8_080)
            == "Reload the model to use the local server.")
    }
}
