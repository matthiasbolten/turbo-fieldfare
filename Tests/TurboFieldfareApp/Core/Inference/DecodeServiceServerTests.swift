import Foundation
import Synchronization
import Testing
import TurboFieldfareDecodeProtocol
@testable import TurboFieldfareAppCore

@Suite struct DecodeServiceServerTests {
    @Test func serverCommandsAndEventsRoundTrip() throws {
        func roundTrip<T: Codable>(_ value: T) throws -> T {
            let pipe = Pipe()
            try pipe.fileHandleForWriting.write(contentsOf: DecodeFrameCodec.encode(value))
            try pipe.fileHandleForWriting.close()
            return try DecodeFrameCodec.read(T.self, from: pipe.fileHandleForReading)
        }
        let request = DecodeStartServerRequest(port: 9_000, queueLimit: 3, modelID: "m")
        guard case .startHTTPServer(let started) = try roundTrip(
            DecodeServiceCommand.startHTTPServer(request)) else {
            Issue.record("start changed its kind"); return
        }
        #expect(started == request)
        let id = UUID()
        guard case .stopHTTPServer(id) = try roundTrip(DecodeServiceCommand.stopHTTPServer(id)),
              case .cancelGeneration(id) = try roundTrip(
                DecodeServiceCommand.cancelGeneration(id)) else {
            Issue.record("an ID was lost"); return
        }
        let status = try roundTrip(DecodeServiceEvent(
            kind: .serverStatus, generationID: id, serverPort: 9_000, serverModelID: "m",
            serverIsGenerating: true, serverQueued: 2))
        #expect(status.kind == .serverStatus)
        #expect(status.serverPort == 9_000)
        #expect(status.serverModelID == "m")
        #expect(status.serverIsGenerating == true)
        #expect(status.serverQueued == 2)
    }

    /// A loaded client on a socket the test answers by hand.
    private func loadedClient() async throws
        -> (DecodeServiceInferenceClient, DecodeServiceTestSocket) {
        let socket = try DecodeServiceTestSocket()
        let client = DecodeServiceInferenceClient(testConnection: { (socket.input, socket.output) })
        let loading = Task {
            try await client.ensureLoaded(
                modelDirectory: FileManager.default.temporaryDirectory, maxContextTokens: 512,
                options: AppRuntimeOptions(), forceLogitsHead: true, onState: { _ in })
        }
        guard case .load(let load) = try await socket.readCommand() else {
            throw AppInferenceError.unknown("expected a load")
        }
        try socket.send(DecodeServiceEvent(kind: .ready, generationID: load.requestID))
        try await loading.value
        return (client, socket)
    }

    @Test func startReportsTheEndpointThenActivityThenTheLoss() async throws {
        let (client, socket) = try await loadedClient()
        defer { client.shutdownForTermination() }
        let (seen, continuation) = AsyncStream.makeStream(of: AppServerNotification.self)
        client.observeServer { continuation.yield($0) }
        let starting = Task {
            try await client.startServer(port: 9_001, queueLimit: 2, prefillEnabled: false)
        }
        guard case .startHTTPServer(let request) = try await socket.readCommand() else {
            Issue.record("expected a start"); return
        }
        #expect(request.port == 9_001)
        #expect(request.queueLimit == 2)
        #expect(!request.prefillEnabled)
        try socket.send(DecodeServiceEvent(
            kind: .serverStarted, generationID: request.requestID,
            serverPort: 9_001, serverModelID: "model"))
        let endpoint = try await starting.value
        #expect(endpoint == AppServerEndpoint(port: 9_001, modelID: "model"))
        #expect(endpoint.baseURL == "http://127.0.0.1:9001/v1")

        try socket.send(DecodeServiceEvent(
            kind: .serverStatus, generationID: request.requestID,
            currentMemoryBytes: 123, visionTowerMappedBytes: 45,
            serverIsGenerating: true, serverQueued: 1, serverBlocksChat: true))
        var notifications = seen.makeAsyncIterator()
        #expect(await notifications.next()
            == .activity(AppServerActivity(isGenerating: true, queued: 1, blocksChat: true)))
        #expect(client.currentInferenceMemoryBytes == 123)
        #expect(client.currentInferenceTowerBytes == 45)
        client.setServerPrefill(true)
        guard case .setHTTPServerPrefill(true) = try await socket.readCommand() else {
            Issue.record("the setting was not passed on"); return
        }
        #expect(client.isConnectedToService)
        try socket.peer.close()
        guard case .connectionLost? = await notifications.next() else {
            Issue.record("the loss was not reported"); return
        }
        #expect(!client.isConnectedToService)
    }

    /// Each read of the observer once wrapped it in another closure, and after
    /// some 5,500 notifications the reader thread ran out of stack.
    @Test func notificationsDoNotNestTheObserver() async throws {
        let (client, socket) = try await loadedClient()
        defer { client.shutdownForTermination() }
        let (depths, continuation) = AsyncStream.makeStream(of: Int.self)
        client.observeServer { _ in
            continuation.yield(Thread.callStackReturnAddresses.count)
        }
        var seen: [Int] = []
        var iterator = depths.makeAsyncIterator()
        for _ in 0..<50 {
            try socket.send(DecodeServiceEvent(kind: .serverStatus, generationID: UUID()))
            seen.append(try #require(await iterator.next()))
        }
        #expect(seen.last == seen.first)
    }

    /// Whatever ends a start that is not an answer is a lost service, so that
    /// the app does not offer to retry a server in a process that is gone.
    @Test func aServiceThatDiesWhileStartingIsALostConnection() async throws {
        let (client, socket) = try await loadedClient()
        defer { client.shutdownForTermination() }
        let starting = Task { try await client.startServer(port: 9_003, queueLimit: 0, prefillEnabled: true) }
        _ = try await socket.readCommand()
        try socket.peer.close()
        do {
            _ = try await starting.value
            Issue.record("a lost start succeeded")
        } catch let error as AppInferenceError {
            guard case .connectionLost = error else { Issue.record("\(error)"); return }
        }
    }

    @Test func signsOfLifeAreNotTheAnswer() async throws {
        let (client, socket) = try await loadedClient()
        defer { client.shutdownForTermination() }
        let stopping = Task { try await client.stopServer() }
        guard case .stopHTTPServer(let id) = try await socket.readCommand() else {
            Issue.record("expected a stop"); return
        }
        for kind in [DecodeServiceEventKind.memory, .memory, .serverStopped] {
            try socket.send(DecodeServiceEvent(kind: kind, generationID: id))
        }
        try await stopping.value
        #expect(client.isConnectedToService)
    }

    @Test func aStopThatFailedInTheServiceIsNotOff() async throws {
        let (client, socket) = try await loadedClient()
        defer { client.shutdownForTermination() }
        let stopping = Task { try await client.stopServer() }
        guard case .stopHTTPServer(let id) = try await socket.readCommand() else {
            Issue.record("expected a stop"); return
        }
        try socket.send(DecodeServiceEvent(
            kind: .serverFailed, generationID: id, error: "still open"))
        do {
            try await stopping.value
            Issue.record("a failed stop succeeded")
        } catch AppInferenceError.connectionLost(let reason) {
            #expect(reason.contains("still open"))
        }
        #expect(client.installedRouter == nil)
    }

    /// Whoever drops the stream leaves nothing running in the service. Many
    /// times, since the reader could be faster than the stop.
    @Test func anAbandonedTurnIsAlwaysStopped() async throws {
        let (client, socket) = try await loadedClient()
        defer { client.shutdownForTermination() }
        let model = try makeCompleteModelInstall("server-abandon")
        defer { try? FileManager.default.removeItem(at: model) }
        for _ in 0..<200 {
            let run = Task {
                for try await _ in client.generate(AppGenerationRequest(
                    modelDirectory: model, prompt: "hello", maxNewTokens: 1,
                    maxContextTokens: 512, runtimeOptions: AppRuntimeOptions())) {}
            }
            guard case .generate(let command) = try await socket.readCommand() else {
                Issue.record("expected a turn"); return
            }
            run.cancel()
            guard case .cancelGeneration(command.generationID) = try await socket.readCommand()
            else { Issue.record("the turn was left running"); return }
            _ = try? await run.value
        }
    }

    @Test func aStopBeforeTheCommandIsWrittenFollowsIt() {
        let turns = ServiceTurnRegistry()
        let id = UUID()
        #expect(!turns.stop().isKnown)
        turns.begin(id)
        #expect(!turns.stop(UUID()).isKnown)
        let early = turns.stop(id)
        #expect(early.isKnown)
        #expect(early.toCancel.isEmpty)
        #expect(turns.didSend(id))
        #expect(turns.stop().toCancel == [id])
        turns.end(id)
        #expect(!turns.stop(id).isKnown)
    }

    @Test func aRestoreStoppedBeforeItIsKnownIsNeverSent() async throws {
        let (client, socket) = try await loadedClient()
        defer { client.shutdownForTermination() }
        await #expect(throws: AppInferenceError.cancelled) {
            _ = try await client.restoreConversation(
                AppConversationLineage(tokenIDs: [1, 2, 3], committedTurns: 1),
                epoch: UUID(), options: AppRuntimeOptions(), maxContextTokens: 512,
                isStopped: { true }, onPrefillProgress: { _, _ in })
        }
        // The next thing the service hears of is this.
        client.endConversation()
        guard case .endConversation = try await socket.readCommand() else {
            Issue.record("the restore was sent"); return
        }
        #expect(!client.serviceTurns.stop().isKnown)
    }

    @Test func aWaitingRestoreIsWithdrawnByItsID() async throws {
        let (client, socket) = try await loadedClient()
        defer { client.shutdownForTermination() }
        let restoring = Task {
            try await client.restoreConversation(
                AppConversationLineage(tokenIDs: [1, 2, 3], committedTurns: 1),
                epoch: UUID(), options: AppRuntimeOptions(), maxContextTokens: 512,
                onPrefillProgress: { _, _ in })
        }
        guard case .restoreConversation(let request) = try await socket.readCommand() else {
            Issue.record("expected a restore"); return
        }
        client.cancel()
        guard case .cancelGeneration(request.requestID) = try await socket.readCommand() else {
            Issue.record("the stop did not name the restore"); return
        }
        try socket.send(DecodeServiceEvent(kind: .cancelled, generationID: request.requestID))
        await #expect(throws: AppInferenceError.cancelled) { _ = try await restoring.value }
        #expect(client.installedRouter != nil)
    }

    @Test func aStopNeedsItsConfirmation() async throws {
        for confirmed in [true, false] {
            let (client, socket) = try await loadedClient()
            defer { client.shutdownForTermination() }
            let stopping = Task { try await client.stopServer() }
            guard case .stopHTTPServer(let id) = try await socket.readCommand() else {
                Issue.record("expected a stop"); return
            }
            if confirmed {
                try socket.send(DecodeServiceEvent(kind: .serverStopped, generationID: id))
                try await stopping.value
                #expect(client.installedRouter != nil)
            } else {
                try socket.peer.close()
                do {
                    try await stopping.value
                    Issue.record("an unconfirmed stop succeeded")
                } catch let error as AppInferenceError {
                    guard case .connectionLost = error else { Issue.record("\(error)"); return }
                }
                #expect(client.installedRouter == nil)
            }
        }
    }

    @Test func aRefusedStartCarriesTheServicesReason() async throws {
        let (client, socket) = try await loadedClient()
        defer { client.shutdownForTermination() }
        let starting = Task { try await client.startServer(port: 9_002, queueLimit: 0, prefillEnabled: true) }
        guard case .startHTTPServer(let request) = try await socket.readCommand() else {
            Issue.record("expected a start"); return
        }
        try socket.send(DecodeServiceEvent(
            kind: .serverFailed, generationID: request.requestID, error: "Port 9002 is taken."))
        do {
            _ = try await starting.value
            Issue.record("a refused start succeeded")
        } catch let error as AppInferenceError {
            #expect(error.diagnosticMessage == "Port 9002 is taken.")
        }
    }

    /// Stop must name the turn, or it could end whatever runs by then.
    @Test func cancelNamesTheRunningTurn() async throws {
        let (client, socket) = try await loadedClient()
        defer { client.shutdownForTermination() }
        let model = try makeCompleteModelInstall("server-cancel")
        defer { try? FileManager.default.removeItem(at: model) }
        let request = AppGenerationRequest(
            modelDirectory: model, prompt: "hello", maxNewTokens: 1, maxContextTokens: 512,
            runtimeOptions: AppRuntimeOptions())
        let run = Task { for try await _ in client.generate(request) {} }
        guard case .generate(let command) = try await socket.readCommand() else {
            Issue.record("expected a turn"); return
        }
        client.cancel()
        guard case .cancelGeneration(let id) = try await socket.readCommand() else {
            Issue.record("the stop did not name a turn"); return
        }
        #expect(id == command.generationID)
        try socket.send(DecodeServiceEvent(
            kind: .finished, generationID: id, tokenCount: 0, stopReason: "cancelled"))
        _ = try? await run.value
        // Nothing runs now, so the general stop is what is left.
        client.cancel()
        guard case .cancel = try await socket.readCommand() else {
            Issue.record("a finished turn was stopped again"); return
        }
    }
}

private extension DecodeServiceTestSocket {
    func send(_ event: DecodeServiceEvent) throws {
        try peer.write(contentsOf: DecodeFrameCodec.encode(event))
    }
}
