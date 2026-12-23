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
        let starting = Task { try await client.startServer(port: 9_001, queueLimit: 2) }
        guard case .startHTTPServer(let request) = try await socket.readCommand() else {
            Issue.record("expected a start"); return
        }
        #expect(request.port == 9_001)
        #expect(request.queueLimit == 2)
        try socket.send(DecodeServiceEvent(
            kind: .serverStarted, generationID: request.requestID,
            serverPort: 9_001, serverModelID: "model"))
        let endpoint = try await starting.value
        #expect(endpoint == AppServerEndpoint(port: 9_001, modelID: "model"))
        #expect(endpoint.baseURL == "http://127.0.0.1:9001/v1")

        try socket.send(DecodeServiceEvent(
            kind: .serverStatus, generationID: request.requestID,
            currentMemoryBytes: 123, visionTowerMappedBytes: 45,
            serverIsGenerating: true, serverQueued: 1))
        var notifications = seen.makeAsyncIterator()
        #expect(await notifications.next()
            == .activity(AppServerActivity(isGenerating: true, queued: 1)))
        #expect(client.currentInferenceMemoryBytes == 123)
        #expect(client.currentInferenceTowerBytes == 45)
        try socket.peer.close()
        guard case .connectionLost? = await notifications.next() else {
            Issue.record("the loss was not reported"); return
        }
    }

    /// Whatever ends a start that is not an answer is a lost service, so that
    /// the app does not offer to retry a server in a process that is gone.
    @Test func aServiceThatDiesWhileStartingIsALostConnection() async throws {
        let (client, socket) = try await loadedClient()
        defer { client.shutdownForTermination() }
        let starting = Task { try await client.startServer(port: 9_003, queueLimit: 0) }
        _ = try await socket.readCommand()
        try socket.peer.close()
        do {
            _ = try await starting.value
            Issue.record("a lost start succeeded")
        } catch let error as AppInferenceError {
            guard case .connectionLost = error else { Issue.record("\(error)"); return }
        }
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
        let starting = Task { try await client.startServer(port: 9_002, queueLimit: 0) }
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
