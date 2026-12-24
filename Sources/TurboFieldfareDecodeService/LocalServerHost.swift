import Foundation
import TurboFieldfare
import TurboFieldfareAppCore
import TurboFieldfareDecodeProtocol
import TurboFieldfareServerCore

/// Runs the HTTP server on the model the chat uses.
///
/// Start and stop come from the input thread through `submit`, not through the
/// command loop: the loop waits for a whole chat turn, and switching the server
/// off must not. Both sides of the model go through `coordinator`: with a
/// runner of its own the server generates while the chat does, otherwise the
/// two take the chat's runner in turn.
actor LocalServerHost {
    private enum Command: Sendable {
        case start(DecodeStartServerRequest, signs: Task<Void, Never>)
        case stop(UUID?, signs: Task<Void, Never>?)
        case setPrefill(Bool)
    }

    struct Running {
        let id: UUID
        let modelID: String
        let releaseKV: @Sendable () async -> Void
        let setPrefill: @Sendable (Bool) async -> Void
        let shutdown: @Sendable () async throws -> Void
    }

    nonisolated let coordinator: ServerCoordinator
    private let client: RealInferenceClient
    private let writer: DecodeEventWriter
    private nonisolated let commands: AsyncStream<Command>.Continuation
    private var running: Running?
    /// Why a server could not be closed. Its port may still be open, so from
    /// then on nothing here claims that the server ended, and the app ends this
    /// process when the user switches the server off.
    private var shutdownFailure: String?
    /// False from the moment the model is about to go until the next one is
    /// loaded. A server started in between would keep the old model alive
    /// beside the new one.
    private var modelIsLoaded = false
    /// The pack's files as they were before a load opened them. They belong to
    /// the tower of that load: one that finds its model already there keeps the
    /// tower, and so the files it is compared with.
    private var visionPack = VisionPack()
    private var nextVisionPack = VisionPack()

    struct VisionPack {
        var url: URL?
        var baseline: ServerSharedRuntime.VisionPackBaseline?
        var loadCount: Int?
    }
    /// One start, stop or model change at a time, in order of arrival.
    private var isChanging = false
    private var changeWaiters: [CheckedContinuation<Void, Never>] = []
    private var activity = ServerActivity()
    /// Reports again while a request runs, for the memory figure.
    private var memoryReports: Task<Void, Never>?

    /// Below the silence after which the app ends this process.
    private let signOfLifeInterval: Duration
    /// As long as a load may take. After that the app may give up.
    private static let signOfLifeLimit: Duration = .seconds(900)

    init(client: RealInferenceClient, writer: DecodeEventWriter,
         signOfLifeInterval: Duration = .seconds(15)) {
        self.signOfLifeInterval = signOfLifeInterval
        self.client = client
        self.writer = writer
        // Only the newest state matters, and the coordinator must not wait for
        // the app to read its socket.
        let (activity, activityContinuation) = AsyncStream.makeStream(
            of: ServerActivity.self, bufferingPolicy: .bufferingNewest(1))
        let (commandStream, commandContinuation) = AsyncStream.makeStream(of: Command.self)
        coordinator = ServerCoordinator(queueLimit: 0) { activityContinuation.yield($0) }
        commands = commandContinuation
        Task { [weak self] in
            for await value in activity { await self?.report(value) }
        }
        Task { [weak self] in
            for await command in commandStream { await self?.perform(command) }
        }
    }

    nonisolated func start(_ request: DecodeStartServerRequest) {
        commands.yield(.start(request, signs: signsOfLife(for: request.requestID)))
    }

    /// `requestID` is nil when the app is gone and nobody waits for the answer.
    nonisolated func stop(_ requestID: UUID?) {
        commands.yield(.stop(requestID, signs: requestID.map { signsOfLife(for: $0) }))
    }

    /// Until the command is answered. A request only notices a stop between two
    /// steps, and the first step after a load, its own or the chat's, verifies
    /// all expert files: minutes on a slow volume.
    private nonisolated func signsOfLife(for requestID: UUID) -> Task<Void, Never> {
        let interval = signOfLifeInterval
        return Task { [weak self] in
            let end = ContinuousClock.now + Self.signOfLifeLimit
            while ContinuousClock.now < end {
                do { try await Task.sleep(for: interval) } catch { return }
                await self?.sendSignOfLife(for: requestID)
            }
        }
    }

    /// Here, where the answer is sent too, so that none can follow it.
    private func sendSignOfLife(for requestID: UUID) {
        guard !Task.isCancelled else { return }
        try? writer.write(DecodeServiceEvent(kind: .memory, generationID: requestID))
    }

    /// In order with the starts, so it reaches the server it was meant for.
    nonisolated func setPrefill(_ isEnabled: Bool) { commands.yield(.setPrefill(isEnabled)) }

    /// Called before a load or unload. Ends the server and its requests, and
    /// with them every reference it held to the model.
    func modelWillChange(loading directory: URL? = nil) async {
        await beginChange()
        defer { endChange() }
        modelIsLoaded = false
        await stopRunning()
        // Looked at before the load opens the pack, so the server's later
        // checks compare with the files the tower was opened from.
        let url = directory.flatMap { try? VisionPackLocation.companionURL(forTextModel: $0) }
        nextVisionPack = VisionPack(
            url: url, baseline: url.map(ServerSharedRuntime.VisionPackBaseline.init))
    }

    /// `loadCount` is `RealInferenceClient.loadCount` after the load.
    func modelDidLoad(loadCount: Int) {
        modelIsLoaded = true
        guard visionPack.loadCount != loadCount else { return }
        visionPack = nextVisionPack
        visionPack.loadCount = loadCount
    }

    var visionPackInUse: VisionPack { visionPack }

    /// Called inside a chat turn, before it writes the KV.
    func chatWillUseKV() async {
        await running?.releaseKV()
    }

    private func perform(_ command: Command) async {
        await beginChange()
        defer { endChange() }
        switch command {
        case .start(let request, let signs):
            await stopRunning()
            do {
                if let shutdownFailure {
                    throw AppInferenceError.unknown(
                        "The last local server could not be closed (\(shutdownFailure)). "
                            + "Turn the server off to end it.")
                }
                let started = try await startServer(request)
                running = started
                signs.cancel()
                try? writer.write(DecodeServiceEvent(
                    kind: .serverStarted, generationID: request.requestID,
                    currentMemoryBytes: AppMemorySampler().sample(),
                    serverPort: request.port,
                    serverModelID: started.modelID))
            } catch {
                signs.cancel()
                try? writer.write(DecodeServiceEvent(
                    kind: .serverFailed, generationID: request.requestID,
                    error: Self.message(for: error, port: request.port)))
            }
        case .setPrefill(let isEnabled):
            await running?.setPrefill(isEnabled)
        case .stop(let requestID, let signs):
            await stopRunning()
            signs?.cancel()
            if let requestID {
                try? writer.write(DecodeServiceEvent(
                    kind: shutdownFailure == nil ? .serverStopped : .serverFailed,
                    generationID: requestID,
                    error: shutdownFailure.map { "the local server could not be closed: \($0)" },
                    currentMemoryBytes: AppMemorySampler().sample()))
                reportFreedMemory()
            }
        }
    }

    private func startServer(_ request: DecodeStartServerRequest) async throws -> Running {
        guard modelIsLoaded else { throw AppInferenceError.modelNotLoaded }
        guard DecodeStartServerRequest.allowedPorts.contains(request.port),
              DecodeStartServerRequest.allowedQueueLimits.contains(request.queueLimit) else {
            throw AppInferenceError.invalidRequest("The server settings are out of range.")
        }
        let shared = try await client.sharedRuntime()
        let own = await ownRunner(beside: shared)
        let session = try ServerModelSession.sharing(ServerSharedRuntime(
            modelDirectory: shared.modelDirectory, context: shared.context,
            model: shared.model, tokenizer: shared.tokenizer,
            runner: own?.runner ?? shared.runner, scratch: own?.scratch ?? shared.scratch,
            configuration: shared.configuration,
            visionRuntime: shared.visionRuntime,
            visionRuntimeError: shared.visionRuntimeError,
            visionResidencyPolicy: shared.visionResidencyPolicy,
            visionPackURL: visionPack.url, visionPackBaseline: visionPack.baseline))
        await session.setPrefillEnabled(request.prefillEnabled)
        await coordinator.setQueueLimit(request.queueLimit)
        // No request is left from the last server, which may have been set up
        // the other way.
        await coordinator.setInterleaves(own != nil)
        let modelID = request.modelID ?? session.defaultModelID
        let server = TurboFieldfareHTTPServer(
            modelID: modelID,
            queueLimit: request.queueLimit,
            backend: own == nil
                ? SharedRunnerBackend(session: session, client: client) : session,
            coordinator: coordinator,
            chatDialect: session.chatDialect,
            visionCapability: session.visionCapability,
            visionWatch: session.visionWatch)
        do {
            _ = try await server.start(port: request.port)
        } catch {
            await close { try await server.shutdown() }
            throw error
        }
        return Running(id: request.requestID, modelID: modelID,
                       releaseKV: { [hasOwnRunner = own != nil] in
                           if !hasOwnRunner { await session.releaseKV() }
                       },
                       setPrefill: { await session.setPrefillEnabled($0) },
                       shutdown: { try await server.shutdown() })
    }

    /// Nobody expects a switch to take minutes, and the chat's runner is there.
    private static let ownRunnerWait: Duration = .seconds(20)

    /// Nil when memory does not allow one, the chat keeps the model too long, or
    /// it could not be made. The server then works all the same, taking turns
    /// with the chat.
    private func ownRunner(beside shared: AppSharedRuntime) async -> ServerRunner? {
        guard ServerRunnerAdmission.allowsOwnRunner(
            contextBytes: shared.runner.contextBytes,
            expertCacheBytes: shared.model.expertCacheBytes(
                slots: shared.configuration.expertCacheSlots),
            hostMemoryBytes: ContextAdmission.hostMemoryBytes,
            environment: ProcessInfo.processInfo.environment) else { return nil }
        do {
            // The chat may be generating on the same model. Its first prompt
            // after a load also verifies all expert files, which takes minutes
            // on a slow volume.
            return try await coordinator.turns.run(waitingAtMost: Self.ownRunnerWait) {
                try ServerRunner(beside: shared)
            }
        } catch {
            FileHandle.standardError.write(Data(
                "Local server without a runner of its own: \(error)\n".utf8))
            return nil
        }
    }

    private func stopRunning() async {
        guard let current = running else { return }
        running = nil
        await close(current.shutdown)
    }

    /// For tests: a server that is already running.
    func adopt(_ server: Running) { running = server }

    private func close(_ shutdown: @Sendable () async throws -> Void) async {
        do { try await shutdown() } catch {
            shutdownFailure = "\(error)"
            FileHandle.standardError.write(Data("Local server shutdown: \(error)\n".utf8))
        }
    }

    private func report(_ activity: ServerActivity) {
        self.activity = activity
        sendStatus()
        guard activity.isGenerating else {
            memoryReports?.cancel()
            memoryReports = nil
            return
        }
        guard memoryReports == nil else { return }
        memoryReports = Task { [weak self] in
            while true {
                do { try await Task.sleep(for: .seconds(1)) } catch { return }
                await self?.sendStatus()
            }
        }
    }

    private func sendStatus() {
        guard let running, !Task.isCancelled else { return }
        try? writer.write(DecodeServiceEvent(
            kind: .serverStatus, generationID: running.id,
            currentMemoryBytes: AppMemorySampler().sample(),
            visionTowerMappedBytes: client.currentVisionTowerBytes,
            serverIsGenerating: activity.isGenerating, serverQueued: activity.queued,
            serverBlocksChat: activity.chatIsWaiting))
    }

    /// The memory of the server's runner is only gone about a second after the
    /// stop, and an idle service sends nothing else that would say so.
    private func reportFreedMemory() {
        Task { [weak self] in
            try? await Task.sleep(for: .seconds(2))
            await self?.sendMemoryWithoutServer()
        }
    }

    private func sendMemoryWithoutServer() {
        guard running == nil, modelIsLoaded else { return }
        try? writer.write(DecodeServiceEvent(
            kind: .serverStatus, generationID: UUID(),
            currentMemoryBytes: AppMemorySampler().sample()))
    }

    private func beginChange() async {
        if isChanging {
            await withCheckedContinuation { changeWaiters.append($0) }
        } else {
            isChanging = true
        }
    }

    private func endChange() {
        if changeWaiters.isEmpty { isChanging = false }
        else { changeWaiters.removeFirst().resume() }
    }

    static func message(for error: any Error, port: Int) -> String {
        if TurboFieldfareHTTPServer.isAddressInUse(error) {
            return "Port \(port) is already in use by another program."
        }
        if case AppInferenceError.reloadRequired = error {
            return "Reload the model to use the local server."
        }
        return (error as? AppInferenceError)?.userMessage ?? "\(error)"
    }
}

/// The server's session on the chat's runner: every request takes the KV first.
private struct SharedRunnerBackend: ServerInferenceBackend {
    let session: ServerModelSession
    let client: RealInferenceClient

    func prepare(_ request: ValidatedChatRequest) async throws -> ServerPreparedRequest {
        try await session.prepare(request)
    }

    func generate(_ request: ValidatedChatRequest,
                  onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void)
        async throws -> ServerCompletion {
        await client.lendKV()
        return try await session.generate(request, onEvent: onEvent)
    }

    func generate(_ prepared: ServerPreparedRequest,
                  onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void)
        async throws -> ServerCompletion {
        await client.lendKV()
        return try await session.generate(prepared, onEvent: onEvent)
    }
}
