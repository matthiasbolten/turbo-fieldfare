import Darwin
import Foundation
import Synchronization
import TurboFieldfare
import TurboFieldfareDecodeProtocol

public final class DecodeServiceInferenceClient: AppModelLifecycleClient,
    AppInferenceMemoryReporting, AppInferenceTranscriptReporting, AppServerControlling,
    @unchecked Sendable {
    private struct Connection {
        var input: FileHandle?
        var responses: DecodeServiceResponseRouter?
        var loadedDirectory: URL?
        var launchLabel: String?
        var socketPath: String?
    }

    /// How long a wait for a service event may go quiet before the connection
    /// is declared dead. A load is bounded by the model, not by the protocol,
    /// so it gets the long one; generation events include prefill progress and
    /// per-token snapshots, so silence there means something is wrong.
    public static let loadTimeout: Duration = .seconds(900)
    public static let generationTimeout: Duration = .seconds(300)
    /// A reset does no model work, but it queues behind the service's serial
    /// command loop. The app blocks New chat during a run, so this only has to
    /// cover a load or a teardown finishing, not a whole generation.
    public static let conversationResetTimeout: Duration = .seconds(60)
    /// Restore prefills the whole conversation, including its images. It needs
    /// a longer silence deadline than reset, but cannot wait forever if the
    /// service stops answering.
    public static let conversationRestoreTimeout: Duration = .seconds(1_800)

    /// A silence, not the whole command: ending the server waits until a request
    /// notices, and the service says every 15 seconds that it is still at it.
    public static let serverCommandTimeout: Duration = .seconds(60)

    private let connection = Mutex(Connection())
    /// In a struct, because a closure that is itself the `Mutex` value gets
    /// wrapped in one more closure by every `withLock { $0 }`.
    private struct ServerObserver {
        var handler: (@Sendable (AppServerNotification) -> Void)?
    }
    private let serverObserver = Mutex(ServerObserver())
    /// The turn `cancel()` stops, or nil when none is running.
    let serviceTurns = ServiceTurnRegistry()
    private let commandWriteLock = NSLock()
    private let appDataDirectory: URL
    private let serviceURL: URL
    private let testConnection: (@Sendable () throws -> (input: FileHandle, output: FileHandle))?
    private let inferenceMemory = Mutex<UInt64?>(nil)
    /// Held while the service starts, so a load that follows a cancelled one
    /// finds that service instead of starting a second.
    private let launchLock = NSLock()
    private let inferenceTowerMemory = Mutex<UInt64?>(nil)
    public let generationTranscriptMailbox = GenerationTranscriptMailbox()

    public var currentInferenceMemoryBytes: UInt64? {
        inferenceMemory.withLock { $0 }
    }

    public var currentInferenceTowerBytes: UInt64? {
        inferenceTowerMemory.withLock { $0 }
    }

    public init(serviceURL: URL? = nil, appDataDirectory: URL = AppDataLocation.resolve()) {
        self.appDataDirectory = appDataDirectory.standardizedFileURL
        self.serviceURL = serviceURL ?? Self.defaultServiceURL()
        self.testConnection = nil
        DecodeUnixSocket.ignoreSIGPIPEProcessWide()
    }

    init(testInput: FileHandle, responseOutput: FileHandle) {
        self.appDataDirectory = AppDataLocation.resolve()
        self.serviceURL = Self.defaultServiceURL()
        self.testConnection = nil
        DecodeUnixSocket.ignoreSIGPIPEProcessWide()
        let responses = makeRouter(output: responseOutput)
        connection.withLock {
            $0.input = testInput
            $0.responses = responses
        }
    }

    var connectionIsInstalled: Bool {
        connection.withLock { $0.input != nil && $0.responses != nil }
    }

    init(testConnection: @escaping @Sendable () throws -> (input: FileHandle, output: FileHandle)) {
        self.appDataDirectory = AppDataLocation.resolve()
        self.serviceURL = Self.defaultServiceURL()
        self.testConnection = testConnection
        DecodeUnixSocket.ignoreSIGPIPEProcessWide()
    }

    var installedRouter: DecodeServiceResponseRouter? {
        connection.withLock { $0.responses }
    }

    private func invalidateConnection(
        expecting router: DecodeServiceResponseRouter? = nil
    ) {
        let dead = connection.withLock { state -> Connection? in
            if let router, state.responses !== router { return nil }
            defer { state = Connection() }
            return state
        }
        guard let dead else { return }
        guard dead.input != nil || dead.launchLabel != nil else { return }
        let ownsService = dead.launchLabel != nil
        if let input = dead.input {
            // Never interleave shutdown with a partial frame or wait behind a
            // writer blocked on a dead service. Socket shutdown and process
            // termination below interrupt that writer instead.
            if ownsService, commandWriteLock.try() {
                try? input.write(contentsOf: DecodeFrameCodec.encode(
                    DecodeServiceCommand.shutdown))
                commandWriteLock.unlock()
            }
            try? input.close()
        }
        dead.responses?.closeStream()
        if ownsService {
            if let label = dead.launchLabel { Self.removeLaunchJob(label: label) }
            if let socketPath = dead.socketPath { unlink(socketPath) }
        }
        inferenceMemory.withLock { $0 = nil }
        inferenceTowerMemory.withLock { $0 = nil }
    }

    /// Runs a transport operation, dropping the connection if it fails.
    /// Generation-level failures reported *by* the service are ordinary events
    /// and never reach here; only a broken transport does.
    private func transport<T>(expecting responses: DecodeServiceResponseRouter,
                              _ body: () async throws -> T) async throws -> T {
        do {
            return try await body()
        } catch is CancellationError {
            // A caller that stopped listening, not a broken transport. Tearing
            // the connection down here would make an abandoned stream cost a
            // service relaunch and a full reload; `ensureLoaded` treats its own
            // cancellation the same way.
            throw CancellationError()
        } catch {
            invalidateConnection(expecting: responses)
            if let appError = error as? AppInferenceError { throw appError }
            throw AppInferenceError.connectionLost(String(describing: error))
        }
    }

    func write(_ command: DecodeServiceCommand,
               to input: FileHandle,
               expecting responses: DecodeServiceResponseRouter) throws {
        do {
            try commandWriteLock.withLock {
                let descriptor = try connection.withLock { state in
                    guard state.responses === responses, state.input === input else {
                        throw AppInferenceError.connectionLost(
                            "the decode service connection was replaced before the request was written")
                    }
                    let descriptor = dup(input.fileDescriptor)
                    guard descriptor >= 0 else {
                        throw POSIXError(.init(rawValue: errno) ?? .EIO)
                    }
                    return descriptor
                }
                // Teardown may close the original immediately after the lock
                // is released. Only this write owns the duplicate; shutdown
                // still interrupts its socket I/O without closing its FileHandle.
                let writer = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
                try writer.write(contentsOf: DecodeFrameCodec.encode(command))
            }
        } catch {
            invalidateConnection(expecting: responses)
            throw AppInferenceError.connectionLost(
                "could not write a request: \(error)")
        }
    }

    public func ensureLoaded(modelDirectory: URL, maxContextTokens: Int,
                             options: AppRuntimeOptions, forceLogitsHead: Bool,
                             onState: @escaping @Sendable (AppModelLoadState) -> Void) async throws {
        onState(.loading(.validatingDirectory))
        let request = DecodeLoadRequest(
            modelPath: modelDirectory.path, maxContextTokens: maxContextTokens,
            runtimeOptions: Self.decodeRuntimeOptions(options),
            forceLogitsHead: forceLogitsHead)
        let handles = try await Task.detached(priority: .userInitiated) { [self] in
            try launchLock.withLock { try ensureProcess() }
        }.value
        // Cancelled during a cold start: the unload that follows found no
        // service to talk to, so this load must not reach it either.
        try Task.checkCancellation()
        try write(.load(request), to: handles.input, expecting: handles.responses)
        let event: DecodeServiceEvent
        do {
            event = try await handles.responses.next(
                matching: request.requestID, timeout: Self.loadTimeout)
        } catch is CancellationError {
            // The service runs commands serially, so an abandoned load would
            // block every later command including the unload the UI is waiting
            // on. Tell it to stop; the connection stays usable.
            try? write(.cancel, to: handles.input, expecting: handles.responses)
            throw CancellationError()
        } catch {
            invalidateConnection(expecting: handles.responses)
            if let appError = error as? AppInferenceError { throw appError }
            throw AppInferenceError.connectionLost(
                "the decode service ended during model load: \(error)")
        }
        switch event.kind {
        case .ready:
            break
        case .failed:
            throw AppInferenceError.modelLoadFailed(
                event.error ?? "decode service load failed")
        default:
            throw AppInferenceError.modelLoadFailed(
                "decode service returned \(event.kind.rawValue) for a load request")
        }
        inferenceMemory.withLock { $0 = event.currentMemoryBytes }
        inferenceTowerMemory.withLock { $0 = event.visionTowerMappedBytes }
        connection.withLock { $0.loadedDirectory = modelDirectory.standardizedFileURL }
        onState(.ready(modelDirectory: modelDirectory, loadSeconds: 0))
    }

    public func unload() async {
        let requestID = UUID()
        guard let handles = currentHandles() else { return }
        try? write(.unload(requestID), to: handles.input, expecting: handles.responses)
        guard let event = try? await handles.responses.next(matching: requestID),
              event.kind == .unloaded else { return }
        connection.withLock { $0.loadedDirectory = nil }
        inferenceMemory.withLock { $0 = nil }
        inferenceTowerMemory.withLock { $0 = nil }
    }

    public func generate(_ request: AppGenerationRequest)
        -> AsyncThrowingStream<AppInferenceEvent, Error> {
        AsyncThrowingStream { continuation in
            let generationID = UUID()
            serviceTurns.begin(generationID)
            let task = Task.detached(priority: .userInitiated) { [self] in
                defer { serviceTurns.end(generationID) }
                do {
                    try request.validate()
                    guard let handles = currentHandles() else {
                        throw AppInferenceError.modelNotLoaded
                    }
                    generationTranscriptMailbox.reset()
                    let command = DecodeGenerationRequest(
                        prompt: request.prompt,
                        imageAttachments: request.imageAttachments.map {
                            DecodeImageAttachment(
                                id: $0.id,
                                path: $0.fileURL.path,
                                displayName: $0.displayName,
                                encodedBytes: $0.encodedBytes,
                                sha256: $0.sha256)
                        },
                        maxNewTokens: request.maxNewTokens,
                        maxContextTokens: request.maxContextTokens,
                        temperature: request.temperature,
                        topK: request.topK,
                        topP: request.topP,
                        repetitionPenalty: request.repetitionPenalty,
                        runtimeOptions: Self.decodeRuntimeOptions(request.runtimeOptions),
                        generationID: generationID,
                        conversationEpoch: request.conversationEpoch,
                        turnIndex: request.turnIndex,
                        reasoningEffort: request.reasoningEffort)
                    // Given up before the service heard of it.
                    try Task.checkCancellation()
                    try write(.generate(command), to: handles.input,
                              expecting: handles.responses)
                    if serviceTurns.didSend(generationID) {
                        sendCancel(.cancelGeneration(generationID))
                    }

                    var expectedSequence: UInt64 = 1
                    var lastMetricYield = Date.distantPast
                    var hasYieldedVisibleText = false
                    while true {
                        let event = try await transport(expecting: handles.responses) {
                            try await handles.responses.next(
                                matching: generationID, timeout: Self.generationTimeout)
                        }
                        // Only when the event carries a figure: an event
                        // without one says nothing about memory, and clearing
                        // the last reading made the display flicker to empty.
                        if let bytes = event.currentMemoryBytes {
                            inferenceMemory.withLock { $0 = bytes }
                        }
                        if let tower = event.visionTowerMappedBytes {
                            inferenceTowerMemory.withLock { $0 = tower }
                        }
                        guard event.generationID == generationID else { continue }

                        // Over in the service, so there is nothing left to stop.
                        if [.finished, .cancelled, .failed].contains(event.kind) {
                            serviceTurns.end(generationID)
                        }
                        if event.kind == .memory {
                            // The stored reading is not observed by the UI, so
                            // yield an event that causes it to redraw.
                            continuation.yield(.memorySample)
                            continue
                        }
                        if event.kind == .prefill || event.kind == .snapshot {
                            guard event.sequence == expectedSequence else {
                                throw AppInferenceError.unknown(
                                    "decode service event sequence changed from \(expectedSequence) to \(event.sequence)")
                            }
                            expectedSequence &+= 1
                        }
                        if event.kind == .prefill,
                           let done = event.prefillDone,
                           let total = event.prefillTotal {
                            continuation.yield(.prefillProgress(done: done, total: total))
                            continue
                        }
                        if event.kind == .snapshot {
                            generationTranscriptMailbox.append(event.textDelta)
                            if let reasoning = event.reasoningDelta, !reasoning.isEmpty {
                                continuation.yield(.token(AppTokenEvent(
                                    index: max(0, event.tokenCount - 1),
                                    textDelta: "",
                                    elapsedDecodeSeconds: event.decodeSeconds,
                                    reasoningDelta: reasoning)))
                            }
                            let now = Date()
                            let beginsVisibleText = !hasYieldedVisibleText
                                && event.textDelta.contains { !$0.isWhitespace }
                            if beginsVisibleText
                                || now.timeIntervalSince(lastMetricYield) >= 0.5 {
                                lastMetricYield = now
                                hasYieldedVisibleText = hasYieldedVisibleText || beginsVisibleText
                                continuation.yield(.token(AppTokenEvent(
                                    index: max(0, event.tokenCount - 1),
                                    textDelta: beginsVisibleText ? event.textDelta : "",
                                    elapsedDecodeSeconds: event.decodeSeconds)))
                            }
                            continue
                        }

                        let diagnostics = Self.diagnostics(
                            event, options: request.runtimeOptions)
                        switch event.kind {
                        case .finished:
                            continuation.yield(.finished(diagnostics))
                            continuation.finish()
                        case .cancelled:
                            continuation.yield(.cancelled(diagnostics))
                            continuation.finish()
                        case .failed:
                            let error = AppInferenceError.unknown(
                                event.error ?? "decode service failed")
                            continuation.yield(.failed(error, partial: diagnostics))
                            continuation.finish(throwing: error)
                        case .lineageLost:
                            // Carried across as its own case, not flattened into
                            // `.unknown`: the app has to clear the conversation
                            // rather than offer a retry that would fail the same
                            // way every time.
                            let error = AppInferenceError.conversationLineageLost(
                                event.error ?? "the conversation's KV no longer matches it")
                            continuation.yield(.failed(error, partial: diagnostics))
                            continuation.finish(throwing: error)
                        default:
                            continue
                        }
                        return
                    }
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { [weak self] _ in
                // Only a turn that is still running, and only that turn. Asked
                // before the reader is cancelled: the reader ends the turn's
                // entry on its way out, and the service would go on with a turn
                // nobody waits for.
                let turns = self?.serviceTurns.stop(generationID).toCancel ?? []
                task.cancel()
                for id in turns { self?.sendCancel(.cancelGeneration(id)) }
            }
        }
    }

    /// Opens `epoch` on the service and waits for it to say so.
    ///
    /// Not fire-and-forget: the app numbers the next turn from zero the moment
    /// this returns, and a turn numbered against a reset the service never
    /// applied is refused by its gate — which is the safe outcome, but the user
    /// sees a rejected message instead of a new chat.
    public func resetConversation(epoch: UUID) async throws {
        guard let handles = currentHandles() else {
            // Not "nothing is loaded" — `currentHandles` is nil when the
            // *connection* is gone. Returning normally let the caller record an
            // epoch the service had never heard of, and because it then matched
            // the app's own, the reset was never retried: every later turn was
            // refused and no recovery path could fire. And the class the
            // transport uses for the same loss, so the app marks the model as
            // needing a reload rather than showing a generic failure with no
            // Retry Load behind it.
            throw AppInferenceError.connectionLost(
                "the decode service connection is gone; the new chat was not opened")
        }
        let requestID = UUID()
        try write(.resetConversation(
            DecodeResetConversationRequest(epoch: epoch, requestID: requestID)),
            to: handles.input, expecting: handles.responses)
        let event = try await transport(expecting: handles.responses) {
            try await handles.responses.next(
                matching: requestID, timeout: Self.conversationResetTimeout)
        }
        guard event.kind == .conversationReset else {
            throw AppInferenceError.unknown(
                event.error ?? "decode service refused to start a new conversation")
        }
    }

    /// Nobody waits for it. Every later command goes behind it on the same
    /// socket, so it cannot reach the conversation that comes next.
    public func endConversation() {
        sendCommand(.endConversation)
    }

    /// Replays a stored conversation onto the service and waits for it to say
    /// the KV holds it.
    ///
    /// Bounded and cancellable like `resetConversation`, but on its own
    /// deadline: a reset drops a cache, while this one prefills a whole
    /// conversation — minutes at 8K on the reference Mac. Sharing the reset's
    /// timeout would abandon every large reopen as a hang.
    public func restoreConversation(
        _ lineage: AppConversationLineage,
        epoch: UUID,
        options: AppRuntimeOptions,
        maxContextTokens: Int,
        onPrefillProgress: @escaping @Sendable (Int, Int) -> Void
    ) async throws -> Int {
        try await restoreConversation(
            lineage, epoch: epoch, options: options, maxContextTokens: maxContextTokens,
            isStopped: { false }, onPrefillProgress: onPrefillProgress)
    }

    public func restoreConversation(
        _ lineage: AppConversationLineage,
        epoch: UUID,
        options: AppRuntimeOptions,
        maxContextTokens: Int,
        isStopped: @escaping @Sendable () -> Bool,
        onPrefillProgress: @escaping @Sendable (Int, Int) -> Void
    ) async throws -> Int {
        guard let handles = currentHandles() else {
            // The service died while idle and the router tore the connection
            // down with nothing telling the window. Reported as a refused
            // replay this ended the held lineage and left the model advertised
            // as ready; as a lost connection it puts Retry Load on screen.
            throw AppInferenceError.connectionLost(
                "the decode service connection is gone")
        }
        let requestID = UUID()
        serviceTurns.begin(requestID)
        defer { serviceTurns.end(requestID) }
        // From here `cancel()` finds the restore. A stop from before that is
        // seen here.
        if isStopped() { throw AppInferenceError.cancelled }
        try write(.restoreConversation(DecodeRestoreConversationRequest(
            epoch: epoch,
            tokenIDs: lineage.tokenIDs,
            images: lineage.images.map {
                DecodeReplayImage(
                    tokenLowerBound: $0.tokenLowerBound,
                    tokenCount: $0.tokenCount,
                    path: $0.fileURL.path,
                    expectedDigest: $0.expectedDigest,
                    gridRows: $0.gridRows,
                    gridColumns: $0.gridColumns)
            },
            boundaryTokenIDs: lineage.boundaryTokenIDs,
            boundaryNeedsReplay: lineage.boundaryNeedsReplay,
            committedTurns: lineage.committedTurns,
            maxContextTokens: maxContextTokens,
            runtimeOptions: Self.decodeRuntimeOptions(options),
            requestID: requestID)), to: handles.input, expecting: handles.responses)
        if serviceTurns.didSend(requestID) { sendCancel(.cancelGeneration(requestID)) }
        while true {
            let event = try await transport(expecting: handles.responses) {
                try await handles.responses.next(
                    matching: requestID, timeout: Self.conversationRestoreTimeout)
            }
            if let bytes = event.currentMemoryBytes {
                inferenceMemory.withLock { $0 = bytes }
            }
            switch event.kind {
            case .prefill:
                if let done = event.prefillDone, let total = event.prefillTotal {
                    onPrefillProgress(done, total)
                }
            case .memory:
                continue
            case .cancelled:
                // Withdrawn while it waited for an HTTP request. The KV still
                // holds what it held.
                throw AppInferenceError.cancelled
            case .conversationRestored:
                // The service's count, not the lineage's length. They agree when
                // the replay did what the record said, and when they do not it
                // is the KV that decides what the next turn resumes onto.
                guard let tokens = event.conversationTokenCount else {
                    throw AppInferenceError.conversationRestoreFailed(
                        "the decode service restored a conversation without saying "
                            + "how many tokens it holds")
                }
                return tokens
            default:
                throw AppInferenceError.conversationRestoreFailed(
                    event.error ?? "the decode service refused to reopen this chat")
            }
        }
    }

    /// Stops the chat turn that is running, or withdraws a restore that still
    /// waits for the model. HTTP requests go on.
    public func cancel() {
        let stopped = serviceTurns.stop()
        guard stopped.isKnown else { return sendCancel(.cancel) }
        for id in stopped.toCancel { sendCancel(.cancelGeneration(id)) }
    }

    private func sendCancel(_ command: DecodeServiceCommand) { sendCommand(command) }

    /// For commands without an answer.
    private func sendCommand(_ command: DecodeServiceCommand) {
        guard let handles = currentHandles() else { return }
        try? write(command, to: handles.input, expecting: handles.responses)
    }

    // MARK: - Local server

    public func observeServer(
        _ handler: @escaping @Sendable (AppServerNotification) -> Void
    ) {
        serverObserver.withLock { $0.handler = handler }
    }

    /// Only looks. `currentHandles` also tears a dead connection down, which
    /// can take a while.
    public var isConnectedToService: Bool {
        guard let router = installedRouter else { return false }
        return !router.isTerminated
    }

    public func setServerPrefill(_ isEnabled: Bool) {
        sendCommand(.setHTTPServerPrefill(isEnabled))
    }

    public func startServer(port: Int, queueLimit: Int, prefillEnabled: Bool)
        async throws -> AppServerEndpoint {
        guard let handles = currentHandles() else {
            throw AppInferenceError.connectionLost("the decode service connection is gone")
        }
        let request = DecodeStartServerRequest(
            port: port, queueLimit: queueLimit, prefillEnabled: prefillEnabled)
        try write(.startHTTPServer(request), to: handles.input, expecting: handles.responses)
        let event = try await transport(expecting: handles.responses) {
            try await Self.serverAnswer(to: request.requestID, from: handles.responses)
        }
        guard event.kind == .serverStarted, let port = event.serverPort,
              let modelID = event.serverModelID else {
            throw AppInferenceError.unknown(
                event.error ?? "the decode service refused to start the server")
        }
        noteMemory(event)
        return AppServerEndpoint(port: port, modelID: modelID)
    }

    public func stopServer() async throws {
        // Without a service there is no server either.
        guard let handles = currentHandles() else { return }
        let requestID = UUID()
        try write(.stopHTTPServer(requestID), to: handles.input,
                  expecting: handles.responses)
        // A service that does not answer is ended with its connection: an open
        // port nobody can close is worse than a model that has to load again.
        try await transport(expecting: handles.responses) {
            let event = try await Self.serverAnswer(to: requestID, from: handles.responses)
            guard event.kind == .serverStopped else {
                throw AppInferenceError.connectionLost(
                    event.error
                        ?? "the decode service did not confirm that the local server ended")
            }
            noteMemory(event)
        }
    }

    private static func serverAnswer(
        to requestID: UUID, from responses: DecodeServiceResponseRouter
    ) async throws -> DecodeServiceEvent {
        while true {
            let event = try await responses.next(
                matching: requestID, timeout: serverCommandTimeout)
            // Only says that the service is alive.
            if event.kind != .memory { return event }
        }
    }

    private func noteMemory(_ event: DecodeServiceEvent) {
        guard let bytes = event.currentMemoryBytes else { return }
        inferenceMemory.withLock { $0 = bytes }
    }

    public func shutdownForTermination() {
        invalidateConnection()
    }

    deinit {
        invalidateConnection()
    }

    func ensureProcess() throws
        -> (input: FileHandle, responses: DecodeServiceResponseRouter) {
        if let handles = currentHandles() { return handles }
        if let testConnection {
            let handles = try testConnection()
            let responses = makeRouter(output: handles.output)
            connection.withLock {
                $0.input = handles.input
                $0.responses = responses
            }
            return (handles.input, responses)
        }
        return try launchIndependentService()
    }

    static func appDataArguments(_ root: URL) -> [String] {
        ["--app-data-directory", root.standardizedFileURL.path]
    }

    private func launchIndependentService() throws
        -> (input: FileHandle, responses: DecodeServiceResponseRouter) {
        guard FileManager.default.isExecutableFile(atPath: serviceURL.path) else {
            throw AppInferenceError.modelLoadFailed(
                "decode service executable is missing at \(serviceURL.path); run swift build -c release before launching the app")
        }
        let identifier = "\(getuid()).\(getpid()).\(UUID().uuidString.lowercased())"
        let label = "com.turbofieldfare.decode.\(identifier)"
        let socketPath = "/private/tmp/turbofieldfare-decode-\(identifier).sock"
        let propertyListURL = URL(
            fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("\(label).plist")
        let propertyList: [String: Any] = [
            "Label": label,
            "ProgramArguments": [
                serviceURL.path,
                "--socket", socketPath,
                "--launch-label", label,
            ] + Self.appDataArguments(appDataDirectory),
            "RunAtLoad": true,
            "KeepAlive": false,
            "ProcessType": "Interactive",
        ]
        let propertyListData = try PropertyListSerialization.data(
            fromPropertyList: propertyList, format: .xml, options: 0)
        try propertyListData.write(to: propertyListURL, options: .atomic)
        defer { try? FileManager.default.removeItem(at: propertyListURL) }

        let launcher = Process()
        let errors = Pipe()
        launcher.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        launcher.arguments = [
            "bootstrap", "gui/\(getuid())", propertyListURL.path,
        ]
        launcher.standardOutput = FileHandle.nullDevice
        launcher.standardError = errors
        try launcher.run()
        launcher.waitUntilExit()
        guard launcher.terminationStatus == 0 else {
            let data = try? errors.fileHandleForReading.readToEnd()
            let detail = data.flatMap { String(data: $0, encoding: .utf8) }?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let message = detail.flatMap { $0.isEmpty ? nil : $0 }
                ?? "launchd could not start the decode service"
            throw AppInferenceError.modelLoadFailed(message)
        }

        // Demand the job without restarting a RunAtLoad winner; the socket is
        // authoritative. `bootstrap` alone does not always leave the job
        // running, and the failure then looked like a socket timeout with no
        // indication that launchd was the cause.
        var kickstartError: String?
        do {
            let starter = Process()
            let starterErrors = Pipe()
            starter.executableURL = URL(fileURLWithPath: "/bin/launchctl")
            starter.arguments = Self.kickstartArguments(uid: getuid(), label: label)
            starter.standardOutput = FileHandle.nullDevice
            starter.standardError = starterErrors
            try starter.run()
            starter.waitUntilExit()
            if starter.terminationStatus != 0 {
                let data = try? starterErrors.fileHandleForReading.readToEnd()
                let detail = data.flatMap { String(data: $0, encoding: .utf8) }?
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                kickstartError = detail.flatMap { $0.isEmpty ? nil : $0 }
                    ?? "exit status \(starter.terminationStatus)"
            }
        } catch {
            kickstartError = String(describing: error)
        }

        var lastError: Error?
        for _ in 0..<200 {
            do {
                let handles = try DecodeUnixSocket.connect(path: socketPath)
                let responses = makeRouter(output: handles.output)
                connection.withLock {
                    $0.input = handles.input
                    $0.responses = responses
                    $0.launchLabel = label
                    $0.socketPath = socketPath
                }
                return (handles.input, responses)
            } catch {
                lastError = error
                usleep(10_000)
            }
        }
        Self.removeLaunchJob(label: label)
        throw AppInferenceError.modelLoadFailed(
            Self.socketFailureMessage(
                socketError: lastError.map(String.init(describing:)),
                kickstartError: kickstartError))
    }

    /// `kickstart` demands the job; it deliberately omits `-k`, which would
    /// restart a job that a RunAtLoad bootstrap already won. The socket is what
    /// decides readiness, so restarting a healthy service would only lose it.
    static func kickstartArguments(uid: uid_t, label: String) -> [String] {
        ["kickstart", "gui/\(uid)/\(label)"]
    }

    /// The socket timeout stays the primary diagnostic, because that is what the
    /// caller actually observed; a launchctl failure is appended when there was
    /// one, since it usually explains the timeout.
    static func socketFailureMessage(socketError: String?, kickstartError: String?)
        -> String {
        let kickstartDetail = kickstartError.map {
            "; launchctl kickstart failed: \($0)"
        } ?? ""
        return "decode service socket did not become ready: \(socketError ?? "unknown error")\(kickstartDetail)"
    }

    private func currentHandles()
        -> (input: FileHandle, responses: DecodeServiceResponseRouter)? {
        let handles = connection.withLock { state
            -> (input: FileHandle, responses: DecodeServiceResponseRouter)? in
            guard let input = state.input, let responses = state.responses else {
                return nil
            }
            return (input, responses)
        }
        guard let handles else { return nil }
        if handles.responses.isTerminated {
            invalidateConnection(expecting: handles.responses)
            return nil
        }
        return handles
    }

    private func makeRouter(output: FileHandle) -> DecodeServiceResponseRouter {
        DecodeServiceResponseRouter(output: output, onServerStatus: { [weak self] event in
            if let bytes = event.currentMemoryBytes {
                self?.inferenceMemory.withLock { $0 = bytes }
            }
            if let tower = event.visionTowerMappedBytes {
                self?.inferenceTowerMemory.withLock { $0 = tower }
            }
            self?.notifyServerObserver(.activity(AppServerActivity(
                isGenerating: event.serverIsGenerating ?? false,
                queued: event.serverQueued ?? 0,
                blocksChat: event.serverBlocksChat ?? false)))
        }) { [weak self] router, error in
            self?.invalidateConnection(expecting: router)
            self?.notifyServerObserver(.connectionLost("\(error)"))
        }
    }

    private func notifyServerObserver(_ notification: AppServerNotification) {
        serverObserver.withLock { $0.handler }?(notification)
    }

    private static func diagnostics(_ event: DecodeServiceEvent,
                                    options: AppRuntimeOptions) -> AppDiagnostics {
        let stop = AppStopReason(rawValue: event.stopReason ?? "")
            ?? (event.kind == .cancelled ? .cancelled
                : (event.kind == .failed || event.kind == .lineageLost) ? .failed
                : .maxTokens)
        return AppDiagnostics(
            generatedTokens: event.tokenCount,
            stopReason: stop,
            promptTokenCount: event.promptTokenCount,
            cachedPromptTokens: event.cachedPromptTokens,
            computedPrefillTokens: event.computedPrefillTokens,
            conversationTokens: event.conversationTokenCount,
            promptTokenIDs: event.promptTokenIDs,
            generatedTokenIDs: event.generatedTokenIDs,
            boundaryTokenIDs: event.boundaryTokenIDs,
            boundaryNeedsReplay: event.boundaryNeedsReplay,
            prefillSeconds: event.prefillSeconds,
            timeToFirstTokenSeconds: event.timeToFirstTokenSeconds,
            decodeSeconds: event.decodeSeconds,
            tokensPerSecond: event.tokensPerSecond,
            peakMemoryBytes: event.peakMemoryBytes,
            visionTowerMappedBytes: event.visionTowerMappedBytes,
            runtimeOptions: options,
            prefill: prefillDiagnostics(event.prefill, options: options),
            runner: event.runner.map(runnerDiagnostics))
    }

    private static func prefillDiagnostics(
        _ value: DecodePrefillDiagnostics?, options: AppRuntimeOptions
    ) -> PrefillExecutionDiagnostics? {
        guard let value,
              let executedMode = PrefillExecutedMode(rawValue: value.executedMode),
              let completeness = PrefillChunkCompleteness(
                rawValue: value.chunkCompleteness) else { return nil }
        let kvStorage = value.kvStorageMode.flatMap(PrefillKVStorageMode.init(rawValue:))
        return PrefillExecutionDiagnostics(
            config: options.prefillConfig,
            executedMode: executedMode,
            kvStorageMode: kvStorage,
            chunkCompleteness: completeness,
            unsupportedReason: value.unsupportedReason)
    }

    private static func runnerDiagnostics(_ value: DecodeRunnerDiagnostics)
        -> AppRunnerDiagnostics {
        AppRunnerDiagnostics(
            cb1MillisecondsPerToken: value.cb1MillisecondsPerToken,
            ioMillisecondsPerToken: value.ioMillisecondsPerToken,
            cb2MillisecondsPerToken: value.cb2MillisecondsPerToken,
            headMillisecondsPerToken: value.headMillisecondsPerToken,
            rdadviseMillisecondsPerToken: value.rdadviseMillisecondsPerToken,
            rdadviseCallsPerToken: value.rdadviseCallsPerToken,
            rdadviseMegabytesPerToken: value.rdadviseMegabytesPerToken,
            rdadviseSkippedPerToken: value.rdadviseSkippedPerToken,
            rdadviseFailures: value.rdadviseFailures)
    }

    static func decodeRuntimeOptions(_ options: AppRuntimeOptions)
        -> DecodeRuntimeOptions {
        DecodeRuntimeOptions(
            expertCacheSlots: options.expertCacheSlots,
            expertCachePolicy: options.expertCachePolicy.rawValue,
            prefillEnabled: options.prefillEnabled,
            expertPrefetchEnabled: options.expertPrefetchEnabled,
            prefillChunkTokens: options.prefillChunkTokens,
            rdadvisePolicy: options.rdadvisePolicy.rawValue,
            modelVerification: options.modelVerification.rawValue,
            visionResidencyPolicy: options.visionResidencyPolicy.rawValue)
    }

    private static func removeLaunchJob(label: String) {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        process.arguments = ["bootout", "gui/\(getuid())/\(label)"]
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try? process.run()
        process.waitUntilExit()
    }

    private static func defaultServiceURL() -> URL {
        return Bundle.main.executableURL!
            .deletingLastPathComponent()
            .appendingPathComponent("TurboFieldfareDecodeService")
    }
}
