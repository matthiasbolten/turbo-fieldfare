import Darwin
import Synchronization
import TurboFieldfare
import Foundation
import TurboFieldfareAppCore
import TurboFieldfareDecodeProtocol

enum DecodeServiceError: Error, CustomStringConvertible {
    case attachmentOutsideStore(path: String)
    case replayImageOutsideStore(path: String)

    var description: String {
        switch self {
        case .attachmentOutsideStore(let path):
            "image attachment is not a staged attachment: \(path)"
        case .replayImageOutsideStore(let path):
            "replay image is not inside the app's conversation store: \(path)"
        }
    }
}

@main enum TurboFieldfareDecodeServiceMain {
    static func main() async {
        if CommandLine.arguments.contains("--check-resources") {
            do {
                try AppBundledResources.verify()
                print("PASS decode helper resources: prompts and Metal shaders")
                Foundation.exit(0)
            } catch {
                FileHandle.standardError.write(Data("Decode helper resource check failed: \(error)\n".utf8))
                Foundation.exit(1)
            }
        }
        let appDataDirectory = argument(after: "--app-data-directory")
            .map { URL(fileURLWithPath: $0, isDirectory: true) } ?? AppDataLocation.resolve(environment: [:])
        let socketPath = argument(after: "--socket")
        let launchLabel = argument(after: "--launch-label")
        let handles: (input: FileHandle, output: FileHandle)
        do {
            handles = if let socketPath {
                try DecodeUnixSocket.listenAndAccept(path: socketPath)
            } else {
                (.standardInput, .standardOutput)
            }
        } catch {
            FileHandle.standardError.write(Data("Decode service transport failed: \(error)\n".utf8))
            Foundation.exit(1)
        }
        defer {
            if let socketPath { unlink(socketPath) }
            if let launchLabel { retireLaunchJob(launchLabel) }
        }

        DecodeUnixSocket.ignoreSIGPIPEProcessWide()
        let client = RealInferenceClient()
        let commands = DecodeCommandQueue()
        let writer = DecodeEventWriter(handles.output)
        let localServer = LocalServerHost(client: client, writer: writer)
        let chatTurns = ChatTurnCancellation()
        let loadInFlight = ServiceLoadCancellation()
        let input = Thread {
            do {
                while true {
                    let command = try DecodeFrameCodec.read(
                        DecodeServiceCommand.self, from: handles.input)
                    // Stopping a running turn is cooperative: it ends at the
                    // next token boundary and keeps what it produced, so the
                    // conversation can continue from it. Cancelling the task
                    // instead throws out of the decode loop and the turn is
                    // rewound. An HTTP request is never stopped from here.
                    switch command {
                    case .load: loadInFlight.enqueueLoad()
                    case .generate(let request): chatTurns.enqueue(request.generationID)
                    case .restoreConversation(let request): chatTurns.enqueue(request.requestID)
                    case .cancel:
                        chatTurns.cancel { client.stop() }
                        loadInFlight.cancel()
                    case .cancelGeneration(let id):
                        chatTurns.cancel(id) { client.stop() }
                    // Not queued: the command loop waits for a whole chat turn.
                    case .startHTTPServer(let request):
                        localServer.start(request)
                        continue
                    case .stopHTTPServer(let requestID):
                        localServer.stop(requestID)
                        continue
                    case .setHTTPServerPrefill(let isEnabled):
                        localServer.setPrefill(isEnabled)
                        continue
                    default: break
                    }
                    commands.append(command)
                    if case .shutdown = command { break }
                }
            } catch {
                commands.close()
            }
            // The app is gone or going. The server lives as long as it does,
            // and nothing may keep the loop waiting behind an HTTP request.
            localServer.stop(nil)
            chatTurns.cancel {}
        }
        input.name = "TurboFieldfare.DecodeService.Input"
        input.qualityOfService = .userInitiated
        input.start()

        var modelDirectory: URL?
        var loadedOptions: DecodeRuntimeOptions?
        var conversation = DecodeConversationGate()
        // A restore keeps the model for the turn it was made for. After any
        // other command that turn has had its chance, however it ended.
        var restoredLast = false
        while true {
            if !restoredLast { await localServer.coordinator.endHold() }
            guard let command = await nextCommand(commands) else { break }
            if case .restoreConversation = command { restoredLast = true }
            else { restoredLast = false }
            switch command {
            case .load(let request):
                let directory = URL(fileURLWithPath: request.modelPath)
                // The server goes first: it holds the model being replaced. Also
                // when the load is refused below, since the app then counts the
                // old model as gone.
                await localServer.modelWillChange(loading: directory)
                // Outside the `do`, because the queued load ends here even if
                // it never starts: its runtime options are parsed below and can
                // throw, and a load left counted as queued makes the next
                // generation's cancel latch onto a later load.
                defer { loadInFlight.finish() }
                // The session drops what it held before it loads, so a load
                // that then fails or is cancelled leaves nothing loaded. The
                // facts below have to say so, or the next generate passed the
                // directory and options checks, opened a writer thread and
                // failed inside the run with "model is not loaded".
                var loadStarted = false
                defer {
                    if loadStarted, modelDirectory == nil {
                        conversation.endLineage()
                        loadedOptions = nil
                    }
                }
                do {
                    let options = try appRuntimeOptions(request.runtimeOptions)
                    if let refusal = DecodeLoadAdmission.refusal(
                        maxContextTokens: request.maxContextTokens,
                        hostMemoryBytes: ContextAdmission.hostMemoryBytes,
                        environment: ProcessInfo.processInfo.environment,
                        expertCacheSlots: options.expertCacheSlots,
                        config: try ArchConfig.forModelDirectory(directory)) {
                        try? writer.write(DecodeServiceEvent(
                            kind: .failed, generationID: request.requestID, error: refusal))
                        break
                    }
                    // The session load already checks for cancellation between
                    // its stages; running it in a task is what gives the input
                    // thread something to cancel.
                    let load = Task {
                        try await client.ensureLoaded(
                            modelDirectory: directory,
                            maxContextTokens: request.maxContextTokens,
                            options: options,
                            forceLogitsHead: request.forceLogitsHead) { _ in }
                    }
                    loadInFlight.begin(load)
                    loadStarted = true
                    modelDirectory = nil
                    try await load.value
                    modelDirectory = directory
                    await localServer.modelDidLoad(loadCount: client.loadCount)
                    loadedOptions = request.runtimeOptions
                    // A load builds a new runner and a new KV, so whatever
                    // lineage was open no longer has tokens behind it.
                    conversation.endLineage()
                    let memory = AppMemorySampler().sample()
                    try writer.write(DecodeServiceEvent(
                        kind: .ready, generationID: request.requestID,
                        currentMemoryBytes: memory, peakMemoryBytes: memory))
                } catch {
                    try? writer.write(DecodeServiceEvent(
                        kind: .failed, generationID: request.requestID,
                        error: "\(error)"))
                }
            case .resetConversation(let request):
                conversation.reset(to: request.epoch)
                await client.resetConversation()
                // Not `try?`. The gate has already reset; if the app never
                // hears so it waits out the whole timeout for a reply that
                // cannot come, and then cannot tell that from a slow service.
                // Closing the stream makes it an EOF the client rebuilds from.
                do { try writer.write(DecodeServiceEvent(
                    kind: .conversationReset, generationID: request.requestID,
                    conversationTokenCount: 0,
                    conversationEpoch: request.epoch))
                } catch {
                    let message = "Decode service closing after a lost "
                        + "conversation reset: \(error)\n"
                    FileHandle.standardError.write(Data(message.utf8))
                    await localServer.modelWillChange()
                    await client.unload()
                    writer.close()
                    return
                }
            case .endConversation:
                conversation.endLineage()
                await client.resetConversation()
            case .restoreConversation(let request):
                defer { chatTurns.finish(request.requestID) }
                guard modelDirectory != nil else {
                    // Not `try?`: the app waits out the whole restore deadline
                    // for a terminal event that never lands. A lost write is an
                    // EOF the client rebuilds from, the same as below.
                    do {
                        try writer.write(DecodeServiceEvent(
                            kind: .failed, generationID: request.requestID,
                            error: "model is not loaded"))
                    } catch {
                        let message = "Decode service closing after a lost "
                            + "conversation restore refusal: \(error)\n"
                        FileHandle.standardError.write(Data(message.utf8))
                        await localServer.modelWillChange()
                        await client.unload()
                        writer.close()
                        return
                    }
                    continue
                }
                // False until the restore has the model. Stopped before that,
                // it has touched nothing.
                let hasBegun = Mutex(false)
                // The gate opens only after the KV actually holds the tokens.
                // Opening it first and failing the replay would leave the app
                // free to send turns onto a lineage that does not exist.
                do {
                    let lineage = try restoreLineage(
                        request, appDataDirectory: appDataDirectory)
                    let options = try appRuntimeOptions(request.runtimeOptions)
                    // Progress goes straight out: the writer thread belongs to a
                    // generation, and a restore has none.
                    let writeFailure = Mutex<Error?>(nil)
                    // An HTTP request ahead of it can take longer than the app
                    // waits for a silent service.
                    let waiting = Task {
                        while !Task.isCancelled {
                            try await Task.sleep(for: .seconds(15))
                            try writer.write(DecodeServiceEvent(
                                kind: .memory, generationID: request.requestID))
                        }
                    }
                    defer { waiting.cancel() }
                    let restore: @Sendable () async throws -> Int = {
                        waiting.cancel()
                        guard chatTurns.start(request.requestID, {
                            hasBegun.withLock { $0 = true }
                        }) != nil else { throw CancellationError() }
                        await localServer.chatWillUseKV()
                        let tokens = try await client.restoreConversation(
                            lineage, epoch: request.epoch, options: options,
                            maxContextTokens: request.maxContextTokens
                        ) { done, total in
                            do {
                                try writer.write(DecodeServiceEvent(
                                    kind: .prefill, generationID: request.requestID,
                                    prefillDone: done, prefillTotal: total,
                                    conversationEpoch: request.epoch))
                            } catch {
                                writeFailure.withLock { $0 = $0 ?? error }
                            }
                        }
                        // The app restores a chat in order to send a message to
                        // it. A request running in between would take the KV and
                        // make that turn replay the chat a second time.
                        await localServer.coordinator.holdForInteractive(limit: .seconds(10))
                        return tokens
                    }
                    // In a task of its own, so that a stop can end the wait.
                    let result = Mutex<Result<Int, any Error>>(.failure(CancellationError()))
                    let turn = Task {
                        do {
                            let tokens = try await localServer.coordinator.run(
                                priority: .interactive, restore)
                            result.withLock { $0 = .success(tokens) }
                        } catch {
                            result.withLock { $0 = .failure(error) }
                        }
                    }
                    chatTurns.attach(turn, to: request.requestID)
                    await turn.value
                    let tokens = try result.withLock { $0 }.get()
                    if let error = writeFailure.withLock({ $0 }) { throw error }
                    conversation.restore(to: request.epoch,
                                         committedTurns: request.committedTurns)
                    try writer.write(DecodeServiceEvent(
                        kind: .conversationRestored, generationID: request.requestID,
                        conversationTokenCount: tokens,
                        conversationEpoch: request.epoch))
                } catch {
                    let isWithdrawn = error is CancellationError && !hasBegun.withLock { $0 }
                    // The lineage that was open is gone with the KV the restore
                    // reset, and the event says so: reporting the old epoch as
                    // still open, and leaving the gate to admit its next turn,
                    // was a turn prefilled as an opening one under a transcript
                    // showing every exchange before it. A restore withdrawn
                    // while it waited leaves both as they were.
                    if !isWithdrawn { conversation.restoreFailed() }
                    // Same reasoning as the reset path: a terminal event that
                    // never lands leaves the app waiting out its whole timeout
                    // for a reply that cannot come.
                    do {
                        try writer.write(DecodeServiceEvent(
                            kind: isWithdrawn ? .cancelled : .failed,
                            generationID: request.requestID,
                            // The cause, not the sentence: the client phrases
                            // it, and forwarding the phrasing made the app show
                            // it twice.
                            error: (error as? AppInferenceError)?.diagnosticMessage
                                ?? "\(error)",
                            conversationEpoch: conversation.openEpoch))
                    } catch {
                        let message = "Decode service closing after a lost "
                            + "conversation restore: \(error)\n"
                        FileHandle.standardError.write(Data(message.utf8))
                        await localServer.modelWillChange()
                        await client.unload()
                        writer.close()
                        return
                    }
                }
            case .generate(let request):
                defer { chatTurns.finish(request.generationID) }
                guard let modelDirectory else {
                    try? writer.write(DecodeServiceEvent(
                        kind: .failed, generationID: request.generationID,
                        error: "model is not loaded"))
                    continue
                }
                // Prefill is chosen per request, not at load, so it must not be
                // part of this comparison: toggling it and pressing Generate was
                // refused as a mismatched session.
                var comparable = request.runtimeOptions
                comparable.prefillEnabled = loadedOptions?.prefillEnabled
                    ?? comparable.prefillEnabled
                comparable.prefillChunkTokens = loadedOptions?.prefillChunkTokens
                    ?? comparable.prefillChunkTokens
                guard comparable == loadedOptions else {
                    try? writer.write(DecodeServiceEvent(
                        kind: .failed, generationID: request.generationID,
                        error: "generation runtime options do not match the loaded session"))
                    continue
                }
                // Fail closed before the model is touched. The decision
                // lives in `DecodeConversationGate`, where its boundary cases
                // are tested without a socket or a model.
                let admission: DecodeConversationGate.Admission
                switch conversation.admit(request) {
                case .success(let value):
                    admission = value
                case .failure(let rejection):
                    try? writer.write(rejection.terminalEvent(
                        generationID: request.generationID,
                        conversationEpoch: conversation.openEpoch))
                    continue
                }
                let isConversationTurn: Bool
                if case .turn = admission { isConversationTurn = true }
                else { isConversationTurn = false }
                let outbox = DecodeServiceOutbox(
                    generationID: request.generationID,
                    towerBytes: { client.currentVisionTowerBytes },
                    conversationTokens: {
                        isConversationTurn ? client.currentConversationTokens : nil
                    })
                let writerFinished = DispatchSemaphore(value: 0)
                let writerThread = Thread {
                    defer { writerFinished.signal() }
                    do { try outbox.runWriter(to: writer) }
                    catch {
                        FileHandle.standardError.write(Data("IPC writer failed: \(error)\n".utf8))
                    }
                }
                writerThread.name = "TurboFieldfare.DecodeService.Writer"
                writerThread.qualityOfService = .userInitiated
                writerThread.start()

                do {
                    // The trust boundary: these paths arrive over a socket, and
                    // this process opens and hashes whatever they name. Without
                    // this, a peer could use the service to report on any file
                    // the user can read.
                    if let outside = (request.imageAttachments ?? []).first(where: {
                        !AppImageAttachmentStore.contains(URL(fileURLWithPath: $0.path))
                    }) {
                        throw DecodeServiceError.attachmentOutsideStore(
                            path: outside.path)
                    }
                    let options = try appRuntimeOptions(request.runtimeOptions)
                    let continues = isConversationTurn
                    let stream: @Sendable () async throws -> Void = {
                        await localServer.chatWillUseKV()
                        // The conversation already in the KV is what the image
                        // budget has to fit around; reserving zero admits an
                        // image that only fits an empty context.
                        let carried = await client.conversationTokenCount
                        let generation = AppGenerationRequest(
                            modelDirectory: modelDirectory, prompt: request.prompt,
                            imageAttachments: (request.imageAttachments ?? []).map {
                                StagedImage(
                                    id: $0.id,
                                    fileURL: URL(fileURLWithPath: $0.path),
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
                            runtimeOptions: options,
                            continuesConversation: continues,
                            conversationTokens: continues ? carried : 0,
                            reasoningEffort: request.reasoningEffort)
                        guard let events = chatTurns.start(request.generationID, {
                            client.generate(generation)
                        }) else { throw CancellationError() }
                        for try await event in events {
                            outbox.publish(event)
                        }
                    }
                    // If the server uses the same runner, the turn waits for an
                    // HTTP request that is running, ahead of those that are
                    // queued. In a task of its own, so that a stop can end the
                    // wait.
                    let failure = Mutex<(any Error)?>(nil)
                    let turn = Task {
                        do {
                            try await localServer.coordinator.run(
                                priority: .interactive, stream)
                        } catch {
                            failure.withLock { $0 = error }
                        }
                    }
                    chatTurns.attach(turn, to: request.generationID)
                    await turn.value
                    if let error = failure.withLock({ $0 }) {
                        if error is CancellationError {
                            // Stopped before it had the model. Ignored if the
                            // run already reported how it ended.
                            outbox.publish(.cancelled(AppDiagnostics(
                                generatedTokens: 0, stopReason: .cancelled,
                                timeToFirstTokenSeconds: nil, decodeSeconds: 0,
                                tokensPerSecond: 0, peakMemoryBytes: nil,
                                runtimeOptions: options)))
                        }
                        throw error
                    }
                    // Reached only when the stream completed. A turn that threw
                    // was rewound by the conversation (or broke its lineage), so
                    // its tokens are not in the KV and it must not advance the
                    // order the next turn has to match — the app does not count
                    // it either, and a one-sided count rejects every later turn.
                    // A turn stopped by the user does reach here: it ends at a
                    // token boundary with its partial reply committed.
                    conversation.commit(admission)
                    outbox.finish()
                } catch {
                    outbox.finish(error: error)
                }
                await withCheckedContinuation { continuation in
                    DispatchQueue.global(qos: .userInitiated).async {
                        writerFinished.wait()
                        continuation.resume()
                    }
                }
            case .cancel, .cancelGeneration, .startHTTPServer, .stopHTTPServer,
                 .setHTTPServerPrefill:
                break // the input thread's
            case .unload(let requestID):
                await localServer.modelWillChange()
                await client.unload()
                modelDirectory = nil
                loadedOptions = nil
                conversation.endLineage()
                try? writer.write(DecodeServiceEvent(
                    kind: .unloaded, generationID: requestID))
            case .shutdown:
                await localServer.modelWillChange()
                await client.unload()
                return
            }
        }
        // The app went away without a shutdown.
        await localServer.modelWillChange()
    }

    private static func nextCommand(_ commands: DecodeCommandQueue)
        async -> DecodeServiceCommand? {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(returning: commands.next())
            }
        }
    }

    /// The wire request as a lineage, with every path checked against the
    /// conversation store first.
    ///
    /// Same trust boundary as an image attachment: these paths arrive over a
    /// socket and this process opens and hashes whatever they name. Without the
    /// check a peer could use the service to read any file the user can, and
    /// the app-data root supplied at launch is the only place a stored
    /// conversation can legitimately live, even when model weights move.
    static func restoreLineage(
        _ request: DecodeRestoreConversationRequest,
        appDataDirectory: URL
    ) throws -> AppConversationLineage {
        let images = try request.images.map { image -> AppConversationReplayImage in
            let url = URL(fileURLWithPath: image.path)
            guard ConversationStoreLocation.contains(
                url, forAppDataDirectory: appDataDirectory) else {
                throw DecodeServiceError.replayImageOutsideStore(path: image.path)
            }
            return AppConversationReplayImage(
                tokenLowerBound: image.tokenLowerBound,
                tokenCount: image.tokenCount,
                fileURL: url,
                expectedDigest: image.expectedDigest,
                gridRows: image.gridRows,
                gridColumns: image.gridColumns)
        }
        return AppConversationLineage(
            tokenIDs: request.tokenIDs,
            images: images,
            boundaryTokenIDs: request.boundaryTokenIDs,
            boundaryNeedsReplay: request.boundaryNeedsReplay,
            committedTurns: request.committedTurns)
    }

    static func appRuntimeOptions(_ options: DecodeRuntimeOptions) throws
        -> AppRuntimeOptions {
        guard let cachePolicy = AppExpertCachePolicy(
            rawValue: options.expertCachePolicy) else {
            throw AppInferenceError.invalidRequest(
                "unknown expert cache policy \(options.expertCachePolicy)")
        }
        guard let rdadvisePolicy = AppRDAdvicePolicy(
            rawValue: options.rdadvisePolicy) else {
            throw AppInferenceError.invalidRequest(
                "unknown RDADVISE policy \(options.rdadvisePolicy)")
        }
        guard let modelVerification = AppModelVerification(
            rawValue: options.modelVerification) else {
            throw AppInferenceError.invalidRequest(
                "unknown model verification \(options.modelVerification)")
        }
        // An unknown policy is a request for behaviour that does not exist;
        // absent means the shipped default.
        guard let visionResidencyPolicy = VisionResidencyPolicy(
            rawValue: options.visionResidencyPolicy ?? VisionResidencyPolicy.onDemand.rawValue)
        else {
            throw AppInferenceError.invalidRequest(
                "unknown vision residency policy \(options.visionResidencyPolicy ?? "")")
        }
        let resolved = AppRuntimeOptions(
            expertCacheSlots: options.expertCacheSlots,
            expertCachePolicy: cachePolicy,
            prefillEnabled: options.prefillEnabled,
            expertPrefetchEnabled: options.expertPrefetchEnabled,
            prefillChunkTokens: options.prefillChunkTokens,
            rdadvisePolicy: rdadvisePolicy,
            modelVerification: modelVerification,
            visionResidencyPolicy: visionResidencyPolicy)
        try resolved.validate()
        return resolved
    }

    private static func argument(after name: String) -> String? {
        let arguments = CommandLine.arguments
        guard let index = arguments.firstIndex(of: name),
              arguments.indices.contains(index + 1) else { return nil }
        return arguments[index + 1]
    }

    private static func retireLaunchJob(_ label: String) {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        process.arguments = ["bootout", "gui/\(getuid())/\(label)"]
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try? process.run()
    }
}
