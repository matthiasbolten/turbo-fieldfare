import Foundation
import Synchronization
import Testing
@testable import TurboFieldfareAppCore

/// A lifecycle client that can also serve.
private final class ServingClient: AppModelLifecycleClient, AppServerControlling,
    AppInferenceMemoryReporting, @unchecked Sendable {
    let memory = Mutex<UInt64?>(nil)
    var currentInferenceMemoryBytes: UInt64? { memory.withLock { $0 } }
    let stopFailure = Mutex<AppInferenceError?>(nil)
    /// Leaves a start unanswered until it is cancelled or the test ends it.
    let startHangs = Mutex(false)
    let lifecycle = MockLifecycleInferenceClient()
    let calls = Mutex<[String]>([])
    let failure = Mutex<AppInferenceError?>(nil)
    private let observer = Mutex<(@Sendable (AppServerNotification) -> Void)?>(nil)

    let isConnected = Mutex(false)
    var isConnectedToService: Bool { isConnected.withLock { $0 } }
    /// What each start and each later change said about prefill.
    let prefill = Mutex<[Bool]>([])
    func setServerPrefill(_ isEnabled: Bool) { prefill.withLock { $0.append(isEnabled) } }

    func startServer(port: Int, queueLimit: Int, prefillEnabled: Bool)
        async throws -> AppServerEndpoint {
        prefill.withLock { $0.append(prefillEnabled) }
        calls.withLock { $0.append("start \(port) \(queueLimit)") }
        while startHangs.withLock({ $0 }) { try? await Task.sleep(for: .milliseconds(5)) }
        if let error = failure.withLock({ $0 }) { throw error }
        return AppServerEndpoint(port: port, modelID: "mock")
    }
    func stopServer() async throws {
        calls.withLock { $0.append("stop") }
        if let error = stopFailure.withLock({ $0 }) { throw error }
    }
    func observeServer(_ handler: @escaping @Sendable (AppServerNotification) -> Void) {
        observer.withLock { $0 = handler }
    }
    func notify(_ notification: AppServerNotification) { observer.withLock { $0 }?(notification) }

    func ensureLoaded(modelDirectory: URL, maxContextTokens: Int, options: AppRuntimeOptions,
                      forceLogitsHead: Bool,
                      onState: @escaping @Sendable (AppModelLoadState) -> Void) async throws {
        try await lifecycle.ensureLoaded(
            modelDirectory: modelDirectory, maxContextTokens: maxContextTokens,
            options: options, forceLogitsHead: forceLogitsHead, onState: onState)
    }
    func resetConversation(epoch: UUID) async throws {
        try await lifecycle.resetConversation(epoch: epoch)
    }
    func restoreConversation(_ lineage: AppConversationLineage, epoch: UUID,
                             options: AppRuntimeOptions, maxContextTokens: Int,
                             onPrefillProgress: @escaping @Sendable (Int, Int) -> Void)
        async throws -> Int {
        try await lifecycle.restoreConversation(
            lineage, epoch: epoch, options: options, maxContextTokens: maxContextTokens,
            onPrefillProgress: onPrefillProgress)
    }
    func unload() async { await lifecycle.unload() }
    let turnHangs = Mutex(false)
    func generate(_ request: AppGenerationRequest) -> AsyncThrowingStream<AppInferenceEvent, Error> {
        AsyncThrowingStream { continuation in
            Task {
                while turnHangs.withLock({ $0 }) { try? await Task.sleep(for: .milliseconds(5)) }
                do {
                    for try await event in lifecycle.generate(request) { continuation.yield(event) }
                    continuation.finish()
                } catch { continuation.finish(throwing: error) }
            }
        }
    }
    func cancel() {}
    func shutdownForTermination() {}
}

@MainActor
@Suite struct AppModelServerTests {
    private func makeModel(_ client: any AppInferenceClient, greedy: Bool = false,
                           hostMemoryBytes: UInt64 = 64 << 30) throws -> (AppModel, URL) {
        let directory = try makeCompleteModelInstall("server-state")
        let model = AppModel(modelDirectory: directory, client: client,
                             hostMemoryBytes: hostMemoryBytes)
        if greedy { model.temperature = 0 }
        return (model, directory)
    }

    private func wait(_ model: AppModel, _ condition: (AppModel) -> Bool,
                      sourceLocation: SourceLocation = #_sourceLocation) async {
        for _ in 0..<1_000 {
            if condition(model) { return }
            try? await Task.sleep(for: .milliseconds(5))
        }
        Issue.record("still \(model.serverState)", sourceLocation: sourceLocation)
    }

    @Test func followsTheModelAndTheSwitch() async throws {
        let client = ServingClient()
        let (model, directory) = try makeModel(client, greedy: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(model.supportsServer)
        #expect(model.serverState == .off)
        model.setServerPort(9_100)
        model.setServerQueueLimit(2)
        model.setServerEnabled(true)
        #expect(model.serverState == .waitingForModel)

        model.loadModel()
        await wait(model) { $0.serverState.endpoint != nil }
        #expect(model.serverState == .running(AppServerEndpoint(port: 9_100, modelID: "mock")))
        // HTTP requests may sample, whatever the chat does.
        #expect(client.lifecycle.ensureLoadedCalls.last?.3 == true)
        #expect(model.canRun || model.promptText.isEmpty)
        #expect(model.serverReloadNote != nil)

        // Fixed while the server is on.
        #expect(!model.canEditServerSettings)
        model.setServerPort(9_200)
        #expect(model.serverSettings.port == 9_100)

        model.setServerEnabled(false)
        await wait(model) { $0.serverState == .off }
        #expect(client.calls.withLock { $0 } == ["start 9100 2", "stop"])
        #expect(model.serverReloadNote == nil)
        // The session can sample, and greedy decoding needs less than that.
        #expect(!model.hasStaleLoadedRuntime)
        #expect(!model.canReloadModel)

        model.setServerEnabled(true)
        await wait(model) { $0.serverState.endpoint != nil }
        model.unloadModel()
        await wait(model) { $0.serverState == .waitingForModel }
    }

    /// A greedy session has no logits head, so it cannot serve before a reload.
    @Test func aModelLoadedForGreedyAsksForAReload() async throws {
        let client = ServingClient()
        let (model, directory) = try makeModel(client, greedy: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        model.loadModel()
        await wait(model) { $0.loadState.isReady }
        #expect(client.lifecycle.ensureLoadedCalls.last?.3 == false)
        model.setServerEnabled(true)
        #expect(model.serverState == .reloadRequired)
        #expect(client.calls.withLock { $0 }.isEmpty)
        #expect(model.canReloadModel)
        model.reloadModel()
        await wait(model) { $0.serverState.endpoint != nil }
        #expect(client.lifecycle.ensureLoadedCalls.last?.3 == true)
    }

    @Test func aPortInUseIsShownAndCanBeRetried() async throws {
        let client = ServingClient()
        let (model, directory) = try makeModel(client)
        defer { try? FileManager.default.removeItem(at: directory) }
        client.failure.withLock { $0 = .unknown("Port 8080 is already in use by another program.") }
        model.setServerEnabled(true)
        model.loadModel()
        await wait(model) { if case .failed = $0.serverState { true } else { false } }
        #expect(model.serverState == .failed("Port 8080 is already in use by another program."))
        #expect(model.loadState.isReady, "a server that did not start is not a failed model")
        client.failure.withLock { $0 = nil }
        model.retryServer()
        await wait(model) { $0.serverState.endpoint != nil }
    }

    @Test func activityKeepsItsOrderAndALossIsReported() async throws {
        let client = ServingClient()
        let (model, directory) = try makeModel(client)
        defer { try? FileManager.default.removeItem(at: directory) }
        model.setServerEnabled(true)
        model.loadModel()
        await wait(model) { $0.serverState.endpoint != nil }
        for queued in 0...50 {
            client.notify(.activity(AppServerActivity(isGenerating: true, queued: queued)))
        }
        await wait(model) { $0.serverActivity.queued == 50 }
        #expect(model.serverActivity == AppServerActivity(isGenerating: true, queued: 50))
        #expect(!model.isWaitingForServer, "no chat turn is waiting")

        client.notify(.connectionLost("gone"))
        await wait(model) { $0.serverState == .waitingForModel }
        #expect(!model.loadState.isReady)
        #expect(model.serverActivity == AppServerActivity())
        #expect(model.error != nil)
    }

    /// The process with the model died, not only a server that would not open.
    /// Either the notification or the failed start can be first.
    @Test(arguments: [false, true])
    func aServiceLostWhileStartingNeedsTheModelAgain(notified: Bool) async throws {
        let client = ServingClient()
        let (model, directory) = try makeModel(client)
        defer { try? FileManager.default.removeItem(at: directory) }
        client.startHangs.withLock { $0 = true }
        model.setServerEnabled(true)
        model.loadModel()
        await wait(model) { $0.serverState == .starting }
        client.failure.withLock { $0 = .connectionLost("gone") }
        if notified { client.notify(.connectionLost("gone")) }
        else { client.startHangs.withLock { $0 = false } }
        await wait(model) { $0.serverState == .waitingForModel }
        #expect(!model.loadState.isReady)
        #expect(model.error != nil)
        client.startHangs.withLock { $0 = false }
    }

    /// The service never hears of a reload the app refuses itself, so model and
    /// server go on, and the window must not say otherwise.
    @Test func aRefusedReloadLeavesTheServerRunningAndStoppable() async throws {
        let client = ServingClient()
        let (model, directory) = try makeModel(client, hostMemoryBytes: 8 << 30)
        defer { try? FileManager.default.removeItem(at: directory) }
        model.setServerEnabled(true)
        model.loadModel()
        await wait(model) { $0.serverState.endpoint != nil }
        let context = model.maxContextTokens
        model.setMaxContextTokens(262_144)
        try #require(model.canReloadModel)
        model.reloadModel()
        #expect(model.error != nil)
        #expect(model.loadState.isReady)
        #expect(model.serverState.endpoint != nil)
        #expect(client.lifecycle.ensureLoadedCallCount() == 1)
        model.setServerEnabled(false)
        await wait(model) { $0.serverState == .off }
        #expect(client.calls.withLock { $0.last } == "stop")
        model.setMaxContextTokens(context)
        #expect(!model.hasStaleLoadedRuntime)
    }

    /// Whatever the window thinks of the model: a server that was started and
    /// not seen to end is told to.
    @Test func switchingOffReachesTheServiceWithoutAReadyModel() async throws {
        let client = ServingClient()
        let (model, directory) = try makeModel(client)
        defer { try? FileManager.default.removeItem(at: directory) }
        model.setServerEnabled(true)
        model.loadModel()
        await wait(model) { $0.serverState.endpoint != nil }
        model.loadState = .failed(.modelLoadFailed("only here"))
        #expect(model.serverState == .waitingForModel)
        model.setServerEnabled(false)
        await wait(model) { $0.serverState == .off }
        #expect(client.calls.withLock { $0.last } == "stop")
    }

    /// The answer is complete, so the turn has no loss to report.
    @Test func aLossDuringATurnThatEndsWellIsNotForgotten() async throws {
        let client = ServingClient()
        let (model, directory) = try makeModel(client)
        defer { try? FileManager.default.removeItem(at: directory) }
        model.setServerEnabled(true)
        model.loadModel()
        await wait(model) { $0.serverState.endpoint != nil }
        client.turnHangs.withLock { $0 = true }
        model.promptText = "hello"
        model.send()
        client.notify(.connectionLost("gone"))
        await wait(model) { $0.pendingServiceLoss != nil }
        #expect(model.loadState.isReady)
        client.turnHangs.withLock { $0 = false }
        await wait(model) { !$0.isTurnInFlight }
        #expect(!model.loadState.isReady)
        #expect(model.serverState == .waitingForModel)
        #expect(model.error == .connectionLost("gone"))
        #expect(model.pendingServiceLoss == nil)
    }

    /// The end of a replaced connection can be reported when the next service
    /// is in use already.
    @Test func aLateLossOfAReplacedServiceLeavesTheNewModelAlone() async throws {
        let client = ServingClient()
        let (model, directory) = try makeModel(client)
        defer { try? FileManager.default.removeItem(at: directory) }
        model.setServerEnabled(true)
        model.loadModel()
        await wait(model) { $0.serverState.endpoint != nil }
        client.isConnected.withLock { $0 = true }
        client.notify(.connectionLost("the old one"))
        // In order, so the loss has been looked at once this one is seen.
        client.notify(.activity(AppServerActivity(isGenerating: true, queued: 3)))
        await wait(model) { $0.serverActivity.queued == 3 }
        #expect(model.loadState.isReady)
        #expect(model.serverState.endpoint != nil)
        #expect(model.error == nil)

        client.isConnected.withLock { $0 = false }
        client.notify(.connectionLost("this one"))
        await wait(model) { !$0.loadState.isReady }
        #expect(model.error == .connectionLost("this one"))
    }

    /// Like the chat, the server takes a changed Prefill over without a reload.
    @Test func prefillFollowsTheSettingWithoutAReload() async throws {
        let client = ServingClient()
        let (model, directory) = try makeModel(client)
        defer { try? FileManager.default.removeItem(at: directory) }
        model.runtimeOptions.prefillEnabled = false
        model.loadModel()
        await wait(model) { $0.loadState.isReady }
        model.runtimeOptions.prefillEnabled = true
        #expect(client.prefill.withLock { $0 } == [], "no server yet")
        client.startHangs.withLock { $0 = true }
        model.setServerEnabled(true)
        await wait(model) { _ in client.prefill.withLock { $0 } == [true] }
        // While it starts: said again once it runs.
        model.runtimeOptions.prefillEnabled = false
        client.startHangs.withLock { $0 = false }
        await wait(model) { $0.serverState.endpoint != nil }
        #expect(client.prefill.withLock { $0 } == [true, false])
        model.runtimeOptions.prefillEnabled = true
        model.runtimeOptions.rdadvisePolicy = .off
        #expect(client.prefill.withLock { $0 } == [true, false, true])
        #expect(client.calls.withLock { $0.count } == 1, "no restart")
        #expect(!model.hasStaleLoadedRuntime)
    }

    /// "Off" is a promise that the port is closed.
    @Test func aStopWithoutConfirmationIsALostService() async throws {
        let client = ServingClient()
        let (model, directory) = try makeModel(client)
        defer { try? FileManager.default.removeItem(at: directory) }
        model.setServerEnabled(true)
        model.loadModel()
        await wait(model) { $0.serverState.endpoint != nil }
        client.stopFailure.withLock { $0 = .connectionLost("no answer") }
        model.setServerEnabled(false)
        await wait(model) { $0.serverState == .off }
        #expect(!model.loadState.isReady)
        #expect(model.error != nil)
    }

    @Test func requestsRefreshTheMemoryFigure() async throws {
        let client = ServingClient()
        let (model, directory) = try makeModel(client)
        defer { try? FileManager.default.removeItem(at: directory) }
        model.setServerEnabled(true)
        model.loadModel()
        await wait(model) { $0.serverState.endpoint != nil }
        client.memory.withLock { $0 = 987_654 }
        client.notify(.activity(AppServerActivity(isGenerating: true, queued: 0)))
        await wait(model) { $0.liveMemoryBytes == 987_654 }
        // Switched off without a request: the server's KV cache is gone.
        client.memory.withLock { $0 = 123_456 }
        model.setServerEnabled(false)
        await wait(model) { $0.serverState == .off }
        #expect(model.liveMemoryBytes == 123_456)
        // Freed a moment later.
        client.memory.withLock { $0 = 100_000 }
        client.notify(.activity(AppServerActivity()))
        await wait(model) { $0.liveMemoryBytes == 100_000 }
        #expect(model.serverState == .off)
        client.memory.withLock { $0 = 234_567 }
        model.setServerEnabled(true)
        await wait(model) { $0.serverState.endpoint != nil }
        #expect(model.liveMemoryBytes == 234_567)
    }

    @Test func aClientThatCannotServeOffersNothing() throws {
        let (model, directory) = try makeModel(MockLifecycleInferenceClient())
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(!model.supportsServer)
    }

    @Test func settingsSurviveARelaunchAndOldFilesHaveItOff() throws {
        let settings = MacAppSettings(serverEnabled: true, serverPort: 9_300, serverQueueLimit: 7)
        let data = try JSONEncoder().encode(settings)
        #expect(try JSONDecoder().decode(MacAppSettings.self, from: data) == settings)
        var object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        for key in ["serverEnabled", "serverPort", "serverQueueLimit"] {
            #expect(object.removeValue(forKey: key) != nil)
        }
        let old = try JSONDecoder().decode(
            MacAppSettings.self, from: JSONSerialization.data(withJSONObject: object))
        #expect(!old.serverEnabled)
        #expect(old.serverPort == AppServerSettings.defaultPort)
        #expect(old.serverQueueLimit == AppServerSettings.defaultQueueLimit)
    }

    @Test func outOfRangeValuesAreRefused() throws {
        let (model, directory) = try makeModel(ServingClient())
        defer { try? FileManager.default.removeItem(at: directory) }
        model.setServerPort(80)
        model.setServerPort(70_000)
        model.setServerQueueLimit(-1)
        #expect(model.serverSettings == AppServerSettings())
    }
}
