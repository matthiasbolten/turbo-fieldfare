import Foundation
import Synchronization
import TurboFieldfareDecodeProtocol

public struct AppServerSettings: Equatable, Sendable {
    public static let defaultPort = 8_080
    public static let defaultQueueLimit = 4
    public static let allowedPorts = DecodeStartServerRequest.allowedPorts
    /// Same bounds as the service accepts, minus the sizes no one picks.
    public static let allowedQueueLimits = 0...16

    public var isEnabled: Bool
    public var port: Int
    public var queueLimit: Int

    public init(isEnabled: Bool = false, port: Int = defaultPort,
                queueLimit: Int = defaultQueueLimit) {
        self.isEnabled = isEnabled
        self.port = port
        self.queueLimit = queueLimit
    }
}

public enum AppServerState: Equatable, Sendable {
    case off
    /// Switched on; opens as soon as a model is loaded.
    case waitingForModel
    /// The model was loaded for greedy decoding only, which cannot serve the
    /// sampling an HTTP request may ask for.
    case reloadRequired
    case starting
    case running(AppServerEndpoint)
    case stopping
    case failed(String)

    public var endpoint: AppServerEndpoint? {
        if case .running(let endpoint) = self { return endpoint }
        return nil
    }

    public var label: String {
        switch self {
        case .off: "Off"
        case .waitingForModel: "Waiting for a loaded model"
        case .reloadRequired: "Reload the model to start"
        case .starting: "Starting"
        case .running: "Running"
        case .stopping: "Stopping"
        case .failed: "Not running"
        }
    }
}

/// Whether the user stopped the replay or turn that is running, readable off
/// the main actor.
final class RunStopFlag: Sendable {
    private let value = Mutex(false)
    var isSet: Bool {
        get { value.withLock { $0 } }
        set { value.withLock { $0 = newValue } }
    }
}

extension AppModel {
    /// False for a client that cannot serve, such as the in-process one.
    public var supportsServer: Bool { client is any AppServerControlling }

    /// The port and queue are fixed while the server is on.
    public var canEditServerSettings: Bool {
        !serverSettings.isEnabled && serverState != .stopping
    }

    /// The user's turn is waiting for an HTTP request to finish.
    public var isWaitingForServer: Bool { isTurnInFlight && serverActivity.blocksChat }

    /// Loading or unloading now would end HTTP requests.
    public var serverReloadNote: String? {
        guard serverState.endpoint != nil else { return nil }
        return "The local server is running. Reloading or unloading the model "
            + "ends its open requests. After a reload it starts again."
    }

    public func setServerEnabled(_ enabled: Bool) {
        guard serverSettings.isEnabled != enabled else { return }
        serverSettings.isEnabled = enabled
        persistSettings()
        refreshServer()
    }

    public func setServerPort(_ port: Int) {
        guard canEditServerSettings, AppServerSettings.allowedPorts.contains(port),
              serverSettings.port != port else { return }
        serverSettings.port = port
        persistSettings()
    }

    public func setServerQueueLimit(_ limit: Int) {
        guard canEditServerSettings, AppServerSettings.allowedQueueLimits.contains(limit),
              serverSettings.queueLimit != limit else { return }
        serverSettings.queueLimit = limit
        persistSettings()
    }

    /// Tries again after a failure, such as a port that was in use.
    public func retryServer() {
        guard case .failed = serverState else { return }
        refreshServer()
    }

    func observeServer() {
        guard let controller = client as? any AppServerControlling else { return }
        // One consumer, because separate tasks may arrive out of order and an
        // old state would then stay on screen.
        let (notifications, continuation) = AsyncStream.makeStream(of: AppServerNotification.self)
        controller.observeServer { continuation.yield($0) }
        Task { [weak self] in
            for await notification in notifications { self?.apply(notification) }
        }
    }

    private func apply(_ notification: AppServerNotification) {
        switch notification {
        case .activity(let activity):
            // Also while starting: the first request can be faster than the
            // answer to the start.
            switch serverState {
            case .starting, .running:
                serverActivity = activity
            default: break
            }
            // The service sends its memory along, once more after the server
            // has ended; without a chat turn nothing else would refresh the
            // figure.
            sampleMemoryWithServer()
        case .connectionLost(let reason):
            // Of a service that was replaced meanwhile: the model in use now
            // is not affected.
            if (client as? any AppServerControlling)?.isConnectedToService == true { return }
            // With no server in use, the next turn or load finds out.
            switch serverState {
            case .starting, .running, .stopping: serviceWasLost(.connectionLost(reason))
            default: break
            }
        }
    }

    /// The process with the model is gone, not only the server in it. A load
    /// that is running reports that itself, and so does a turn, unless its
    /// answer was complete already: looked at again when the send is over.
    private func serviceWasLost(_ lost: AppInferenceError) {
        guard loadState.isReady else { return }
        guard !isTurnInFlight else {
            pendingServiceLoss = lost
            return
        }
        recordLostServiceConnection(lost)
        error = lost
    }

    /// The send is over. If it reported the loss, the model is not ready any
    /// more and there is nothing to add.
    func applyPendingServiceLoss() {
        guard let lost = pendingServiceLoss else { return }
        pendingServiceLoss = nil
        serviceWasLost(lost)
    }

    /// The service ends the server by itself when the model goes; this only
    /// makes the window say so.
    func serverModelBecameUnavailable() {
        serverGeneration &+= 1
        serverActivity = AppServerActivity()
        serverState = serverSettings.isEnabled ? .waitingForModel : .off
    }

    /// Brings the server in line with the settings and the loaded model.
    func refreshServer() {
        guard let controller = client as? any AppServerControlling else { return }
        serverGeneration &+= 1
        let generation = serverGeneration
        serverActivity = AppServerActivity()
        let settings = serverSettings
        // In order: a quick off and on must not reach the service as on and off.
        let previous = serverTask
        guard settings.isEnabled else {
            guard loadState.isReady || serverMayBeOpen else { serverState = .off; return }
            serverState = .stopping
            serverTask = Task { [weak self] in
                await previous?.value
                do {
                    try await controller.stopServer()
                    self?.serverMayBeOpen = false
                } catch {
                    // The client has ended the service, and the server with it.
                    self?.serverMayBeOpen = false
                    guard let self, generation == self.serverGeneration else { return }
                    self.serviceWasLost((error as? AppInferenceError)
                        ?? .connectionLost("\(error)"))
                }
                guard let self, generation == self.serverGeneration else { return }
                self.serverState = .off
                self.sampleMemoryWithServer()
            }
            return
        }
        guard loadState.isReady else { serverState = .waitingForModel; return }
        guard loadedRuntimeKey?.forceLogitsHead == true else {
            serverState = .reloadRequired
            return
        }
        serverState = .starting
        serverTask = Task { [weak self] in
            await previous?.value
            guard let current = self?.serverGeneration, current == generation else { return }
            self?.serverMayBeOpen = true
            guard let prefillEnabled = self?.runtimeOptions.prefillEnabled else { return }
            let result: AppServerState
            do {
                result = .running(try await controller.startServer(
                    port: settings.port, queueLimit: settings.queueLimit,
                    prefillEnabled: prefillEnabled))
            } catch AppInferenceError.connectionLost(let reason) {
                guard let self, generation == self.serverGeneration else { return }
                self.serviceWasLost(.connectionLost(reason))
                guard generation == self.serverGeneration else { return }
                // A turn is running and reports the loss.
                self.serverState = .failed(
                    AppInferenceError.connectionLost(reason).diagnosticMessage)
                return
            } catch {
                result = .failed((error as? AppInferenceError)?.diagnosticMessage ?? "\(error)")
            }
            guard let self, generation == self.serverGeneration else { return }
            self.serverState = result
            self.sampleMemoryWithServer()
            // Changed while the server was starting.
            if self.runtimeOptions.prefillEnabled != prefillEnabled {
                self.serverPrefillDidChange()
            }
        }
    }

    private func sampleMemoryWithServer() {
        if loadState.isReady { sampleLiveMemory() }
    }

    /// Prefill is chosen per request, so a running server takes it over without
    /// a reload or a restart.
    func serverPrefillDidChange() {
        guard serverState.endpoint != nil else { return }
        (client as? any AppServerControlling)?
            .setServerPrefill(runtimeOptions.prefillEnabled)
    }
}
