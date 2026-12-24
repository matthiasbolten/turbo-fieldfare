import Foundation

/// Where the local server answers.
public struct AppServerEndpoint: Equatable, Sendable {
    public var port: Int
    /// The model name API clients have to send.
    public var modelID: String

    public init(port: Int, modelID: String) {
        self.port = port
        self.modelID = modelID
    }

    public var baseURL: String { "http://127.0.0.1:\(port)/v1" }
}

/// What the local server is doing. The app's own chat is not part of it.
public struct AppServerActivity: Equatable, Sendable {
    public var isGenerating: Bool
    public var queued: Int
    /// The chat waits until the request that runs is over. Only when the two
    /// share one KV cache; otherwise they generate at the same time.
    public var blocksChat: Bool

    public init(isGenerating: Bool = false, queued: Int = 0, blocksChat: Bool = false) {
        self.isGenerating = isGenerating
        self.queued = queued
        self.blocksChat = blocksChat
    }
}

public enum AppServerNotification: Equatable, Sendable {
    case activity(AppServerActivity)
    /// The process the server ran in is gone, and the loaded model with it.
    case connectionLost(String)
}

/// A client whose loaded model can also serve HTTP requests.
public protocol AppServerControlling: AnyObject, Sendable {
    /// Opens the server on the loaded model, or throws with a reason the user
    /// can act on. Loading or unloading a model ends it.
    func startServer(port: Int, queueLimit: Int, prefillEnabled: Bool)
        async throws -> AppServerEndpoint
    /// Applies to the requests that begin after it, like the chat's own
    /// setting. Does nothing while no server is open.
    func setServerPrefill(_ isEnabled: Bool)
    /// Ends the server and the requests it is working on. Throws when nothing
    /// confirmed that it ended; the connection to the service is then closed.
    func stopServer() async throws
    /// Whether a service is connected now. A loss is reported from another
    /// thread and can arrive when the next service is already in use.
    var isConnectedToService: Bool { get }
    /// `handler` runs on any thread, in order.
    func observeServer(_ handler: @escaping @Sendable (AppServerNotification) -> Void)
}
