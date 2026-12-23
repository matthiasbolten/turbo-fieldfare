import TurboFieldfareAppCore

/// The local server's sentences, apart from the views so tests can read them.
public enum ServerPresentation {
    public static func activityText(_ activity: AppServerActivity) -> String {
        let queue = activity.queued == 0 ? nil : "\(activity.queued) waiting"
        switch (activity.isGenerating, queue) {
        case (true, let queue?): return "Generating, \(queue)"
        case (true, nil): return "Generating"
        case (false, let queue?): return "Behind the chat, \(queue)"
        case (false, nil): return "Idle"
        }
    }

    public static func hudHelp(endpoint: AppServerEndpoint,
                               activity: AppServerActivity) -> String {
        "Local server at \(endpoint.baseURL): \(activityText(activity))"
    }
}
