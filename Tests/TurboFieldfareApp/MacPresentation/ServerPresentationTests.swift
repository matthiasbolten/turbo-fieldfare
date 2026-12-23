import Testing
import TurboFieldfareAppCore
import TurboFieldfareMacPresentation

@Suite struct ServerPresentationTests {
    @Test func activityNamesWhatRunsAndWhatWaits() {
        func text(_ generating: Bool, _ queued: Int) -> String {
            ServerPresentation.activityText(
                AppServerActivity(isGenerating: generating, queued: queued))
        }
        #expect(text(false, 0) == "Idle")
        #expect(text(true, 0) == "Generating")
        #expect(text(true, 2) == "Generating, 2 waiting")
        #expect(text(false, 1) == "Behind the chat, 1 waiting")
        #expect(ServerPresentation.hudHelp(
            endpoint: AppServerEndpoint(port: 8_080, modelID: "m"),
            activity: AppServerActivity())
            == "Local server at http://127.0.0.1:8080/v1: Idle")
    }
}
