import Testing
@testable import TurboFieldfare

/// Stop strings match on Unicode scalars, so a stop that starts or ends
/// inside one Swift `Character` is still found across deltas.
@Suite struct StreamingStopMatcherTests {
    private func run(_ deltas: [String], stops: [String]) -> (output: String, stopped: Bool) {
        var matcher = StreamingStopMatcher(stops: stops)
        var out = ""
        for delta in deltas { out += matcher.push(delta) }
        let stopped = matcher.isStopped
        out += matcher.finish()
        return (out, stopped)
    }

    @Test func flagSplitAcrossDeltasStops() {
        let result = run(["ok ", "\u{1F1E9}", "\u{1F1EA}", " more"], stops: ["\u{1F1E9}\u{1F1EA}"])
        #expect(result.stopped)
        #expect(Array(result.output.unicodeScalars) == Array("ok ".unicodeScalars))
    }

    @Test func combiningMarkAfterEmittedLetterStops() {
        let result = run(["cafe", "\u{0301} au lait"], stops: ["e\u{0301}"])
        #expect(result.stopped)
        #expect(result.output == "caf")
    }

    @Test func partialPrefixIsReleasedWhenItDiverges() {
        let result = run(["ab", "c", "d"], stops: ["cx"])
        #expect(!result.stopped)
        #expect(result.output == "abcd")
    }

    @Test func earliestOfSeveralStopsWins() {
        let result = run(["xx STOP yy END"], stops: ["END", "STOP"])
        #expect(result.stopped)
        #expect(result.output == "xx ")
    }
}
