import Foundation

/// Withholds streamed text that could still become a stop string and stops
/// at the earliest match. Matching works on Unicode scalars, not graphemes:
/// a stop string may begin or end inside what Swift considers one
/// `Character` (a flag's regional indicators arriving in separate deltas,
/// a combining mark after an emitted letter).
public struct StreamingStopMatcher: Sendable {
    private let stops: [[Unicode.Scalar]]
    private var pending: [Unicode.Scalar] = []
    public private(set) var isStopped = false

    public init(stops: [String]) {
        self.stops = stops.filter { !$0.isEmpty }.map { Array($0.unicodeScalars) }
    }

    public mutating func push(_ text: String) -> String {
        guard !isStopped else { return "" }
        pending.append(contentsOf: text.unicodeScalars)
        if let match = earliestMatch() {
            let output = Self.string(pending[..<match])
            pending = []
            isStopped = true
            return output
        }
        let boundary = pending.count - longestPossibleSuffix()
        let output = Self.string(pending[..<boundary])
        pending.removeFirst(boundary)
        return output
    }

    public mutating func finish() -> String {
        guard !isStopped else { return "" }
        defer { pending = [] }
        return Self.string(pending[...])
    }

    private func earliestMatch() -> Int? {
        guard !stops.isEmpty, !pending.isEmpty else { return nil }
        for start in pending.indices {
            for stop in stops where pending.count - start >= stop.count
                && pending[start..<(start + stop.count)].elementsEqual(stop) {
                return start
            }
        }
        return nil
    }

    private func longestPossibleSuffix() -> Int {
        var best = 0
        for stop in stops {
            let maximum = min(pending.count, stop.count - 1)
            for length in stride(from: maximum, through: 1, by: -1)
            where pending.suffix(length).elementsEqual(stop.prefix(length)) {
                best = max(best, length)
                break
            }
        }
        return best
    }

    private static func string(_ scalars: ArraySlice<Unicode.Scalar>) -> String {
        var view = String.UnicodeScalarView()
        view.append(contentsOf: scalars)
        return String(view)
    }
}
