import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// The checks a stored Qwen 3.6 image passes before and after its copy is
/// encoded on restore: a grid that fits the span, one whole marker run, and
/// features with the recorded count and grid. Anything missing or
/// contradictory refuses the replay before the KV is touched.
@Suite struct QwenReplayImageTests {
    private static let start = QwenMultimodalPromptRenderer.visionStartID
    private static let end = QwenMultimodalPromptRenderer.visionEndID
    private static let pad = QwenMultimodalPromptRenderer.imageTokenID

    /// [1, 2, start, pad × 6, end, 3]: the image is at 3..<9.
    private static let tokens: [Int32] = [1, 2, start] + Array(repeating: pad, count: 6) + [end, 3]

    private static func image(_ range: Range<Int> = 3..<9,
                              grid: VisionImageGrid? = VisionImageGrid(rows: 2, columns: 3))
        -> MultimodalReplayImage {
        MultimodalReplayImage(tokenRange: range, pixelsURL: URL(fileURLWithPath: "/tmp/q.png"),
                              expectedDigest: "d", grid: grid)
    }

    private static func refuses(_ body: () throws -> Void) -> Bool {
        do {
            try body()
            return false
        } catch MultimodalConversationError.invalidReplayImage {
            return true
        } catch {
            return false
        }
    }

    @Test func aWholeRunWithItsGridPasses() throws {
        try MultimodalConversation.checkReplaySpan(Self.image(), tokenIDs: Self.tokens,
                                                   layout: .qwen36)
    }

    /// No grid, a grid of another size, or an empty side.
    @Test(arguments: [nil, VisionImageGrid(rows: 2, columns: 2),
                      VisionImageGrid(rows: 0, columns: 6), VisionImageGrid(rows: 6, columns: 0)])
    func aGridThatDoesNotFitIsRefused(grid: VisionImageGrid?) {
        #expect(Self.refuses {
            try MultimodalConversation.checkReplaySpan(Self.image(grid: grid),
                                                       tokenIDs: Self.tokens, layout: .qwen36)
        })
    }

    /// The span must be exactly the pads between the two markers.
    @Test(arguments: [2..<9, 3..<8, 4..<10, 0..<6])
    func aSpanThatIsNotTheMarkerRunIsRefused(range: Range<Int>) {
        let grid = VisionImageGrid(rows: 1, columns: range.count)
        #expect(Self.refuses {
            try MultimodalConversation.checkReplaySpan(Self.image(range, grid: grid),
                                                       tokenIDs: Self.tokens, layout: .qwen36)
        })
    }

    @Test func aMissingMarkerIsRefused() {
        var noStart = Self.tokens
        noStart[2] = 7
        var noEnd = Self.tokens
        noEnd[9] = 7
        var textInside = Self.tokens
        textInside[5] = 7
        for ids in [noStart, noEnd, textInside] {
            #expect(Self.refuses {
                try MultimodalConversation.checkReplaySpan(Self.image(), tokenIDs: ids,
                                                           layout: .qwen36)
            })
        }
    }

    /// Gemma and Inkling records carry no grid; one that does is refused,
    /// and their spans are not held to Qwen's markers.
    @Test func otherFamiliesTakeNoGrid() throws {
        for layout in [VisionFeatureLayout.gemma4, .inkling2] {
            #expect(Self.refuses {
                try MultimodalConversation.checkReplaySpan(Self.image(), tokenIDs: Self.tokens,
                                                           layout: layout)
            })
            try MultimodalConversation.checkReplaySpan(
                Self.image(0..<4, grid: nil), tokenIDs: Self.tokens, layout: layout)
        }
    }

    private static func lineage(_ ids: [Int32], _ images: [MultimodalReplayImage])
        -> MultimodalConversationLineage {
        MultimodalConversationLineage(tokenIDs: ids, images: images)
    }

    /// Every run needs its record: missing first, last or all records refuse
    /// the replay.
    @Test func everyRunNeedsItsRecord() throws {
        let two = Self.tokens + [Self.start] + Array(repeating: Self.pad, count: 6) + [Self.end]
        let first = Self.image(3..<9)
        let second = Self.image(12..<18)
        try MultimodalConversation.checkQwenImageRunsRecorded(Self.lineage(two, [first, second]))
        for kept in [[first], [second], []] {
            #expect(Self.refuses {
                try MultimodalConversation.checkQwenImageRunsRecorded(Self.lineage(two, kept))
            })
        }
        // The right number of records, but one names another place.
        #expect(Self.refuses {
            try MultimodalConversation.checkQwenImageRunsRecorded(
                Self.lineage(two, [first, Self.image(11..<17)]))
        })
        try MultimodalConversation.checkQwenImageRunsRecorded(Self.lineage([1, 2, 3], []))
    }

    /// The model can generate a marker or pad on its own, and the live
    /// conversation goes on with it; the replay of that conversation does too.
    @Test func aLoneMarkerIsNotAnImage() throws {
        for lone in [[Self.pad], [Self.start], [Self.end], [Self.start, Self.end],
                     [Self.start, Self.pad], [Self.pad, Self.end], [Self.start, Self.pad, 7, Self.end]] {
            try MultimodalConversation.checkQwenImageRunsRecorded(Self.lineage([1] + lone + [2], []))
            try MultimodalConversation.checkQwenImageRunsRecorded(
                Self.lineage(Self.tokens + lone + [2], [Self.image()]))
        }
    }

    /// The boundary is prefilled ahead of the next turn, so a run in it, or
    /// one that only closes in it, is an image without a record.
    @Test func aRunInTheBoundaryIsRefused() throws {
        func check(_ ids: [Int32], _ boundary: [Int32]) throws {
            try MultimodalConversation.checkQwenImageRunsRecorded(MultimodalConversationLineage(
                tokenIDs: ids, images: [], uncommittedBoundary: boundary, boundaryNeedsReplay: true))
        }
        #expect(Self.refuses { try check([1, 2], [Self.start, Self.pad, Self.end]) })
        #expect(Self.refuses { try check([1, Self.start, Self.pad], [Self.end]) })
        try check([1, 2], [Self.pad])
        try check([1, 2], [9])
    }

    @Test func wholeRunsAreFoundWithTheirRows() {
        let s = Self.start, e = Self.end, p = Self.pad
        let runs = QwenMultimodalPromptRenderer.imageRuns(in:)
        #expect(runs([]) == [])
        #expect(runs([s, p, p, e, 1, s, p, e]) == [1..<3, 6..<7])
        // A start marker inside a broken run opens the next one.
        #expect(runs([s, p, s, p, e]) == [3..<4])
        #expect(runs([s, s, p, e, e]) == [2..<3])
        #expect(runs([p, p, e, s, e, s, p]) == [])
    }

    private static func features(count: Int, grid: VisionImageGrid?) throws -> VisionFeatures {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let buffer = try #require(device.makeBuffer(length: max(1, count) * 2048 * 4,
                                                    options: .storageModeShared))
        return VisionFeatures(buffer: buffer, tokenCount: count, hiddenSize: 2048,
                              gpuNanoseconds: 0, scratchBytes: 0, attentionVariant: nil,
                              projectorPath: nil, expertResidencyTransition: nil,
                              preprocessing: nil, layout: .qwen36, grid: grid)
    }

    /// The digest binds the pixels, not their shape: a copy of the same
    /// bytes read as 3×2 instead of 2×3 encodes to the right count and the
    /// wrong grid, and is refused.
    @Test func featuresMustHaveTheRecordedCountAndGrid() throws {
        let recorded = Self.image()
        try MultimodalConversation.checkReplayFeatures(
            Self.features(count: 6, grid: VisionImageGrid(rows: 2, columns: 3)), of: recorded)
        let transposed = try Self.features(count: 6, grid: VisionImageGrid(rows: 3, columns: 2))
        #expect(Self.refuses { try MultimodalConversation.checkReplayFeatures(transposed, of: recorded) })
        let shorter = try Self.features(count: 4, grid: VisionImageGrid(rows: 2, columns: 2))
        #expect(Self.refuses { try MultimodalConversation.checkReplayFeatures(shorter, of: recorded) })
        let gridless = try Self.features(count: 6, grid: nil)
        #expect(Self.refuses { try MultimodalConversation.checkReplayFeatures(gridless, of: recorded) })
    }
}
