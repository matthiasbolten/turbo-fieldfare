import Foundation
import Testing
import TurboFieldfare
@testable import TurboFieldfareAppCore

/// Reopening a Qwen conversation with pictures: the image token and the
/// two markers around each run are Qwen's own, and each image's merged grid
/// comes from the stored copy's recorded size. Missing or contradictory
/// facts refuse the replay; the transcript stays readable.
@Suite struct QwenConversationDocumentTests {
    private static func identity(_ family: ModelFamily) -> ConversationIdentity {
        ConversationIdentity(
            modelID: "Qwen/\(family.rawValue)",
            sourceSnapshotHash: "qwen",
            templateIdentity: GFTokenizer.chatTemplateIdentity(for: family),
            imageProcessingVersion: VisionImageProcessing.version)
    }

    private static let start = QwenMultimodalPromptRenderer.visionStartID
    private static let end = QwenMultimodalPromptRenderer.visionEndID
    private static let pad = QwenMultimodalPromptRenderer.imageTokenID

    private static func opened(_ records: [TranscriptRecord],
                               boundary: ConversationBoundary = ConversationBoundary(),
                               family: ModelFamily = .qwen36)
        -> ConversationOpenResult {
        ConversationOpenResult(
            meta: ConversationMeta(
                id: UUID(), title: "stored", createdAt: Date(), updatedAt: Date(),
                identity: identity(family),
                session: ConversationSessionSettings(
                    contextTokens: 8_192, expertCacheSlots: 16,
                    visionResidencyPolicy: "on-demand"),
                sampling: ConversationSampling(
                    temperature: 0.2, topKEnabled: true, topK: 64,
                    topPEnabled: true, topP: 0.95, maxNewTokens: 8_192),
                boundary: boundary),
            records: records, isReadOnly: false, droppedTornFinalLine: false)
    }

    private static func image(_ name: String, width: Int, height: Int,
                              softTokens: Int) -> ConversationImageRecord {
        ConversationImageRecord(
            id: UUID(), displayName: name,
            pixelsFile: "images/\(name).png",
            thumbnailFile: "images/\(name).thumb.jpg",
            sourceDigest: name, modelInputDigest: "digest-\(name)",
            width: width, height: height, softTokens: softTokens)
    }

    private static func run(_ count: Int) -> [Int32] {
        [start] + Array(repeating: pad, count: count) + [end]
    }

    private static func load(_ records: [TranscriptRecord],
                             boundary: ConversationBoundary = ConversationBoundary(),
                             family: ModelFamily = .qwen36)
        -> ConversationDocument {
        ConversationDocument.load(
            opened(records, boundary: boundary, family: family), directory: URL(fileURLWithPath: "/tmp/conversations/q"))
    }

    private static func userTurn(_ tokens: [Int32],
                                 _ images: [ConversationImageRecord]) -> TranscriptRecord {
        .turn(ConversationTurnRecord(role: .user, at: Date(), text: "look",
                                     images: images, tokens: tokens))
    }

    private static let reply = TranscriptRecord.turn(
        ConversationTurnRecord(role: .assistant, at: Date(), text: "ok", tokens: [9]))

    /// Two image turns, one of them with two images: every run is found
    /// between its markers and carries the grid of its recorded size
    /// (rows = height / 32, columns = width / 32).
    @Test(arguments: [ModelFamily.qwen36, .qwen4])
    func imageTurnsReplayWithTheirGrids(family: ModelFamily) throws {
        let first = [Int32(1)] + Self.run(6) + [2] + Self.run(4)
        let second = [Int32(3)] + Self.run(2)
        let document = Self.load([
            Self.userTurn(first, [Self.image("a", width: 96, height: 64, softTokens: 6),
                                  Self.image("b", width: 128, height: 32, softTokens: 4)]),
            Self.reply,
            Self.userTurn(second, [Self.image("c", width: 32, height: 64, softTokens: 2)]),
            Self.reply,
        ], family: family)
        let lineage = try document.lineage.get()
        #expect(lineage.images.map(\.tokenLowerBound) == [2, 11, first.count + 1 + 2])
        #expect(lineage.images.map(\.tokenCount) == [6, 4, 2])
        #expect(lineage.images.map(\.gridRows) == [2, 1, 2])
        #expect(lineage.images.map(\.gridColumns) == [3, 4, 1])
        for placed in lineage.images {
            let span = placed.tokenLowerBound..<(placed.tokenLowerBound + placed.tokenCount)
            #expect(span.allSatisfy { lineage.tokenIDs[$0] == Self.pad })
            #expect(lineage.tokenIDs[span.lowerBound - 1] == Self.start)
            #expect(lineage.tokenIDs[span.upperBound] == Self.end)
        }
    }

    /// The markers and rows add up to the record, but the rows are not
    /// framed by the markers, so they are not where the template put an
    /// image.
    static let unframedRuns: [[Int32]] = {
        let pads: [Int32] = Array(repeating: pad, count: 4)
        let markersFirst: [Int32] = [start, end] + pads
        let markersAfter: [Int32] = pads + [start, end]
        let split: [Int32] = [start, pad, pad, end, pad, pad]
        return [markersFirst, markersAfter, split]
    }()

    @Test(arguments: unframedRuns, [ModelFamily.qwen36, .qwen4])
    func aRunWithoutItsMarkersRefusesTheLineage(tokens: [Int32], family: ModelFamily) {
        let document = Self.load([
            Self.userTurn(tokens, [Self.image("a", width: 64, height: 64, softTokens: 4)]),
            Self.reply,
        ], family: family)
        #expect(throws: ConversationRecordError.imageSpanNotInItsTurn) {
            try document.lineage.get()
        }
        // The transcript stays readable.
        #expect(document.turns.count == 2)
    }

    /// A recorded size that does not give the recorded image tokens refuses
    /// the lineage: a side that is not a multiple of 32, too many or too few
    /// blocks, no pixels at all.
    static let unfittingSizes: [(Int, Int, Int)] = [
        (100, 64, 6), (64, 64, 6), (96, 64, 4), (0, 64, 4), (96, 0, 4),
    ]

    @Test(arguments: unfittingSizes)
    func aSizeThatDoesNotFitTheTokensRefusesTheLineage(width: Int, height: Int, tokens: Int) {
        let document = Self.load([
            Self.userTurn([1] + Self.run(tokens),
                          [Self.image("a", width: width, height: height, softTokens: tokens)]),
            Self.reply,
        ])
        #expect(throws: ConversationRecordError.imageGridMismatch) {
            try document.lineage.get()
        }
    }

    /// A missing or broken marker leaves the run without its record's
    /// frame: the counts no longer match.
    static let halfFramedRuns: [[Int32]] = {
        let pads: [Int32] = Array(repeating: pad, count: 4)
        let noStart: [Int32] = [1] + pads + [end]
        let noEnd: [Int32] = [start] + pads + [2]
        return [noStart, noEnd, pads]
    }()

    @Test(arguments: halfFramedRuns)
    func aRunMissingAMarkerRefusesTheLineage(tokens: [Int32]) {
        let document = Self.load([
            Self.userTurn(tokens, [Self.image("a", width: 64, height: 64, softTokens: 4)]),
            Self.reply,
        ])
        #expect(throws: ConversationRecordError.imageRecordMissing) {
            try document.lineage.get()
        }
    }

    /// A copy of one record in the place of another would put the same pixels
    /// into both runs.
    @Test func aRecordInAnotherOnesPlaceRefusesTheLineage() {
        let copied = Self.image("b", width: 64, height: 64, softTokens: 4)
        let document = Self.load([
            Self.userTurn([1] + Self.run(4) + [2] + Self.run(4), [copied, copied]), Self.reply,
        ])
        #expect(throws: ConversationRecordError.imageRecordMissing) {
            try document.lineage.get()
        }
    }

    /// Every run needs its record. Two runs of the same length with only
    /// one record would otherwise put that image into the first run and
    /// replay the second as ordinary tokens; with none, the image turn would
    /// replay as text.
    static let missingRecords: [[Int]] = [[1], [0], []]

    @Test(arguments: missingRecords)
    func aRunWithoutItsRecordRefusesTheLineage(kept: [Int]) {
        let records = [Self.image("a", width: 64, height: 64, softTokens: 4),
                       Self.image("b", width: 64, height: 64, softTokens: 4)]
        let document = Self.load([
            Self.userTurn([1] + Self.run(4) + [2] + Self.run(4), kept.map { records[$0] }),
            Self.reply,
        ])
        #expect(throws: ConversationRecordError.imageRecordMissing) {
            try document.lineage.get()
        }
        #expect(document.turns.count == 2)
    }

    /// The model can generate a marker or pad on its own. No visible text
    /// shows it and the live chat goes on, so the reopened chat must as well,
    /// with and without images; the same goes for one spelled out in a text
    /// message.
    @Test(arguments: [[pad], [start], [end], [start, pad]])
    func aLoneGeneratedMarkerKeepsTheChatUsable(lone: [Int32]) throws {
        let answer = TranscriptRecord.turn(ConversationTurnRecord(
            role: .assistant, at: Date(), text: "ok", tokens: [9] + lone + [8]))
        let text = Self.load([Self.userTurn([1, 2], []), answer,
                              Self.userTurn([3] + lone + [4], []), Self.reply])
        #expect(try text.lineage.get().images.isEmpty)
        let withImage = Self.load([
            Self.userTurn([1] + Self.run(4), [Self.image("a", width: 64, height: 64, softTokens: 4)]),
            answer,
        ])
        #expect(try withImage.lineage.get().images.count == 1)
    }

    private static func answer(leaving boundary: [Int32], needsReplay: Bool) -> TranscriptRecord {
        .turn(ConversationTurnRecord(
            role: .assistant, at: Date(), text: "ok", tokens: [9],
            boundary: ConversationBoundary(tokens: boundary, needsReplay: needsReplay)))
    }

    /// An answer cut off at a generated marker leaves it to the next turn,
    /// whose recorded tokens start with it. It is the answer's token and not
    /// one of that turn's images, so the chat replays with every image at
    /// its own run.
    @Test(arguments: [[pad], [start], [end]])
    func aMarkerLeftByTheLastAnswerIsNotTheNextTurnsImage(left: [Int32]) throws {
        let first = [Int32(1)] + Self.run(4)
        let second = left + [2] + Self.run(6) + [3] + Self.run(4)
        let document = Self.load([
            Self.userTurn(first, [Self.image("a", width: 64, height: 64, softTokens: 4)]),
            Self.answer(leaving: left, needsReplay: true),
            Self.userTurn(second, [Self.image("b", width: 96, height: 64, softTokens: 6),
                                   Self.image("c", width: 64, height: 64, softTokens: 4)]),
            Self.reply,
        ])
        let lineage = try document.lineage.get()
        let base = first.count + 1
        #expect(lineage.tokenIDs == first + [9] + second + [9])
        #expect(lineage.images.map(\.tokenLowerBound) == [2, base + 3, base + 12])
        for placed in lineage.images {
            let span = placed.tokenLowerBound..<(placed.tokenLowerBound + placed.tokenCount)
            #expect(span.allSatisfy { lineage.tokenIDs[$0] == Self.pad })
            #expect(lineage.tokenIDs[span.lowerBound - 1] == Self.start)
            #expect(lineage.tokenIDs[span.upperBound] == Self.end)
        }
    }

    /// Only the token the last answer really left is set aside: one that was
    /// committed, one the turn does not start with, or a second one is
    /// unaccounted for beside an image.
    @Test func onlyTheReplayedBoundaryIsSetAside() {
        let picture = Self.image("a", width: 64, height: 64, softTokens: 4)
        let cases: [(needsReplay: Bool, tokens: [Int32])] = [
            (false, [Self.pad, 2] + Self.run(4)),
            (true, [2, Self.pad] + Self.run(4)),
            (true, [Self.pad, Self.pad, 2] + Self.run(4)),
        ]
        for (needsReplay, tokens) in cases {
            let document = Self.load([
                Self.userTurn([1], []),
                Self.answer(leaving: [Self.pad], needsReplay: needsReplay),
                Self.userTurn(tokens, [picture]), Self.reply,
            ])
            #expect(throws: ConversationRecordError.imageRecordMissing) {
                try document.lineage.get()
            }
        }
    }

    /// A turn that lost its records and a marker, or whose run is broken,
    /// holds no whole run any more. It still holds more image rows than any
    /// text turn does, and must not replay as text.
    static let brokenRunsWithoutRecords: [[Int32]] = {
        let rows = QwenImageGeometry.minimumTokens
        let pads: [Int32] = Array(repeating: pad, count: rows)
        let half: [Int32] = Array(repeating: pad, count: rows / 2)
        return [[1, start] + pads + [7], [1] + pads + [end], [1] + pads + [7],
                [start] + half + [7] + half + [end]]
    }()

    @Test(arguments: brokenRunsWithoutRecords)
    func aBrokenRunWithoutItsRecordRefusesTheLineage(tokens: [Int32]) {
        let document = Self.load([Self.userTurn(tokens, []), Self.reply])
        #expect(throws: ConversationRecordError.imageRecordMissing) {
            try document.lineage.get()
        }
        #expect(document.turns.count == 2)
    }

    /// Images belong to user turns: an answer that names one, or holds a
    /// whole run, is not a transcript this app wrote.
    @Test func anAnswerHoldsNoImage() {
        let picture = Self.image("a", width: 64, height: 64, softTokens: 4)
        for images in [[picture], []] {
            let document = Self.load([
                Self.userTurn([1, 2], []),
                .turn(ConversationTurnRecord(role: .assistant, at: Date(), text: "ok",
                                             images: images, tokens: [9] + Self.run(4))),
            ])
            #expect(throws: ConversationRecordError.imageRecordMissing) {
                try document.lineage.get()
            }
        }
    }

    /// The boundary is prefilled with the next turn and has no records.
    @Test func aRunInTheBoundaryRefusesTheLineage() throws {
        let records = [Self.userTurn([1, 2], []), Self.reply]
        let damaged = Self.load(records, boundary: ConversationBoundary(
            tokens: Self.run(1), needsReplay: true))
        #expect(throws: ConversationRecordError.imageRecordMissing) {
            try damaged.lineage.get()
        }
        let usual = Self.load(records, boundary: ConversationBoundary(
            tokens: [Self.pad], needsReplay: true))
        #expect(try usual.lineage.get().boundaryTokenIDs == [Self.pad])
    }

    /// A text-only Qwen turn has no runs and no records, and replays.
    @Test func aTextTurnNeedsNoRecords() throws {
        let document = Self.load([Self.userTurn([1, 2, 3], []), Self.reply])
        let lineage = try document.lineage.get()
        #expect(lineage.images.isEmpty)
    }

    /// Gemma's image token is ordinary text in Qwen's vocabulary, so it is
    /// never taken for a Qwen image.
    @Test func gemmasImageTokenIsNotAQwenImage() {
        let gemma = MultimodalPromptRenderer.imageTokenID
        let document = Self.load([
            Self.userTurn([Self.start] + Array(repeating: gemma, count: 4) + [Self.end],
                          [Self.image("a", width: 64, height: 64, softTokens: 4)]),
            Self.reply,
        ])
        #expect(throws: ConversationRecordError.imageRecordMissing) {
            try document.lineage.get()
        }
    }

    /// The template identity alone decides the family; every other identity
    /// keeps Gemma's token, as before.
    @Test func theFamilyComesFromTheTemplateIdentity() {
        func family(_ identity: String) -> ModelFamily {
            ConversationDocument.imageFamily(for: ConversationIdentity(
                modelID: "m", sourceSnapshotHash: "s", templateIdentity: identity,
                imageProcessingVersion: VisionImageProcessing.version))
        }
        #expect(family(GFTokenizer.chatTemplateIdentity(for: .qwen36)) == .qwen36)
        #expect(family(GFTokenizer.chatTemplateIdentity(for: .qwen4)) == .qwen4)
        #expect(family(GFTokenizer.chatTemplateIdentity(for: .inkling2)) == .inkling2)
        #expect(family(GFTokenizer.chatTemplateIdentity) == .gemma4)
        #expect(family("something else") == .gemma4)
    }
}
