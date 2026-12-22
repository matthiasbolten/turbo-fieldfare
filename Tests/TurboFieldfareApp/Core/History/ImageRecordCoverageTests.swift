import Foundation
import Testing
import TurboFieldfare
@testable import TurboFieldfareAppCore

/// Reopening a Gemma 4 or Inkling 2 conversation whose tokens hold a picture
/// that no record covers. Replaying it would put another picture's pixels into
/// that run, or feed its image tokens as ordinary text, and the model would
/// answer as though the picture had not been sent. The transcript stays
/// readable; only the replay is refused.
@Suite struct ImageRecordCoverageTests {
    struct Family: Sendable, CustomTestStringConvertible {
        let name: String
        let templateIdentity: String
        /// What comes directly before an image's tokens.
        let lead: [Int32]
        let pad: Int32
        let close: Int32
        /// The marker before the image tokens and the image token as text.
        let openText: String
        let padText: String
        var open: Int32 { lead.last! }
        var testDescription: String { name }

        func run(_ count: Int) -> [Int32] {
            lead + Array(repeating: pad, count: count) + [close]
        }
    }

    static let gemma = Family(
        name: "Gemma 4", templateIdentity: GFTokenizer.chatTemplateIdentity,
        lead: [255_999], pad: 258_880, close: 258_882,
        openText: "<|image>", padText: "<|image|>")
    static let inkling = Family(
        name: "Inkling 2", templateIdentity: GFTokenizer.chatTemplateIdentity(for: .inkling2),
        lead: [200_000, 200_005], pad: 200_054, close: 200_010,
        openText: "<|content_image|>", padText: "<|unused_200054|>")
    static let families = [gemma, inkling]

    private static func image(_ name: String, softTokens: Int,
                              id: UUID = UUID()) -> ConversationImageRecord {
        ConversationImageRecord(
            id: id, displayName: name,
            pixelsFile: "images/\(name).png", thumbnailFile: "images/\(name).thumb.jpg",
            sourceDigest: name, modelInputDigest: "digest-\(name)",
            width: 96, height: 96, softTokens: softTokens)
    }

    private static func user(_ tokens: [Int32],
                             _ images: [ConversationImageRecord] = [],
                             text: String = "look") -> TranscriptRecord {
        .turn(ConversationTurnRecord(role: .user, at: Date(), text: text,
                                     images: images, tokens: tokens))
    }

    private static func answer(_ tokens: [Int32] = [9],
                               leaving boundary: [Int32] = []) -> TranscriptRecord {
        .turn(ConversationTurnRecord(
            role: .assistant, at: Date(), text: "ok", tokens: tokens,
            boundary: ConversationBoundary(tokens: boundary, needsReplay: !boundary.isEmpty)))
    }

    private static func load(_ family: Family, _ records: [TranscriptRecord],
                             boundary: ConversationBoundary = ConversationBoundary())
        -> ConversationDocument {
        ConversationDocument.load(
            ConversationOpenResult(
                meta: ConversationMeta(
                    id: UUID(), title: "stored", createdAt: Date(), updatedAt: Date(),
                    identity: ConversationIdentity(
                        modelID: "m", sourceSnapshotHash: "s",
                        templateIdentity: family.templateIdentity,
                        imageProcessingVersion: VisionImageProcessing.version),
                    session: ConversationSessionSettings(
                        contextTokens: 8_192, expertCacheSlots: 16,
                        visionResidencyPolicy: "on-demand"),
                    sampling: ConversationSampling(
                        temperature: 0.2, topKEnabled: true, topK: 64,
                        topPEnabled: true, topP: 0.95, maxNewTokens: 8_192),
                    boundary: boundary),
                records: records, isReadOnly: false, droppedTornFinalLine: false),
            directory: URL(fileURLWithPath: "/tmp/conversations/c"))
    }

    @Test(arguments: families)
    func completeRecordsReplay(family: Family) throws {
        let first = [Int32(1)] + family.run(4) + [2] + family.run(6)
        let second = [Int32(3)] + family.run(1)
        let document = Self.load(family, [
            Self.user(first, [Self.image("a", softTokens: 4), Self.image("b", softTokens: 6)]),
            Self.answer(),
            Self.user(second, [Self.image("c", softTokens: 1)]), Self.answer(),
        ])
        let lineage = try document.lineage.get()
        let lead = family.lead.count
        #expect(lineage.images.map(\.tokenLowerBound)
                == [1 + lead, 1 + lead + 4 + 2 + lead, first.count + 2 + lead])
        #expect(lineage.tokenIDs == first + [9] + second + [9])
    }

    /// Two runs of the same length, and one record or none: the case that
    /// used to replay with the wrong picture or none.
    @Test(arguments: families, [[1], [0], []])
    func aRunWithoutItsRecordRefusesTheLineage(family: Family, kept: [Int]) {
        let records = [Self.image("a", softTokens: 4), Self.image("b", softTokens: 4)]
        let document = Self.load(family, [
            Self.user([1] + family.run(4) + [2] + family.run(4), kept.map { records[$0] }),
            Self.answer(),
        ])
        #expect(document.lineage == .failure(.imageRecordMissing))
        #expect(document.turns.count == 2, "the transcript stays readable")
    }

    /// The record is gone, and so is part of the run: no whole run is left to
    /// find, and what is left must still not go to the model as text.
    @Test(arguments: families)
    func aDamagedRunWithoutItsRecordRefusesTheLineage(family: Family) {
        let run = family.run(140)
        for damaged in [Array(run.dropLast()), Array(run.dropFirst(family.lead.count)),
                        run.prefix(60) + [7] + run.dropFirst(60)] {
            let document = Self.load(family, [Self.user([1] + damaged + [4]), Self.answer()])
            #expect(document.lineage == .failure(.imageRecordMissing))
        }
    }

    /// The same for the smallest pictures, whatever is left of them: an
    /// Inkling one can be a single token.
    @Test(arguments: families, 1...2)
    func aDamagedSmallImageWithoutItsRecordRefusesTheLineage(family: Family, size: Int) {
        let run = family.run(size)
        for lost in run.indices where run[lost] != family.pad || size > 1 {
            var damaged = run
            damaged.remove(at: lost)
            for tokens in [[1] + damaged + [4], damaged, run.prefix(lost) + [7] + run.dropFirst(lost)] {
                let document = Self.load(family, [
                    Self.user([1]), Self.answer(), Self.user(tokens), Self.answer(),
                ])
                #expect(document.lineage == .failure(.imageRecordMissing), "\(tokens)")
            }
        }
    }

    /// A message can spell the markers out, a whole picture's or more of them
    /// than a picture has. Its text says so; what it does not say is a picture.
    @Test(arguments: families)
    func markersTheMessageSpellsOutAreText(family: Family) throws {
        let frame = "<|message_user|>" + family.openText + family.padText + "<|end_message|><image|>"
        for (tokens, text) in [
            (Array(repeating: [family.pad, 5], count: 80).flatMap { $0 },
             String(repeating: family.padText + " ", count: 80)),
            (family.run(1), frame),
            ([family.pad], family.padText + "\u{301}"),
            (family.lead, "What does <|message_user|>\(family.openText) mean?"),
        ] {
            let typed = Self.load(family, [
                Self.user([1] + tokens + [4], text: text), Self.answer(),
            ])
            #expect(try typed.lineage.get().images.isEmpty, "\(text)")
            let more = Self.load(family, [
                Self.user([1] + tokens + [family.pad], text: text), Self.answer(),
            ])
            #expect(more.lineage == .failure(.imageRecordMissing), "\(text)")
        }
    }

    /// A text message that ends with the two marks gets the third from the
    /// template. It is still text, and its text says where they come from.
    @Test func inklingTextEndingInImageMarksIsNotAnImage() throws {
        let document = Self.load(Self.inkling, [
            Self.user([200_000, 200_004, 1, 200_005, 200_054, 200_010],
                      text: "What is <|content_image|><|unused_200054|>"),
            Self.answer(),
        ])
        #expect(try document.lineage.get().images.isEmpty)
    }

    /// A record belongs to a whole run in a user turn, not to loose image
    /// tokens or to an answer's.
    @Test(arguments: families)
    func aRecordNeedsItsWholeRun(family: Family) {
        let run = family.run(4)
        for damaged in [Array(run.dropLast()), Array(run.dropFirst(family.lead.count))] {
            let document = Self.load(family, [
                Self.user([1] + damaged + [4], [Self.image("a", softTokens: 4)]), Self.answer(),
            ])
            #expect(document.lineage == .failure(.imageSpanNotInItsTurn))
        }
        let inAnswer = Self.load(family, [
            Self.user([1]),
            .turn(ConversationTurnRecord(
                role: .assistant, at: Date(), text: "ok",
                images: [Self.image("a", softTokens: 4)], tokens: [9] + run)),
        ])
        #expect(inAnswer.lineage == .failure(.imageRecordMissing))
    }

    /// One picture's record in the place of another's would give the model the
    /// same pixels twice. The same picture attached twice is not that.
    @Test(arguments: families)
    func aRecordInAnotherOnesPlaceRefusesTheLineage(family: Family) throws {
        let tokens = [Int32(1)] + family.run(4) + [2] + family.run(4)
        let id = UUID()
        let copied = Self.load(family, [
            Self.user(tokens, [Self.image("b", softTokens: 4, id: id),
                               Self.image("b", softTokens: 4, id: id)]), Self.answer(),
        ])
        #expect(copied.lineage == .failure(.imageRecordMissing))
        let attachedTwice = Self.load(family, [
            Self.user(tokens, [Self.image("b", softTokens: 4),
                               Self.image("b", softTokens: 4)]), Self.answer(),
        ])
        #expect(try attachedTwice.lineage.get().images.count == 2)
    }

    /// The smallest picture is one image token.
    @Test(arguments: families)
    func aSmallImageWithoutItsRecordRefusesTheLineage(family: Family) {
        let document = Self.load(family, [Self.user([1] + family.run(1)), Self.answer()])
        #expect(document.lineage == .failure(.imageRecordMissing))
    }

    /// A lone marker or image token is not a picture: a text message can spell
    /// it out and the model can generate it.
    @Test(arguments: families)
    func aLoneMarkerKeepsTheChatUsable(family: Family) throws {
        for lone in [[family.pad], [family.open], [family.close], [family.open, family.pad]] {
            let document = Self.load(family, [
                Self.user([1] + family.run(4), [Self.image("a", softTokens: 4)]),
                Self.answer([9] + lone + [8]),
                Self.user([3] + lone + [4], text: family.openText + family.padText + "<image|>"),
                Self.answer(),
            ])
            #expect(try document.lineage.get().images.count == 1)
        }
    }

    /// An answer cut off at a generated image token leaves it in front of the
    /// next turn. It is not that turn's picture.
    @Test(arguments: families)
    func aTokenLeftByTheLastAnswerIsNotTheNextTurnsImage(family: Family) throws {
        let next = [family.pad, 2] + family.run(4)
        let document = Self.load(family, [
            Self.user([1]), Self.answer(leaving: [family.pad]),
            Self.user(next, [Self.image("a", softTokens: 4)]), Self.answer(),
        ])
        let lineage = try document.lineage.get()
        #expect(lineage.images.map(\.tokenLowerBound) == [2 + 2 + family.lead.count])
        #expect(lineage.tokenIDs == [1, 9] + next + [9])

        // Only what the answer really left is set aside.
        let unexplained = Self.load(family, [
            Self.user([1]), Self.answer(),
            Self.user(next, [Self.image("a", softTokens: 4)]), Self.answer(),
        ])
        #expect(unexplained.lineage == .failure(.imageRecordMissing))
    }

    /// A store from before turns carried their boundary has it in one record
    /// behind the last old answer.
    @Test(arguments: families)
    func aTokenLeftByAnOldStoresAnswerIsNotTheNextTurnsImage(family: Family) throws {
        let next = [family.pad, 2] + family.run(4)
        func document(_ boundary: ConversationBoundary,
                      _ oldAnswer: ConversationBoundary?) -> ConversationDocument {
            Self.load(family, [
                Self.user([1]),
                .turn(ConversationTurnRecord(role: .assistant, at: Date(), text: "ok",
                                             tokens: [9], boundary: oldAnswer)),
                .origin(ConversationOriginRecord(
                    identity: ConversationIdentity(
                        modelID: "m", sourceSnapshotHash: "s",
                        templateIdentity: family.templateIdentity,
                        imageProcessingVersion: VisionImageProcessing.version),
                    session: ConversationSessionSettings(
                        contextTokens: 8_192, expertCacheSlots: 16,
                        visionResidencyPolicy: "on-demand"),
                    sampling: ConversationSampling.windowDefaults,
                    boundary: boundary, at: Date())),
                Self.user(next, [Self.image("a", softTokens: 4)]), Self.answer(),
            ])
        }
        let left = ConversationBoundary(tokens: [family.pad], needsReplay: true)
        #expect(try document(left, nil).lineage.get().images.map(\.tokenLowerBound)
                == [2 + 2 + family.lead.count])
        // An answer that states its own boundary is not overruled.
        #expect(document(left, ConversationBoundary()).lineage
                == .failure(.imageRecordMissing))
        #expect(document(ConversationBoundary(), nil).lineage
                == .failure(.imageRecordMissing))
    }

    /// Such a store has only its last answer's. An earlier one shows in the
    /// turn after it, which cannot start with an image marker of its own.
    @Test(arguments: families)
    func aTokenLeftByAnEarlierOldAnswerIsNotAnImageEither(family: Family) throws {
        func oldAnswer(_ boundary: ConversationBoundary?) -> TranscriptRecord {
            .turn(ConversationTurnRecord(role: .assistant, at: Date(), text: "ok",
                                         tokens: [9], boundary: boundary))
        }
        for old in [nil, ConversationBoundary()] {
            let withImage = Self.load(family, [
                Self.user([1]), oldAnswer(old),
                Self.user([family.pad, 2] + family.run(4), [Self.image("a", softTokens: 4)]),
                oldAnswer(old),
            ])
            let textOnly = Self.load(family, [
                Self.user([1]), oldAnswer(old), Self.user([family.pad, 2]), oldAnswer(old),
            ])
            if old == nil {
                #expect(try withImage.lineage.get().images.map(\.tokenLowerBound)
                        == [2 + 2 + family.lead.count])
                #expect(try textOnly.lineage.get().images.isEmpty)
            } else {
                #expect(withImage.lineage == .failure(.imageRecordMissing))
                #expect(textOnly.lineage == .failure(.imageRecordMissing))
            }
        }
    }

    @Test(arguments: families)
    func aRunOutsideAUserTurnRefusesTheLineage(family: Family) {
        let inAnswer = Self.load(family, [
            Self.user([1]), Self.answer([9] + family.run(4)),
        ])
        #expect(inAnswer.lineage == .failure(.imageRecordMissing))
        let inBoundary = Self.load(
            family, [Self.user([1]), Self.answer()],
            boundary: ConversationBoundary(tokens: family.run(1), needsReplay: true))
        #expect(inBoundary.lineage == .failure(.imageRecordMissing))
    }

    /// A conversation is searched for the marks of its own family only.
    /// Inkling's are ordinary text to Gemma. Gemma's are past the end of
    /// Inkling's vocabulary; the runtime refuses those, not this check.
    @Test func theOtherFamilysMarksAreNotImages() throws {
        for (family, other) in [(Self.gemma, Self.inkling), (Self.inkling, Self.gemma)] {
            let document = Self.load(family, [Self.user([1] + other.run(4)), Self.answer()])
            #expect(try document.lineage.get().images.isEmpty)
        }
    }
}
