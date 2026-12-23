import Foundation
import TurboFieldfare

/// Why a stored conversation's records cannot be put back into a KV.
///
/// Typed rather than a string so a caller pins the case, and worded exactly as
/// the window has always worded it: these two sentences reach the user through
/// `AppInferenceError.conversationRestoreFailed`, and a conversation that was
/// refused yesterday must be refused in the same words today.
public enum ConversationRecordError: Error, Equatable, Sendable,
                                     CustomStringConvertible {
    /// A turn with no recorded IDs. Replaying the turns around it would hand
    /// the model a conversation with a hole in the middle.
    case turnWithoutTokens
    /// A stored image's placeholder run is not where the turn that cites it
    /// says. The tower's features would land on text.
    case imageSpanNotInItsTurn
    /// The recorded IDs hold a picture's placeholders that no record covers:
    /// its stored copy could not be written, or its record is gone or was
    /// replaced by a second copy of another one.
    case imageRecordMissing
    /// Qwen 3.6: a stored image's recorded size does not give the grid its
    /// recorded image tokens need, so its rows would be placed wrongly.
    case imageGridMismatch

    public var description: String {
        switch self {
        case .turnWithoutTokens:
            return "a stored turn has no recorded tokens"
        case .imageSpanNotInItsTurn:
            return "a stored image's soft tokens are not in the turn that cites it"
        case .imageRecordMissing:
            return "a stored image was never written, and its turn still cites it"
        case .imageGridMismatch:
            return "a stored image's size does not fit its recorded image tokens"
        }
    }

    /// The same fact as the row and the notice state it.
    public var continuabilityReason: ConversationContinuability.Reason {
        switch self {
        case .turnWithoutTokens: .tokenCountUnknown
        case .imageRecordMissing: .imageRecordMissing
        case .imageSpanNotInItsTurn, .imageGridMismatch: .imageRecordMismatch
        }
    }
}

/// A stored conversation as the app uses it, built by one walk over the records.
///
/// Display and replay read the same value, so they cannot disagree about which
/// turn holds which image. They used to be three separate walks — one for the
/// chat turns, one for the pairs the transcript draws, one for the lineage —
/// and two of them disagreeing is what produced a reopened turn drawn with no
/// pictures at all, and a conversation with pictures in two turns that could
/// never be continued again.
public struct ConversationDocument: Sendable {
    public let id: UUID
    public let meta: ConversationMeta
    /// Every recorded turn, with its images resolved against the conversation's
    /// own folder: paths are stored store-relative so the folder can be moved.
    public let turns: [AppChatTurn]
    /// The same turns as the exchanges the transcript draws.
    public let pairs: [(user: AppChatTurn, assistant: AppChatTurn)]
    /// The records as the inference side needs them, or why they cannot be.
    ///
    /// A failure here is a permanent property of what is on disk, which is why
    /// it travels with the document rather than being raised from a call the
    /// display path also has to make.
    public let lineage: Result<AppConversationLineage, ConversationRecordError>

    public static func load(_ opened: ConversationOpenResult,
                            directory: URL) -> ConversationDocument {
        var turns: [AppChatTurn] = []
        var pairs: [(user: AppChatTurn, assistant: AppChatTurn)] = []
        var pendingUser: AppChatTurn?
        var tokenIDs: [Int32] = []
        var images: [AppConversationReplayImage] = []
        var committedTurns = 0
        let family = Self.imageFamily(for: opened.meta.identity)
        // Where the turns that can hold pictures are in `tokenIDs`; each has
        // had its image tokens accounted for.
        var checkedTurns: [Range<Int>] = []
        // What the last answer left outside the KV. The next turn was
        // prefilled with it in front, and its recorded tokens start with it.
        var replayedBoundary: [Int32] = []
        var lastAnswerHasNoBoundary = false
        var failure: ConversationRecordError?

        for record in opened.records {
            if case .origin(let origin) = record, lastAnswerHasNoBoundary {
                // A store from before turns carried their boundary: opening it
                // moved the last answer's here, behind that answer.
                replayedBoundary = Self.replayedTokens(of: origin.boundary)
                lastAnswerHasNoBoundary = false
            }
            guard case .turn(let turn) = record else { continue }

            let chatTurn = AppChatTurn(
                id: turn.id,
                role: turn.role == .user ? .user : .assistant,
                text: turn.text,
                images: turn.images.map {
                    ChatImage.stored(storedAttachment($0, in: directory))
                },
                promptTokens: turn.promptTokens,
                cachedTokens: turn.cachedTokens,
                generatedTokens: turn.generatedTokens,
                tokenIDs: turn.tokens)
            turns.append(chatTurn)
            if chatTurn.role == .user {
                pendingUser = chatTurn
            } else if let user = pendingUser {
                pairs.append((user: user, assistant: chatTurn))
                pendingUser = nil
            }

            // The replay half of the same pass. It keeps walking after a
            // failure so the turns above are complete — the transcript is still
            // readable, and losing what the user already read helps nobody.
            guard failure == nil else { continue }
            guard turn.imageWriteFailed != true else {
                // The same refusal the projection makes, from the same fact:
                // the IDs below hold placeholder runs that no file backs.
                failure = .imageRecordMissing
                continue
            }
            guard let tokens = turn.tokens else {
                failure = .turnWithoutTokens
                continue
            }
            // Those tokens are the answer's: a marker the model generated
            // there is not one of this turn's images.
            var inherited = 0
            if turn.role == .user {
                if tokens.starts(with: replayedBoundary) { inherited = replayedBoundary.count }
                if lastAnswerHasNoBoundary, let first = tokens.first,
                   Self.isImageMarker(first, family: family) {
                    // An old answer that did not record what it left. No turn
                    // starts with an image marker of its own: the chat format
                    // comes first.
                    inherited = 1
                }
            }
            let ownTokens = Array(tokens.dropFirst(inherited))
            replayedBoundary = turn.boundary.map(Self.replayedTokens) ?? []
            lastAnswerHasNoBoundary = turn.role == .assistant && turn.boundary == nil
            guard Set(turn.images.map(\.id)).count == turn.images.count else {
                // Every attachment has an id of its own, even the same picture
                // attached twice. A repeated one is a copy in the place of
                // another picture's record, whose run would get these pixels.
                failure = .imageRecordMissing
                continue
            }
            let isQwen = family == .qwen36 || family == .qwen4
            let everyRunHasARecord = isQwen
                ? Self.qwenRunsMatchRecords(
                    role: turn.role, tokens: ownTokens, images: turn.images)
                : Self.imageTokensAreAccountedFor(turn, tokens: ownTokens, family: family)
            if !everyRunHasARecord {
                // A run with no record would replay as ordinary tokens, or
                // take another image's pixels; neither is this conversation.
                failure = .imageRecordMissing
                continue
            }
            // Located rather than stored: a recorded offset and a recorded
            // token sequence can disagree, and then the tower's features land
            // on text. The nth record belongs to the nth run of its own turn,
            // framed as the family's prompt writes it.
            let runs = turn.role == .user ? Self.imageRuns(in: ownTokens, family: family) : []
            for (indexInTurn, image) in turn.images.enumerated() {
                guard indexInTurn < runs.count, runs[indexInTurn].count == image.softTokens else {
                    failure = .imageSpanNotInItsTurn
                    break
                }
                var grid: (rows: Int, columns: Int)?
                if isQwen {
                    guard let derived = Self.qwenGrid(width: image.width, height: image.height,
                                                      softTokens: image.softTokens) else {
                        failure = .imageGridMismatch
                        break
                    }
                    grid = derived
                }
                images.append(AppConversationReplayImage(
                    tokenLowerBound: tokenIDs.count + inherited + runs[indexInTurn].lowerBound,
                    tokenCount: image.softTokens,
                    fileURL: directory.appendingPathComponent(image.pixelsFile),
                    expectedDigest: image.modelInputDigest,
                    gridRows: grid?.rows,
                    gridColumns: grid?.columns))
            }
            if turn.role == .user {
                checkedTurns.append(tokenIDs.count + inherited..<tokenIDs.count + tokens.count)
            }
            tokenIDs += tokens
            if turn.role == .user { committedTurns += 1 }
        }

        if failure == nil, Self.imageRuns(in: tokenIDs + opened.meta.boundary.tokens, family: family)
            .contains(where: { run in !checkedTurns.contains { $0.contains(run.lowerBound) } }) {
            // A run in an answer or in the boundary, which no turn's record
            // can cover.
            failure = .imageRecordMissing
        }

        let lineage: Result<AppConversationLineage, ConversationRecordError>
        if let failure {
            lineage = .failure(failure)
        } else {
            lineage = .success(AppConversationLineage(
                tokenIDs: tokenIDs, images: images,
                boundaryTokenIDs: opened.meta.boundary.tokens,
                boundaryNeedsReplay: opened.meta.boundary.needsReplay,
                committedTurns: committedTurns))
        }
        return ConversationDocument(
            id: opened.meta.id, meta: opened.meta, turns: turns, pairs: pairs,
            lineage: lineage)
    }

    private static func replayedTokens(of boundary: ConversationBoundary) -> [Int32] {
        boundary.needsReplay ? boundary.tokens : []
    }

    /// The family whose image tokens the conversation holds, told by its
    /// template identity; Gemma 4 for any other identity, as before.
    static func imageFamily(for identity: ConversationIdentity) -> ModelFamily {
        switch identity.templateIdentity {
        case GFTokenizer.chatTemplateIdentity(for: .inkling2): .inkling2
        case GFTokenizer.chatTemplateIdentity(for: .qwen36): .qwen36
        case GFTokenizer.chatTemplateIdentity(for: .qwen4): .qwen4
        default: .gemma4
        }
    }

    /// The whole image runs in `tokens`, as the family's prompt frames them.
    static func imageRuns(in tokens: [Int32], family: ModelFamily) -> [Range<Int>] {
        switch family {
        case .inkling2: InklingMultimodalPromptRenderer.imageRuns(in: tokens)
        case .qwen36, .qwen4: QwenMultimodalPromptRenderer.imageRuns(in: tokens)
        case .gemma4: MultimodalPromptRenderer.imageRuns(in: tokens)
        }
    }

    private static func isImageMarker(_ token: Int32, family: ModelFamily) -> Bool {
        switch family {
        case .inkling2:
            InklingMultimodalPromptRenderer.imageMarkers.contains { $0.id == token }
        case .qwen36, .qwen4:
            [QwenMultimodalPromptRenderer.visionStartID, QwenMultimodalPromptRenderer.imageTokenID,
             QwenMultimodalPromptRenderer.visionEndID].contains(token)
        case .gemma4:
            MultimodalPromptRenderer.imageMarkers.contains { $0.id == token }
        }
    }

    /// Whether every image token of a Gemma or Inkling turn has a source.
    ///
    /// In a user turn with records that is a record: the prompt renderer
    /// refuses a typed image token beside an image, so one more is a picture
    /// whose record is gone. Too few is left to the placement, which names
    /// that fault. In a user turn without records it is the typed message,
    /// which has to spell out every marker the turn holds; the tokens of a
    /// picture that lost its record are in no message, however few are left.
    /// An answer can hold single markers, which the model generates and no
    /// text shows, but no whole run.
    static func imageTokensAreAccountedFor(_ turn: ConversationTurnRecord, tokens: [Int32],
                                           family: ModelFamily) -> Bool {
        let markers = family == .inkling2
            ? InklingMultimodalPromptRenderer.imageMarkers
            : MultimodalPromptRenderer.imageMarkers
        guard turn.role == .user else {
            return turn.images.isEmpty && imageRuns(in: tokens, family: family).isEmpty
        }
        guard !turn.images.isEmpty else {
            return markers.allSatisfy { marker in
                let held = tokens.count { $0 == marker.id }
                return held == 0 || held <= occurrences(of: marker.text, in: turn.text)
            }
        }
        let image = family == .inkling2
            ? InklingMultimodalPromptRenderer.imageTokenID
            : MultimodalPromptRenderer.imageTokenID
        var covered = 0
        for record in turn.images {
            let (sum, overflow) = covered.addingReportingOverflow(max(0, record.softTokens))
            covered = overflow ? Int.max : sum
        }
        return tokens.count { $0 == image } <= covered
    }

    /// Compared as bytes, as the tokenizer does: a combining character after
    /// a marker is part of its last `Character`.
    private static func occurrences(of marker: String, in text: String) -> Int {
        let marker = Array(marker.utf8), text = Array(text.utf8)
        var count = 0, index = 0
        while index + marker.count <= text.count {
            if text[index] == marker[0], text[index..<index + marker.count].elementsEqual(marker) {
                count += 1
                index += marker.count
            } else {
                index += 1
            }
        }
        return count
    }

    /// Whether a Qwen turn's image runs are exactly its records.
    ///
    /// A user turn with images takes its markers from them alone (the prompt
    /// renderer refuses marker text beside an image), so every marker and row
    /// must be accounted for; the span search then pins each record to its own
    /// run in order. Any other turn has no records and must hold no whole run.
    /// It may hold a lone marker or pad: the model can generate one, which no
    /// visible text shows, and a text turn can spell one out. A user turn with
    /// as many rows as the smallest image has is not such a text: it is an
    /// image turn that lost its records and part of its run.
    static func qwenRunsMatchRecords(role: ConversationTurnRecord.Role, tokens: [Int32],
                                     images: [ConversationImageRecord]) -> Bool {
        let runs = QwenMultimodalPromptRenderer.imageRuns(in: tokens)
        func count(_ id: Int32) -> Int { tokens.count { $0 == id } }
        guard !images.isEmpty else {
            return runs.isEmpty && (role != .user
                || count(QwenMultimodalPromptRenderer.imageTokenID)
                    < QwenImageGeometry.minimumTokens)
        }
        guard role == .user else { return false }
        guard images.allSatisfy({ $0.softTokens > 0 }) else { return false }
        return count(QwenMultimodalPromptRenderer.visionStartID) == images.count
            && count(QwenMultimodalPromptRenderer.visionEndID) == images.count
            && count(QwenMultimodalPromptRenderer.imageTokenID)
                == images.reduce(0) { $0.addingReportingOverflow($1.softTokens).partialValue }
    }

    /// Qwen 3.6's merged grid from the stored copy's recorded size: one
    /// image token per 32×32 block, so both sides must be multiples of 32
    /// and the blocks must be exactly the recorded image tokens.
    static func qwenGrid(width: Int, height: Int,
                         softTokens: Int) -> (rows: Int, columns: Int)? {
        let factor = QwenImageGeometry.factor
        guard width > 0, height > 0, width % factor == 0, height % factor == 0 else {
            return nil
        }
        let rows = height / factor, columns = width / factor
        let (product, overflow) = rows.multipliedReportingOverflow(by: columns)
        guard !overflow, product == softTokens else { return nil }
        return (rows, columns)
    }

    /// The thumbnail, not the model input.
    ///
    /// The two copies exist for different readers: the PNG is the exact bytes
    /// the tower patchified and must not be resampled, while the thumbnail was
    /// written at the 720 points the transcript asks for and is lossy on
    /// purpose. `sha256` carries the source digest because that is the key the
    /// thumbnail cache uses, so a picture already on screen in the composer is
    /// not decoded a second time for the transcript.
    private static func storedAttachment(_ image: ConversationImageRecord,
                                         in directory: URL) -> StoredImage {
        let thumbnail = directory.appendingPathComponent(image.thumbnailFile)
        // The model input when the thumbnail is not there. It is the same
        // picture — 768 square, what the tower was shown — so a conversation
        // whose thumbnail was lost still shows what it was asked about rather
        // than a turn that looks like it never had an image. Reading it is a
        // read: the bytes replay needs are untouched.
        let fileURL = FileManager.default.fileExists(atPath: thumbnail.path)
            ? thumbnail
            : directory.appendingPathComponent(image.pixelsFile)
        // Display only, never a gate: this figure reaches the composer's
        // capacity arithmetic for staged pictures, and a stored one is already
        // in the conversation. A file whose size cannot be read is drawn as
        // zero bytes rather than refused, which is a decision rather than an
        // oversight.
        let bytes = (try? fileURL.resourceValues(forKeys: [.fileSizeKey]))?.fileSize
        // The conversation store owns these, and the type says so: no release
        // path that finishes a turn can be handed one.
        return StoredImage(
            id: image.id,
            fileURL: fileURL,
            displayName: image.displayName,
            encodedBytes: bytes ?? 0,
            sha256: image.sourceDigest)
    }
}

extension ConversationDocument: Equatable {
    /// Written out rather than synthesized: `pairs` is an array of tuples, which
    /// has no `Equatable` conformance to derive from.
    public static func == (lhs: ConversationDocument,
                           rhs: ConversationDocument) -> Bool {
        lhs.id == rhs.id && lhs.meta == rhs.meta && lhs.turns == rhs.turns
            && lhs.lineage == rhs.lineage
            && lhs.pairs.count == rhs.pairs.count
            && zip(lhs.pairs, rhs.pairs).allSatisfy {
                $0.user == $1.user && $0.assistant == $1.assistant
            }
    }
}
