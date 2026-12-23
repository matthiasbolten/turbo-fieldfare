import Foundation
import TurboFieldfare

public enum ServerPromptCacheMode: String, Sendable, Equatable {
    case off
    case singlePrefix = "single-prefix"
}

struct ServerPromptCacheDomain: Sendable, Equatable {
    let modelID: String
    let sourceSnapshotHash: String?
    let runtimeProfileHash: String
    let maximumContext: Int
    let kvStorage: String
    let fp16RingEnabled: Bool
    let templateSHA256: String
}

struct CachedAssistantTurn: Sendable, Equatable {
    let message: GFTokenizer.Message
    let rawStopReason: StopReason
}

struct ServerPromptCacheEntry: Sendable, Equatable {
    let domain: ServerPromptCacheDomain
    let inputMessages: [GFTokenizer.Message]
    /// Per-message image content hashes for `inputMessages`. Plain message
    /// equality cannot see images - image parts contribute nothing to a
    /// message's flattened text - so two prompts differing only in their image
    /// would compare equal without this.
    let inputImageIdentities: [[String]]
    let tools: [GFTokenizer.FunctionDefinition]
    let assistantTurn: CachedAssistantTurn
    let kvBackedTokenIDs: [Int32]
    let uncommittedBoundaryTokenIDs: [Int32]
    let kvPosition: Int
    /// False when only the prompt snapshot can be reused: the generated turn
    /// ended in a way the KV paths cannot continue from.
    var kvReusable = true
    /// The producer state at the end of the prompt, for models whose KV holds
    /// sections a re-rendered history leaves out or writes differently
    /// (the thinking of Inkling and Qwen4).
    var promptSnapshot: RawPromptSnapshot?
}

/// Why a prefix could not be reused. Carried so a miss is diagnosable rather
/// than indistinguishable from every other miss: a bridge that fails to render
/// is a defect worth seeing, and a history that simply diverged is not.
enum ServerPromptCacheMissReason: String, Sendable, Equatable, CaseIterable {
    case noEntry = "no-entry"
    case domainChanged = "domain-changed"
    case toolsChanged = "tools-changed"
    case unusableEntry = "unusable-entry"
    case historyDiverged = "history-diverged"
    case unsupportedContinuation = "unsupported-continuation"
    case boundaryMismatch = "boundary-mismatch"
    case bridgeRenderFailed = "bridge-render-failed"
    case missingImageIdentity = "missing-image-identity"
    case imagesDiverged = "images-diverged"
    case continuationBridgeUnavailable = "continuation-bridge-unavailable"
    /// The KV holds tokens a fresh render leaves out, and with them the new
    /// turn no longer fits; the fresh render may.
    case continuationExceedsContext = "continuation-exceeds-context"
}

enum ServerPromptCachePublishRejection: String, Sendable, Equatable, CaseIterable {
    case invalidKVPosition = "invalid-kv-position"
    case emptyKV = "empty-kv"
    case invalidBoundaryCount = "invalid-boundary-count"
    case stopStringFiltered = "stop-string-filtered"
    case unsupportedStopReason = "unsupported-stop-reason"
    case missingImageIdentity = "missing-image-identity"
}

enum ServerPromptCachePublishResult: Sendable, Equatable {
    case published
    case rejected(ServerPromptCachePublishRejection)
}

enum ServerPromptCacheMatch: Sendable, Equatable {
    case miss(ServerPromptCacheMissReason)
    case hit(effectivePromptIDs: [Int32], cachedPromptTokens: Int)
    /// The history and its images match, but the new turn carries its own
    /// image, so the effective prompt can only be produced by rendering. The
    /// caller renders just that turn as a continuation on the cached tokens;
    /// history is never re-rendered, because the KV holds tokens the model
    /// generated and a fresh render re-tokenises that assistant text.
    case renderThenResume(cachedPromptTokens: Int)
    /// The new prompt continues the previous request's prompt, and its images
    /// there are the same: return the producer to the end of that prompt and
    /// prefill the rest, the canonical assistant turn included.
    case restore(effectivePromptIDs: [Int32], snapshot: RawPromptSnapshot)

    static let miss: ServerPromptCacheMatch = .miss(.noEntry)

    /// A hit whose prompt does not fit the context is a miss: the KV can be
    /// longer than a fresh render of the same history, which was admitted.
    func fitting(maxContext: Int) -> ServerPromptCacheMatch {
        if case .hit(let effective, _) = self, effective.count >= maxContext {
            return .miss(.continuationExceedsContext)
        }
        return self
    }

    var missReason: ServerPromptCacheMissReason? {
        if case .miss(let reason) = self { return reason }
        return nil
    }
}

struct ServerPromptCache: Sendable {
    private(set) var entry: ServerPromptCacheEntry?

    var kvBackedTokenIDs: [Int32]? { entry?.kvBackedTokenIDs }
    var inputMessageCount: Int? { entry?.inputMessages.count }

    mutating func invalidate() {
        entry = nil
    }

    /// Per-message image identity, or nil when a multimodal request did not
    /// carry one entry per message. Nil is fail-closed: without identity an
    /// image-bearing prompt would be indistinguishable from one carrying a
    /// different image, so it must neither publish nor match.
    static func identities(for request: ValidatedChatRequest) -> [[String]]? {
        let count = request.messages.count
        if request.multimodalMessages == nil, request.imageIdentities.isEmpty {
            return Array(repeating: [], count: count)
        }
        guard request.imageIdentities.count == count else { return nil }
        return request.imageIdentities
    }

    @discardableResult
    mutating func publish(
        domain: ServerPromptCacheDomain,
        request: ValidatedChatRequest,
        content: String,
        calls: [ParsedToolCall],
        result: RawDecodeResult,
        stopStringFiltered: Bool = false
    ) -> ServerPromptCachePublishResult {
        // First-failure order is diagnostic policy. The old prefix must also
        // go: its KV no longer belongs to us after this generation.
        entry = nil
        guard result.kvPosition == result.kvBackedTokenIDs.count else {
            return .rejected(.invalidKVPosition)
        }
        guard !result.kvBackedTokenIDs.isEmpty else { return .rejected(.emptyKV) }
        guard result.uncommittedBoundaryTokenIDs.count == 1 else {
            return .rejected(.invalidBoundaryCount)
        }
        // How the turn ended matters only to the KV paths. The state at the
        // end of the prompt was saved before the first generated token, so a
        // snapshot stays reusable whatever followed it.
        var kvRejection: ServerPromptCachePublishRejection?
        if stopStringFiltered {
            kvRejection = .stopStringFiltered
        } else if !(result.reason == .endOfTurn || result.reason == .toolCalls
                    || result.reason == .maxTokens) {
            kvRejection = .unsupportedStopReason
        }
        if let kvRejection, result.promptSnapshot == nil { return .rejected(kvRejection) }
        let historicalCalls = calls.map {
            GFTokenizer.HistoricalToolCall(
                id: $0.id,
                name: $0.name,
                arguments: $0.arguments,
                argumentsJSON: $0.argumentsJSON)
        }
        let assistant = GFTokenizer.Message(
            role: .assistant,
            content: calls.isEmpty ? content : nil,
            toolCalls: historicalCalls)
        guard let identities = Self.identities(for: request) else {
            return .rejected(.missingImageIdentity)
        }
        entry = ServerPromptCacheEntry(
            domain: domain,
            inputMessages: request.messages,
            inputImageIdentities: identities,
            tools: request.tools,
            assistantTurn: CachedAssistantTurn(
                message: assistant,
                rawStopReason: result.reason),
            kvBackedTokenIDs: result.kvBackedTokenIDs,
            uncommittedBoundaryTokenIDs: result.uncommittedBoundaryTokenIDs,
            kvPosition: result.kvPosition,
            kvReusable: kvRejection == nil,
            promptSnapshot: result.promptSnapshot)
        return .published
    }

    /// The image prompts of Inkling and Qwen4, whose KV holds generated
    /// thinking that a client may not send back. The KV is reused only when the
    /// rendered ids, with every image expanded to its token run, start with
    /// the whole KV, and every image inside that prefix is the image the KV
    /// was built from, by content hash in prompt order. Equal ids alone do not
    /// suffice: images of the same size expand to the same run. Failing that, the same test runs
    /// against the previous request's prompt and its snapshot.
    func matchImagePrefix(
        domain: ServerPromptCacheDomain,
        request: ValidatedChatRequest,
        promptIDs: [Int32],
        imageRanges: [Range<Int>]
    ) -> ServerPromptCacheMatch {
        guard let entry else { return .miss(.noEntry) }
        guard entry.domain == domain else { return .miss(.domainChanged) }
        guard entry.tools == request.tools else { return .miss(.toolsChanged) }
        guard let requestIdentities = Self.identities(for: request) else {
            return .miss(.missingImageIdentity)
        }
        let requestImages = requestIdentities.flatMap { $0 }
        let entryImages = entry.inputImageIdentities.flatMap { $0 }
        guard requestImages.count == imageRanges.count else { return .miss(.imagesDiverged) }
        /// The images before `cached` lie wholly inside it and are the
        /// entry's, in order.
        func imagesMatch(before cached: Int) -> Bool {
            let cachedImages = imageRanges.filter { $0.lowerBound < cached }
            return cachedImages.allSatisfy { $0.upperBound <= cached }
                && entryImages.count == cachedImages.count
                && requestImages.prefix(cachedImages.count).elementsEqual(entryImages)
        }

        var reason = ServerPromptCacheMissReason.unusableEntry
        if entry.kvReusable,
           entry.kvPosition == entry.kvBackedTokenIDs.count,
           entry.kvPosition > 0,
           entry.uncommittedBoundaryTokenIDs.count == 1 {
            let cached = entry.kvPosition
            if promptIDs.count > cached,
               promptIDs.prefix(cached).elementsEqual(entry.kvBackedTokenIDs) {
                guard imagesMatch(before: cached) else { return .miss(.imagesDiverged) }
                return .hit(effectivePromptIDs: promptIDs, cachedPromptTokens: cached)
            }
            reason = .historyDiverged
        }
        if let snapshot = entry.promptSnapshot {
            let cached = snapshot.state.position
            guard promptIDs.count > cached,
                  promptIDs.prefix(cached).elementsEqual(snapshot.promptTokenIDs) else {
                return .miss(.historyDiverged)
            }
            guard imagesMatch(before: cached) else { return .miss(.imagesDiverged) }
            return .restore(effectivePromptIDs: promptIDs, snapshot: snapshot)
        }
        return .miss(reason)
    }

    /// `renderedPromptIDs` is nil for multimodal requests, where the rendered
    /// ids cannot establish identity: image placeholder tokens are the same
    /// token repeated whichever image they stand for.
    func match(
        domain: ServerPromptCacheDomain,
        request: ValidatedChatRequest,
        renderedPromptIDs: [Int32]?,
        tokenizer: GFTokenizer
    ) -> ServerPromptCacheMatch {
        guard let entry else { return .miss(.noEntry) }
        guard entry.domain == domain else { return .miss(.domainChanged) }
        guard entry.tools == request.tools else { return .miss(.toolsChanged) }
        guard let requestIdentities = Self.identities(for: request) else {
            return .miss(.missingImageIdentity)
        }
        // The previous request's prompt and the state at its end. Text only on
        // both sides: ids cannot tell images apart, and an image request on
        // Inkling or Qwen4 goes through `matchImagePrefix`.
        func snapshotRestore() -> ServerPromptCacheMatch? {
            guard let snapshot = entry.promptSnapshot,
                  let renderedPromptIDs,
                  requestIdentities.allSatisfy(\.isEmpty),
                  entry.inputImageIdentities.allSatisfy(\.isEmpty) else { return nil }
            let cached = snapshot.state.position
            guard renderedPromptIDs.count > cached,
                  renderedPromptIDs.prefix(cached).elementsEqual(snapshot.promptTokenIDs) else {
                return nil
            }
            return .restore(effectivePromptIDs: renderedPromptIDs, snapshot: snapshot)
        }
        guard entry.kvReusable,
              entry.kvPosition == entry.kvBackedTokenIDs.count,
              entry.kvPosition > 0,
              entry.uncommittedBoundaryTokenIDs.count == 1 else {
            return snapshotRestore() ?? .miss(.unusableEntry)
        }

        // Rendered ids cannot identify an image, so the cheap prefix path is
        // refused whenever either side carries one. Keeping that decision here
        // rather than in the caller means the invariant holds for every caller.
        if let renderedPromptIDs,
           requestIdentities.allSatisfy(\.isEmpty),
           entry.inputImageIdentities.allSatisfy(\.isEmpty),
           renderedPromptIDs.count > entry.kvPosition,
           renderedPromptIDs.prefix(entry.kvPosition)
            .elementsEqual(entry.kvBackedTokenIDs) {
            return .hit(
                effectivePromptIDs: renderedPromptIDs,
                cachedPromptTokens: entry.kvPosition)
        }

        // Inkling's KV history can hold sections the client never sends back
        // (thinking) or an unclosed section after a length cutoff, so a
        // re-rendered conversation is not a continuation of it. Only the
        // token-exact prefix above is safe to reuse. Qwen4 keeps each turn's
        // generated thinking in the KV history, which the client may not
        // echo back (`reasoning_content`) and the template trims; it gets
        // the same rule. Both runners save their state at the end of the
        // prompt, so the previous prompt's snapshot carries the turn instead.
        guard tokenizer.dialect != .inkling, tokenizer.dialect != .qwen4 else {
            return snapshotRestore() ?? .miss(.historyDiverged)
        }

        let inputCount = entry.inputMessages.count
        guard request.messages.count > inputCount + 1,
              request.messages.prefix(inputCount)
                .elementsEqual(entry.inputMessages),
              assistantMatches(
                request.messages[inputCount],
                entry.assistantTurn.message) else {
            return .miss(.historyDiverged)
        }
        guard requestIdentities.prefix(inputCount)
            .elementsEqual(entry.inputImageIdentities) else {
            return .miss(.imagesDiverged)
        }
        // The text bridge encoders cannot render an image, so a continuation
        // carrying one resumes by rendering just that turn - but only after a
        // clean end of turn. A `.maxTokens` entry holds a generated token
        // outside the KV that the bridge does not replay, and a `.toolCalls`
        // entry's boundary is a tool-response marker it does not emit; both
        // would resume onto a prompt the client never sent.
        if !requestIdentities.dropFirst(inputCount).allSatisfy(\.isEmpty) {
            guard entry.assistantTurn.rawStopReason == .endOfTurn else {
                return .miss(.unsupportedContinuation)
            }
            return .renderThenResume(cachedPromptTokens: entry.kvPosition)
        }
        let continuation = Array(request.messages.dropFirst(inputCount + 1))

        if entry.assistantTurn.message.toolCalls.isEmpty {
            return matchTextContinuation(
                entry: entry,
                continuation: continuation,
                tokenizer: tokenizer)
        }
        return matchToolContinuation(
            entry: entry,
            request: request,
            continuation: continuation,
            tokenizer: tokenizer)
    }

    private func assistantMatches(
        _ incoming: GFTokenizer.Message,
        _ cached: GFTokenizer.Message
    ) -> Bool {
        guard incoming.role == .assistant,
              cached.role == .assistant,
              incoming.toolCalls == cached.toolCalls,
              incoming.toolCallID == cached.toolCallID,
              incoming.name == cached.name else {
            return false
        }
        if !cached.toolCalls.isEmpty {
            return (incoming.content ?? "").isEmpty
                && (cached.content ?? "").isEmpty
        }
        return incoming.content == cached.content
    }

    private func matchTextContinuation(
        entry: ServerPromptCacheEntry,
        continuation: [GFTokenizer.Message],
        tokenizer: GFTokenizer
    ) -> ServerPromptCacheMatch {
        guard continuation.count == 1,
              continuation[0].role == .user,
              let content = continuation[0].content,
              continuation[0].toolCalls.isEmpty,
              continuation[0].toolCallID == nil,
              entry.assistantTurn.rawStopReason == .endOfTurn
                || entry.assistantTurn.rawStopReason == .maxTokens else {
            return .miss(.unsupportedContinuation)
        }
        var bridge = tokenizer.encodeTextContinuation(userContent: content)
        if entry.assistantTurn.rawStopReason == .maxTokens {
            bridge = entry.uncommittedBoundaryTokenIDs + bridge
        } else if bridge.first != entry.uncommittedBoundaryTokenIDs.first {
            return .miss(.boundaryMismatch)
        }
        return .hit(
            effectivePromptIDs: entry.kvBackedTokenIDs + bridge,
            cachedPromptTokens: entry.kvPosition)
    }

    private func matchToolContinuation(
        entry: ServerPromptCacheEntry,
        request: ValidatedChatRequest,
        continuation: [GFTokenizer.Message],
        tokenizer: GFTokenizer
    ) -> ServerPromptCacheMatch {
        let calls = entry.assistantTurn.message.toolCalls
        guard entry.assistantTurn.rawStopReason == .toolCalls,
              continuation.count == calls.count,
              zip(continuation, calls).allSatisfy({ message, call in
                  message.role == .tool
                    && message.toolCallID == call.id
                    && (message.name == nil || message.name == call.name)
                    && message.content != nil
                    && message.toolCalls.isEmpty
              }) else {
            return .miss(.unsupportedContinuation)
        }
        // Not `try?` discarded: a bridge that fails to render is a distinct and
        // diagnosable condition, not the same as a history that simply
        // diverged, and both would otherwise arrive as one anonymous miss.
        let bridge: [Int32]
        do {
            bridge = try tokenizer.encodeToolResultContinuation(
                cachedMessages: entry.inputMessages,
                assistant: entry.assistantTurn.message,
                incomingMessages: request.messages,
                tools: request.tools)
        } catch {
            return .miss(.bridgeRenderFailed)
        }
        guard bridge.first == entry.uncommittedBoundaryTokenIDs.first else {
            return .miss(.boundaryMismatch)
        }
        return .hit(
            effectivePromptIDs: entry.kvBackedTokenIDs + bridge,
            cachedPromptTokens: entry.kvPosition)
    }
}
