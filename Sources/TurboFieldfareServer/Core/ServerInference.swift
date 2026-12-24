import CryptoKit
import Foundation
import TurboFieldfare

public enum ServerInferenceEvent: Equatable, Sendable {
    case content(String)
    case toolCall(ParsedToolCall)
    /// Thinking text (Inkling, Qwen4), sent as `reasoning_content`.
    case reasoning(String)
}

public struct ServerCompletion: Equatable, Sendable {
    public let content: String
    public let toolCalls: [ParsedToolCall]
    public let finishReason: String
    public let usage: OpenAIUsage
    /// Thinking text of the turn (Inkling, Qwen4); empty for other dialects.
    public let reasoningContent: String
    /// Wall time the runtime spent prefilling the prompt and decoding the
    /// completion, as `runRawCompletion` already measures them around those two
    /// phases; nothing is timed here. Defaulted to zero so a backend that does
    /// not decode through the runtime — the test doubles, the compatibility
    /// harness — reports no timing rather than a fabricated one.
    public let prefillSeconds: Double
    public let decodeSeconds: Double

    public init(content: String,
                toolCalls: [ParsedToolCall],
                finishReason: String,
                usage: OpenAIUsage,
                prefillSeconds: Double = 0,
                decodeSeconds: Double = 0,
                reasoningContent: String = "") {
        self.reasoningContent = reasoningContent
        self.content = content
        self.toolCalls = toolCalls
        self.finishReason = finishReason
        self.usage = usage
        self.prefillSeconds = prefillSeconds
        self.decodeSeconds = decodeSeconds
    }
}

enum StructuredOutputFailureKind: String, Equatable, Sendable {
    case decoderConsume = "decoder_consume"
    case decoderFinish = "decoder_finish"
    case orphanToolResponse = "orphan_tool_response"
}

enum StructuredOutputFailureCause: String, Equatable, Sendable {
    case malformed
    case unknownTool = "unknown_tool"
    case oversized
    case unexpected
    case none

    static func classify(_ error: Error) -> Self {
        guard let parserError = error as? GemmaToolCallParserError else {
            return .unexpected
        }
        switch parserError {
        case .malformed: return .malformed
        case .unknownTool: return .unknownTool
        case .oversized: return .oversized
        }
    }
}

struct StructuredOutputFailureDiagnostics: Equatable, Sendable {
    let renderedPromptTokens: Int
    let effectivePromptTokens: Int
    let resultPromptTokens: Int
    let cachedPromptTokens: Int
    let computedPrefillTokens: Int
    let completionTokens: Int
    let maxCompletionTokens: Int
    let rawStop: String
    let kvPosition: Int
    let kvBackedTokens: Int
    let boundaryTokens: Int
    let decodedCalls: Int
    let visibleBytes: Int
    let stopStringMatched: Bool
    let toolStartCount: Int
    let toolEndCount: Int
    let toolResponseCount: Int
    let toolResponseEndCount: Int
    let lastToolStartOffset: Int
    let lastToolEndOffset: Int
    let lastToolResponseOffset: Int
    let lastToolResponseEndOffset: Int
    let effectiveCountMatchesResult: Bool
    let effectivePrefixMatchesKV: Bool
    let kvPositionMatchesHistory: Bool
    let completionCountMatchesHistory: Bool
    let prefillAccountingMatches: Bool
    let renderedPromptHash: String
    let effectivePromptHash: String
    let generatedHash: String

    init(
        renderedPromptIDs: [Int32],
        effectivePromptIDs: [Int32],
        result: RawDecodeResult,
        maxCompletionTokens: Int,
        decodedCalls: Int,
        visibleBytes: Int,
        stopStringMatched: Bool,
        toolStartID: Int32,
        toolEndID: Int32,
        toolResponseID: Int32,
        toolResponseEndID: Int32
    ) {
        let safePrefillCount = min(
            max(result.prefillTokens, 0),
            result.kvBackedTokenIDs.count)
        let committedGenerated = result.kvBackedTokenIDs.dropFirst(safePrefillCount)
        let boundary = result.uncommittedBoundaryTokenIDs[...]
        let generatedSegments = [committedGenerated, boundary]

        var toolStartCount = 0
        var toolEndCount = 0
        var toolResponseCount = 0
        var toolResponseEndCount = 0
        var lastToolStartOffset = -1
        var lastToolEndOffset = -1
        var lastToolResponseOffset = -1
        var lastToolResponseEndOffset = -1
        var offset = 0
        for segment in generatedSegments {
            for tokenID in segment {
                if tokenID == toolStartID {
                    toolStartCount += 1
                    lastToolStartOffset = offset
                }
                if tokenID == toolEndID {
                    toolEndCount += 1
                    lastToolEndOffset = offset
                }
                if tokenID == toolResponseID {
                    toolResponseCount += 1
                    lastToolResponseOffset = offset
                }
                if tokenID == toolResponseEndID {
                    toolResponseEndCount += 1
                    lastToolResponseEndOffset = offset
                }
                offset += 1
            }
        }

        let (prefillAccounted, prefillOverflow) = result.cachedPromptTokens
            .addingReportingOverflow(result.computedPrefillTokens)

        self.renderedPromptTokens = renderedPromptIDs.count
        self.effectivePromptTokens = effectivePromptIDs.count
        self.resultPromptTokens = result.prefillTokens
        self.cachedPromptTokens = result.cachedPromptTokens
        self.computedPrefillTokens = result.computedPrefillTokens
        self.completionTokens = result.newTokens
        self.maxCompletionTokens = maxCompletionTokens
        self.rawStop = Self.rawStop(result.reason)
        self.kvPosition = result.kvPosition
        self.kvBackedTokens = result.kvBackedTokenIDs.count
        self.boundaryTokens = result.uncommittedBoundaryTokenIDs.count
        self.decodedCalls = decodedCalls
        self.visibleBytes = visibleBytes
        self.stopStringMatched = stopStringMatched
        self.toolStartCount = toolStartCount
        self.toolEndCount = toolEndCount
        self.toolResponseCount = toolResponseCount
        self.toolResponseEndCount = toolResponseEndCount
        self.lastToolStartOffset = lastToolStartOffset
        self.lastToolEndOffset = lastToolEndOffset
        self.lastToolResponseOffset = lastToolResponseOffset
        self.lastToolResponseEndOffset = lastToolResponseEndOffset
        self.effectiveCountMatchesResult = effectivePromptIDs.count == result.prefillTokens
        self.effectivePrefixMatchesKV = result.kvBackedTokenIDs.count >= effectivePromptIDs.count
            && result.kvBackedTokenIDs.prefix(effectivePromptIDs.count)
                .elementsEqual(effectivePromptIDs)
        self.kvPositionMatchesHistory = result.kvPosition == result.kvBackedTokenIDs.count
        self.completionCountMatchesHistory = offset == result.newTokens
        self.prefillAccountingMatches = !prefillOverflow
            && prefillAccounted == result.prefillTokens
        self.renderedPromptHash = Self.i32leSHA256([renderedPromptIDs[...]])
        self.effectivePromptHash = Self.i32leSHA256([effectivePromptIDs[...]])
        self.generatedHash = Self.i32leSHA256(generatedSegments)
    }

    static func i32leSHA256(_ segments: [ArraySlice<Int32>]) -> String {
        var hasher = SHA256()
        var bytes = Data()
        bytes.reserveCapacity(4_096)
        for segment in segments {
            for tokenID in segment {
                var littleEndian = UInt32(bitPattern: tokenID).littleEndian
                withUnsafeBytes(of: &littleEndian) {
                    bytes.append(contentsOf: $0)
                }
                if bytes.count == 4_096 {
                    hasher.update(data: bytes)
                    bytes.removeAll(keepingCapacity: true)
                }
            }
        }
        if !bytes.isEmpty { hasher.update(data: bytes) }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    var logDescription: String {
        [
            "rendered_prompt_tokens=\(renderedPromptTokens)",
            "effective_prompt_tokens=\(effectivePromptTokens)",
            "result_prompt_tokens=\(resultPromptTokens)",
            "cached_prompt_tokens=\(cachedPromptTokens)",
            "computed_prefill_tokens=\(computedPrefillTokens)",
            "completion_tokens=\(completionTokens)",
            "max_completion_tokens=\(maxCompletionTokens)",
            "raw_stop=\(rawStop)",
            "kv_position=\(kvPosition)",
            "kv_backed_tokens=\(kvBackedTokens)",
            "boundary_tokens=\(boundaryTokens)",
            "decoded_calls=\(decodedCalls)",
            "visible_bytes=\(visibleBytes)",
            "stop_string_matched=\(stopStringMatched)",
            "tool_start_count=\(toolStartCount)",
            "tool_end_count=\(toolEndCount)",
            "tool_response_count=\(toolResponseCount)",
            "tool_response_end_count=\(toolResponseEndCount)",
            "last_tool_start_offset=\(lastToolStartOffset)",
            "last_tool_end_offset=\(lastToolEndOffset)",
            "last_tool_response_offset=\(lastToolResponseOffset)",
            "last_tool_response_end_offset=\(lastToolResponseEndOffset)",
            "effective_count_matches_result=\(effectiveCountMatchesResult)",
            "effective_prefix_matches_kv=\(effectivePrefixMatchesKV)",
            "kv_position_matches_history=\(kvPositionMatchesHistory)",
            "completion_count_matches_history=\(completionCountMatchesHistory)",
            "prefill_accounting_matches=\(prefillAccountingMatches)",
            "rendered_prompt_i32le_sha256=\(renderedPromptHash)",
            "effective_prompt_i32le_sha256=\(effectivePromptHash)",
            "generated_i32le_sha256=\(generatedHash)",
        ].joined(separator: " ")
    }

    private static func rawStop(_ reason: StopReason) -> String {
        switch reason {
        case .eos: "eos"
        case .endOfTurn: "end_of_turn"
        case .maxTokens: "max_tokens"
        case .stopString: "stop_string"
        case .cancelled: "cancelled"
        case .toolCalls: "tool_calls"
        }
    }
}

struct StructuredOutputFailure: Error, CustomDebugStringConvertible, Sendable {
    let kind: StructuredOutputFailureKind
    let cause: StructuredOutputFailureCause
    let diagnostics: StructuredOutputFailureDiagnostics

    var debugDescription: String {
        "structured_output_failure kind=\(kind.rawValue) "
            + "cause=\(cause.rawValue) \(diagnostics.logDescription)"
    }
}

public struct ServerPreparedRequest: Sendable {
    public let request: ValidatedChatRequest
    fileprivate let promptIDs: [Int32]?

    public var promptTokenCount: Int? { promptIDs?.count }

    init(request: ValidatedChatRequest, promptIDs: [Int32]? = nil) {
        self.request = request
        self.promptIDs = promptIDs
    }
}

public protocol ServerInferenceBackend: Sendable {
    func prepare(_ request: ValidatedChatRequest) async throws -> ServerPreparedRequest
    func generate(_ request: ValidatedChatRequest,
                  onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void) async throws -> ServerCompletion
    func generate(_ prepared: ServerPreparedRequest,
                  onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void) async throws -> ServerCompletion
}

public extension ServerInferenceBackend {
    func prepare(_ request: ValidatedChatRequest) async throws -> ServerPreparedRequest {
        ServerPreparedRequest(request: request)
    }

    func generate(
        _ prepared: ServerPreparedRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        try await generate(prepared.request, onEvent: onEvent)
    }
}

/// Who asks the coordinator for the model.
public enum ServerTurnPriority: Equatable, Sendable {
    /// An HTTP request: first come, first served, bounded by the queue limit.
    case request
    /// The Mac app's chat: always admitted, and next in line. Unless the two
    /// sides interleave, it waits for the generation that is running.
    case interactive
}

/// What the HTTP side of a coordinator is doing.
public struct ServerActivity: Equatable, Sendable {
    /// An HTTP request is running.
    public var isGenerating: Bool
    /// HTTP requests waiting for their turn.
    public var queued: Int
    /// The chat has not begun, because of the HTTP request that runs: until it
    /// is over, or if the two sides interleave, until it hands the model over.
    public var chatIsWaiting: Bool

    public init(isGenerating: Bool = false, queued: Int = 0, chatIsWaiting: Bool = false) {
        self.isGenerating = isGenerating
        self.queued = queued
        self.chatIsWaiting = chatIsWaiting
    }
}

/// Admits the generations on one loaded model.
///
/// One HTTP request and one chat turn at most run at a time. By default they
/// also exclude each other, because they use the same KV cache. When each side
/// has a runner of its own, `setInterleaves(true)` lets both run, and they take
/// turns on the model through `turns`.
public actor ServerCoordinator {
    private struct Waiter {
        let id: UUID
        let priority: ServerTurnPriority
        let continuation: CheckedContinuation<Void, Error>
    }

    private var queueLimit: Int
    private let onActivity: (@Sendable (ServerActivity) -> Void)?
    private var lastActivity = ServerActivity()
    private var admittedCount = 0
    private var requestIsActive = false
    private var chatIsActive = false
    private var interleaves = false
    /// The admitted chat turn that does not have the model yet.
    private var chatWithoutModel: UUID?
    private var chatWaitsForModel = false
    /// A handover usually comes within a few tokens; that is not worth a notice.
    private let chatWaitNotice: Duration
    /// Every operation runs through it, so that work for a second runner can
    /// also find a safe moment while the first one generates.
    public nonisolated let turns: ModelTurnScheduler
    private var waiters: [Waiter] = []
    private var shuttingDown = false
    /// Set while the model is kept free for the next interactive turn.
    private var hold: UUID?

    /// `onActivity` runs on this actor with every change of the HTTP side, so
    /// it must not block.
    public init(queueLimit: Int,
                turns: ModelTurnScheduler = ModelTurnScheduler(),
                chatWaitNotice: Duration = .milliseconds(500),
                onActivity: (@Sendable (ServerActivity) -> Void)? = nil) {
        self.queueLimit = queueLimit
        self.turns = turns
        self.chatWaitNotice = chatWaitNotice
        self.onActivity = onActivity
    }

    /// Applies to requests that arrive from now on.
    public func setQueueLimit(_ limit: Int) { queueLimit = limit }

    /// Whether requests and chat turns may run at the same time. Only when they
    /// use different runners.
    public func setInterleaves(_ value: Bool) {
        interleaves = value
        grantWaiters()
    }

    public var activity: ServerActivity {
        ServerActivity(
            isGenerating: requestIsActive,
            queued: waiters.count { $0.priority == .request },
            chatIsWaiting: requestIsActive
                && (chatWaitsForModel || waiters.contains { $0.priority == .interactive }))
    }

    /// Keeps HTTP requests waiting until the next interactive turn has begun.
    /// For the owner of an interactive turn whose work goes on in a second one:
    /// without it, a request would run between the two. Ends by itself after
    /// `limit`, so a second turn that never comes cannot block the server.
    /// Without effect while the two sides interleave.
    public func holdForInteractive(limit: Duration) {
        let id = UUID()
        hold = id
        Task {
            try? await Task.sleep(for: limit)
            if self.hold == id { self.endHold() }
        }
    }

    /// The second turn will not come.
    public func endHold() {
        guard hold != nil else { return }
        hold = nil
        grantWaiters()
    }

    private func reportActivity() {
        let now = activity
        guard now != lastActivity else { return }
        lastActivity = now
        onActivity?(now)
    }

    public func run<T: Sendable>(
        priority: ServerTurnPriority = .request,
        onQueued: @escaping @Sendable () -> Void = {},
        _ operation: @escaping @Sendable () async throws -> T
    ) async throws -> T {
        try await runPreparing(
            priority: priority,
            onQueued: onQueued,
            prepare: { () },
            operation: { _ in try await operation() })
    }

    func runPreparing<Prepared: Sendable, T: Sendable>(
        priority: ServerTurnPriority = .request,
        onQueued: @escaping @Sendable () -> Void = {},
        prepare: @escaping @Sendable () async throws -> Prepared,
        operation: @escaping @Sendable (Prepared) async throws -> T
    ) async throws -> T {
        try Task.checkCancellation()
        guard !shuttingDown else { throw CancellationError() }
        if priority == .request {
            // One more than may wait, for the request that runs. None runs while
            // the chat has the model, so then the extra one is refused here,
            // before its prompt is prepared.
            let running = !interleaves && (chatIsActive || hold != nil) ? 0 : 1
            guard admittedCount - running < queueLimit else {
                throw ServerRequestError.queueFull
            }
            admittedCount += 1
        }
        defer { if priority == .request { admittedCount -= 1 } }

        let prepared = try await prepare()
        try Task.checkCancellation()
        let wasQueued = try await acquire(priority, onQueued: onQueued)
        defer { release(priority) }
        // Admitted beside the other side, it may still have to wait for the
        // model, for example while that one encodes an image.
        guard priority == .interactive else {
            return try await turns.run(onWait: { if !wasQueued { onQueued() } }) {
                try await operation(prepared)
            }
        }
        let id = UUID()
        chatWithoutModel = id
        defer { chatHasModel(id) }
        return try await turns.run(onWait: {
            if !wasQueued { onQueued() }
            Task { await self.noticeChatWait(id) }
        }) {
            await self.chatHasModel(id)
            return try await operation(prepared)
        }
    }

    private func noticeChatWait(_ id: UUID) async {
        try? await Task.sleep(for: chatWaitNotice)
        guard chatWithoutModel == id else { return }
        chatWaitsForModel = true
        reportActivity()
    }

    /// Or does not wait for it any more.
    private func chatHasModel(_ id: UUID) {
        guard chatWithoutModel == id else { return }
        chatWithoutModel = nil
        chatWaitsForModel = false
        reportActivity()
    }

    private func canStart(_ priority: ServerTurnPriority) -> Bool {
        switch priority {
        case .request:
            !requestIsActive && (interleaves || (!chatIsActive && hold == nil))
        case .interactive:
            !chatIsActive && (interleaves || !requestIsActive)
        }
    }

    private func start(_ priority: ServerTurnPriority) {
        switch priority {
        case .request: requestIsActive = true
        case .interactive:
            chatIsActive = true
            hold = nil
        }
    }

    /// Returns whether it had to wait, and so called `onQueued`.
    private func acquire(_ priority: ServerTurnPriority,
                         onQueued: @escaping @Sendable () -> Void) async throws -> Bool {
        try Task.checkCancellation()
        guard !shuttingDown else { throw CancellationError() }
        if canStart(priority) {
            start(priority)
            reportActivity()
            return false
        }
        if priority == .request {
            guard activity.queued < queueLimit else { throw ServerRequestError.queueFull }
        }
        onQueued()
        let id = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let waiter = Waiter(id: id, priority: priority, continuation: continuation)
                switch priority {
                case .request:
                    waiters.append(waiter)
                case .interactive:
                    waiters.insert(waiter, at: waiters.firstIndex {
                        $0.priority == .request
                    } ?? waiters.endIndex)
                }
                reportActivity()
            }
        } onCancel: {
            Task { await self.cancelWaiter(id) }
        }
        if Task.isCancelled {
            release(priority)
            throw CancellationError()
        }
        return true
    }

    private func cancelWaiter(_ id: UUID) {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else { return }
        let waiter = waiters.remove(at: index)
        reportActivity()
        waiter.continuation.resume(throwing: CancellationError())
    }

    private func release(_ priority: ServerTurnPriority) {
        switch priority {
        case .request: requestIsActive = false
        case .interactive: chatIsActive = false
        }
        grantWaiters()
    }

    /// Chats are at the front, so they get the model first.
    private func grantWaiters() {
        while let index = waiters.firstIndex(where: { canStart($0.priority) }) {
            let next = waiters.remove(at: index)
            start(next.priority)
            next.continuation.resume()
        }
        reportActivity()
    }

    public func shutdown() {
        shuttingDown = true
        let queued = waiters
        waiters.removeAll()
        reportActivity()
        for waiter in queued {
            waiter.continuation.resume(throwing: CancellationError())
        }
    }

    public var queuedCount: Int { waiters.count }
    public var isActive: Bool { requestIsActive || chatIsActive }
}

/// How the server reads the images of a request: one plan per image, and the
/// encode reads the plan the count came from.
///
/// Planning opens the file, sniffs it, parses its metadata and — for a JPEG —
/// walks its markers. Counting with a plan and then letting `encodeImage(at:)`
/// re-plan internally did all of that a second time per image, and the two
/// opens saw two files: one rewritten in between produced a count the laid-out
/// span no longer matched, and the turn died on `placeholderMismatch` naming
/// nothing the client did.
///
/// Both multimodal paths go through here so the pattern has one implementation
/// to keep correct rather than one per path.
enum ServerRequestImages {
    /// An image planned once: the count that lays out its placeholder span,
    /// and — while the plan behind that count is still open — the bytes the
    /// count was taken from.
    struct Planned {
        let url: URL
        let softTokenCount: Int
        let plan: VisionTowerPlan?
    }

    /// How many of a request's images keep their plan open at once.
    ///
    /// A plan owns the descriptor its ImageIO source reads through, and what
    /// bounds a request's image count is the context budget alone — an
    /// 8,192-token context admits some 2,700 single-token images. One
    /// descriptor each would exhaust the process table and take the listening
    /// socket down with it, so past this many the plan is released after
    /// counting and remade at encode time. Real requests carry a handful of
    /// images and never reach it.
    static let maximumOpenPlans = 32

    /// Plans every image before any of them is encoded.
    ///
    /// Two reasons for the order: the counts that lay out the placeholder spans
    /// then come from the same open files the encodes read, and a request whose
    /// last image cannot be read at all is refused before the tower has run on
    /// the images ahead of it.
    static func plans(
        for urls: [URL],
        with planner: any VisionImagePlanning,
        maximumOpenPlans: Int = ServerRequestImages.maximumOpenPlans,
        checkCancellation: () throws -> Void = {}
    ) throws -> [Planned] {
        var planned: [Planned] = []
        planned.reserveCapacity(urls.count)
        for url in urls {
            // Planning a JPEG walks its whole scan, so an abandoned request
            // stops at the next image rather than reading all of them first.
            try checkCancellation()
            let plan = try planner.towerPlan(fileURL: url)
            planned.append(Planned(
                url: url,
                softTokenCount: plan.tokenCount,
                plan: planned.count < maximumOpenPlans ? plan : nil))
        }
        return planned
    }

    /// What an image's encode reads through.
    enum Source {
        /// The plan the image's count was taken from, still open.
        case plan(VisionTowerPlan)
        /// The file again, for an image the open bound released.
        case reopened(URL)
    }

    /// An image is encoded from the plan its count was taken from. Only one
    /// whose plan the open bound released is read a second time.
    ///
    /// Returned rather than dispatched through caller-supplied closures:
    /// Swift 6.2's region isolation rejects an actor-isolated closure that
    /// captures a session's `VisionRuntime` and `Model` and is handed to a
    /// nonisolated callee, which broke the build on Xcode 26.0-26.3.
    static func source(for image: Planned) -> Source {
        guard let plan = image.plan else { return .reopened(image.url) }
        return .plan(plan)
    }

    /// Every image of a request planned, each still paired with the id its
    /// features are filed under.
    ///
    /// The pairing is the reason this is not two statements at the call site:
    /// `[UUID: URL]` has no order, so the ids and the plans have to be taken
    /// from one snapshot. Pairing them from two walks of the dictionary files
    /// one image's features under another's id, and when both project to the
    /// same soft-token count nothing downstream can notice.
    ///
    /// Planning every image before the caller encodes any is the other half:
    /// the spans are laid out from the same open files the encodes read, and a
    /// request whose last image cannot be read at all is refused before the
    /// tower has run on the ones ahead of it.
    static func plannedEntries(
        _ imageFiles: [UUID: URL],
        with planner: any VisionImagePlanning,
        maximumOpenPlans: Int = ServerRequestImages.maximumOpenPlans,
        checkCancellation: () throws -> Void = {}
    ) throws -> [(id: UUID, image: Planned)] {
        let entries = Array(imageFiles)
        let planned = try plans(
            for: entries.map { $0.value },
            with: planner,
            maximumOpenPlans: maximumOpenPlans,
            checkCancellation: checkCancellation)
        return zip(entries, planned).map { (id: $0.key, image: $1) }
    }

    /// A file the caller supplied that cannot be read is a bad request, not a
    /// server fault, and it stays one wherever the read fails. Admission reads
    /// dimensions with stream verification off; the encode re-plans with it on,
    /// so a truncated upload is admitted and only fails the second read.
    /// Without this that second failure reached the generic handler as a 500,
    /// which official clients retry and 4xx they do not.
    static func requestError(forUnreadable error: any Error) -> any Error {
        if error is ServerRequestError || error is CancellationError { return error }
        return ServerRequestError.invalid(
            message: "image could not be read: \(error)",
            param: "messages", code: "invalid_image")
    }

    /// An encode can still fail on the file itself: Inkling plans from headers
    /// alone and only verifies the stream when it decodes. Those failures are
    /// the caller's; a failed allocation, the tower, or the GPU stay the
    /// server's own.
    static func requestError(forEncodeFailure error: any Error) -> any Error {
        // The pack failing to open or verify mid-run is image support being
        // unavailable, not a server fault.
        if error is VisionPackError {
            return ServerRequestError.invalid(
                message: "image support is unavailable",
                param: "messages", code: "vision_unavailable")
        }
        guard let imageError = error as? VisionImageError else { return error }
        if case .allocationFailed = imageError { return error }
        return requestError(forUnreadable: imageError)
    }
}

/// A loaded model handed to `ServerModelSession.sharing`.
///
/// `@unchecked`: see there for what its owner has to guarantee.
public struct ServerSharedRuntime: @unchecked Sendable {
    /// The image pack's files as they were before the tower opened them.
    public struct VisionPackBaseline: Sendable {
        let inspection: VisionPackWatch.Inspection

        public init(packURL: URL) { inspection = VisionPackWatch.inspect(packURL) }
    }

    let modelDirectory: URL
    let context: MetalContext
    let model: Model
    let tokenizer: GFTokenizer
    let runner: any ForwardRunner
    let scratch: RawCompletionScratch
    let configuration: RuntimeConfiguration
    let visionRuntime: (any VisionTower)?
    let visionRuntimeError: (any Error)?
    let visionResidencyPolicy: VisionResidencyPolicy
    let visionPackURL: URL?
    let visionPackBaseline: VisionPackBaseline?

    public init(modelDirectory: URL, context: MetalContext, model: Model,
                tokenizer: GFTokenizer, runner: any ForwardRunner,
                scratch: RawCompletionScratch, configuration: RuntimeConfiguration,
                visionRuntime: (any VisionTower)?, visionRuntimeError: (any Error)?,
                visionResidencyPolicy: VisionResidencyPolicy,
                visionPackURL: URL?, visionPackBaseline: VisionPackBaseline?) {
        self.modelDirectory = modelDirectory
        self.context = context
        self.model = model
        self.tokenizer = tokenizer
        self.runner = runner
        self.scratch = scratch
        self.configuration = configuration
        self.visionRuntime = visionRuntime
        self.visionRuntimeError = visionRuntimeError
        self.visionResidencyPolicy = visionResidencyPolicy
        self.visionPackURL = visionPackURL
        self.visionPackBaseline = visionPackBaseline
    }
}

public actor ServerModelSession: ServerInferenceBackend {
    /// Chat dialect of the loaded tokenizer; drives request-validation rules.
    public nonisolated let chatDialect: ChatDialect
    /// Family-derived API model identifier used when --model-id is absent.
    public nonisolated var defaultModelID: String {
        switch modelFamily {
        case .gemma4: return "gemma-4-26b-a4b-it"
        case .qwen36: return "qwen3.6-35b-a3b"
        case .inkling2: return "inkling-2-mini"
        case .qwen4: return "qwen4-35b-a3b"
        }
    }
    private nonisolated let modelFamily: ModelFamily

    private let context: MetalContext
    private let model: Model
    private let tokenizer: GFTokenizer
    private let runner: any ForwardRunner
    private let scratch: RawCompletionScratch
    /// How prompts are prefilled, and the cache domain that goes with it.
    struct PrefillProfile {
        let config: PrefillRuntimeConfig
        let domain: ServerPromptCacheDomain
    }
    private var prefill: PrefillProfile
    /// Nil for a session whose setting is fixed at load.
    private let prefillChoices: PrefillChoices?
    struct PrefillChoices { let on: PrefillProfile; let off: PrefillProfile }
    private let maxContext: Int
    private let promptCacheMode: ServerPromptCacheMode
    private var promptCache = ServerPromptCache()
    public nonisolated let visionCapability: String
    /// The startup pack, rechecked before every image request and by
    /// `/health` and `/v1/models`.
    public nonisolated let visionWatch: VisionPackWatch
    private let visionRuntime: (any VisionTower)?
    private let visionResidencyPolicy: VisionResidencyPolicy

    /// What the cached KV was actually produced by. Six configuration fields
    /// plus every `TURBO_FIELDFARE_*` variable in the environment: those select
    /// kernels - about nineteen vision switches alone - and one of them set to
    /// `0` silently picks a different attention path. Leaving them out meant a
    /// prefix built by one kernel set could be reused under another, with
    /// nothing recording that anything had changed.
    static func runtimeIdentityString(
        runtime: RuntimeConfiguration,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String {
        let configuration = [
            String(runtime.expertCacheSlots),
            runtime.expertCachePolicy.rawValue,
            runtime.rdadvisePolicy.rawValue,
            runtime.prefillPolicy.rawValue,
            String(runtime.prefillChunkTokens),
            runtime.headPath.rawValue,
        ]
        let switches = environment
            .filter { $0.key.hasPrefix("TURBO_FIELDFARE_") }
            .map { "\($0.key)=\($0.value)" }
            .sorted()
        return (configuration + switches).joined(separator: ":")
    }

    public static func load(modelDirectory: URL,
                            maxContext: Int,
                            visionPackURL: URL? = nil,
                            visionResidencyPolicy: VisionResidencyPolicy = .onDemand,
                            promptCacheMode: ServerPromptCacheMode = .singlePrefix,
                            runtimeConfiguration: RuntimeConfiguration) async throws -> ServerModelSession {
        let templateURL = try chatTemplateURL(forModelDirectory: modelDirectory)
        // Adapts the dialect to the model's family (Qwen4 shares ChatML's tokens).
        let tokenizer = try await GFTokenizer.load(forModelDirectory: modelDirectory)
        let context = try MetalContext()
        let runtime = runtimeConfiguration
        let model = try Model.load(
            directoryURL: modelDirectory,
            device: context.device,
            streamingMode: .pread(slotCount: runtime.expertCacheSlots),
            expertCachePolicy: runtime.modelExpertCachePolicy,
            integrityPolicy: .fullSha256)
        let runner = try makeForwardRunner(model: model,
                                           context: context,
                                           maxContext: maxContext,
                                           runtimeConfiguration: runtime)
        let scratch = try RawCompletionScratch(context: context, vocab: model.config.vocabSize,
                                               samplingVocab: model.config.samplingVocabSize,
                                               logitSoftcap: Float(model.config.finalLogitSoftcap))
        let promptCacheDomain = try Self.promptCacheDomain(
            model: model, runtime: runtime, maxContext: maxContext, templateURL: templateURL)
        let visionRuntime: (any VisionTower)?
        let visionCapability: String
        // An explicit pack path is an operator's statement that the pack is
        // there; a typo must fail loudly at startup, not serve text with vision
        // silently missing.
        if let visionPackURL,
           !FileManager.default.fileExists(atPath: visionPackURL.path) {
            throw VisionPackError.packNotFound(visionPackURL.path)
        }
        // A model directory without the .gturbo suffix has no companion
        // location; that only means vision is missing, never that a
        // text-serving load must fail.
        let resolvedVisionPackURL = visionPackURL
            ?? (try? VisionPackLocation.companionURL(forTextModel: modelDirectory))
        // Taken before the tower opens the pack, so the watch's comparison
        // afterwards covers the very files that were verified.
        let packBeforeOpen = resolvedVisionPackURL.map(VisionPackWatch.inspect)
        if !model.config.family.supportsImageInput {
            // A family without an image tower. A pack named on the command
            // line must fail loudly here too.
            guard visionPackURL == nil else {
                throw VisionRuntimeError.invalidInput(
                    "image input is only available for \(ModelFamily.imageInputFamilyNames), "
                        + "not \(model.config.family.rawValue)")
            }
            visionRuntime = nil
            visionCapability = "unsupported"
        } else if let hardwareCapability = Self.hardwareVisionCapability(
            supportsVisionRuntime: VisionRuntime.isSupported(on: context.device)) {
            visionRuntime = nil
            visionCapability = hardwareCapability
            ServerLog.visionRuntimeUnsupported()
        } else if let resolvedVisionPackURL,
           FileManager.default.fileExists(atPath: resolvedVisionPackURL.path) {
            do {
                visionRuntime = try openVisionTower(
                    textModelURL: modelDirectory,
                    context: context,
                    visionPackURL: resolvedVisionPackURL)
                visionCapability = "ready"
            } catch {
                visionRuntime = nil
                visionCapability = Self.unavailableVisionCapability(for: error)
                if visionCapability == "unsupported" {
                    ServerLog.visionRuntimeUnsupported(
                        at: resolvedVisionPackURL, error: error)
                } else {
                    ServerLog.visionPackInvalid(at: resolvedVisionPackURL, error: error)
                }
            }
        } else {
            visionRuntime = nil
            visionCapability = "missing"
        }
        let visionWatch = VisionPackWatch(capability: slotCheckedCapability(
                                            visionCapability, model: model, runner: runner),
                                          packURL: resolvedVisionPackURL,
                                          baseline: packBeforeOpen)
        return ServerModelSession(context: context,
                                  model: model,
                                  tokenizer: tokenizer,
                                  runner: runner,
                                  scratch: scratch,
                                  prefill: PrefillProfile(config: runtime.prefillConfig,
                                                          domain: promptCacheDomain),
                                  maxContext: maxContext,
                                  promptCacheMode: promptCacheMode,
                                  visionRuntime: visionRuntime,
                                  visionCapability: visionWatch.lastKnown,
                                  visionWatch: visionWatch,
                                  visionResidencyPolicy: visionResidencyPolicy)
    }

    private static func promptCacheDomain(
        model: Model, runtime: RuntimeConfiguration, maxContext: Int, templateURL: URL
    ) throws -> ServerPromptCacheDomain {
        func digest(_ data: Data) -> String {
            SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        }
        return ServerPromptCacheDomain(
            modelID: model.modelID,
            sourceSnapshotHash: model.sourceSnapshotHash,
            runtimeProfileHash: digest(Data(runtimeIdentityString(runtime: runtime).utf8)),
            maximumContext: maxContext,
            kvStorage: PrefillKVStorageMode.fp16.rawValue,
            fp16RingEnabled: runtime.fp16RingEnabled,
            templateSHA256: digest(try Data(contentsOf: templateURL)))
    }

    private static func chatTemplateURL(forModelDirectory modelDirectory: URL) throws -> URL {
        guard let folder = GFTokenizer.tokenizerFolder(forModelDirectory: modelDirectory) else {
            throw GFTokenizerError.missingToolTemplate
        }
        let url = folder.appendingPathComponent("chat_template.jinja")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw GFTokenizerError.missingToolTemplate
        }
        return url
    }

    /// A session on a model someone else loaded and goes on using: the Mac
    /// app's decode service, whose chat runs on the same model.
    ///
    /// The owner runs both users through one `ServerCoordinator` and drops this
    /// session before it unloads the model. If the runner is shared as well, it
    /// also calls `releaseKV()` before it writes the KV itself.
    public static func sharing(_ shared: ServerSharedRuntime) throws -> ServerModelSession {
        let capability: String
        if !shared.model.config.family.supportsImageInput
            || !VisionRuntime.isSupported(on: shared.context.device) {
            capability = "unsupported"
        } else if shared.visionRuntime != nil {
            capability = "ready"
        } else if let packURL = shared.visionPackURL,
                  FileManager.default.fileExists(atPath: packURL.path) {
            capability = shared.visionRuntimeError.map(unavailableVisionCapability) ?? "invalid"
        } else {
            capability = "missing"
        }
        let watch = VisionPackWatch(capability: slotCheckedCapability(
                                        capability, model: shared.model, runner: shared.runner),
                                    packURL: shared.visionPackURL,
                                    baseline: shared.visionPackBaseline?.inspection)
        let maxContext = shared.runner.maxContext
        let templateURL = try chatTemplateURL(forModelDirectory: shared.modelDirectory)
        func profile(_ runtime: RuntimeConfiguration) throws -> PrefillProfile {
            PrefillProfile(config: runtime.prefillConfig, domain: try promptCacheDomain(
                model: shared.model, runtime: runtime, maxContext: maxContext,
                templateURL: templateURL))
        }
        return ServerModelSession(
            context: shared.context, model: shared.model, tokenizer: shared.tokenizer,
            runner: shared.runner, scratch: shared.scratch,
            prefill: try profile(shared.configuration),
            prefillChoices: PrefillChoices(
                on: try profile(shared.configuration.withPrefill(true)),
                off: try profile(shared.configuration.withPrefill(false))),
            maxContext: maxContext,
            promptCacheMode: .singlePrefix,
            visionRuntime: watch.lastKnown == "ready" ? shared.visionRuntime : nil,
            visionCapability: watch.lastKnown,
            visionWatch: watch,
            visionResidencyPolicy: shared.visionResidencyPolicy)
    }

    /// Forgets the cached prefix because another user of the runner is about to
    /// write the KV. The next request prefills its whole prompt.
    public func releaseKV() {
        promptCache.invalidate()
    }

    /// Changes how the requests that begin from now on are prefilled. Only for
    /// a shared session: the app lets the user change it without a reload.
    public func setPrefillEnabled(_ isEnabled: Bool) {
        guard let prefillChoices else { return }
        prefill = isEnabled ? prefillChoices.on : prefillChoices.off
    }

    static let tooFewSlotsCapability = "too-few-cache-slots"

    /// Images only run under chunked prefill, which `RealForwardRunner` refuses
    /// below its slot minimum, and only after the image was encoded.
    static func slotCheckedCapability(_ capability: String, model: Model,
                                      runner: any ForwardRunner) -> String {
        slotCheckedCapability(
            capability, slots: model.routedExpertCacheSlotCount(layer: 0),
            runnerNeedsMinimum: runner is RealForwardRunner)
    }

    static func slotCheckedCapability(_ capability: String, slots: Int?,
                                      runnerNeedsMinimum: Bool) -> String {
        guard capability == "ready", runnerNeedsMinimum, let slots,
              slots < RuntimeConfiguration.minimumExpertCacheSlotsForChunkedPrefill
        else { return capability }
        return tooFewSlotsCapability
    }

    static func hardwareVisionCapability(
        supportsVisionRuntime: Bool
    ) -> String? {
        supportsVisionRuntime ? nil : "unsupported"
    }

    static func unavailableVisionCapability(for error: Error) -> String {
        guard let runtimeError = error as? VisionRuntimeError else {
            return "invalid"
        }
        if case .unsupportedKernel = runtimeError {
            return "unsupported"
        }
        return "invalid"
    }

    private init(context: MetalContext,
                 model: Model,
                 tokenizer: GFTokenizer,
                 runner: any ForwardRunner,
                 scratch: RawCompletionScratch,
                 prefill: PrefillProfile,
                 prefillChoices: PrefillChoices? = nil,
                 maxContext: Int,
                 promptCacheMode: ServerPromptCacheMode,
                 visionRuntime: (any VisionTower)?,
                 visionCapability: String,
                 visionWatch: VisionPackWatch,
                 visionResidencyPolicy: VisionResidencyPolicy) {
        self.context = context
        self.model = model
        self.tokenizer = tokenizer
        self.chatDialect = tokenizer.dialect
        self.modelFamily = model.config.family
        self.runner = runner
        self.scratch = scratch
        self.prefill = prefill
        self.prefillChoices = prefillChoices
        self.maxContext = maxContext
        self.promptCacheMode = promptCacheMode
        self.visionRuntime = visionRuntime
        self.visionResidencyPolicy = visionResidencyPolicy
        self.visionCapability = visionCapability
        self.visionWatch = visionWatch
    }

    /// Refuses an image request unless the tower is open and its pack is
    /// still the one checked at startup. Runs before any cache match, so a
    /// cached image turn is not continued past a deleted or replaced pack,
    /// and again after encoding, so features from a pack exchanged in between
    /// never reach the model.
    private func requireVisionPack() throws {
        guard visionRuntime != nil, try visionWatch.check() == "ready" else {
            throw ServerRequestError.invalid(
                message: "image support is unavailable",
                param: "messages", code: "vision_unavailable")
        }
    }

    public func generate(
        _ request: ValidatedChatRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        let prepared = try await prepare(request)
        return try await generate(prepared, onEvent: onEvent)
    }

    public func prepare(_ request: ValidatedChatRequest) async throws -> ServerPreparedRequest {
        do {
            return try prepareRequest(request)
        } catch let error as GFTokenizerError {
            throw Self.clientError(for: error) ?? error
        }
    }

    /// Messages the chat template refuses are the client's to fix.
    static func clientError(for error: GFTokenizerError) -> ServerRequestError? {
        guard case .invalidChatTemplate = error else { return nil }
        return .invalid(message: error.description, param: "messages", code: "invalid_message")
    }

    /// Whether `request` would go on from the cached KV by rendering only its
    /// new turn, although a full render of it is refused. Inkling and Qwen4
    /// render every image prompt in full before the cache is asked.
    static func continuesCache(_ request: ValidatedChatRequest, cache: ServerPromptCache,
                               domain: ServerPromptCacheDomain, tokenizer: GFTokenizer,
                               maxContext: Int) -> Bool {
        guard tokenizer.dialect == .gemma || tokenizer.dialect == .chatml else { return false }
        switch cache.match(domain: domain, request: request, renderedPromptIDs: nil,
                           tokenizer: tokenizer).fitting(maxContext: maxContext) {
        case .hit, .renderThenResume: break
        case .miss, .restore: return false
        }
        // The new turn must not be what the renderer refused.
        guard let marker = MultimodalPrompt.placeholder(for: tokenizer.dialect) else { return true }
        return request.messages.last?.content?.contains(marker) != true
    }

    private func prepareRequest(_ request: ValidatedChatRequest) throws -> ServerPreparedRequest {
        if !request.imageFiles.isEmpty {
            try requireVisionPack()
            try Self.requireNoReservedMarker(request, dialect: tokenizer.dialect)
            try ServerImageTokenBudget.requireFit(
                request, softTokens: try imageSoftTokenCounts(request), tokenizer: tokenizer,
                maxContext: maxContext, layout: visionRuntime?.featureLayout ?? .gemma4,
                continuesCache: {
                    promptCacheMode == .singlePrefix && Self.continuesCache(
                        request, cache: promptCache, domain: prefill.domain,
                        tokenizer: tokenizer, maxContext: maxContext)
                })
        }
        return ServerPreparedRequest(
            request: request,
            promptIDs: request.multimodalMessages == nil ? try renderPrompt(request) : nil)
    }

    /// The encode side of a planned image, bound to this session's runtime.
    private func encodeTurnImage(
        _ image: ServerRequestImages.Planned, visionRuntime: any VisionTower
    ) throws -> VisionFeatures {
        do {
            switch ServerRequestImages.source(for: image) {
            case .plan(let plan):
                return try visionRuntime.encode(
                    plan,
                    languageModel: model,
                    residencyPolicy: visionResidencyPolicy,
                    checkCancellation: { try Task.checkCancellation() })
            case .reopened(let url):
                return try visionRuntime.encodeImage(
                    at: url,
                    languageModel: model,
                    residencyPolicy: visionResidencyPolicy,
                    checkCancellation: { try Task.checkCancellation() })
            }
        } catch {
            // The client only learns that image support is unavailable; the
            // reason has to reach the operator.
            if error is VisionPackError { ServerLog.visionPackUnusable(error: error) }
            throw ServerRequestImages.requestError(forEncodeFailure: error)
        }
    }

    /// Projected token count per image from headers alone; no pixel is decoded
    /// and no scan is walked.
    private func imageSoftTokenCounts(
        _ request: ValidatedChatRequest
    ) throws -> [UUID: Int] {
        guard let visionRuntime else {
            throw ServerRequestError.invalid(
                message: "image support is unavailable",
                param: "messages", code: "vision_unavailable")
        }
        var counts: [UUID: Int] = [:]
        counts.reserveCapacity(request.imageFiles.count)
        for (id, url) in request.imageFiles {
            do {
                counts[id] = try visionRuntime.admissionTokenCount(fileURL: url)
            } catch {
                throw ServerRequestImages.requestError(forUnreadable: error)
            }
        }
        return counts
    }

    /// Whether a failed continuation means that this turn cannot be written
    /// as one, so the whole conversation has to be rendered. A disconnect, an
    /// unreadable image, a missing pack, or a tower or GPU that failed is not
    /// that: a full render would encode every earlier image again and hide
    /// the cause, while the cached prefix is untouched and stays valid.
    static func leavesOnlyAFullRender(_ error: any Error) -> Bool {
        error is MultimodalPromptRendererError || error is MultimodalPrefillInputError
            || error is GFTokenizerError || error is ContinuationExceedsContext
    }

    /// The cached KV plus the new turn reach the context limit.
    struct ContinuationExceedsContext: Error {}

    /// The trailing user turn rendered as a continuation, with only its own
    /// images encoded. Token counts come from geometry, so the turn's shape is
    /// known before any encode.
    private func multimodalContinuation(
        request: ValidatedChatRequest,
        cachedMessageCount: Int
    ) async throws -> MultimodalPrefillInput {
        guard let messages = request.multimodalMessages, let visionRuntime,
              messages.count == cachedMessageCount + 2,
              let turn = messages.last, turn.role == .user,
              turn.toolCalls.isEmpty, turn.toolCallID == nil else {
            throw MultimodalPromptRendererError.placeholderMismatch
        }
        var parts: [MultimodalContinuationPart] = []
        var urls: [URL] = []
        for part in turn.content {
            switch part {
            case .text(let value):
                parts.append(.text(value))
            case .image(let id):
                guard let url = request.imageFiles[id] else {
                    throw MultimodalPromptRendererError.missingImage(id)
                }
                parts.append(.image)
                urls.append(url)
            }
        }
        let images: [ServerRequestImages.Planned]
        do {
            images = try ServerRequestImages.plans(
                for: urls,
                with: visionRuntime,
                checkCancellation: { try Task.checkCancellation() })
        } catch {
            throw ServerRequestImages.requestError(forUnreadable: error)
        }
        let bridge = try tokenizer.encodeMultimodalUserContinuation(
            textAndImages: parts, imageTokenCounts: images.map(\.softTokenCount),
            reasoningEffort: request.reasoningEffort)
        // Before any image is encoded.
        guard (promptCache.kvBackedTokenIDs?.count ?? 0) + bridge.effectiveTokenIDs.count < maxContext else {
            throw ContinuationExceedsContext()
        }
        var spans: [MultimodalImageSpan] = []
        for (range, image) in zip(bridge.imageTokenRanges, images) {
            try Task.checkCancellation()
            let features = try encodeTurnImage(image, visionRuntime: visionRuntime)
            guard features.tokenCount == range.count else {
                // Geometry disagreed with the encode; refuse rather than inject
                // a span of the wrong length.
                throw MultimodalPromptRendererError.placeholderMismatch
            }
            spans.append(MultimodalImageSpan(tokenRange: range, features: features))
            try await ModelTurn.current?.didEncodeImage()
        }
        return try MultimodalPrefillInput(
            effectiveTokenIDs: bridge.effectiveTokenIDs,
            embeddingTokenIDs: bridge.embeddingTokenIDs,
            imageSpans: spans)
    }

    /// Every image planned and the prompt of an Inkling or Qwen4 request laid
    /// out with their token counts; nothing is encoded yet.
    private func imagePromptLayout(
        _ request: ValidatedChatRequest
    ) throws -> ImagePromptLayout {
        guard let messages = request.multimodalMessages, let visionRuntime else {
            throw ServerRequestError.invalid(
                message: "image support is unavailable",
                param: "messages", code: "vision_unavailable")
        }
        let planned: [(id: UUID, image: ServerRequestImages.Planned)]
        do {
            planned = try ServerRequestImages.plannedEntries(
                request.imageFiles,
                with: visionRuntime,
                checkCancellation: { try Task.checkCancellation() })
        } catch {
            throw ServerRequestImages.requestError(forUnreadable: error)
        }
        let images = Dictionary(uniqueKeysWithValues: planned.map { ($0.id, $0.image) })
        do {
            let counts = images.mapValues(\.softTokenCount)
            if tokenizer.dialect == .qwen4 {
                let tokens = try QwenMultimodalPromptRenderer.tokens(
                    messages: messages, imageTokenCounts: counts, tokenizer: tokenizer,
                    tools: request.tools, reasoningEffort: request.reasoningEffort)
                return ImagePromptLayout(tokenIDs: tokens.tokenIDs, imageRanges: tokens.imageRanges,
                                         imageOrder: tokens.imageOrder, images: images)
            }
            let tokens = try InklingMultimodalPromptRenderer.tokens(
                messages: messages, imageTokenCounts: counts, tokenizer: tokenizer,
                tools: request.tools, reasoningEffort: request.reasoningEffort)
            return ImagePromptLayout(tokenIDs: tokens.tokenIDs, imageRanges: tokens.imageRanges,
                                     imageOrder: tokens.imageOrder, images: images)
        } catch let error as MultimodalPromptRendererError {
            throw Self.clientError(for: error) ?? error
        }
    }

    /// The prefill input for the prompt after `cachedTokens`: the images that
    /// start there are encoded and placed; those before it are already in the
    /// KV. Nil when no image is left to place.
    private func encodeImages(
        _ layout: ImagePromptLayout, after cachedTokens: Int
    ) async throws -> MultimodalPrefillInput? {
        guard let visionRuntime else {
            throw ServerRequestError.invalid(
                message: "image support is unavailable",
                param: "messages", code: "vision_unavailable")
        }
        let ids = layout.tokenIDs
        var spans: [MultimodalImageSpan] = []
        for (range, id) in zip(layout.imageRanges, layout.imageOrder)
        where range.lowerBound >= cachedTokens {
            try Task.checkCancellation()
            guard let image = layout.images[id] else {
                throw MultimodalPromptRendererError.missingImage(id)
            }
            let features = try encodeTurnImage(image, visionRuntime: visionRuntime)
            guard features.tokenCount == range.count else {
                throw ServerRequestError.invalid(
                    message: "an image changed while the request was read",
                    param: "messages", code: "invalid_image")
            }
            spans.append(MultimodalImageSpan(
                tokenRange: (range.lowerBound - cachedTokens)..<(range.upperBound - cachedTokens),
                features: features))
            try await ModelTurn.current?.didEncodeImage()
        }
        guard !spans.isEmpty else { return nil }
        let suffix = Array(ids.dropFirst(cachedTokens))
        return try MultimodalPrefillInput(effectiveTokenIDs: suffix, embeddingTokenIDs: suffix,
                                          imageSpans: spans)
    }

    private func renderMultimodal(
        _ request: ValidatedChatRequest
    ) async throws -> MultimodalPrefillInput {
        guard let messages = request.multimodalMessages, let visionRuntime else {
            throw ServerRequestError.invalid(
                message: "image support is unavailable",
                param: "messages", code: "vision_unavailable")
        }
        do {
            var features: [UUID: VisionFeatures] = [:]
            // Scoped, so the plans — up to `maximumOpenPlans` live ImageIO
            // descriptors — are released before the render walks the whole
            // history, rather than held across it.
            do {
                let planned: [(id: UUID, image: ServerRequestImages.Planned)]
                do {
                    planned = try ServerRequestImages.plannedEntries(
                        request.imageFiles,
                        with: visionRuntime,
                        checkCancellation: { try Task.checkCancellation() })
                } catch {
                    throw ServerRequestImages.requestError(forUnreadable: error)
                }
                // Refuses what the render below would, before any encode.
                _ = try MultimodalPrompt.tokenCount(
                    messages: messages,
                    imageTokenCounts: Dictionary(uniqueKeysWithValues: planned.map {
                        ($0.id, $0.image.softTokenCount)
                    }),
                    tokenizer: tokenizer, tools: request.tools, reasoningEffort: request.reasoningEffort)
                features.reserveCapacity(planned.count)
                for entry in planned {
                    try Task.checkCancellation()
                    features[entry.id] = try encodeTurnImage(
                        entry.image, visionRuntime: visionRuntime)
                    try await ModelTurn.current?.didEncodeImage()
                }
            }
            return try MultimodalPrompt.render(
                messages: messages,
                featuresByID: features,
                tokenizer: tokenizer,
                tools: request.tools,
                reasoningEffort: request.reasoningEffort)
        } catch let error as MultimodalPromptRendererError {
            throw Self.clientError(for: error) ?? error
        }
    }

    /// Refuses vision-marker text in a Qwen 3.6 image conversation (Qwen4
    /// keeps such text as ordinary text). The cache continues a hit by tokenizing only the new turn's text, which would let
    /// marker text through that a full render refuses. Part of `prepare`, so
    /// the refusal does not depend on the cache and still has its HTTP status:
    /// a streamed answer starts only after it.
    static func requireNoReservedMarker(
        _ request: ValidatedChatRequest, dialect: ChatDialect
    ) throws {
        guard dialect == .chatml, let messages = request.multimodalMessages else { return }
        do {
            try QwenMultimodalPromptRenderer.requireNoReservedMarker(
                messages: messages, tools: request.tools)
        } catch let error as MultimodalPromptRendererError {
            throw clientError(for: error) ?? error
        }
    }

    /// Renderer failures a client can cause with its own message content are
    /// request rejections, not server errors; the rest stay opaque and surface
    /// as 500s because they mean the server's own layout went wrong.
    static func clientError(
        for error: MultimodalPromptRendererError
    ) -> ServerRequestError? {
        switch error {
        case .reservedImageMarker:
            .invalid(
                message: "message text contains a reserved image placeholder token",
                param: "messages", code: "invalid_message")
        case .placeholderMismatch:
            .invalid(
                message: "message content could not be aligned with its images",
                param: "messages", code: "invalid_message")
        case .emptyMessages, .emptyContent:
            .invalid(
                message: "multimodal messages must not be empty",
                param: "messages", code: "invalid_message")
        case .imageOutsideUserMessage:
            .invalid(
                message: "images are only supported in user messages",
                param: "messages", code: "invalid_message")
        case .missingImage, .unexpectedImage:
            nil
        }
    }

    public func generate(
        _ prepared: ServerPreparedRequest,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        let request = prepared.request
        var completionStarted = false
        var completed = false
        defer {
            // Rendering, planning and image encoding touch no KV state, so a
            // request that fails or is cancelled before the completion starts
            // leaves the cache exactly as the last completed request left it.
            // Image encoding is seconds long, so this window is not rare.
            if completionStarted, !completed {
                promptCache.invalidate()
                runner.reset()
                // A failed or abandoned request leaves no snapshot to return
                // to, so its storage (up to ~170 MiB on Inkling, ~62 MiB on
                // Qwen4) goes too. A plain miss keeps it for the next turn's
                // snapshot.
                (runner as? any PromptStateSnapshotting)?.discardPromptSnapshot()
            }
        }
        // Fixed for the whole request: the setting may change while it runs, and
        // the prefix has to be stored under what produced it.
        let prefill = self.prefill
        let needsToolTemplate = Self.usesToolTemplate(request)
        let isMultimodal = request.multimodalMessages != nil
        if isMultimodal {
            try requireVisionPack()
        }

        // Matched before any image is encoded. A multimodal hit continues from
        // the cached KV, so the images already inside that prefix are never
        // re-encoded; only a full-prefill miss needs them.
        let renderedTextIDs: [Int32]? = isMultimodal
            ? nil : try (prepared.promptIDs ?? renderPrompt(request))
        // Inkling and Qwen4 lay out the whole image prompt from the images'
        // headers, so the cache can compare it before any image is encoded.
        let imageLayout: ImagePromptLayout? = isMultimodal
            && (tokenizer.dialect == .inkling || tokenizer.dialect == .qwen4)
            ? try imagePromptLayout(request) : nil
        var cacheMatch: ServerPromptCacheMatch = .miss
        if promptCacheMode == .singlePrefix {
            if let imageLayout {
                cacheMatch = promptCache.matchImagePrefix(
                    domain: prefill.domain,
                    request: request,
                    promptIDs: imageLayout.tokenIDs,
                    imageRanges: imageLayout.imageRanges)
            } else {
                cacheMatch = promptCache.match(
                    domain: prefill.domain,
                    request: request,
                    renderedPromptIDs: renderedTextIDs,
                    tokenizer: tokenizer)
            }
        }
        cacheMatch = cacheMatch.fitting(maxContext: maxContext)
        let effectivePromptIDs: [Int32]
        let completionStart: RawCompletionStart
        var multimodalInput: MultimodalPrefillInput?
        switch cacheMatch {
        case .hit(let effective, let cached):
            effectivePromptIDs = effective
            completionStart = .resume(cachedPromptTokens: cached)
            // Only the images after the cached prefix are encoded.
            if let imageLayout {
                multimodalInput = try await encodeImages(imageLayout, after: cached)
            }
        case .restore(let effective, let snapshot):
            // Back to the end of the previous prompt; the rest, the canonical
            // assistant turn included, is prefilled. Only the images after
            // that point are encoded.
            ServerLog.promptCacheRestore(cachedTokens: snapshot.state.position)
            effectivePromptIDs = effective
            completionStart = .restore(snapshot)
            if let imageLayout {
                multimodalInput = try await encodeImages(
                    imageLayout, after: snapshot.state.position)
            }
        case .renderThenResume(let cached):
            // Build the new turn as a continuation on the cached KV rather than
            // re-rendering history: the KV holds tokens the model generated, and
            // a fresh render re-tokenises that assistant text, so the two cannot
            // be compared. Only this turn's images are encoded.
            do {
                let bridge = try await multimodalContinuation(
                    request: request,
                    cachedMessageCount: promptCache.inputMessageCount ?? 0)
                effectivePromptIDs = (promptCache.kvBackedTokenIDs ?? [])
                    + bridge.effectiveTokenIDs
                multimodalInput = bridge
                completionStart = .resume(cachedPromptTokens: cached)
            } catch where Self.leavesOnlyAFullRender(error) {
                try requireVisionPack()
                ServerLog.promptCacheMiss(reason: error is ContinuationExceedsContext
                    ? .continuationExceedsContext : .continuationBridgeUnavailable)
                let rendered = try await renderMultimodal(request)
                effectivePromptIDs = rendered.effectiveTokenIDs
                multimodalInput = rendered
                completionStart = .reset
            }
        case .miss(let reason):
            if promptCacheMode == .singlePrefix {
                ServerLog.promptCacheMiss(reason: reason)
            }
            if let renderedTextIDs {
                effectivePromptIDs = renderedTextIDs
                multimodalInput = nil
            } else if let imageLayout {
                effectivePromptIDs = imageLayout.tokenIDs
                multimodalInput = try await encodeImages(imageLayout, after: 0)
            } else {
                let rendered = try await renderMultimodal(request)
                effectivePromptIDs = rendered.effectiveTokenIDs
                multimodalInput = rendered
            }
            completionStart = .reset
        }
        if multimodalInput != nil {
            try requireVisionPack()
        }
        // What the template renders versus what actually prefills: on a text
        // cache hit the two genuinely differ, and that difference is the point
        // of the rendered/effective split in the failure diagnostics. A
        // multimodal resume has no full render to compare against, so the
        // effective ids stand in.
        let renderedPromptIDs = renderedTextIDs ?? effectivePromptIDs
        guard effectivePromptIDs.count < maxContext else {
            throw ServerRequestError.invalid(
                message: "effective prompt exceeds the configured context",
                param: "messages",
                code: "context_length_exceeded")
        }

        var config = request.generationConfig
        config.maxNewTokens = min(
            request.maximumCompletionTokens,
            maxContext - effectivePromptIDs.count)
        config.stopStrings = []

        let decoder = needsToolTemplate
            ? StructuredAssistantDecoder(
                tokenizer: tokenizer,
                allowedTools: Set(request.tools.map(\.name)),
                promptIDs: effectivePromptIDs)
            : nil
        var stopMatcher = StreamingStopMatcher(stops: request.generationConfig.stopStrings)
        var content = ""
        var reasoning = ""
        var calls: [ParsedToolCall] = []
        var decodingError: Error?
        var shouldStop = false

        // Only now does the run touch the KV. Until here a miss leaves the
        // entry alone, so a request that fails or is cancelled while its
        // images are encoded does not cost the previous conversation its KV.
        if case .reset = completionStart { promptCache.invalidate() }
        completionStarted = true
        let result = try await runRawCompletion(
            producer: runner,
            tokenizer: tokenizer,
            promptIds: effectivePromptIDs,
            multimodalInput: multimodalInput,
            config: config,
            context: context,
            scratch: scratch,
            // Image spans only run under chunked prefill, and the app can share a
            // model that was loaded with prefill off.
            prefillConfig: multimodalInput == nil
                ? prefill.config
                : prefill.config.coercedForImagePrompt() ?? prefill.config,
            start: completionStart,
            capturePromptSnapshot: promptCacheMode == .singlePrefix,
            shouldStop: { shouldStop }) { progress in
                guard decodingError == nil else { return }
                do {
                    func handle(_ events: [StructuredAssistantEvent]) {
                        for event in events {
                            switch event {
                            case .content(let text):
                                let visible = stopMatcher.push(text)
                                if !visible.isEmpty {
                                    content += visible
                                    onEvent(.content(visible))
                                }
                                if stopMatcher.isStopped { shouldStop = true }
                            case .toolCall(let call):
                                calls.append(call)
                                onEvent(.toolCall(call))
                            }
                        }
                    }
                    switch progress {
                    case .prefill:
                        break
                    case .token(_, let tokenID, let delta):
                        let events = if let decoder {
                            try decoder.consume(tokenID: tokenID, delta: delta)
                        } else {
                            delta.isEmpty ? [] : [StructuredAssistantEvent.content(delta)]
                        }
                        handle(events)
                    case .reasoning(let text):
                        reasoning += text
                        onEvent(.reasoning(text))
                    case .tail(let text):
                        // The flush tail is not tied to a token ID, so it must
                        // go through the decoder's channel state explicitly;
                        // appending it directly would leak text held back
                        // inside the thought channel or a tool call.
                        let events = if let decoder {
                            try decoder.consumeTail(text)
                        } else {
                            text.isEmpty ? [] : [StructuredAssistantEvent.content(text)]
                        }
                        handle(events)
                    }
                } catch {
                    decodingError = error
                    shouldStop = true
                }
        }
        func structuredFailure(
            kind: StructuredOutputFailureKind,
            cause: StructuredOutputFailureCause
        ) -> StructuredOutputFailure {
            StructuredOutputFailure(
                kind: kind,
                cause: cause,
                diagnostics: StructuredOutputFailureDiagnostics(
                    renderedPromptIDs: renderedPromptIDs ?? effectivePromptIDs,
                    effectivePromptIDs: effectivePromptIDs,
                    result: result,
                    maxCompletionTokens: config.maxNewTokens,
                    decodedCalls: calls.count,
                    visibleBytes: content.utf8.count,
                    stopStringMatched: stopMatcher.isStopped,
                    toolStartID: tokenizer.toolCallStartID,
                    toolEndID: tokenizer.toolCallEndID,
                    toolResponseID: tokenizer.toolResponseID,
                    toolResponseEndID: tokenizer.toolResponseEndID))
        }
        if let decodingError {
            throw structuredFailure(
                kind: .decoderConsume,
                cause: .classify(decodingError))
        }
        do {
            try decoder?.finish()
        } catch {
            throw structuredFailure(
                kind: .decoderFinish,
                cause: .classify(error))
        }
        if needsToolTemplate, result.reason == .toolCalls, calls.isEmpty {
            throw structuredFailure(kind: .orphanToolResponse, cause: .none)
        }
        let tail = stopMatcher.finish()
        if !tail.isEmpty {
            content += tail
            onEvent(.content(tail))
        }
        let reason: String
        if !calls.isEmpty {
            reason = "tool_calls"
        } else if result.reason == .maxTokens {
            reason = "length"
        } else {
            reason = "stop"
        }
        // Publishing an image turn is safe now that the entry carries per-message
        // image identity: a later turn whose images differ is refused by
        // `imagesDiverged` rather than resumed onto a KV built from a different
        // picture.
        if promptCacheMode == .singlePrefix {
            let publication = promptCache.publish(
                domain: prefill.domain,
                request: request,
                content: content,
                calls: calls,
                result: result,
                stopStringFiltered: stopMatcher.isStopped)
            ServerLog.promptCachePublication(publication)
        }
        completed = true
        return ServerCompletion(
            content: content,
            toolCalls: calls,
            finishReason: reason,
            usage: OpenAIUsage(promptTokens: result.prefillTokens,
                               completionTokens: result.newTokens,
                               totalTokens: result.prefillTokens + result.newTokens,
                               cachedTokens: result.cachedPromptTokens),
            prefillSeconds: result.prefillSeconds,
            decodeSeconds: result.decodeSeconds,
            reasoningContent: reasoning)
    }

    private func renderPrompt(_ request: ValidatedChatRequest) throws -> [Int32] {
        try Self.renderPrompt(request, tokenizer: tokenizer, maxContext: maxContext)
    }

    static func renderPrompt(_ request: ValidatedChatRequest, tokenizer: GFTokenizer,
                             maxContext: Int) throws -> [Int32] {
        let promptIDs: [Int32]
        if usesToolTemplate(request) {
            promptIDs = try tokenizer.encodeToolChat(
                messages: request.messages,
                tools: request.tools,
                reasoningEffort: request.reasoningEffort)
        } else {
            promptIDs = try tokenizer.encodeChat(
                request.messages, reasoningEffort: request.reasoningEffort)
        }
        guard promptIDs.count < maxContext else {
            throw ServerRequestError.invalid(
                message: "prompt exceeds the configured context",
                param: "messages",
                code: "context_length_exceeded")
        }
        return promptIDs
    }

    private static func usesToolTemplate(_ request: ValidatedChatRequest) -> Bool {
        !request.tools.isEmpty || request.messages.contains {
            $0.role == .developer || $0.role == .tool || !$0.toolCalls.isEmpty
        }
    }
}

/// An image prompt laid out from the images' headers.
struct ImagePromptLayout {
    let tokenIDs: [Int32]
    /// One run of image tokens per image, in prompt order.
    let imageRanges: [Range<Int>]
    let imageOrder: [UUID]
    let images: [UUID: ServerRequestImages.Planned]
}
