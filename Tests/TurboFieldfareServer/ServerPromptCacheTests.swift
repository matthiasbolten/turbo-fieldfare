import Foundation
import Testing

@testable import TurboFieldfare
@testable import TurboFieldfareServerCore

@Suite("Server prompt cache")
struct ServerPromptCacheTests {
    private let domain = ServerPromptCacheDomain(
        modelID: "model",
        sourceSnapshotHash: "snapshot",
        runtimeProfileHash: "profile",
        maximumContext: 16_384,
        kvStorage: "fp16",
        fp16RingEnabled: true,
        templateSHA256: "template")

    @Test(arguments: ServerPromptCachePublishRejection.allCases)
    func publicationExplainsRejectionAndInvalidatesPreviousEntry(_ reason: ServerPromptCachePublishRejection) {
        let initial = request(messages: [.init(role: .user, content: "secret-prompt-sentinel")])
        var cache = ServerPromptCache()
        #expect(cache.publish(domain: domain, request: initial, content: "secret-output-sentinel",
                              calls: [], result: rawResult(prompt: [2], kvBacked: [2, 3], boundary: 106,
                                                          reason: .endOfTurn)) == .published)
        let result = RawDecodeResult(
            prefillTokens: 1, cachedPromptTokens: 0, computedPrefillTokens: 1,
            prefillSeconds: 0, newTokens: 1, decodeSeconds: 0,
            reason: reason == .unsupportedStopReason ? .eos : .endOfTurn,
            kvPosition: reason == .invalidKVPosition ? 3 : (reason == .emptyKV ? 0 : 2),
            kvBackedTokenIDs: reason == .emptyKV ? [] : [2, 3],
            uncommittedBoundaryTokenIDs: reason == .invalidBoundaryCount ? [] : [106],
            withheldTrailingKVTokens: 0)
        let invalidIdentity = request(messages: initial.messages, imageIdentities: [[], ["secret-image"]])
        let publication = cache.publish(
            domain: domain, request: reason == .missingImageIdentity ? invalidIdentity : initial,
            content: "secret-output-sentinel", calls: [], result: result,
            stopStringFiltered: reason == .stopStringFiltered)
        #expect(publication == .rejected(reason))
        #expect(cache.entry == nil)
        #expect(ServerLog.promptCachePublicationMessage(publication) ==
            "prompt cache publication rejected reason=\(reason.rawValue)")
    }

    @Test func publicationRejectionPrecedenceIsDeterministic() {
        let initial = request(messages: [.init(role: .user, content: "private")], imageIdentities: [[], []])
        var cache = ServerPromptCache()
        for (position, ids, boundary, filtered, stop, expected) in [
            (1, [Int32](), [Int32](), true, StopReason.eos, ServerPromptCachePublishRejection.invalidKVPosition),
            (0, [], [], true, .eos, .emptyKV),
            (1, [2], [], true, .eos, .invalidBoundaryCount),
            (1, [2], [106], true, .eos, .stopStringFiltered),
            (1, [2], [106], false, .eos, .unsupportedStopReason),
            (1, [2], [106], false, .endOfTurn, .missingImageIdentity),
        ] {
            let result = RawDecodeResult(
                prefillTokens: 1, cachedPromptTokens: 0, computedPrefillTokens: 1,
                prefillSeconds: 0, newTokens: 1, decodeSeconds: 0, reason: stop,
                kvPosition: position, kvBackedTokenIDs: ids,
                uncommittedBoundaryTokenIDs: boundary, withheldTrailingKVTokens: 0)
            #expect(cache.publish(domain: domain, request: initial, content: "private", calls: [],
                                  result: result, stopStringFiltered: filtered) == .rejected(expected))
        }
    }

    @Test func textContinuationUsesActualGeneratedHistoryAndOnlyPrefillsSuffix() async throws {
        let tokenizer = try await GFTokenizer.load()
        let initial = request(messages: [
            GFTokenizer.Message(role: .user, content: "first"),
        ])
        let initialPrompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(initial.messages),
            addBOS: false)
        let generated = tokenizer.encode("answer", addBOS: false)
        let kvBacked = initialPrompt + generated
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain,
            request: initial,
            content: "answer",
            calls: [],
            result: rawResult(
                prompt: initialPrompt,
                kvBacked: kvBacked,
                boundary: tokenizer.endOfTurnID,
                reason: .endOfTurn))

        let continuation = request(messages: initial.messages + [
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "second"),
        ])
        let rendered = tokenizer.encode(
            try tokenizer.applyChatTemplate(continuation.messages),
            addBOS: false)
        let match = cache.match(
            domain: domain,
            request: continuation,
            renderedPromptIDs: rendered,
            tokenizer: tokenizer)

        guard case .hit(let effective, let cached) = match else {
            Issue.record("expected text continuation hit")
            return
        }
        let bridge = tokenizer.encodeTextContinuation(userContent: "second")
        #expect(cached == kvBacked.count)
        #expect(effective == kvBacked + bridge)
        #expect(!rendered.prefix(kvBacked.count).elementsEqual(kvBacked))
        #expect(effective[cached] == tokenizer.endOfTurnID)
    }

    @Test func missDiagnosticsSeparateNoEntryDomainAndToolsBeforePrefixReuse() async throws {
        // The public cache used one unusable-entry reason for all three. A
        // matching token prefix must still never bypass domain or tool checks.
        let tokenizer = try await GFTokenizer.load()
        let initial = request(messages: [.init(role: .user, content: "first")])
        let prefix: [Int32] = [2, 3]
        var cache = ServerPromptCache()
        #expect(cache.match(domain: domain, request: initial, renderedPromptIDs: prefix + [4],
                            tokenizer: tokenizer).missReason == .noEntry)
        cache.publish(domain: domain, request: initial, content: "answer", calls: [],
                      result: rawResult(prompt: [2], kvBacked: prefix, boundary: 106, reason: .endOfTurn))
        let otherDomain = ServerPromptCacheDomain(
            modelID: domain.modelID, sourceSnapshotHash: domain.sourceSnapshotHash,
            runtimeProfileHash: "different-runtime", maximumContext: domain.maximumContext,
            kvStorage: domain.kvStorage, fp16RingEnabled: domain.fp16RingEnabled,
            templateSHA256: domain.templateSHA256)
        #expect(cache.match(domain: otherDomain, request: initial, renderedPromptIDs: prefix + [4],
                            tokenizer: tokenizer).missReason == .domainChanged)
        let tools = [GFTokenizer.FunctionDefinition(
            name: "read", description: "Read a file.", parameters: .object(["type": .string("object")]))]
        let changedTools = request(messages: initial.messages, tools: tools)
        #expect(cache.match(domain: domain, request: changedTools, renderedPromptIDs: prefix + [4],
                            tokenizer: tokenizer).missReason == .toolsChanged)
        #expect(cache.match(domain: domain, request: initial, renderedPromptIDs: prefix + [4],
                            tokenizer: tokenizer) == .hit(effectivePromptIDs: prefix + [4], cachedPromptTokens: 2))
    }

    @Test func capturedOpenCodeToolResultUsesFrozenToolBoundary() async throws {
        let tokenizer = try await GFTokenizer.load()
        let initial = try validatedFixture("opencode-1.15.11-initial.json")
        let continuation = try validatedFixture("opencode-1.15.11-tool-result.json")
        let initialPrompt = try tokenizer.encodeToolChat(
            messages: initial.messages,
            tools: initial.tools)
        let assistant = continuation.messages[initial.messages.count]
        let prefix = try tokenizer.encodeToolChat(
            messages: initial.messages + [assistant],
            tools: initial.tools)
        let callStart = try #require(prefix.lastIndex(of: tokenizer.toolCallStartID))
        let callEnd = try #require(prefix.lastIndex(of: tokenizer.toolCallEndID))
        let generatedCall = Array(prefix[callStart...callEnd])
        let kvBacked = initialPrompt + generatedCall
        let historicalCall = try #require(assistant.toolCalls.first)
        let parsedCall = ParsedToolCall(
            id: historicalCall.id,
            name: historicalCall.name,
            arguments: historicalCall.arguments,
            argumentsJSON: try historicalCall.arguments.encoded())
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain,
            request: initial,
            content: "",
            calls: [parsedCall],
            result: rawResult(
                prompt: initialPrompt,
                kvBacked: kvBacked,
                boundary: tokenizer.toolResponseID,
                reason: .toolCalls))
        let rendered = try tokenizer.encodeToolChat(
            messages: continuation.messages,
            tools: continuation.tools)

        let match = cache.match(
            domain: domain,
            request: continuation,
            renderedPromptIDs: rendered,
            tokenizer: tokenizer)

        guard case .hit(let effective, let cached) = match else {
            Issue.record("expected captured OpenCode tool-result hit")
            return
        }
        let bridge = try tokenizer.encodeToolResultContinuation(
            cachedMessages: initial.messages,
            assistant: assistant,
            incomingMessages: continuation.messages,
            tools: continuation.tools)
        #expect(cached == kvBacked.count)
        #expect(effective == kvBacked + bridge)
        #expect(bridge.first == tokenizer.toolResponseID)
        #expect(!rendered.prefix(kvBacked.count).elementsEqual(kvBacked))
    }

    /// A model that repeats a tool call verbatim must keep its cache.
    ///
    /// The repeat renders to a token sequence the history already contains, so
    /// the old unique-match rule refused the bridge and the conversation
    /// stayed uncached from the first verbatim repeat on; the boundary is
    /// resolved by position instead. A bridge that cannot render is still a
    /// named condition rather than a swallowed one — the divergent-history
    /// shape at the end still refuses — but with message-equal leading history
    /// the pinned render is deterministic, so `.bridgeRenderFailed` inside
    /// `match` is defense in depth rather than a reachable outcome.
    @Test func aRepeatedToolCallResolvesByPositionAndHits() async throws {
        let tokenizer = try await GFTokenizer.load()
        let call = GFTokenizer.HistoricalToolCall(
            id: "call_repeat", name: "read", arguments: .object(["path": .string("a.txt")]))
        let tools = [GFTokenizer.FunctionDefinition(
            name: "read",
            description: "Read a file.",
            parameters: .object(["type": .string("object")]))]
        let earlier: [GFTokenizer.Message] = [
            GFTokenizer.Message(role: .user, content: "read a.txt"),
            GFTokenizer.Message(role: .assistant, content: nil, toolCalls: [call]),
            GFTokenizer.Message(role: .tool, content: "contents", toolCallID: call.id),
            GFTokenizer.Message(role: .user, content: "read it again"),
        ]
        let cached = request(messages: earlier, tools: tools)
        let assistant = GFTokenizer.Message(
            role: .assistant, content: nil, toolCalls: [call])
        let prefix = try tokenizer.encodeToolChat(
            messages: earlier + [assistant], tools: tools)
        // The KV holds what the model generated, not a fresh render of it, so
        // the cheap prefix path cannot match and the bridge is what decides.
        let initialPrompt = try tokenizer.encodeToolChat(
            messages: earlier, tools: tools)
        let callStart = try #require(prefix.lastIndex(of: tokenizer.toolCallStartID))
        let callEnd = try #require(prefix.lastIndex(of: tokenizer.toolCallEndID))
        let kvBacked = initialPrompt + Array(prefix[callStart...callEnd])
        let parsed = ParsedToolCall(
            id: call.id, name: call.name, arguments: call.arguments,
            argumentsJSON: try call.arguments.encoded())
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain,
            request: cached,
            content: "",
            calls: [parsed],
            result: rawResult(
                prompt: initialPrompt,
                kvBacked: kvBacked,
                boundary: tokenizer.toolResponseID,
                reason: .toolCalls))

        let continuation = request(
            messages: earlier + [
                assistant,
                GFTokenizer.Message(
                    role: .tool, content: "contents", toolCallID: call.id),
            ],
            tools: tools)
        let bridge = try tokenizer.encodeToolResultContinuation(
            cachedMessages: earlier,
            assistant: assistant,
            incomingMessages: continuation.messages,
            tools: tools)
        // The bridge continues from the cached repeat, not its earlier
        // identical twin. Both twins are followed by a tool response, so the
        // first-token check alone cannot tell them apart; a twin-anchored
        // bridge would replay the first response and the repeated call turn.
        #expect(bridge.first == tokenizer.toolResponseID)
        #expect(bridge.filter { $0 == tokenizer.toolResponseID }.count == 1)
        #expect(!bridge.contains(tokenizer.toolCallStartID))

        let match = cache.match(
            domain: domain,
            request: continuation,
            renderedPromptIDs: try tokenizer.encodeToolChat(
                messages: continuation.messages, tools: tools),
            tokenizer: tokenizer)

        guard case .hit(let effective, let cached) = match else {
            Issue.record("expected repeated-call tool-result hit")
            return
        }
        #expect(cached == kvBacked.count)
        #expect(effective == kvBacked + bridge)

        // A cached history that diverged from the incoming one cannot anchor
        // the repeated sequence by position, and the ambiguous fallback still
        // refuses rather than guessing a twin.
        let diverged = [GFTokenizer.Message(role: .user, content: "read b.txt")]
            + earlier.dropFirst()
        #expect(throws: (any Error).self) {
            try tokenizer.encodeToolResultContinuation(
                cachedMessages: diverged,
                assistant: assistant,
                incomingMessages: continuation.messages,
                tools: tools)
        }
    }

    /// The prompt-cache domain used to cover six configuration fields and
    /// nothing else, while roughly nineteen `TURBO_FIELDFARE_VISION_*` switches
    /// select kernels - one of them set to `0` picks a different attention path
    /// and costs 55% of the encode. A prefix built under one selection could be
    /// resumed under another with nothing recording the change.
    @Test func runtimeIdentityCoversTheSwitchesThatSelectKernels() {
        let runtime = RuntimeConfiguration()
        let plain = ServerModelSession.runtimeIdentityString(
            runtime: runtime, environment: [:])
        let switched = ServerModelSession.runtimeIdentityString(
            runtime: runtime,
            environment: ["TURBO_FIELDFARE_VISION_ATTENTION_MPP": "0"])
        #expect(plain != switched, "a kernel switch did not change cache identity")

        // Unrelated variables stay out of it, or every shell would invalidate.
        #expect(ServerModelSession.runtimeIdentityString(
            runtime: runtime, environment: ["PATH": "/usr/bin"]) == plain)

        // Stable for the same input, and order-independent.
        #expect(ServerModelSession.runtimeIdentityString(
            runtime: runtime,
            environment: ["TURBO_FIELDFARE_B": "1", "TURBO_FIELDFARE_A": "1"])
            == ServerModelSession.runtimeIdentityString(
                runtime: runtime,
                environment: ["TURBO_FIELDFARE_A": "1", "TURBO_FIELDFARE_B": "1"]))

        // And the value matters, not just the name.
        #expect(ServerModelSession.runtimeIdentityString(
            runtime: runtime, environment: ["TURBO_FIELDFARE_VISION_ATTENTION_MPP": "1"])
            != switched)
    }

    @Test func mismatchedLineageDomainAndUnsafeStopsMiss() async throws {
        let tokenizer = try await GFTokenizer.load()
        let initial = request(messages: [
            GFTokenizer.Message(role: .user, content: "first"),
        ])
        let prompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(initial.messages),
            addBOS: false)
        var cache = ServerPromptCache()

        for reason in [StopReason.stopString, .eos] {
            cache.publish(
                domain: domain,
                request: initial,
                content: "answer",
                calls: [],
                result: rawResult(
                    prompt: prompt,
                    kvBacked: prompt,
                    boundary: tokenizer.eosID,
                    reason: reason))
            #expect(cache.entry == nil)
        }

        cache.publish(
            domain: domain,
            request: initial,
            content: "answer",
            calls: [],
            result: rawResult(
                prompt: prompt,
                kvBacked: prompt + tokenizer.encode("answer", addBOS: false),
                boundary: tokenizer.endOfTurnID,
                reason: .endOfTurn))
        let changed = request(messages: [
            GFTokenizer.Message(role: .user, content: "changed"),
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "second"),
        ])
        let rendered = tokenizer.encode(
            try tokenizer.applyChatTemplate(changed.messages),
            addBOS: false)
        // A changed first message is a diverged history, and the miss now says
        // so rather than arriving as an anonymous one.
        #expect(cache.match(
            domain: domain,
            request: changed,
            renderedPromptIDs: rendered,
            tokenizer: tokenizer).missReason == .historyDiverged)
    }

    @Test func tailCompletedStopStringDoesNotPublishPrefix() async throws {
        let tokenizer = try await GFTokenizer.load()
        let initial = request(messages: [
            GFTokenizer.Message(role: .user, content: "first"),
        ])
        let prompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(initial.messages),
            addBOS: false)
        var matcher = StreamingStopMatcher(stops: ["🌳stop"])
        #expect(matcher.push("answer 🌳") == "answer ")
        #expect(matcher.push("stop") == "")
        #expect(matcher.isStopped)

        var cache = ServerPromptCache()
        cache.publish(
            domain: domain,
            request: initial,
            content: "answer ",
            calls: [],
            result: rawResult(
                prompt: prompt,
                kvBacked: prompt,
                boundary: tokenizer.endOfTurnID,
                reason: .endOfTurn),
            stopStringFiltered: matcher.isStopped)
        #expect(cache.entry == nil)
    }

    /// Why `ServerModelSession.generate` must never publish a multimodal turn.
    ///
    /// This cache identifies a prefix by its flattened message text, and image
    /// parts contribute nothing to that. An image turn's KV holds rows built
    /// from projected image features, but its cached `inputMessages` are just
    /// the text. A later text-only continuation of that conversation — a client
    /// that resends the history without the `image_url` parts — then matches,
    /// and resumes from a prefix whose content it never sent.
    ///
    /// This publishes an image turn directly, bypassing the guard, to show the
    /// cache handing that prefix over. It fails the day the cache learns image
    /// identity, at which point the guard can be relaxed deliberately rather
    /// than by accident.
    @Test func anImageBuiltPrefixWouldBeHandedToATextContinuation() async throws {
        let tokenizer = try await GFTokenizer.load()
        var cache = ServerPromptCache()
        let opening = [GFTokenizer.Message(role: .user, content: "describe this")]

        let imageTurn = ValidatedChatRequest(
            messages: opening,
            multimodalMessages: [MultimodalMessage(
                role: .user,
                content: [.text("describe this"), .image(id: UUID())])],
            imageFiles: [UUID(): URL(fileURLWithPath: "/dev/null")],
            imageIdentities: [["sha-of-the-image"]],
            tools: [],
            stream: false,
            includeUsage: false,
            generationConfig: GenerationConfig(maxNewTokens: 16, temperature: 0),
            maximumCompletionTokens: 16)
        // The condition the session's guard tests.
        #expect(imageTurn.multimodalMessages != nil)

        let prefix = tokenizer.encode(
            try tokenizer.applyChatTemplate(opening), addBOS: false)
        cache.publish(
            domain: domain,
            request: imageTurn,
            content: "a description",
            calls: [],
            result: rawResult(prompt: prefix,
                              kvBacked: prefix + tokenizer.encode("a description", addBOS: false),
                              boundary: tokenizer.endOfTurnID,
                              reason: .endOfTurn))

        // The same conversation, continued, with the image part dropped.
        let continuation = request(messages: opening + [
            GFTokenizer.Message(role: .assistant, content: "a description"),
            GFTokenizer.Message(role: .user, content: "and now?"),
        ])
        #expect(continuation.multimodalMessages == nil)

        let rendered = tokenizer.encode(
            try tokenizer.applyChatTemplate(continuation.messages), addBOS: false)
        let match = cache.match(
            domain: domain,
            request: continuation,
            renderedPromptIDs: rendered,
            tokenizer: tokenizer)
        // Refused by identity now, not by a blanket rule: the entry remembers
        // which image built it, so a client that drops the image parts cannot
        // resume onto a KV holding projected features it never sent. This is
        // what replaced the publish guard in `ServerModelSession.generate`.
        #expect(match.missReason == .imagesDiverged,
                "an image-built prefix was handed to a text continuation")
    }

    /// Image parts contribute nothing to a message's flattened text, so two
    /// prompts differing only in their image compare equal as messages. The
    /// cache must separate them on image content hash.
    @Test func differentImageWithIdenticalTextDoesNotReuseThePrefix() async throws {
        let tokenizer = try await GFTokenizer.load()
        let messages = [GFTokenizer.Message(role: .user, content: "describe")]
        let initial = request(messages: messages, imageIdentities: [["image-a"]])
        let prompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(initial.messages), addBOS: false)
        let kvBacked = prompt + tokenizer.encode("answer", addBOS: false)
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain, request: initial, content: "answer", calls: [],
            result: rawResult(prompt: prompt, kvBacked: kvBacked,
                              boundary: tokenizer.endOfTurnID, reason: .endOfTurn))

        let follow = messages + [
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "and now"),
        ]
        let sameImage = cache.match(
            domain: domain,
            request: request(messages: follow,
                             imageIdentities: [["image-a"], [], []]),
            renderedPromptIDs: nil, tokenizer: tokenizer)
        guard case .hit = sameImage else {
            Issue.record("the same image must continue from the cached prefix")
            return
        }

        let otherImage = cache.match(
            domain: domain,
            request: request(messages: follow,
                             imageIdentities: [["image-b"], [], []]),
            renderedPromptIDs: nil, tokenizer: tokenizer)
        #expect(otherImage.missReason == .imagesDiverged)

        let noImage = cache.match(
            domain: domain,
            request: request(messages: follow, imageIdentities: [[], [], []]),
            renderedPromptIDs: nil, tokenizer: tokenizer)
        #expect(noImage.missReason == .imagesDiverged)
    }

    /// A continuation carrying its own image cannot use the text bridge, but the
    /// cached prefix is still valid, so it resumes after a render instead of
    /// being discarded.
    @Test func continuationCarryingItsOwnImageResumesAfterRender() async throws {
        let tokenizer = try await GFTokenizer.load()
        let messages = [GFTokenizer.Message(role: .user, content: "describe")]
        let initial = request(messages: messages, imageIdentities: [["image-a"]])
        let prompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(initial.messages), addBOS: false)
        let kvBacked = prompt + tokenizer.encode("answer", addBOS: false)
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain, request: initial, content: "answer", calls: [],
            result: rawResult(prompt: prompt, kvBacked: kvBacked,
                              boundary: tokenizer.endOfTurnID, reason: .endOfTurn))

        let follow = messages + [
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "and this one"),
        ]
        let match = cache.match(
            domain: domain,
            request: request(messages: follow,
                             imageIdentities: [["image-a"], [], ["image-b"]]),
            renderedPromptIDs: nil, tokenizer: tokenizer)
        // The history and its images match, so this resumes via a render
        // rather than throwing the cached prefix away.
        #expect(match == .renderThenResume(cachedPromptTokens: kvBacked.count))
    }

    // MARK: - Image identity revalidation

    /// Publishing after each turn must keep an image conversation reusable
    /// indefinitely, not only for the first follow-up.
    @Test func imageConversationKeepsReusingAcrossManyTurns() async throws {
        let tokenizer = try await GFTokenizer.load()
        var messages = [GFTokenizer.Message(role: .user, content: "describe")]
        var identities: [[String]] = [["image-a"]]
        var cache = ServerPromptCache()

        var prompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(messages), addBOS: false)
        var kvBacked = prompt + tokenizer.encode("answer 0", addBOS: false)
        cache.publish(
            domain: domain,
            request: request(messages: messages, imageIdentities: identities),
            content: "answer 0", calls: [],
            result: rawResult(prompt: prompt, kvBacked: kvBacked,
                              boundary: tokenizer.endOfTurnID, reason: .endOfTurn))

        for turn in 1...5 {
            messages.append(GFTokenizer.Message(
                role: .assistant, content: "answer \(turn - 1)"))
            messages.append(GFTokenizer.Message(
                role: .user, content: "follow up \(turn)"))
            identities.append([])
            identities.append([])
            let follow = request(messages: messages, imageIdentities: identities)
            let match = cache.match(
                domain: domain, request: follow,
                renderedPromptIDs: nil, tokenizer: tokenizer)
            guard case .hit(let effective, let cached) = match else {
                Issue.record("turn \(turn) lost the cached image prefix")
                return
            }
            #expect(cached == kvBacked.count)
            prompt = effective
            kvBacked = effective + tokenizer.encode("answer \(turn)", addBOS: false)
            cache.publish(
                domain: domain, request: follow,
                content: "answer \(turn)", calls: [],
                result: rawResult(prompt: prompt, kvBacked: kvBacked,
                                  boundary: tokenizer.endOfTurnID,
                                  reason: .endOfTurn))
        }
    }

    /// Identity must distinguish a message's images by content, by count, and
    /// by order within the message.
    @Test func multipleImagesAreDistinguishedByContentCountAndOrder() async throws {
        let tokenizer = try await GFTokenizer.load()
        let messages = [GFTokenizer.Message(role: .user, content: "compare")]
        let all = ["img-1", "img-2", "img-3", "img-4"]
        let initial = request(messages: messages, imageIdentities: [all])
        let prompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(messages), addBOS: false)
        let kvBacked = prompt + tokenizer.encode("answer", addBOS: false)
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain, request: initial, content: "answer", calls: [],
            result: rawResult(prompt: prompt, kvBacked: kvBacked,
                              boundary: tokenizer.endOfTurnID, reason: .endOfTurn))

        let follow = messages + [
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "again"),
        ]
        func match(_ leading: [String]) -> ServerPromptCacheMatch {
            cache.match(
                domain: domain,
                request: request(messages: follow,
                                 imageIdentities: [leading, [], []]),
                renderedPromptIDs: nil, tokenizer: tokenizer)
        }
        guard case .hit = match(all) else {
            Issue.record("identical four-image prefix must reuse")
            return
        }
        #expect(match(["img-1", "img-2", "img-4", "img-3"]).missReason == .imagesDiverged)
        #expect(match(["img-1", "img-2", "img-3"]).missReason == .imagesDiverged)
        #expect(match(all + ["img-5"]).missReason == .imagesDiverged)
        #expect(match(["img-1", "img-9", "img-3", "img-4"]).missReason == .imagesDiverged)
    }

    /// The same image moved to a different message is a different prompt, even
    /// though the flattened text and the multiset of images are unchanged.
    @Test func movingAnImageBetweenMessagesMisses() async throws {
        let tokenizer = try await GFTokenizer.load()
        let messages = [
            GFTokenizer.Message(role: .user, content: "one"),
            GFTokenizer.Message(role: .assistant, content: "ok"),
            GFTokenizer.Message(role: .user, content: "two"),
        ]
        let initial = request(messages: messages,
                              imageIdentities: [["image-a"], [], []])
        let prompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(messages), addBOS: false)
        let kvBacked = prompt + tokenizer.encode("answer", addBOS: false)
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain, request: initial, content: "answer", calls: [],
            result: rawResult(prompt: prompt, kvBacked: kvBacked,
                              boundary: tokenizer.endOfTurnID, reason: .endOfTurn))

        let follow = messages + [
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "three"),
        ]
        let moved = cache.match(
            domain: domain,
            request: request(messages: follow,
                             imageIdentities: [[], [], ["image-a"], [], []]),
            renderedPromptIDs: nil, tokenizer: tokenizer)
        #expect(moved.missReason == .imagesDiverged)
    }

    /// A multimodal request whose identity array does not line up with its
    /// messages must neither publish nor match, since it cannot be told apart
    /// from a request carrying a different image.
    @Test func malformedImageIdentityIsFailClosed() async throws {
        let tokenizer = try await GFTokenizer.load()
        let messages = [GFTokenizer.Message(role: .user, content: "describe")]
        let prompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(messages), addBOS: false)
        let kvBacked = prompt + tokenizer.encode("answer", addBOS: false)
        let malformed = ValidatedChatRequest(
            messages: messages,
            multimodalMessages: [MultimodalMessage(
                role: .user, content: [.image(id: UUID()), .text("describe")])],
            imageFiles: [UUID(): URL(fileURLWithPath: "/dev/null")],
            imageIdentities: [],
            tools: [],
            stream: false,
            includeUsage: false,
            generationConfig: GenerationConfig(maxNewTokens: 16, temperature: 0),
            maximumCompletionTokens: 16)

        var cache = ServerPromptCache()
        cache.publish(
            domain: domain, request: malformed, content: "answer", calls: [],
            result: rawResult(prompt: prompt, kvBacked: kvBacked,
                              boundary: tokenizer.endOfTurnID, reason: .endOfTurn))
        #expect(cache.entry == nil)

        cache.publish(
            domain: domain,
            request: request(messages: messages, imageIdentities: [["image-a"]]),
            content: "answer", calls: [],
            result: rawResult(prompt: prompt, kvBacked: kvBacked,
                              boundary: tokenizer.endOfTurnID, reason: .endOfTurn))
        let follow = messages + [
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "again"),
        ]
        let malformedFollow = ValidatedChatRequest(
            messages: follow,
            multimodalMessages: [MultimodalMessage(
                role: .user, content: [.image(id: UUID())])],
            imageFiles: [UUID(): URL(fileURLWithPath: "/dev/null")],
            imageIdentities: [],
            tools: [],
            stream: false,
            includeUsage: false,
            generationConfig: GenerationConfig(maxNewTokens: 16, temperature: 0),
            maximumCompletionTokens: 16)
        #expect(cache.match(domain: domain, request: malformedFollow,
                            renderedPromptIDs: nil,
                            tokenizer: tokenizer).missReason
                == .missingImageIdentity)
    }

    /// A text-only conversation must keep hitting after the image work; the
    /// identity comparison has to be inert when no image is present.
    @Test func textOnlyConversationIsUnaffectedByImageIdentity() async throws {
        let tokenizer = try await GFTokenizer.load()
        let messages = [GFTokenizer.Message(role: .user, content: "first")]
        let initial = request(messages: messages)
        let prompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(messages), addBOS: false)
        let kvBacked = prompt + tokenizer.encode("answer", addBOS: false)
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain, request: initial, content: "answer", calls: [],
            result: rawResult(prompt: prompt, kvBacked: kvBacked,
                              boundary: tokenizer.endOfTurnID, reason: .endOfTurn))
        let follow = request(messages: messages + [
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "second"),
        ])
        guard case .hit = cache.match(
            domain: domain, request: follow,
            renderedPromptIDs: nil, tokenizer: tokenizer) else {
            Issue.record("text-only continuation must still reuse the prefix")
            return
        }
    }

    /// Nothing privileges the first turn. An image introduced at turn three is
    /// prefilled once as a miss, joins the cached prefix, and is reused by every
    /// later text turn exactly like a turn-one image.
    @Test func imageIntroducedAtALaterTurnJoinsTheCachedPrefix() async throws {
        let tokenizer = try await GFTokenizer.load()
        var cache = ServerPromptCache()
        var messages = [GFTokenizer.Message(role: .user, content: "turn 1")]
        var identities: [[String]] = [[]]

        func publish(_ request: ValidatedChatRequest,
                     _ content: String) -> [Int32] {
            let prompt = (try? tokenizer.applyChatTemplate(request.messages))
                .map { tokenizer.encode($0, addBOS: false) } ?? []
            let kvBacked = prompt + tokenizer.encode(content, addBOS: false)
            cache.publish(
                domain: domain, request: request, content: content, calls: [],
                result: rawResult(prompt: prompt, kvBacked: kvBacked,
                                  boundary: tokenizer.endOfTurnID,
                                  reason: .endOfTurn))
            return kvBacked
        }

        // Turns 1 and 2 are text only.
        _ = publish(request(messages: messages, imageIdentities: identities),
                    "answer 1")
        messages += [
            GFTokenizer.Message(role: .assistant, content: "answer 1"),
            GFTokenizer.Message(role: .user, content: "turn 2"),
        ]
        identities += [[], []]
        _ = publish(request(messages: messages, imageIdentities: identities),
                    "answer 2")

        // Turn 3 introduces an image. The text bridge cannot render it, so this
        // resumes after a render rather than discarding the prefix.
        messages += [
            GFTokenizer.Message(role: .assistant, content: "answer 2"),
            GFTokenizer.Message(role: .user, content: "look at this"),
        ]
        identities += [[], ["image-late"]]
        let introducing = request(messages: messages, imageIdentities: identities)
        guard case .renderThenResume = cache.match(
            domain: domain, request: introducing,
            renderedPromptIDs: nil, tokenizer: tokenizer) else {
            Issue.record("introducing an image should resume after a render")
            return
        }
        let kvWithImage = publish(introducing, "answer 3")

        // Turn 4 onward reuses the prefix that now contains the late image.
        for turn in 4...6 {
            messages += [
                GFTokenizer.Message(role: .assistant,
                                    content: "answer \(turn - 1)"),
                GFTokenizer.Message(role: .user, content: "turn \(turn)"),
            ]
            identities += [[], []]
            let follow = request(messages: messages, imageIdentities: identities)
            guard case .hit(let effective, let cached) = cache.match(
                domain: domain, request: follow,
                renderedPromptIDs: nil, tokenizer: tokenizer) else {
                Issue.record("turn \(turn) lost the late image prefix")
                return
            }
            if turn == 4 { #expect(cached == kvWithImage.count) }
            let kvBacked = effective + tokenizer.encode("answer \(turn)",
                                                        addBOS: false)
            cache.publish(
                domain: domain, request: follow, content: "answer \(turn)",
                calls: [],
                result: rawResult(prompt: effective, kvBacked: kvBacked,
                                  boundary: tokenizer.endOfTurnID,
                                  reason: .endOfTurn))
        }

        // And the late image is still identity-checked, not merely carried.
        messages += [
            GFTokenizer.Message(role: .assistant, content: "answer 6"),
            GFTokenizer.Message(role: .user, content: "turn 7"),
        ]
        var swapped = identities + [[], []]
        swapped[5] = ["image-other"]
        #expect(cache.match(
            domain: domain,
            request: request(messages: messages, imageIdentities: swapped),
            renderedPromptIDs: nil,
            tokenizer: tokenizer).missReason == .imagesDiverged)
    }

    /// The rendered-prefix fast path must not be usable for an image request:
    /// placeholder tokens are identical whatever image they stand for, so
    /// rendered ids cannot tell two images apart. Previously this was safe only
    /// because the caller passed nil for multimodal requests.
    @Test func renderedPrefixFastPathRefusesImageRequests() async throws {
        let tokenizer = try await GFTokenizer.load()
        let messages = [GFTokenizer.Message(role: .user, content: "describe")]
        let initial = request(messages: messages, imageIdentities: [["image-a"]])
        let prompt = tokenizer.encode(
            try tokenizer.applyChatTemplate(messages), addBOS: false)
        let kvBacked = prompt + tokenizer.encode("answer", addBOS: false)
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain, request: initial, content: "answer", calls: [],
            result: rawResult(prompt: prompt, kvBacked: kvBacked,
                              boundary: tokenizer.endOfTurnID, reason: .endOfTurn))

        // Same rendered ids, different image: the fast path would hit on tokens
        // alone, so it must be refused.
        let follow = messages + [
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "again"),
        ]
        let rendered = kvBacked + tokenizer.encodeTextContinuation(userContent: "again")
        let other = cache.match(
            domain: domain,
            request: request(messages: follow,
                             imageIdentities: [["image-b"], [], []]),
            renderedPromptIDs: rendered, tokenizer: tokenizer)
        #expect(other.missReason == .imagesDiverged)
    }

    /// Inkling lays out an image prompt from the images' headers and resumes
    /// when the cached KV is a token prefix of it. Equal tokens are not
    /// enough: two images of one size expand to the same run, so the content
    /// hashes of every image inside the prefix must match in order.
    @Test func inklingImagePrefixReusesOnlyTheSameImages() {
        let messages = [GFTokenizer.Message(role: .user, content: "describe")]
        // Opening prompt: header, a three-token image run, a text section.
        let opening: [Int32] = [11, 12, 54, 54, 54, 13, 14]
        let kvBacked = opening + [21, 22, 23]
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain, request: request(messages: messages, imageIdentities: [["image-a"]]),
            content: "answer", calls: [],
            result: rawResult(prompt: opening, kvBacked: kvBacked, boundary: 6, reason: .endOfTurn))

        let follow = messages + [
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "and this"),
        ]
        let followIDs = kvBacked + [6, 11, 12, 54, 54, 13]
        let ranges = [2..<5, 13..<15]
        func match(_ identities: [[String]], ids: [Int32] = followIDs,
                   ranges: [Range<Int>] = ranges) -> ServerPromptCacheMatch {
            cache.matchImagePrefix(
                domain: domain,
                request: request(messages: follow, imageIdentities: identities),
                promptIDs: ids, imageRanges: ranges)
        }

        guard case .hit(let effective, let cached) = match([["image-a"], [], ["image-b"]]) else {
            Issue.record("the same leading image must resume from the cached prefix")
            return
        }
        #expect(cached == kvBacked.count)
        #expect(effective == followIDs)

        #expect(match([["image-z"], [], ["image-b"]]).missReason == .imagesDiverged,
                "a different picture of the same size expands to the same tokens")
        #expect(match([[], [], ["image-b"]]).missReason == .imagesDiverged)
        #expect(match([["image-a"], [], ["image-b"]],
                      ids: [11, 12, 54, 54, 54, 13, 99] + Array(followIDs.dropFirst(7)))
                    .missReason == .historyDiverged)
        // An image run that crosses the end of the cached KV cannot be split.
        #expect(match([["image-a"], [], ["image-b"]],
                      ranges: [2..<5, 9..<12]).missReason == .imagesDiverged)
        // A prompt no longer than the KV leaves nothing to prefill.
        #expect(match([["image-a"], [], []], ids: kvBacked, ranges: [2..<5]).missReason
                    == .historyDiverged)
    }

    private func request(
        messages: [GFTokenizer.Message],
        tools: [GFTokenizer.FunctionDefinition] = [],
        imageIdentities: [[String]] = []
    ) -> ValidatedChatRequest {
        ValidatedChatRequest(
            messages: messages,
            imageIdentities: imageIdentities,
            tools: tools,
            stream: false,
            includeUsage: false,
            generationConfig: GenerationConfig(maxNewTokens: 16, temperature: 0),
            maximumCompletionTokens: 16)
    }

    @Test func inklingReusesOnlyTokenExactPrefixes() async throws {
        let folder = try #require(Bundle.module.url(forResource: "InklingTokenizer",
                                                    withExtension: nil, subdirectory: "Fixtures"))
        let tokenizer = try await GFTokenizer.load(from: folder)
        #expect(tokenizer.dialect == .inkling)
        let initial = request(messages: [GFTokenizer.Message(role: .user, content: "first")])
        let initialPrompt = tokenizer.encode(try tokenizer.applyChatTemplate(initial.messages), addBOS: false)
        let continuation = request(messages: initial.messages + [
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "second"),
        ])
        let rendered = tokenizer.encode(try tokenizer.applyChatTemplate(continuation.messages), addBOS: false)

        // A turn with hidden thinking: the rendered history lacks it -> miss.
        let thinking = tokenizer.encode(
            "<|message_model|><|content_thinking|>plan<|end_message|>"
            + "<|message_model|><|content_text|>answer<|end_message|>", addBOS: false)
        var cache = ServerPromptCache()
        cache.publish(domain: domain, request: initial, content: "answer", calls: [],
                      result: rawResult(prompt: initialPrompt, kvBacked: initialPrompt + thinking,
                                        boundary: tokenizer.endOfTurnID, reason: .endOfTurn))
        guard case .miss = cache.match(domain: domain, request: continuation,
                                       renderedPromptIDs: rendered, tokenizer: tokenizer) else {
            Issue.record("Inkling must not bridge a history that differs from the render")
            return
        }

        // A length cutoff inside a text section: only the token-exact prefix
        // is reused, and the render supplies the closing <|end_message|>
        // instead of a bridge appending end-sampling to the open section.
        let cut = tokenizer.encode("<|message_model|><|content_text|>ans", addBOS: false)
        cache.publish(domain: domain, request: initial, content: "ans", calls: [],
                      result: rawResult(prompt: initialPrompt, kvBacked: initialPrompt + cut,
                                        boundary: cut.last!, reason: .maxTokens))
        let cutContinuation = request(messages: initial.messages + [
            GFTokenizer.Message(role: .assistant, content: "ans"),
            GFTokenizer.Message(role: .user, content: "second"),
        ])
        let cutRendered = tokenizer.encode(try tokenizer.applyChatTemplate(cutContinuation.messages),
                                           addBOS: false)
        guard case .hit(let cutEffective, _) = cache.match(
            domain: domain, request: cutContinuation, renderedPromptIDs: cutRendered,
            tokenizer: tokenizer) else {
            Issue.record("expected the exact-prefix hit after a cutoff")
            return
        }
        #expect(cutEffective == cutRendered)
        #expect(cutEffective[initialPrompt.count + cut.count] == tokenizer.inklingTokens!.endMessage)

        // A plain answer whose tokens are exactly the rendered turn: hit.
        let plain = tokenizer.encode("<|message_model|><|content_text|>answer<|end_message|>", addBOS: false)
        cache.publish(domain: domain, request: initial, content: "answer", calls: [],
                      result: rawResult(prompt: initialPrompt, kvBacked: initialPrompt + plain,
                                        boundary: tokenizer.endOfTurnID, reason: .endOfTurn))
        guard case .hit(let effective, let cached) = cache.match(
            domain: domain, request: continuation, renderedPromptIDs: rendered, tokenizer: tokenizer) else {
            Issue.record("expected an exact-prefix hit")
            return
        }
        #expect(effective == rendered)
        #expect(cached == initialPrompt.count + plain.count)
    }

    private func rawResult(
        prompt: [Int32],
        kvBacked: [Int32],
        boundary: Int32,
        reason: StopReason,
        snapshot: Bool = false,
        newTokens: Int = 1
    ) -> RawDecodeResult {
        RawDecodeResult(
            prefillTokens: prompt.count,
            cachedPromptTokens: 0,
            computedPrefillTokens: prompt.count,
            prefillSeconds: 0,
            newTokens: newTokens,
            decodeSeconds: 0,
            reason: reason,
            kvPosition: kvBacked.count,
            kvBackedTokenIDs: kvBacked,
            uncommittedBoundaryTokenIDs: [boundary],
            promptSnapshot: snapshot
                ? RawPromptSnapshot(state: PromptStateSnapshot(position: prompt.count),
                                    promptTokenIDs: prompt)
                : nil)
    }

    /// Inkling's KV holds the thinking the rendered history leaves out, so
    /// only the previous prompt's snapshot can carry the next turn. It is
    /// reused whatever ended the turn, and only for the same tools, the same
    /// earlier messages and a prompt that adds something.
    @Test func inklingRestoresThePromptSnapshotPastHiddenThinking() async throws {
        let folder = try #require(Bundle.module.url(forResource: "InklingTokenizer",
                                                    withExtension: nil, subdirectory: "Fixtures"))
        let tokenizer = try await GFTokenizer.load(from: folder)
        let initial = request(messages: [GFTokenizer.Message(role: .user, content: "first")])
        let initialPrompt = tokenizer.encode(try tokenizer.applyChatTemplate(initial.messages), addBOS: false)
        func continuation(_ first: String = "first") -> ValidatedChatRequest {
            request(messages: [
                GFTokenizer.Message(role: .user, content: first),
                GFTokenizer.Message(role: .assistant, content: "answer"),
                GFTokenizer.Message(role: .user, content: "second"),
            ])
        }
        func render(_ request: ValidatedChatRequest) throws -> [Int32] {
            tokenizer.encode(try tokenizer.applyChatTemplate(request.messages), addBOS: false)
        }
        let rendered = try render(continuation())
        let thinking = tokenizer.encode(
            "<|message_model|><|content_thinking|>plan<|end_message|>"
            + "<|message_model|><|content_text|>answer<|end_message|>", addBOS: false)
        var cache = ServerPromptCache()
        func publish(_ reason: StopReason, stopString: Bool = false,
                     snapshot: Bool = true) -> ServerPromptCachePublishResult {
            cache = ServerPromptCache()
            return cache.publish(
                domain: domain, request: initial, content: "answer", calls: [],
                result: rawResult(prompt: initialPrompt, kvBacked: initialPrompt + thinking,
                                  boundary: tokenizer.endOfTurnID, reason: reason, snapshot: snapshot),
                stopStringFiltered: stopString)
        }
        func match(_ request: ValidatedChatRequest, ids: [Int32]? = nil) throws -> ServerPromptCacheMatch {
            cache.match(domain: domain, request: request, renderedPromptIDs: try ids ?? render(request),
                        tokenizer: tokenizer)
        }

        for (reason, stopString) in [(StopReason.endOfTurn, false), (.maxTokens, false),
                                     (.endOfTurn, true), (.cancelled, false)] {
            #expect(publish(reason, stopString: stopString) == .published)
            guard case .restore(let effective, let snapshot) = try match(continuation()) else {
                Issue.record("\(reason), stop string \(stopString): expected a snapshot restore")
                continue
            }
            #expect(effective == rendered)
            #expect(snapshot.state.position == initialPrompt.count)
            #expect(snapshot.promptTokenIDs == initialPrompt)
        }
        // Without a snapshot the KV paths decide, as before.
        #expect(publish(.cancelled, snapshot: false) == .rejected(.unsupportedStopReason))
        #expect(publish(.endOfTurn, snapshot: false) == .published)
        #expect(try match(continuation()).missReason == .historyDiverged)

        #expect(publish(.endOfTurn) == .published)
        #expect(try match(continuation("other")).missReason == .historyDiverged)
        #expect(try match(initial).missReason == .historyDiverged,
                "the same prompt again leaves nothing to prefill")
        let tool = GFTokenizer.FunctionDefinition(
            name: "read", description: "Read a file.", parameters: .object(["type": .string("object")]))
        let withTools = request(messages: continuation().messages, tools: [tool])
        #expect(try match(withTools, ids: rendered).missReason == .toolsChanged)
    }

    /// Qwen4 keeps every turn's thinking in its KV. A token-exact echo of
    /// the generated turn, its `reasoning_content` included, continues the
    /// KV; one that leaves the thinking out, or a turn the KV cannot
    /// continue (arguments the template writes differently, a stop string),
    /// returns to the previous prompt's snapshot. Rendered by the server's
    /// own path on the ChatML fixture tokenizer adapted to Qwen4, and
    /// published the way the server publishes a generation.
    @Test func qwen4RestoresThePromptSnapshotWhenTheKVDoesNotContinue() async throws {
        let folder = try #require(Bundle.module.url(forResource: "ChatMLTokenizer",
                                                    withExtension: nil, subdirectory: "Fixtures"))
        let tokenizer = try await GFTokenizer.load(from: folder).adapted(to: .qwen4)
        #expect(tokenizer.dialect == .qwen4)
        let tool = GFTokenizer.FunctionDefinition(
            name: "read", description: "Read a file.", parameters: .object(["type": .string("object")]))
        func chat(_ messages: [GFTokenizer.Message], tools: [GFTokenizer.FunctionDefinition] = [],
                  effort: ReasoningEffort = .default, maxTokens: Int = 64,
                  stopStrings: [String] = []) -> ValidatedChatRequest {
            var config = GenerationConfig(maxNewTokens: maxTokens, temperature: 0)
            config.stopStrings = stopStrings
            return ValidatedChatRequest(
                messages: messages, imageIdentities: [], tools: tools, stream: false, includeUsage: false,
                generationConfig: config, maximumCompletionTokens: maxTokens, reasoningEffort: effort)
        }
        // `ServerInference.renderPrompt`: the tool template only when the
        // request needs it.
        func render(_ request: ValidatedChatRequest) throws -> [Int32] {
            let toolTemplate = !request.tools.isEmpty || request.messages.contains {
                $0.role == .developer || $0.role == .tool || !$0.toolCalls.isEmpty
            }
            return toolTemplate
                ? try tokenizer.encodeToolChat(messages: request.messages, tools: request.tools,
                                               reasoningEffort: request.reasoningEffort)
                : try tokenizer.encodeChat(request.messages, reasoningEffort: request.reasoningEffort)
        }
        let user = GFTokenizer.Message(role: .user, content: "first")
        let next = GFTokenizer.Message(role: .user, content: "second")
        let initial = chat([user])
        let prompt = try render(initial)
        var cache = ServerPromptCache()
        var published: RawPromptSnapshot?
        /// The `generated` tokens entered the KV; `boundary` was sampled
        /// after them and did not. Together they fit the request's limit.
        func publish(_ request: ValidatedChatRequest, generated: [Int32], reason: StopReason,
                     boundary: Int32 = tokenizer.endOfTurnID, content: String = "answer",
                     calls: [ParsedToolCall] = [], stopString: Bool = false, snapshot: Bool = true,
                     kvReusable: Bool = true,
                     sourceLocation: SourceLocation = #_sourceLocation) throws {
            cache = ServerPromptCache()
            let prompt = try render(request)
            #expect(generated.count + 1 <= request.maximumCompletionTokens,
                    "the turn fits the limit", sourceLocation: sourceLocation)
            #expect(cache.publish(
                domain: domain, request: request, content: calls.isEmpty ? content : "", calls: calls,
                result: rawResult(prompt: prompt, kvBacked: prompt + generated, boundary: boundary,
                                  reason: reason, snapshot: snapshot, newTokens: generated.count + 1),
                stopStringFiltered: stopString) == .published, sourceLocation: sourceLocation)
            #expect(cache.entry?.kvReusable == kvReusable, sourceLocation: sourceLocation)
            published = cache.entry?.promptSnapshot
        }
        func match(_ request: ValidatedChatRequest) throws -> ServerPromptCacheMatch {
            cache.match(domain: domain, request: request, renderedPromptIDs: try render(request),
                        tokenizer: tokenizer)
        }
        func expectRestore(_ request: ValidatedChatRequest, at position: Int, _ label: String,
                           sourceLocation: SourceLocation = #_sourceLocation) throws {
            guard case .restore(let effective, let snapshot) = try match(request) else {
                Issue.record("\(label): expected a snapshot restore", sourceLocation: sourceLocation)
                return
            }
            #expect(effective == (try render(request)), "\(label)", sourceLocation: sourceLocation)
            #expect(snapshot.state.position == position, "\(label)", sourceLocation: sourceLocation)
            #expect(snapshot == published, "\(label): the published snapshot",
                    sourceLocation: sourceLocation)
        }

        // What the model generated after `<think>`, token for token as the
        // template renders an echoed turn; `<|im_end|>` is the boundary.
        let echoed = chat([user, .init(role: .assistant, content: "answer", reasoning: "plan"), next])
        let echoedIDs = try render(echoed)
        let end = try #require(echoedIDs[prompt.count...].firstIndex(of: tokenizer.endOfTurnID))
        let generated = Array(echoedIDs[prompt.count..<end])
        let bare = chat([user, .init(role: .assistant, content: "answer"), next])

        try publish(initial, generated: generated, reason: .endOfTurn)
        guard case .hit(let effective, let cached) = try match(echoed) else {
            Issue.record("the echoed thinking must continue the KV")
            return
        }
        #expect(effective == echoedIDs)
        #expect(cached == prompt.count + generated.count)
        try expectRestore(bare, at: prompt.count, "thinking left out")

        // A two-token limit cuts the turn inside the thinking: the first
        // token entered the KV, the second is the boundary, nothing was
        // visible. The client sends back an empty answer without the partial
        // thinking: the snapshot.
        let short = chat([user], maxTokens: 2)
        #expect(try render(short) == prompt)
        try publish(short, generated: Array(generated.prefix(1)), reason: .maxTokens,
                    boundary: generated[1], content: "")
        let cutBare = chat([user, .init(role: .assistant, content: ""), next])
        try expectRestore(cutBare, at: prompt.count, "cut off, thinking left out")

        // A stop string, run through the server's matcher over the visible
        // tokens after `</think>`: the token that completes it is sampled
        // but stops the run (cancelled) and stays outside the KV, and the
        // matcher withholds what it already saw of the stop string. The KV
        // cannot continue, so even an echo returns to the snapshot.
        let stopping = chat([user], stopStrings: ["wer"])
        #expect(try render(stopping) == prompt)
        let thinkEnd = try #require(generated.firstIndex {
            tokenizer.decode([$0], skipSpecialTokens: false) == "</think>"
        })
        var matcher = StreamingStopMatcher(stops: stopping.generationConfig.stopStrings)
        var visible = ""
        var stopAt: Int?
        for index in (thinkEnd + 1)..<generated.count {
            visible += matcher.push(tokenizer.decode([generated[index]], skipSpecialTokens: false))
            if matcher.isStopped { stopAt = index; break }
        }
        let stop = try #require(stopAt, "the stop string occurs in the answer")
        #expect(visible == "ans")
        try publish(stopping, generated: Array(generated[..<stop]), reason: .cancelled,
                    boundary: generated[stop], content: visible,
                    stopString: matcher.isStopped, kvReusable: false)
        try expectRestore(chat([user, .init(role: .assistant, content: visible, reasoning: "plan"), next],
                               stopStrings: ["wer"]),
                          at: prompt.count, "stop string")
        // Control: the filter flag alone, with a KV the echo would continue.
        try publish(initial, generated: generated, reason: .endOfTurn, stopString: true,
                    kvReusable: false)
        try expectRestore(echoed, at: prompt.count, "stop-string flag alone")

        // A tool call. The KV holds the call as the model wrote it; the client
        // sends back the parsed arguments, which the server serializes with
        // sorted keys. Echoed in the model's order the KV continues; in
        // another order the template follows the client's JSON text and only
        // the snapshot carries the turn.
        let toolInitial = chat([user], tools: [tool], maxTokens: 128)
        let toolPrompt = try render(toolInitial)
        let arguments = JSONValue.object(["path": .string("notes.txt"), "limit": .integer(5)])
        func toolTurn(_ json: String) -> ValidatedChatRequest {
            chat([
                user,
                .init(role: .assistant, content: nil,
                      toolCalls: [.init(id: "call-1", name: "read", arguments: arguments,
                                        argumentsJSON: json)],
                      reasoning: "plan"),
                .init(role: .tool, content: "hello", toolCallID: "call-1", name: "read"),
            ], tools: [tool])
        }
        let modelOrder = toolTurn(#"{"path": "notes.txt", "limit": 5}"#)
        let sorted = toolTurn(#"{"limit": 5, "path": "notes.txt"}"#)
        let modelOrderIDs = try render(modelOrder)
        let callEnd = try #require(modelOrderIDs[toolPrompt.count...].firstIndex(of: tokenizer.endOfTurnID))
        let written = Array(modelOrderIDs[toolPrompt.count..<callEnd])
        #expect(tokenizer.decode(written, skipSpecialTokens: false).contains(
            "<parameter=path>\nnotes.txt\n</parameter>\n<parameter=limit>"))
        try publish(toolInitial, generated: written, reason: .endOfTurn,
                    calls: [ParsedToolCall(id: "call-1", name: "read", arguments: arguments,
                                           argumentsJSON: #"{"limit":5,"path":"notes.txt"}"#)])
        guard case .hit(_, let toolCached) = try match(modelOrder) else {
            Issue.record("the call in the model's order must continue the KV")
            return
        }
        #expect(toolCached == toolPrompt.count + written.count)
        #expect(try !render(sorted).starts(with: toolPrompt + written))
        try expectRestore(sorted, at: toolPrompt.count, "arguments in another order")

        // Without a snapshot only the KV decides, as before.
        try publish(initial, generated: generated, reason: .endOfTurn, snapshot: false)
        #expect(try match(bare).missReason == .historyDiverged)

        // Misses: another thinking level (its system line), another earlier
        // message, other tools, the same prompt again.
        try publish(initial, generated: generated, reason: .endOfTurn)
        #expect(try match(chat(bare.messages, effort: .none)).missReason == .historyDiverged)
        #expect(try match(chat([.init(role: .user, content: "other")] + bare.messages.dropFirst()))
                    .missReason == .historyDiverged)
        #expect(try match(chat(bare.messages, tools: [tool])).missReason == .toolsChanged)
        #expect(try match(initial).missReason == .historyDiverged,
                "the same prompt again leaves nothing to prefill")
    }

    /// The image path falls back to the snapshot the same way, and compares
    /// the images inside the previous prompt by hash.
    @Test func inklingImagePromptsRestoreTheSnapshotOnlyWithTheSameImages() {
        let messages = [GFTokenizer.Message(role: .user, content: "describe")]
        // Opening prompt: header, a three-token image run, a text section.
        let opening: [Int32] = [11, 12, 54, 54, 54, 13, 14]
        let thinkingAndAnswer: [Int32] = [30, 31, 21, 22, 23]
        var cache = ServerPromptCache()
        cache.publish(
            domain: domain, request: request(messages: messages, imageIdentities: [["image-a"]]),
            content: "answer", calls: [],
            result: rawResult(prompt: opening, kvBacked: opening + thinkingAndAnswer, boundary: 6,
                              reason: .endOfTurn, snapshot: true))

        let follow = messages + [
            GFTokenizer.Message(role: .assistant, content: "answer"),
            GFTokenizer.Message(role: .user, content: "and this"),
        ]
        // The render has the answer without the thinking, then a new image.
        let followIDs = opening + [21, 22, 23, 6, 11, 12, 54, 54, 13]
        let ranges = [2..<5, 13..<15]
        func match(_ identities: [[String]], ids: [Int32] = followIDs,
                   ranges: [Range<Int>] = ranges) -> ServerPromptCacheMatch {
            cache.matchImagePrefix(
                domain: domain,
                request: request(messages: follow, imageIdentities: identities),
                promptIDs: ids, imageRanges: ranges)
        }

        guard case .restore(let effective, let snapshot) = match([["image-a"], [], ["image-b"]]) else {
            Issue.record("the same leading image must restore the prompt snapshot")
            return
        }
        #expect(effective == followIDs)
        #expect(snapshot.state.position == opening.count)
        #expect(match([["image-z"], [], ["image-b"]]).missReason == .imagesDiverged)
        #expect(match([[], [], ["image-b"]]).missReason == .imagesDiverged)
        #expect(match([["image-a"], [], ["image-b"]],
                      ids: [11, 12, 54, 54, 54, 13, 99] + Array(followIDs.dropFirst(7)))
                    .missReason == .historyDiverged)
        #expect(match([["image-a"], [], []], ids: opening, ranges: [2..<5]).missReason
                    == .historyDiverged)
    }

    private func validatedFixture(_ name: String) throws -> ValidatedChatRequest {
        let url = try #require(Bundle.module.url(
            forResource: name,
            withExtension: nil,
            subdirectory: "Fixtures"))
        let request = try JSONDecoder().decode(
            OpenAIChatRequest.self,
            from: Data(contentsOf: url))
        return try OpenAIRequestValidator.validate(
            request,
            modelID: "gemma-4-26b-a4b-it")
    }
}
