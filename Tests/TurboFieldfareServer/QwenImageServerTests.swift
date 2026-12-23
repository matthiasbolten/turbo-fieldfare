import Foundation
import Testing

@testable import TurboFieldfare
@testable import TurboFieldfareServerCore

/// Qwen 3.6 image requests on the server: admitted only while the pack is
/// open, never in tool results, and matched against the prompt cache by
/// where each image sits in its message, not only by which image it is.
@Suite struct QwenImageServerTests {
    private static let imageA = "data:image/png;base64,iVBORw0KGgo="
    private static let imageB = "data:image/png;base64,iVBORw0KGgoAAAA="

    private static func decode(_ messages: String) throws -> OpenAIChatRequest {
        try JSONDecoder().decode(OpenAIChatRequest.self,
                                 from: Data(#"{"model":"m","messages":[\#(messages)]}"#.utf8))
    }

    private static func code(_ body: () throws -> Void) -> String? {
        do {
            try body()
            return nil
        } catch ServerRequestError.invalid(_, _, let code) {
            return code
        } catch {
            return "\(error)"
        }
    }

    private static func imagePart(_ url: String) -> String {
        #"{"type":"image_url","image_url":{"url":"\#(url)"}}"#
    }

    private static func textPart(_ text: String) -> String {
        #"{"type":"text","text":"\#(text)"}"#
    }

    private static func user(_ parts: [String]) -> String {
        #"{"role":"user","content":[\#(parts.joined(separator: ","))]}"#
    }

    // MARK: - Admission

    /// Both Qwen dialects take image parts only with an open pack; without
    /// one the request is refused as before.
    @Test(arguments: [ChatDialect.chatml, .qwen4])
    func imagesNeedAnOpenPack(dialect: ChatDialect) throws {
        let request = try Self.decode(Self.user([Self.imagePart(Self.imageA), Self.textPart("what")]))
        #expect(Self.code {
            _ = try OpenAIRequestValidator.validate(request, modelID: "m", dialect: dialect)
        } == "vision_unavailable")
        let accepted = try OpenAIRequestValidator.validate(
            request, modelID: "m", dialect: dialect, imagesReady: true)
        #expect(accepted.multimodalMessages?.count == 1)
        #expect(accepted.imageFiles.count == 1)
        #expect(accepted.imageIdentities.count == 1)
        #expect(accepted.imageIdentities[0].count == 1)
        #expect(accepted.imageIdentities[0][0].hasPrefix("0:"))
    }

    /// Admission counts the prompt that will run. Both estimates from the
    /// flattened text would admit a prompt that does not fit: Qwen 3.6's
    /// template trims it but not the spaces before an image, and "t" and "h"
    /// are one token when no image stands between them.
    @Test(arguments: [ChatDialect.chatml, .qwen4])
    func admissionCountsTheExactPrompt(dialect: ChatDialect) async throws {
        let base = try await Self.chatML()
        let tokenizer = dialect == .qwen4 ? base.adapted(to: .qwen4) : base
        let request = try OpenAIRequestValidator.validate(
            Self.decode(Self.user(dialect == .chatml
                ? [Self.textPart("what          "), Self.imagePart(Self.imageA)]
                : [Self.textPart("t"), Self.imagePart(Self.imageA), Self.textPart("h")])),
            modelID: "m", dialect: dialect, imagesReady: true)
        let soft = request.imageFiles.mapValues { _ in 64 }
        let exact = try QwenMultimodalPromptRenderer.tokens(
            messages: try #require(request.multimodalMessages), imageTokenCounts: soft,
            tokenizer: tokenizer, reasoningEffort: request.reasoningEffort).tokenIDs.count
        let layout: VisionFeatureLayout = dialect == .qwen4 ? .qwen4 : .qwen36
        func admit(_ maxContext: Int) -> String? {
            Self.code {
                try ServerImageTokenBudget.requireFit(request, softTokens: soft, tokenizer: tokenizer,
                                                      maxContext: maxContext, layout: layout)
            }
        }
        #expect(admit(exact) == "context_length_exceeded")
        #expect(admit(exact + 1) == nil)
        let flattened = try ServerModelSession.renderPrompt(
            request, tokenizer: tokenizer, maxContext: 4_096).count
        #expect(flattened + 64 + 2 < exact)
    }

    /// Tools and the reasoning level lengthen the prompt, so admission has to
    /// count them.
    @Test func admissionCountsToolsAndReasoning() async throws {
        let tokenizer = try await Self.chatML().adapted(to: .qwen4)
        let id = UUID()
        let image = MultimodalMessage(role: .user, content: [.image(id: id), .text("what")])
        let tool = GFTokenizer.FunctionDefinition(name: "look", description: "Looks.", parameters: .object([:]))
        func admits(tools: [GFTokenizer.FunctionDefinition], effort: ReasoningEffort, _ maxContext: Int) -> Bool {
            let request = ValidatedChatRequest(
                messages: [.init(role: .user, content: "what")], multimodalMessages: [image],
                imageIdentities: [["0:a"]], tools: tools, stream: false,
                includeUsage: false, generationConfig: GenerationConfig(maxNewTokens: 16, temperature: 0),
                maximumCompletionTokens: 16, reasoningEffort: effort)
            return Self.code {
                try ServerImageTokenBudget.requireFit(request, softTokens: [id: 64], tokenizer: tokenizer,
                                                      maxContext: maxContext, layout: .qwen4)
            } == nil
        }
        var lengths: Set<Int> = []
        for (tools, effort) in [([], .low), ([], .xhigh), ([tool], .low)]
            as [([GFTokenizer.FunctionDefinition], ReasoningEffort)] {
            let exact = try QwenMultimodalPromptRenderer.tokens(
                messages: [image], imageTokenCounts: [id: 64], tokenizer: tokenizer,
                tools: tools, reasoningEffort: effort).tokenIDs.count
            lengths.insert(exact)
            #expect(!admits(tools: tools, effort: effort, exact))
            #expect(admits(tools: tools, effort: effort, exact + 1))
        }
        #expect(lengths.count == 3)
    }

    /// Messages the chat template refuses are a client error, with and
    /// without tools; other tokenizer errors stay the server's.
    @Test func whatTheTemplateRefusesIsAClientError() async throws {
        let tokenizer = try await Self.chatML()
        let tool = GFTokenizer.FunctionDefinition(name: "look", description: nil, parameters: .object([:]))
        let system = GFTokenizer.Message(role: .system, content: "a")
        let user = GFTokenizer.Message(role: .user, content: "b")
        for (messages, tools) in [([system, system, user], []), ([system, system, user], [tool]),
                                  ([system], [tool]), ([.init(role: .developer, content: "a"), user], [])]
            as [([GFTokenizer.Message], [GFTokenizer.FunctionDefinition])] {
            do {
                _ = try ServerModelSession.renderPrompt(
                    request(messages, messages.map { _ in [] }, tools: tools), tokenizer: tokenizer, maxContext: 4_096)
                Issue.record("accepted \(messages.map(\.role))")
            } catch let error as GFTokenizerError {
                let client = try #require(ServerModelSession.clientError(for: error))
                #expect(Self.code { throw client } == "invalid_message")
            }
        }
        #expect(ServerModelSession.clientError(for: .missingToolTemplate) == nil)
    }

    /// A prompt the renderer refuses is refused at admission, unless the
    /// cached conversation goes on without rendering it. The new turn must
    /// not hold the refused text, and the continuation has to fit.
    @Test func onlyACachedContinuationOutlivesARefusal() async throws {
        let tokenizer = try await Self.chatML()
        let marker = QwenMultimodalPromptRenderer.placeholder
        let first = request([.init(role: .user, content: marker)], [["0:a"]])
        let (cache, kv) = try publishedImageTurn(tokenizer, request: first)
        func next(_ text: String, _ identities: [String] = []) -> ValidatedChatRequest {
            request(first.messages + [.init(role: .assistant, content: "a cat"), .init(role: .user, content: text)],
                    [["0:a"], [], identities])
        }
        func goesOn(_ request: ValidatedChatRequest, _ cache: ServerPromptCache, _ tokenizer: GFTokenizer,
                    _ maxContext: Int = 4_096) -> Bool {
            ServerModelSession.continuesCache(request, cache: cache, domain: domain, tokenizer: tokenizer,
                                              maxContext: maxContext)
        }
        #expect(goesOn(next("and?"), cache, tokenizer))
        #expect(goesOn(next("and?", ["4:b"]), cache, tokenizer))
        #expect(!goesOn(next(marker), cache, tokenizer))
        #expect(!goesOn(next("and?"), ServerPromptCache(), tokenizer))
        #expect(!goesOn(next("and?"), cache, tokenizer, kv.count + 1))
        #expect(!goesOn(next("and?"), cache, tokenizer.adapted(to: .qwen4)))

        let id = UUID()
        let refused = ValidatedChatRequest(
            messages: [.init(role: .user, content: marker)],
            multimodalMessages: [MultimodalMessage(role: .user, content: [.image(id: id), .text(marker)])],
            imageIdentities: [["0:a"]], tools: [], stream: false, includeUsage: false,
            generationConfig: GenerationConfig(maxNewTokens: 16, temperature: 0), maximumCompletionTokens: 16)
        func admit(_ continues: Bool) -> String? {
            Self.code {
                try ServerImageTokenBudget.requireFit(refused, softTokens: [id: 64], tokenizer: tokenizer,
                                                      maxContext: 4_096, layout: .qwen36, continuesCache: { continues })
            }
        }
        #expect(admit(false) == "invalid_message")
        #expect(admit(true) == nil)
    }

    /// A cached continuation that no longer fits is a miss, so the shorter
    /// fresh render that was admitted can run.
    @Test func aContinuationThatDoesNotFitIsAMiss() {
        let hit = ServerPromptCacheMatch.hit(effectivePromptIDs: [1, 2, 3], cachedPromptTokens: 2)
        #expect(hit.fitting(maxContext: 4) == hit)
        #expect(hit.fitting(maxContext: 3) == .miss(.continuationExceedsContext))
        #expect(ServerPromptCacheMatch.renderThenResume(cachedPromptTokens: 9).fitting(maxContext: 3)
                == .renderThenResume(cachedPromptTokens: 9))
        #expect(ServerModelSession.leavesOnlyAFullRender(ServerModelSession.ContinuationExceedsContext()))
    }

    /// The thinking a client sends back reaches Qwen4's image prompt, whose
    /// template renders it; the Qwen 3.6 one has no place for it.
    @Test func thinkingReachesTheQwen4ImagePrompt() throws {
        let request = try Self.decode(Self.user([Self.imagePart(Self.imageA)])
            + #",{"role":"assistant","content":"a cat","reasoning_content":"fur"},{"role":"user","content":"and?"}"#)
        func reasoning(_ dialect: ChatDialect) throws -> [String?] {
            try #require(try OpenAIRequestValidator.validate(
                request, modelID: "m", dialect: dialect, imagesReady: true).multimodalMessages).map(\.reasoning)
        }
        #expect(try reasoning(.qwen4) == [nil, "fur", nil])
        #expect(try reasoning(.chatml) == [nil, nil, nil])
    }

    /// Two requests of one Qwen4 image chat as the session lays them out:
    /// the second prompt starts with the first, so its snapshot is restored
    /// for the same image and refused for another of the same size. The KV
    /// itself holds the thinking and is not a prefix.
    @Test func aQwen4ImageChatResumesFromItsPrompt() async throws {
        let tokenizer = try await Self.chatML().adapted(to: .qwen4)
        func layout(_ json: String) throws -> (ValidatedChatRequest, QwenMultimodalPromptRenderer.Tokens) {
            let request = try OpenAIRequestValidator.validate(
                Self.decode(json), modelID: "m", dialect: .qwen4, imagesReady: true)
            let messages = try #require(request.multimodalMessages)
            let ids = messages.flatMap(\.content).compactMap { part -> UUID? in
                if case .image(let id) = part { id } else { nil }
            }
            return (request, try QwenMultimodalPromptRenderer.tokens(
                messages: messages, imageTokenCounts: Dictionary(uniqueKeysWithValues: ids.map { ($0, 6) }),
                tokenizer: tokenizer, reasoningEffort: request.reasoningEffort))
        }
        let tail = #",{"role":"assistant","content":"a cat"},{"role":"user","content":"and?"}"#
        let opening = Self.user([Self.imagePart(Self.imageA), Self.textPart("what")])
        let (first, prompt) = try layout(opening)
        let kv = prompt.tokenIDs + tokenizer.encode("fur</think>a cat", addBOS: false)
        let snapshot = RawPromptSnapshot(state: PromptStateSnapshot(position: prompt.tokenIDs.count),
                                         promptTokenIDs: prompt.tokenIDs)
        var cache = ServerPromptCache()
        #expect(cache.publish(
            domain: domain, request: first, content: "a cat", calls: [],
            result: RawDecodeResult(
                prefillTokens: prompt.tokenIDs.count, cachedPromptTokens: 0,
                computedPrefillTokens: prompt.tokenIDs.count, prefillSeconds: 0, newTokens: 3,
                decodeSeconds: 0, reason: .endOfTurn, kvPosition: kv.count, kvBackedTokenIDs: kv,
                uncommittedBoundaryTokenIDs: [tokenizer.endOfTurnID],
                promptSnapshot: snapshot)) == .published)

        let (again, next) = try layout(opening + tail)
        let match = cache.matchImagePrefix(domain: domain, request: again, promptIDs: next.tokenIDs,
                                           imageRanges: next.imageRanges)
        guard case .restore(let effective, let restored) = match else {
            Issue.record("the follow-up did not resume from the prompt: \(match)")
            return
        }
        #expect(effective == next.tokenIDs)
        #expect(restored.state.position == prompt.tokenIDs.count)
        let (swapped, same) = try layout(
            Self.user([Self.imagePart(Self.imageB), Self.textPart("what")]) + tail)
        #expect(same.tokenIDs == next.tokenIDs)
        #expect(cache.matchImagePrefix(domain: domain, request: swapped, promptIDs: same.tokenIDs,
                                       imageRanges: same.imageRanges).missReason == .imagesDiverged)
    }

    /// Images stay user-message content even with an open pack: a tool
    /// result or an assistant turn carrying one is refused.
    @Test(arguments: [
        #"{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"read","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}"#,
        #"{"role":"assistant","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}"#,
    ])
    func imagesOutsideUserMessagesAreRefused(tail: String) throws {
        let request = try Self.decode(#"{"role":"user","content":"hi"},"# + tail)
        #expect(Self.code {
            _ = try OpenAIRequestValidator.validate(request, modelID: "m", dialect: .chatml,
                                                    imagesReady: true)
        } == "unsupported_content")
    }

    /// A part that is both text and image would have its image staged by
    /// the body parser and then dropped; it is refused instead.
    @Test(arguments: [
        #"{"type":"text","text":"describe","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}"#,
        #"{"type":"image_url","text":"describe","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}"#,
    ])
    func aPartThatIsTextAndImageIsRefused(part: String) throws {
        let request = try Self.decode(Self.user([part]))
        for dialect in [ChatDialect.chatml, .gemma] {
            #expect(Self.code {
                _ = try OpenAIRequestValidator.validate(request, modelID: "m", dialect: dialect,
                                                        imagesReady: true)
            } == "invalid_message")
        }
    }

    /// Every image the parser staged must be one the model sees.
    @Test func aStagedImageNoPartUsesIsRefused() throws {
        let staged = ServerStagedImage(id: UUID(), fileURL: URL(fileURLWithPath: "/tmp/none.png"),
                                       encodedBytes: 8, sha256: "abc")
        let unused = try Self.decode(Self.user([Self.textPart("turbofieldfare-attachment:t")]))
        #expect(Self.code {
            _ = try OpenAIRequestValidator.validate(unused, modelID: "m", dialect: .chatml,
                                                    imagesReady: true,
                                                    preStagedImages: ["t": staged],
                                                    attachmentLease: nil)
        } == "invalid_message")
        let used = try Self.decode(Self.user([Self.imagePart("turbofieldfare-attachment:t"),
                                              Self.textPart("what")]))
        let accepted = try OpenAIRequestValidator.validate(used, modelID: "m", dialect: .chatml,
                                                           imagesReady: true,
                                                           preStagedImages: ["t": staged],
                                                           attachmentLease: nil)
        #expect(accepted.imageFiles[staged.id] == staged.fileURL)
    }

    // MARK: - Identity

    /// The flattened text of [image, text] and [text, image] is the same,
    /// so the identity records how much text comes before each image.
    @Test func identityRecordsWhereEachImageSits() throws {
        func identities(_ parts: [String]) throws -> [String] {
            try OpenAIRequestValidator.validate(
                Self.decode(Self.user(parts)), modelID: "m", dialect: .chatml,
                imagesReady: true).imageIdentities[0]
        }
        let a = Self.imagePart(Self.imageA), b = Self.imagePart(Self.imageB)
        let before = try identities([a, Self.textPart("abc")])
        let after = try identities([Self.textPart("abc"), a])
        #expect(before.count == 1 && after.count == 1)
        #expect(before != after)
        #expect(before[0].hasPrefix("0:"))
        #expect(after[0].hasPrefix("3:"))
        // The same image: the last field, its content hash, agrees.
        #expect(before[0].split(separator: ":").last == after[0].split(separator: ":").last)
        // Swapped images, and the same image at another place in the text.
        #expect(try identities([a, b, Self.textPart("x")]) != identities([b, a, Self.textPart("x")]))
        #expect(try identities([Self.textPart("x"), a, Self.textPart("yz")])
                != identities([Self.textPart("xy"), a, Self.textPart("z")]))
        // UTF-8 bytes, so a multi-byte character counts by its encoding.
        #expect(try identities([Self.textPart("é"), a])[0].hasPrefix("2:"))
        // Canonically equal but different bytes: "é" and "e" + U+0301 are
        // equal Swift strings, yet the image moved across the "x".
        #expect(try identities([Self.textPart("é"), Self.textPart("x"), a])
                != identities([Self.textPart("e\u{301}"), a, Self.textPart("x")]))
        // Identical requests give identical identities.
        #expect(try identities([Self.textPart("x"), a]) == identities([Self.textPart("x"), a]))
    }

    // MARK: - Prompt cache on ChatML

    private static func chatML() async throws -> GFTokenizer {
        let folder = try #require(Bundle.module.url(forResource: "ChatMLTokenizer",
                                                    withExtension: nil, subdirectory: "Fixtures"))
        let tokenizer = try await GFTokenizer.load(from: folder)
        #expect(tokenizer.dialect == .chatml)
        return tokenizer
    }

    private let domain = ServerPromptCacheDomain(
        modelID: "qwen3.6-35b-a3b", sourceSnapshotHash: "snapshot",
        runtimeProfileHash: "profile", maximumContext: 16_384, kvStorage: "fp16",
        fp16RingEnabled: true, templateSHA256: "template")

    private func request(_ messages: [GFTokenizer.Message],
                         _ identities: [[String]],
                         tools: [GFTokenizer.FunctionDefinition] = []) -> ValidatedChatRequest {
        ValidatedChatRequest(
            messages: messages, imageIdentities: identities, tools: tools, stream: false,
            includeUsage: false,
            generationConfig: GenerationConfig(maxNewTokens: 16, temperature: 0),
            maximumCompletionTokens: 16)
    }

    /// The cache after one image turn: the KV holds the prompt (its image
    /// run stands in as placeholder ids here) and the answer.
    private func publishedImageTurn(_ tokenizer: GFTokenizer, identity: String,
                                    domain: ServerPromptCacheDomain? = nil)
        throws -> (ServerPromptCache, kv: [Int32]) {
        let first = [GFTokenizer.Message(role: .user, content: "describe")]
        return try publishedImageTurn(tokenizer, request: request(first, [[identity]]),
                                      domain: domain)
    }

    private func publishedImageTurn(_ tokenizer: GFTokenizer, request: ValidatedChatRequest,
                                    domain: ServerPromptCacheDomain? = nil)
        throws -> (ServerPromptCache, kv: [Int32]) {
        let first = request.messages
        let prompt = tokenizer.encode(try tokenizer.applyChatTemplate(first), addBOS: false)
            + Array(repeating: QwenMultimodalPromptRenderer.imageTokenID, count: 6)
        let kv = prompt + tokenizer.encode("a cat", addBOS: false)
        var cache = ServerPromptCache()
        let published = cache.publish(
            domain: domain ?? self.domain, request: request, content: "a cat", calls: [],
            result: RawDecodeResult(
                prefillTokens: prompt.count, cachedPromptTokens: 0,
                computedPrefillTokens: prompt.count, prefillSeconds: 0, newTokens: 3,
                decodeSeconds: 0, reason: .endOfTurn, kvPosition: kv.count,
                kvBackedTokenIDs: kv, uncommittedBoundaryTokenIDs: [tokenizer.endOfTurnID],
                promptSnapshot: nil))
        #expect(published == .published)
        return (cache, kv)
    }

    /// An ordinary text question after an image turn continues on the KV:
    /// a hit with the cached prefix, so no image of the history is encoded
    /// again. A new image in the question resumes after rendering just it.
    @Test func aTextFollowUpAfterAnImageHitsTheCache() async throws {
        let tokenizer = try await Self.chatML()
        let (cache, kv) = try publishedImageTurn(tokenizer, identity: "0:hash-a")
        let history = [
            GFTokenizer.Message(role: .user, content: "describe"),
            GFTokenizer.Message(role: .assistant, content: "a cat"),
            GFTokenizer.Message(role: .user, content: "what colour?"),
        ]
        let match = cache.match(domain: domain, request: request(history, [["0:hash-a"], [], []]),
                                renderedPromptIDs: nil, tokenizer: tokenizer)
        guard case .hit(let effective, let cached) = match else {
            Issue.record("the text follow-up missed: \(match)")
            return
        }
        #expect(cached == kv.count)
        #expect(cached > 0)
        #expect(Array(effective.prefix(cached)) == kv)
        #expect(effective.count > cached)

        let withImage = cache.match(
            domain: domain, request: request(history, [["0:hash-a"], [], ["12:hash-b"]]),
            renderedPromptIDs: nil, tokenizer: tokenizer)
        #expect(withImage == .renderThenResume(cachedPromptTokens: kv.count))
    }

    /// The same decisions on requests as the validator builds them from
    /// JSON, so the identities and messages are the real ones: the follow-up
    /// hits, and an image moved in the history misses, also when the two
    /// texts are equal Swift strings of different bytes.
    @Test func validatedRequestsHitAndMissTheCache() async throws {
        let tokenizer = try await Self.chatML()
        let image = Self.imagePart(Self.imageA)
        func validated(_ parts: [String], followUp: Bool) throws -> ValidatedChatRequest {
            let tail = #",{"role":"assistant","content":"a cat"},{"role":"user","content":"and?"}"#
            return try OpenAIRequestValidator.validate(
                Self.decode(Self.user(parts) + (followUp ? tail : "")),
                modelID: "m", dialect: .chatml, imagesReady: true)
        }
        let composed = [Self.textPart("é"), Self.textPart("x"), image]
        let first = try validated(composed, followUp: false)
        let (cache, kv) = try publishedImageTurn(tokenizer, request: first)
        func match(_ parts: [String]) throws -> ServerPromptCacheMatch {
            cache.match(domain: domain, request: try validated(parts, followUp: true),
                        renderedPromptIDs: nil, tokenizer: tokenizer)
        }
        guard case .hit(_, let cached) = try match(composed) else {
            Issue.record("the validated follow-up missed")
            return
        }
        #expect(cached == kv.count)
        #expect(try match([Self.textPart("é"), image, Self.textPart("x")]).missReason
                == .imagesDiverged)
        #expect(try match([Self.textPart("e\u{301}"), image, Self.textPart("x")]).missReason
                == .imagesDiverged)
    }

    /// Marker text in a Qwen image conversation is a client error found
    /// while preparing, before a streamed answer has its status. Text chats
    /// and other dialects are not held to it.
    @Test func markerTextIsRefusedWhilePreparing() throws {
        func prepared(_ parts: [String], _ dialect: ChatDialect) throws {
            let request = try OpenAIRequestValidator.validate(
                Self.decode(Self.user(parts)), modelID: "m", dialect: dialect, imagesReady: true)
            try ServerModelSession.requireNoReservedMarker(request, dialect: dialect)
        }
        let image = Self.imagePart(Self.imageA), marker = Self.textPart("a <|image_pad|> b")
        #expect(Self.code { try prepared([image, marker], .chatml) } == "invalid_message")
        #expect(Self.code { try prepared([image, Self.textPart("a cat?")], .chatml) } == nil)
        #expect(Self.code { try prepared([marker], .chatml) } == nil)
        #expect(Self.code { try prepared([image, marker], .gemma) } == nil)
        #expect(Self.code { try prepared([image, marker], .qwen4) } == nil)
    }

    /// The history's image must be the same image at the same place: the
    /// same hash after other text, another hash, or an extra image all miss.
    @Test func aDifferentHistoryImageMisses() async throws {
        let tokenizer = try await Self.chatML()
        let (cache, _) = try publishedImageTurn(tokenizer, identity: "0:hash-a")
        let history = [
            GFTokenizer.Message(role: .user, content: "describe"),
            GFTokenizer.Message(role: .assistant, content: "a cat"),
            GFTokenizer.Message(role: .user, content: "and?"),
        ]
        for leading in [["8:hash-a"], ["0:hash-b"], ["0:hash-a", "0:hash-b"], []] {
            let match = cache.match(domain: domain, request: request(history, [leading, [], []]),
                                    renderedPromptIDs: nil, tokenizer: tokenizer)
            #expect(match.missReason == .imagesDiverged, "\(leading)")
        }
    }

    /// ChatML ends a tool-calling turn at `<|im_end|>`, so the cached turn's
    /// raw stop reason is end of turn, not tool calls. A tool result after
    /// an image turn therefore misses as an unsupported continuation and the
    /// request is rendered in full; the bridge is never tried.
    @Test func aToolResultAfterAnImageTurnRendersInFull() async throws {
        let tokenizer = try await Self.chatML()
        let tools = [GFTokenizer.FunctionDefinition(name: "look", description: "Look",
                                                    parameters: .object([:]))]
        let first = [GFTokenizer.Message(role: .user, content: "look")]
        let prompt = tokenizer.encode(try tokenizer.applyChatTemplate(first), addBOS: false)
            + Array(repeating: QwenMultimodalPromptRenderer.imageTokenID, count: 6)
        let kv = prompt + tokenizer.encode("<tool_call>", addBOS: false)
        var cache = ServerPromptCache()
        let call = ParsedToolCall(id: "c1", name: "look", arguments: .object([:]),
                                  argumentsJSON: "{}")
        let published = cache.publish(
            domain: domain, request: request(first, [["0:t:hash-a"]], tools: tools),
            content: "", calls: [call],
            result: RawDecodeResult(
                prefillTokens: prompt.count, cachedPromptTokens: 0,
                computedPrefillTokens: prompt.count, prefillSeconds: 0, newTokens: 2,
                decodeSeconds: 0, reason: .endOfTurn, kvPosition: kv.count,
                kvBackedTokenIDs: kv, uncommittedBoundaryTokenIDs: [tokenizer.endOfTurnID],
                promptSnapshot: nil))
        #expect(published == .published)
        let history = first + [
            GFTokenizer.Message(role: .assistant, content: nil, toolCalls: [
                GFTokenizer.HistoricalToolCall(id: "c1", name: "look", arguments: .object([:]),
                                               argumentsJSON: "{}")]),
            GFTokenizer.Message(role: .tool, content: "a zebra", toolCallID: "c1", name: "look"),
        ]
        let match = cache.match(domain: domain,
                                request: request(history, [["0:t:hash-a"], [], []], tools: tools),
                                renderedPromptIDs: nil, tokenizer: tokenizer)
        #expect(match.missReason == .unsupportedContinuation)
    }

    /// The image preprocessing is chosen per process by its switch, which
    /// the cache domain carries through the runtime identity: an entry from
    /// one preprocessing never serves the other.
    @Test func thePreprocessingSwitchChangesTheCacheDomain() async throws {
        let runtime = RuntimeConfiguration()
        func domain(_ environment: [String: String]) -> ServerPromptCacheDomain {
            ServerPromptCacheDomain(
                modelID: "qwen3.6-35b-a3b", sourceSnapshotHash: "snapshot",
                runtimeProfileHash: ServerModelSession.runtimeIdentityString(
                    runtime: runtime, environment: environment),
                maximumContext: 16_384, kvStorage: "fp16",
                fp16RingEnabled: true, templateSHA256: "template")
        }
        let gpu = domain([:])
        let cpu = domain(["TURBO_FIELDFARE_VISION_CPU_RESIZE": "1"])

        let tokenizer = try await Self.chatML()
        let (cache, _) = try publishedImageTurn(tokenizer, identity: "0:hash-a", domain: gpu)
        let history = [
            GFTokenizer.Message(role: .user, content: "describe"),
            GFTokenizer.Message(role: .assistant, content: "a cat"),
            GFTokenizer.Message(role: .user, content: "and?"),
        ]
        func reason(_ domain: ServerPromptCacheDomain) -> ServerPromptCacheMissReason? {
            cache.match(domain: domain, request: request(history, [["0:hash-a"], [], []]),
                        renderedPromptIDs: nil, tokenizer: tokenizer).missReason
        }
        #expect(reason(gpu) == nil)
        #expect(reason(cpu) == .domainChanged)
    }
}
