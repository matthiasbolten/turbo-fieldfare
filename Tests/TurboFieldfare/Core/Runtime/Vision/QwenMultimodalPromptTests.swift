import CryptoKit
import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// The Qwen 3.6 image prompt (plan, phase 3). With the synthetic ChatML test
/// tokenizer (real special-token ids, byte-level vocabulary): rendering,
/// markers, expansion, order, refusals and the continuation's structure.
@Suite struct QwenMultimodalPromptTests {
    typealias R = QwenMultimodalPromptRenderer
    let tok: GFTokenizer

    init() async throws {
        tok = try await GFTokenizer.load(from: try ChatMLTemplateTests.fixtureFolder())
    }

    @Test func fixtureKnowsTheVisionMarkers() {
        #expect(tok.encode("<|vision_start|><|image_pad|><|vision_end|>", addBOS: false)
                    == [R.visionStartID, R.imageTokenID, R.visionEndID])
        #expect(tok.encode("<|vision_pad|><|video_pad|>", addBOS: false) == [R.visionPadID, R.videoPadID])
    }

    @Test func imagesExpandInPlaceInPromptOrder() throws {
        let a = UUID(), b = UUID()
        let messages = [MultimodalMessage(role: .user, content: [
            .text("Compare"), .image(id: a), .text("with"), .image(id: b), .text("please."),
        ])]
        let tokens = try R.tokens(messages: messages, imageTokenCounts: [a: 6, b: 4], tokenizer: tok)
        #expect(tokens.imageOrder == [a, b])
        #expect(tokens.imageRanges.map(\.count) == [6, 4])
        for range in tokens.imageRanges {
            #expect(tokens.tokenIDs[range].allSatisfy { $0 == R.imageTokenID })
            #expect(tokens.tokenIDs[range.lowerBound - 1] == R.visionStartID)
            #expect(tokens.tokenIDs[range.upperBound] == R.visionEndID)
        }
        // Collapsed to one pad each, the tokens are the text template with the
        // markers written in place.
        let text = tok.encode(try tok.applyChatTemplate([GFTokenizer.Message(
            role: .user, content: "Compare\(R.placeholder)with\(R.placeholder)please.")]), addBOS: false)
        #expect(collapse(tokens.tokenIDs) == text)
        #expect(tokens.tokenIDs.filter { $0 == R.imageTokenID }.count == 10)
    }

    @Test func refusesMarkersInText() throws {
        let id = UUID()
        for marker in R.reservedMarkers {
            #expect(throws: MultimodalPromptRendererError.reservedImageMarker, "\(marker)") {
                _ = try R.tokens(messages: [MultimodalMessage(role: .user, content: [
                    .image(id: id), .text("see \(marker)"),
                ])], imageTokenCounts: [id: 4], tokenizer: tok)
            }
            #expect(throws: MultimodalPromptRendererError.reservedImageMarker, "\(marker)") {
                _ = try R.continuation(parts: [.image, .text(marker)], imageTokenCounts: [4],
                                       tokenizer: tok, openingConversation: false)
            }
        }
        // A marker assembled from two text parts, next to a real image.
        for (left, right) in [("<|vision", "_start|>"), ("<|image", "_pad|>"), ("<|vision_", "end|>")] {
            #expect(throws: MultimodalPromptRendererError.reservedImageMarker, "\(left)\(right)") {
                _ = try R.tokens(messages: [MultimodalMessage(role: .user, content: [
                    .image(id: id), .text(left), .text(right),
                ])], imageTokenCounts: [id: 4], tokenizer: tok)
            }
            #expect(throws: MultimodalPromptRendererError.reservedImageMarker, "\(left)\(right)") {
                _ = try R.continuation(parts: [.text(left), .text(right), .image], imageTokenCounts: [4],
                                       tokenizer: tok, openingConversation: true)
            }
        }
    }

    @Test func refusesMisplacedOrMissingImages() throws {
        let a = UUID(), b = UUID()
        func render(_ messages: [MultimodalMessage], _ counts: [UUID: Int]) throws {
            _ = try R.tokens(messages: messages, imageTokenCounts: counts, tokenizer: tok)
        }
        #expect(throws: MultimodalPromptRendererError.imageOutsideUserMessage) {
            try render([MultimodalMessage(role: .user, content: [.text("hi")]),
                        MultimodalMessage(role: .assistant, content: [.image(id: a)])], [a: 4])
        }
        #expect(throws: MultimodalPromptRendererError.imageOutsideUserMessage) {
            try render([MultimodalMessage(role: .system, content: [.image(id: a)]),
                        MultimodalMessage(role: .user, content: [.text("hi")])], [a: 4])
        }
        #expect(throws: MultimodalPromptRendererError.missingImage(a)) {
            try render([MultimodalMessage(role: .user, content: [.image(id: a)])], [:])
        }
        #expect(throws: MultimodalPromptRendererError.unexpectedImage(b)) {
            try render([MultimodalMessage(role: .user, content: [.image(id: a)])], [a: 4, b: 4])
        }
        #expect(throws: MultimodalPromptRendererError.placeholderMismatch) {
            try render([MultimodalMessage(role: .user, content: [.image(id: a), .image(id: a)])], [a: 4])
        }
        #expect(throws: MultimodalPromptRendererError.placeholderMismatch) {
            _ = try R.continuation(parts: [.image, .image], imageTokenCounts: [4],
                                   tokenizer: tok, openingConversation: false)
        }
        #expect(throws: MultimodalPromptRendererError.placeholderMismatch) {
            _ = try R.continuation(parts: [.text("no image")], imageTokenCounts: [],
                                   tokenizer: tok, openingConversation: false)
        }
    }

    @Test func continuationIsTheTextContinuationWithMarkers() throws {
        let parts: [MultimodalContinuationPart] = [.text("  And this one?"), .image, .text("\n")]
        let next = try tok.encodeMultimodalUserContinuation(textAndImages: parts, imageTokenCounts: [4])
        #expect(next.effectiveTokenIDs.first == tok.endOfTurnID)
        #expect(next.effectiveTokenIDs == next.embeddingTokenIDs)
        #expect(next.imageTokenRanges.map(\.count) == [4])
        // The same trimming and framing as a text follow-up.
        #expect(collapse(next.effectiveTokenIDs)
                    == tok.encodeTextContinuation(userContent: "And this one?\(R.placeholder)"))
        // An opening turn is a full first render, with no leading <|im_end|>.
        let id = UUID()
        let opening = try tok.encodeMultimodalUserContinuation(
            textAndImages: [.image, .text("What is this?")], imageTokenCounts: [6],
            openingConversation: true)
        let full = try R.tokens(messages: [MultimodalMessage(role: .user, content: [
            .image(id: id), .text("What is this?"),
        ])], imageTokenCounts: [id: 6], tokenizer: tok)
        #expect(opening.effectiveTokenIDs == full.tokenIDs)
        #expect(opening.imageTokenRanges == full.imageRanges)
    }

    @Test func toolPromptsUseTheJinjaTemplate() throws {
        let id = UUID()
        let tool = GFTokenizer.FunctionDefinition(
            name: "get_weather", description: "Current weather.",
            parameters: try JSONDecoder().decode(JSONValue.self, from: Data(
                #"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"#.utf8)))
        let tokens = try R.tokens(messages: [MultimodalMessage(role: .user, content: [
            .image(id: id), .text("Weather there?"),
        ])], imageTokenCounts: [id: 6], tokenizer: tok, tools: [tool])
        let text = try tok.encodeToolChat(
            messages: [GFTokenizer.Message(role: .user, content: "\(R.placeholder)Weather there?")],
            tools: [tool])
        #expect(collapse(tokens.tokenIDs) == text)
        #expect(tokens.imageRanges.map(\.count) == [6])
    }

    /// A conversation with a past tool call and its result renders through
    /// the tool template even when this request declares no tools, as the
    /// text path does; the call keeps its name and arguments.
    @Test func historicalToolCallsUseTheToolTemplate() throws {
        let id = UUID()
        let arguments = try JSONDecoder().decode(JSONValue.self, from: Data(#"{"city":"Paris"}"#.utf8))
        let call = GFTokenizer.HistoricalToolCall(id: "call_0", name: "get_weather", arguments: arguments)
        let messages = [
            MultimodalMessage(role: .user, content: [.image(id: id), .text("Weather there?")]),
            MultimodalMessage(role: .assistant, content: [], toolCalls: [call]),
            MultimodalMessage(role: .tool, content: [.text("Sunny, 21 C")], toolCallID: "call_0"),
        ]
        let tokens = try R.tokens(messages: messages, imageTokenCounts: [id: 6], tokenizer: tok)
        let text = try tok.encodeToolChat(messages: [
            GFTokenizer.Message(role: .user, content: "\(R.placeholder)Weather there?"),
            GFTokenizer.Message(role: .assistant, content: "", toolCalls: [call]),
            GFTokenizer.Message(role: .tool, content: "Sunny, 21 C", toolCallID: "call_0"),
        ], tools: [])
        #expect(collapse(tokens.tokenIDs) == text)
        let rendered = tok.decode(tokens.tokenIDs, skipSpecialTokens: false)
        #expect(rendered.contains("get_weather") && rendered.contains("Paris"))
        #expect(tokens.imageRanges.map(\.count) == [6])
    }

    /// Counts outside what the tower makes (1 to 1,024) fail before the
    /// prompt is expanded, also those whose total would overflow.
    @Test(arguments: [0, -1, 1_025, Int.max])
    func countsOutsideTheTowerRangeAreRefused(_ count: Int) throws {
        let id = UUID()
        #expect(throws: MultimodalPromptRendererError.placeholderMismatch) {
            _ = try R.tokens(messages: [MultimodalMessage(role: .user, content: [.image(id: id)])],
                             imageTokenCounts: [id: count], tokenizer: tok)
        }
        #expect(throws: MultimodalPromptRendererError.placeholderMismatch) {
            _ = try R.continuation(parts: [.image], imageTokenCounts: [count],
                                   tokenizer: tok, openingConversation: false)
        }
        #expect(throws: MultimodalPromptRendererError.placeholderMismatch) {
            _ = try R.expand([R.visionStartID, R.imageTokenID, R.visionEndID,
                              R.visionStartID, R.imageTokenID, R.visionEndID], counts: [1_024, count])
        }
        let tokens = try R.tokens(messages: [MultimodalMessage(role: .user, content: [.image(id: id)])],
                                  imageTokenCounts: [id: 1_024], tokenizer: tok)
        #expect(tokens.imageRanges.map(\.count) == [1_024])
    }

    /// Marker text is refused wherever it is written, whether or not the
    /// template keeps it: split across parts in a reasoning span the template
    /// drops, in names, call ids, tool calls and tool declarations.
    @Test func refusesMarkersOutsideTheContent() throws {
        let id = UUID()
        let tool = GFTokenizer.FunctionDefinition(name: "get_weather", description: "Current weather.",
                                                  parameters: .object([:]))
        func render(_ extra: [MultimodalMessage], tools: [GFTokenizer.FunctionDefinition] = [tool]) throws {
            _ = try R.tokens(messages: [MultimodalMessage(role: .user, content: [.image(id: id), .text("hi")])]
                                + extra,
                             imageTokenCounts: [id: 4], tokenizer: tok, tools: tools)
        }
        func call(_ name: String = "get_weather", id: String = "call_0",
                  arguments: JSONValue = .object([:])) -> GFTokenizer.HistoricalToolCall {
            GFTokenizer.HistoricalToolCall(id: id, name: name, arguments: arguments)
        }
        let marker = "<|image_pad|>"
        let cases: [(String, () throws -> Void)] = [
            ("split in dropped reasoning", { try render([
                MultimodalMessage(role: .assistant, content: [.text("<think><|image"), .text("_pad|></think>answer")]),
                MultimodalMessage(role: .user, content: [.text("next")]),
            ]) }),
            ("name", { try render([MultimodalMessage(role: .user, content: [.text("x")], name: marker)]) }),
            ("tool call id", { try render([MultimodalMessage(role: .tool, content: [.text("x")], toolCallID: marker)]) }),
            ("call name", { try render([MultimodalMessage(role: .assistant, content: [], toolCalls: [call(marker)])]) }),
            ("call id", { try render([MultimodalMessage(role: .assistant, content: [], toolCalls: [call(id: marker)])]) }),
            ("argument value", { try render([MultimodalMessage(role: .assistant, content: [], toolCalls: [
                call(arguments: .object(["city": .array([.string("a\(marker)")])]))])]) }),
            ("argument key", { try render([MultimodalMessage(role: .assistant, content: [], toolCalls: [
                call(arguments: .object([marker: .null]))])]) }),
            ("arguments text", { try render([MultimodalMessage(role: .assistant, content: [], toolCalls: [
                GFTokenizer.HistoricalToolCall(id: "c", name: "get_weather", arguments: .object([:]),
                                               argumentsJSON: "{\"x\":\"\(marker)\"}")])]) }),
            ("tool description", { try render([], tools: [GFTokenizer.FunctionDefinition(
                name: "get_weather", description: marker, parameters: .object([:]))]) }),
            ("tool parameters", { try render([], tools: [GFTokenizer.FunctionDefinition(
                name: "get_weather", description: nil,
                parameters: .object(["properties": .object([marker: .object([:])])]))]) }),
        ]
        for (label, body) in cases {
            #expect(throws: MultimodalPromptRendererError.reservedImageMarker, "\(label)") { try body() }
        }
        // Split across two parts that the template keeps, too.
        #expect(throws: MultimodalPromptRendererError.reservedImageMarker) {
            _ = try R.continuation(parts: [.image, .text("<|vision"), .text("_end|>")], imageTokenCounts: [4],
                                   tokenizer: tok, openingConversation: false)
        }
    }

    /// A template that reorders, repeats or drops image-bearing messages
    /// still gives well-formed triples; each image's index between start and
    /// pad catches it, also with equal token counts.
    @Test(arguments: [
        ("reversed", "{{ messages[1].content }}{{ messages[0].content }}"),
        ("first twice", "{{ messages[0].content }}{{ messages[0].content }}"),
        ("second dropped", "{{ messages[0].content }}"),
    ])
    func templatesThatMoveImagesAreRefused(_ name: String, _ body: String) async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("qwen-template-\(UUID())")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let fixture = try ChatMLTemplateTests.fixtureFolder()
        for file in ["tokenizer.json", "tokenizer_config.json"] {
            try FileManager.default.copyItem(at: fixture.appendingPathComponent(file),
                                             to: folder.appendingPathComponent(file))
        }
        try Data(body.utf8).write(to: folder.appendingPathComponent("chat_template.jinja"))
        let moved = try await GFTokenizer.load(from: folder)
        let a = UUID(), b = UUID()
        let messages = [MultimodalMessage(role: .user, content: [.text("first"), .image(id: a)]),
                        MultimodalMessage(role: .user, content: [.text("second"), .image(id: b)])]
        let tool = GFTokenizer.FunctionDefinition(name: "f", description: nil, parameters: .object([:]))
        // Except for the dropped message the template does emit two triples.
        let raw = try moved.encodeToolChat(messages: [
            GFTokenizer.Message(role: .user, content: "first\(R.placeholder)"),
            GFTokenizer.Message(role: .user, content: "second\(R.placeholder)"),
        ], tools: [tool])
        #expect(raw.filter { $0 == R.imageTokenID }.count == (name == "second dropped" ? 1 : 2), "\(name)")
        #expect(throws: MultimodalPromptRendererError.placeholderMismatch, "\(name)") {
            _ = try R.tokens(messages: messages, imageTokenCounts: [a: 4, b: 4], tokenizer: moved, tools: [tool])
        }
    }

    @Test func expansionChecksEachImagesIndex() throws {
        let indices = try R.indexTokens(2, tokenizer: tok)
        func triple(_ index: [Int32]) -> [Int32] { [R.visionStartID] + index + [R.imageTokenID, R.visionEndID] }
        let inOrder = triple(indices[0]) + [42] + triple(indices[1])
        let (ids, ranges) = try R.expand(inOrder, counts: [3, 2], indices: indices)
        #expect(ids == [R.visionStartID, R.imageTokenID, R.imageTokenID, R.imageTokenID, R.visionEndID, 42,
                        R.visionStartID, R.imageTokenID, R.imageTokenID, R.visionEndID])
        #expect(ranges == [1..<4, 7..<9])
        for wrong in [triple(indices[1]) + triple(indices[0]), triple(indices[0]) + triple(indices[0]),
                      triple([]) + triple(indices[1]), triple(indices[0]) + triple([])] {
            #expect(throws: MultimodalPromptRendererError.placeholderMismatch) {
                _ = try R.expand(wrong, counts: [3, 2], indices: indices)
            }
        }
    }

    /// Index tokens that coincide would let a moved image pass; they are
    /// refused before any triple is read.
    @Test func coincidingIndicesAreRefused() throws {
        let triple: [Int32] = [R.visionStartID, 48, R.imageTokenID, R.visionEndID]
        #expect(throws: MultimodalPromptRendererError.placeholderMismatch) {
            _ = try R.expand(triple + triple, counts: [2, 2], indices: [[48], [48]])
        }
        let indices = try R.indexTokens(12, tokenizer: tok)
        #expect(Set(indices).count == 12)
    }

    /// Text that starts with a combining mark right after an image, or ends
    /// with a prepending character right before one, sits next to a special
    /// token. The markers must still be found, in both entry points.
    @Test(arguments: ["\u{0301}x", "\u{0301}", "\u{200D}x", "\u{FE0F}", "\u{1F3FB}"])
    func combiningTextBesideAnImage(_ text: String) throws {
        let id = UUID()
        for parts in [[MultimodalContentPart.image(id: id), .text(text)],
                      [.text("a" + text), .image(id: id), .text(text)],
                      [.text("\u{0600}"), .image(id: id)]] {
            let tokens = try R.tokens(messages: [MultimodalMessage(role: .user, content: parts)],
                                      imageTokenCounts: [id: 4], tokenizer: tok)
            #expect(tokens.imageRanges.map(\.count) == [4], "\(parts)")
        }
        let next = try R.continuation(parts: [.text("\u{0600}"), .image, .text(text)], imageTokenCounts: [4],
                                      tokenizer: tok, openingConversation: false)
        #expect(next.imageTokenRanges.map(\.count) == [4])
    }

    /// Many small text parts are checked once per run of text, not once per
    /// part over the whole run.
    @Test func manyTextPartsStayLinear() throws {
        let id = UUID()
        let parts: [MultimodalContentPart] = [.image(id: id)] + Array(repeating: .text("a"), count: 50_000)
        let started = ContinuousClock.now
        let tokens = try R.tokens(messages: [MultimodalMessage(role: .user, content: parts)],
                                  imageTokenCounts: [id: 4], tokenizer: tok)
        #expect(tokens.imageRanges.map(\.count) == [4])
        let continuation = try R.continuation(
            parts: [.image] + Array(repeating: .text("a"), count: 50_000), imageTokenCounts: [4],
            tokenizer: tok, openingConversation: false)
        #expect(continuation.imageTokenRanges.map(\.count) == [4])
        #expect(ContinuousClock.now - started < .seconds(10))
    }

    @Test func spansNeedTheirGrid() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        func features(_ count: Int, _ grid: VisionImageGrid?, _ layout: VisionFeatureLayout = .qwen36) -> VisionFeatures {
            let buffer = device.makeBuffer(length: max(1, count * layout.hiddenSize * 4), options: .storageModeShared)!
            return VisionFeatures(buffer: buffer, tokenCount: count, hiddenSize: layout.hiddenSize,
                                  gpuNanoseconds: 0, scratchBytes: 0, attentionVariant: nil,
                                  projectorPath: nil, expertResidencyTransition: nil, preprocessing: nil,
                                  layout: layout, grid: grid)
        }
        let ids = [Int32](repeating: 1, count: 12)
        func input(_ f: VisionFeatures, _ range: Range<Int>) throws -> MultimodalPrefillInput {
            try MultimodalPrefillInput(effectiveTokenIDs: ids, embeddingTokenIDs: ids,
                                       imageSpans: [MultimodalImageSpan(tokenRange: range, features: f)])
        }
        let ok = try input(features(6, VisionImageGrid(rows: 2, columns: 3)), 2..<8)
        #expect(ok.imageSpans[0].grid == VisionImageGrid(rows: 2, columns: 3))
        // The grid survives shifting and cutting.
        #expect(try ok.prepending([5]).imageSpans[0].grid == VisionImageGrid(rows: 2, columns: 3))
        #expect(try ok.suffix(dropping: 1).imageSpans[0].grid == VisionImageGrid(rows: 2, columns: 3))
        for (f, label) in [(features(6, nil), "no grid"),
                           (features(6, VisionImageGrid(rows: 3, columns: 3)), "grid of 9"),
                           (features(6, VisionImageGrid(rows: Int.max, columns: 2)), "overflowing grid"),
                           (features(6, VisionImageGrid(rows: -2, columns: -3)), "negative grid"),
                           (features(6, VisionImageGrid(rows: 6, columns: 1), .inkling2), "Inkling with a grid")] {
            #expect(throws: MultimodalPrefillInputError.featureShapeMismatch, "\(label)") {
                _ = try input(f, 2..<8)
            }
        }
        #expect(throws: MultimodalPrefillInputError.featureShapeMismatch) {
            _ = try R.render(messages: [MultimodalMessage(role: .user, content: [.image(id: UUID())])],
                             featuresByID: [UUID(): features(6, nil)], tokenizer: tok)
        }
        #expect(VisionImageGrid(rows: Int.max, columns: 2).tokenCount == .max)
        #expect(VisionImageTokenBudget.markerTokensPerImage(for: .qwen36) == 2)
        #expect(VisionFeatureLayout.qwen36.hiddenSize == 2_048 && VisionFeatureLayout.qwen36.maximumTokensPerImage == 1_024)
    }

    private func collapse(_ ids: [Int32]) -> [Int32] {
        var out: [Int32] = []
        for id in ids where !(id == R.imageTokenID && out.last == R.imageTokenID) { out.append(id) }
        return out
    }
}

/// The same prompts with the installed Qwen 3.6 tokenizer, against the token
/// ids of `Fixtures/Qwen36/prompts-golden.json`. Runs only when
/// `scratch/qwen36.gturbo/tokenizer` has the golden's tokenizer and template
/// hashes.
/// The marker checks on their own, as the server runs them before its
/// prompt cache: the same places the renderer refuses, without a tokenizer.
@Suite struct QwenReservedMarkerCheckTests {
    private typealias R = QwenMultimodalPromptRenderer
    private static let marker = "<|image_pad|>"

    @Test func cleanMessagesPass() throws {
        try R.requireNoReservedMarker(messages: [
            MultimodalMessage(role: .user, content: [.image(id: UUID()), .text("what is <this>?")]),
            MultimodalMessage(role: .assistant, content: [.text("a zebra")]),
            MultimodalMessage(role: .user, content: [.text("and its head?")]),
        ])
    }

    @Test func markerTextIsRefusedWhereverItSits() {
        let marker = Self.marker
        let call = { (name: String, id: String, arguments: JSONValue) in
            GFTokenizer.HistoricalToolCall(id: id, name: name, arguments: arguments)
        }
        let image = MultimodalMessage(role: .user, content: [.image(id: UUID()), .text("hi")])
        let cases: [(String, [MultimodalMessage], [GFTokenizer.FunctionDefinition])] = [
            ("follow-up text", [image, MultimodalMessage(role: .user, content: [.text("x\(marker)")])], []),
            ("split across parts", [MultimodalMessage(role: .user, content: [
                .text("<|image"), .text("_pad|>"), .image(id: UUID())])], []),
            ("name", [image, MultimodalMessage(role: .user, content: [.text("x")], name: marker)], []),
            ("tool call id", [image, MultimodalMessage(role: .tool, content: [.text("x")], toolCallID: marker)], []),
            ("call name", [image, MultimodalMessage(role: .assistant, content: [],
                                                    toolCalls: [call(marker, "c", .object([:]))])], []),
            ("argument", [image, MultimodalMessage(role: .assistant, content: [],
                                                   toolCalls: [call("f", "c", .object(["k": .string(marker)]))])], []),
            ("tool declaration", [image], [GFTokenizer.FunctionDefinition(
                name: "f", description: marker, parameters: .object([:]))]),
        ]
        for (label, messages, tools) in cases {
            #expect(throws: MultimodalPromptRendererError.reservedImageMarker, "\(label)") {
                try R.requireNoReservedMarker(messages: messages, tools: tools)
            }
        }
    }
}

@Suite(.enabled(if: QwenInstalledTokenizer.matchesGolden))
struct QwenMultimodalPromptGoldenTests {
    let tok: GFTokenizer
    let golden: [String: Any]

    init() async throws {
        tok = try await GFTokenizer.load(from: QwenInstalledTokenizer.folder)
        golden = try QwenInstalledTokenizer.golden()
    }

    @Test func everyCaseMatchesTheReference() throws {
        let cases = try #require(golden["cases"] as? [[String: Any]])
        try #require(cases.count == 10)
        for c in cases {
            let name = c["name"] as! String
            let grids = try #require(c["image_grids_merged"] as? [[Int]])
            var counts: [UUID: Int] = [:], order: [UUID] = []
            let messages = try QwenInstalledTokenizer.messages(c["messages_json"] as! String) {
                let id = UUID()
                order.append(id)
                return id
            }
            for (id, grid) in zip(order, grids) { counts[id] = grid[0] * grid[1] }
            try #require(order.count == grids.count, "\(name)")
            let tools = try QwenInstalledTokenizer.tools(c["tools_json"] as? String)
            // With tools the text path renders swift-jinja's tojson; the golden
            // keeps that variant beside Python's.
            let reference = tools.isEmpty ? c : try #require(c["swift_jinja_tojson"] as? [String: Any])
            let tokens = try QwenMultimodalPromptRenderer.tokens(
                messages: messages, imageTokenCounts: counts, tokenizer: tok, tools: tools)
            let ids = try #require(reference["token_ids"] as? [Int])
            #expect(tokens.tokenIDs.map(Int.init) == ids, "\(name): \(tokens.tokenIDs.count) vs \(ids.count)")
            let spans = try #require(reference["image_spans"] as? [[Int]])
            #expect(tokens.imageRanges.map { [$0.lowerBound, $0.upperBound] } == spans, "\(name)")
            #expect(tokens.imageOrder == order, "\(name)")
        }
    }

    /// The KV after a first turn is its generation prompt plus the answer;
    /// a follow-up continues it from the sampled `<|im_end|>` on.
    @Test func continuationsMatchTheReference() throws {
        let cases = try #require(golden["continuation_cases"] as? [[String: Any]])
        try #require(cases.count == 2)
        for c in cases {
            let name = c["name"] as! String
            let ids = try #require(c["token_ids"] as? [Int])
            let kv = try #require(c["kv_tokens"] as? Int)
            let grids = try #require(c["image_grids_merged"] as? [[Int]])
            let answer = try #require(c["answer_token_ids"] as? [Int])
            var first: [UUID] = []
            let messages = try QwenInstalledTokenizer.messages(c["first_messages_json"] as! String) {
                let id = UUID(); first.append(id); return id
            }
            let prompt = try QwenMultimodalPromptRenderer.tokens(
                messages: messages,
                imageTokenCounts: Dictionary(uniqueKeysWithValues: zip(first, grids.map { $0[0] * $0[1] })),
                tokenizer: tok)
            #expect((prompt.tokenIDs.map(Int.init) + answer) == Array(ids[..<kv]), "\(name) first turn")
            #expect(tok.encode(c["answer"] as! String, addBOS: false).map(Int.init) == answer, "\(name)")

            let followUp = try #require(try JSONSerialization.jsonObject(
                with: Data((c["follow_up_json"] as! String).utf8)) as? [String: Any])
            let continuation: [Int32]
            if let text = followUp["content"] as? String {
                continuation = tok.encodeTextContinuation(userContent: text)
            } else {
                let parts = try QwenInstalledTokenizer.parts(followUp["content"]).map {
                    switch $0 {
                    case .text(let t): MultimodalContinuationPart.text(t)
                    case .image: MultimodalContinuationPart.image
                    }
                }
                let newGrids = grids.dropFirst(first.count)
                let next = try tok.encodeMultimodalUserContinuation(
                    textAndImages: parts, imageTokenCounts: newGrids.map { $0[0] * $0[1] })
                continuation = next.effectiveTokenIDs
                let spans = try #require(c["image_spans"] as? [[Int]])
                #expect(next.imageTokenRanges.map { [$0.lowerBound + kv, $0.upperBound + kv] }
                            == Array(spans.dropFirst(first.count)), "\(name) spans")
            }
            #expect(continuation.first == tok.endOfTurnID)
            #expect(continuation.map(Int.init) == Array(ids[kv...]), "\(name) continuation")
        }
    }

    /// Combining and prepending characters beside an image with the real
    /// pre-tokenizer.
    @Test(arguments: ["\u{0301}x", "\u{200D}x", "\u{FE0F}", "\u{1F3FB}"])
    func combiningTextBesideAnImage(_ text: String) throws {
        let id = UUID()
        let tokens = try QwenMultimodalPromptRenderer.tokens(
            messages: [MultimodalMessage(role: .user, content: [.text("\u{0600}"), .image(id: id), .text(text)])],
            imageTokenCounts: [id: 4], tokenizer: tok)
        #expect(tokens.imageRanges.map(\.count) == [4])
        let next = try QwenMultimodalPromptRenderer.continuation(
            parts: [.text("a\u{0600}"), .image, .text(text)], imageTokenCounts: [4],
            tokenizer: tok, openingConversation: false)
        #expect(next.imageTokenRanges.map(\.count) == [4])
    }

    @Test func markersAreTheTokenizersOwn() {
        let ids = golden["image_token_ids"] as? [String: Int]
        #expect(ids?["vision_start"] == Int(QwenMultimodalPromptRenderer.visionStartID))
        #expect(ids?["image_pad"] == Int(QwenMultimodalPromptRenderer.imageTokenID))
        #expect(ids?["vision_end"] == Int(QwenMultimodalPromptRenderer.visionEndID))
        #expect(tok.encode(QwenMultimodalPromptRenderer.placeholder, addBOS: false)
                    == [248_053, 248_056, 248_054])
    }
}

enum QwenInstalledTokenizer {
    static let folder = URL(fileURLWithPath: "scratch/qwen36.gturbo/tokenizer", isDirectory: true)

    static func golden() throws -> [String: Any] {
        let dir = try #require(Bundle.module.url(forResource: "Qwen36", withExtension: nil))
        let data = try Data(contentsOf: dir.appendingPathComponent("prompts-golden.json"))
        return try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    static var matchesGolden: Bool {
        guard let golden = try? golden(),
              let tokenizer = try? Data(contentsOf: folder.appendingPathComponent("tokenizer.json")),
              let template = try? Data(contentsOf: folder.appendingPathComponent("chat_template.jinja")) else {
            return false
        }
        func hex(_ d: Data) -> String { SHA256.hash(data: d).map { String(format: "%02x", $0) }.joined() }
        return hex(tokenizer) == golden["tokenizer_sha256"] as? String
            && hex(template) == golden["template_sha256"] as? String
    }

    enum Part { case text(String), image }

    static func parts(_ content: Any?) throws -> [Part] {
        if let text = content as? String { return [.text(text)] }
        let items = try #require(content as? [[String: Any]])
        return try items.map { item in
            switch item["type"] as? String {
            case "image": return .image
            case "text": return .text(try #require(item["text"] as? String))
            default: throw GFTokenizerError.invalidChatTemplate("unexpected content item")
            }
        }
    }

    /// Messages as the golden wrote them; `newImage` names each image in order.
    static func messages(_ json: String, newImage: () -> UUID) throws -> [MultimodalMessage] {
        let list = try #require(try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [[String: Any]])
        return try list.map { m in
            let roleName = try #require(m["role"] as? String)
            let role = try #require(GFTokenizer.Role(rawValue: roleName))
            let content: [MultimodalContentPart] = try parts(m["content"]).map {
                switch $0 {
                case .text(let t): .text(t)
                case .image: .image(id: newImage())
                }
            }
            var calls: [GFTokenizer.HistoricalToolCall] = []
            for (index, call) in ((m["tool_calls"] as? [[String: Any]]) ?? []).enumerated() {
                let function = try #require(call["function"] as? [String: Any])
                let arguments = try JSONSerialization.data(withJSONObject: try #require(function["arguments"]))
                calls.append(GFTokenizer.HistoricalToolCall(
                    id: "call_\(index)", name: try #require(function["name"] as? String),
                    arguments: try JSONDecoder().decode(JSONValue.self, from: arguments)))
            }
            return MultimodalMessage(role: role, content: content, toolCalls: calls)
        }
    }

    static func tools(_ json: String?) throws -> [GFTokenizer.FunctionDefinition] {
        guard let json, json != "null" else { return [] }
        let list = try #require(try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [[String: Any]])
        return try list.map { tool in
            let function = try #require(tool["function"] as? [String: Any])
            let parameters = try JSONSerialization.data(withJSONObject: try #require(function["parameters"]))
            return GFTokenizer.FunctionDefinition(
                name: try #require(function["name"] as? String),
                description: function["description"] as? String,
                parameters: try JSONDecoder().decode(JSONValue.self, from: parameters))
        }
    }
}
