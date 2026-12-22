import Foundation
import Testing
@testable import TurboFieldfare

/// Inkling 2 image prompts against `prompts-golden.json` (the pinned
/// `chat_template.jinja` plus mlx-lm's processor and tokenizer).
@Suite struct InklingMultimodalPromptTests {
    struct Golden: Decodable {
        struct Case: Decodable {
            let name: String
            let messages: [GoldenMessage]
            let image_tokens: [Int]
            let rendered: String
            let expanded: String
            let input_ids: [Int32]
            let image_positions: [Int]
        }
        let cases: [Case]
    }

    struct GoldenMessage: Decodable {
        enum Part: Decodable {
            case text(String), image
            enum Keys: String, CodingKey { case type, text }
            init(from decoder: Decoder) throws {
                let c = try decoder.container(keyedBy: Keys.self)
                self = try c.decode(String.self, forKey: .type) == "image"
                    ? .image : .text(try c.decode(String.self, forKey: .text))
            }
        }
        struct ToolCall: Decodable {
            struct Function: Decodable { let name: String; let arguments: JSONValue }
            let id: String
            let function: Function
        }
        let role: String
        let parts: [Part]
        let toolCalls: [ToolCall]
        let toolCallID: String?
        let name: String?
        enum Keys: String, CodingKey { case role, content, tool_calls, tool_call_id, name }
        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: Keys.self)
            role = try c.decode(String.self, forKey: .role)
            toolCalls = try c.decodeIfPresent([ToolCall].self, forKey: .tool_calls) ?? []
            toolCallID = try c.decodeIfPresent(String.self, forKey: .tool_call_id)
            name = try c.decodeIfPresent(String.self, forKey: .name)
            if let text = try? c.decode(String.self, forKey: .content) {
                // An empty string beside tool calls is passed as no parts.
                parts = text.isEmpty && !toolCalls.isEmpty ? [] : [.text(text)]
            } else {
                parts = try c.decode([Part].self, forKey: .content)
            }
        }
    }

    static func golden() throws -> Golden {
        let dir = try #require(Bundle.module.url(forResource: "Inkling2", withExtension: nil))
        return try JSONDecoder().decode(
            Golden.self, from: Data(contentsOf: dir.appendingPathComponent("prompts-golden.json")))
    }

    /// The case as renderer input: fresh image ids in prompt order.
    static func messages(_ c: Golden.Case) -> ([MultimodalMessage], [UUID: Int]) {
        var counts: [UUID: Int] = [:]
        var next = 0
        let messages = c.messages.map { message in
            MultimodalMessage(
                role: GFTokenizer.Role(rawValue: message.role)!,
                content: message.parts.map { part in
                    switch part {
                    case .text(let text): return .text(text)
                    case .image:
                        let id = UUID()
                        counts[id] = c.image_tokens[next]
                        next += 1
                        return .image(id: id)
                    }
                },
                toolCalls: message.toolCalls.map {
                    GFTokenizer.HistoricalToolCall(id: $0.id, name: $0.function.name,
                                                   arguments: $0.function.arguments)
                },
                toolCallID: message.toolCallID,
                name: message.name)
        }
        return (messages, counts)
    }

    @Test func rendersTheReferenceTemplateText() throws {
        let golden = try Self.golden()
        #expect(golden.cases.count == 6)
        for c in golden.cases {
            let (messages, counts) = Self.messages(c)
            let (rendered, order) = try InklingMultimodalPromptRenderer.renderTemplate(
                messages: messages, imageTokenCounts: counts, tools: [], reasoningEffort: .default)
            #expect(rendered == c.rendered, "\(c.name)")
            #expect(order.count == c.image_tokens.count)
            // The processor's expansion: one placeholder per image token.
            var expanded = ""
            let pieces = rendered.components(separatedBy: InklingChatTemplate.imagePlaceholder)
            for (index, piece) in pieces.enumerated() {
                expanded += piece
                if index < order.count {
                    expanded += String(repeating: InklingChatTemplate.imagePlaceholder,
                                       count: counts[order[index]]!)
                }
            }
            #expect(expanded == c.expanded, "\(c.name)")
        }
    }

    @Test func refusesTypedPlaceholdersAndMisplacedImages() throws {
        let id = UUID()
        func render(_ messages: [MultimodalMessage], _ counts: [UUID: Int] = [:]) throws {
            _ = try InklingMultimodalPromptRenderer.renderTemplate(
                messages: messages, imageTokenCounts: counts, tools: [], reasoningEffort: .default)
        }
        #expect(throws: MultimodalPromptRendererError.reservedImageMarker) {
            try render([MultimodalMessage(role: .user, content: [
                .text("look: <|unused_200054|>"), .image(id: id)])], [id: 4])
        }
        #expect(throws: MultimodalPromptRendererError.reservedImageMarker) {
            try render([MultimodalMessage(role: .assistant, content: [.text("<|unused_200054|>")])])
        }
        #expect(throws: MultimodalPromptRendererError.imageOutsideUserMessage) {
            try render([MultimodalMessage(role: .assistant, content: [.image(id: id)])], [id: 4])
        }
        #expect(throws: MultimodalPromptRendererError.missingImage(id)) {
            try render([MultimodalMessage(role: .user, content: [.image(id: id)])])
        }
        let other = UUID()
        #expect(throws: MultimodalPromptRendererError.unexpectedImage(other)) {
            try render([MultimodalMessage(role: .user, content: [.image(id: id)])], [id: 4, other: 2])
        }
        #expect(throws: MultimodalPromptRendererError.placeholderMismatch) {
            try render([MultimodalMessage(role: .user, content: [.image(id: id), .image(id: id)])], [id: 4])
        }
        // A placeholder typed in a text-only prompt stays a text section.
        let plain = try InklingChatTemplate.render(
            messages: [GFTokenizer.Message(role: .user, content: "x", textParts: ["<|unused_200054|>", "y"])],
            tools: [], reasoningEffort: .default)
        #expect(!plain.contains("<|content_image|>"))
    }
}

/// Token ids against the golden with the real tokenizer of the installed
/// text model; skipped without it.
@Suite(.enabled(if: FileManager.default.fileExists(
    atPath: "scratch/inkling2.gturbo/tokenizer/tokenizer.json")))
struct InklingMultimodalPromptTokenTests {
    @Test func tokensAndImagePositionsMatchTheReference() async throws {
        let tokenizer = try await GFTokenizer.load(
            from: URL(fileURLWithPath: "scratch/inkling2.gturbo/tokenizer", isDirectory: true))
        for c in try InklingMultimodalPromptTests.golden().cases {
            let (messages, counts) = InklingMultimodalPromptTests.messages(c)
            let tokens = try InklingMultimodalPromptRenderer.tokens(
                messages: messages, imageTokenCounts: counts, tokenizer: tokenizer)
            #expect(tokens.tokenIDs == c.input_ids, "\(c.name)")
            #expect(tokens.imageRanges.flatMap { Array($0) } == c.image_positions, "\(c.name)")
            #expect(tokens.imageRanges.map(\.count) == c.image_tokens, "\(c.name)")
            #expect(InklingMultimodalPromptRenderer.imageRuns(in: tokens.tokenIDs)
                    == tokens.imageRanges, "\(c.name)")
            // Each image costs its tokens plus the three section tokens the
            // budget counts.
            let marks = try #require(tokenizer.inklingTokens)
            for range in tokens.imageRanges {
                #expect(tokens.tokenIDs[range.lowerBound - 2] == marks.messageUser)
                #expect(tokens.tokenIDs[range.lowerBound - 1] == marks.contentImage)
                #expect(tokens.tokenIDs[range.upperBound] == marks.endMessage)
            }
            #expect(VisionImageTokenBudget.markerTokensPerImage(for: .inkling2) == 3)
        }
    }
}
