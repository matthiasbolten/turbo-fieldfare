import Foundation

/// The prompt of an Inkling 2 conversation with images, as mlx-lm builds it:
/// the chat template renders each image as its own user section holding one
/// `<|unused_200054|>`, and the processor repeats that token once per image
/// token. Image rows replace the embeddings of exactly those tokens.
public enum InklingMultimodalPromptRenderer {
    public static let imageTokenID = Int32(200_054)
    /// `<|message_user|>`, `<|content_image|>` and `<|end_message|>`: an image
    /// is a section of its own, the first two directly before its tokens and
    /// the last directly after them.
    public static let messageUserID = Int32(200_000)
    public static let contentImageID = Int32(200_005)
    public static let endMessageID = Int32(200_010)
    public static var placeholder: String { InklingChatTemplate.imagePlaceholder }

    /// The image rows of every whole image section in `tokenIDs`. The section
    /// has to start with `<|message_user|>`: a text message that ends with a
    /// spelled-out image mark and image token gets its `<|end_message|>` from
    /// the template, and is still text.
    public static func imageRuns(in tokenIDs: [Int32]) -> [Range<Int>] {
        MultimodalPromptRenderer.framedImageRuns(
            in: tokenIDs, open: contentImageID, image: imageTokenID, close: endMessageID)
            .filter { $0.lowerBound >= 2 && tokenIDs[$0.lowerBound - 2] == messageUserID }
    }

    /// The tokens only an image or typed text can put into a user message,
    /// with the text each is spelled as.
    public static let imageMarkers = [
        (id: contentImageID, text: InklingChatTemplate.Marks.contentImageMark),
        (id: imageTokenID, text: InklingChatTemplate.imagePlaceholder),
    ]

    public struct Tokens: Sendable, Equatable {
        /// The rendered template, one placeholder per image.
        public let rendered: String
        public let tokenIDs: [Int32]
        /// One range of `imageTokenID`s per image, in prompt order.
        public let imageRanges: [Range<Int>]
        public let imageOrder: [UUID]
    }

    /// Renders and tokenizes `messages`; `imageTokenCounts` gives each
    /// image's token count (`InklingImageGeometry.tokenCount`).
    public static func tokens(messages: [MultimodalMessage],
                              imageTokenCounts: [UUID: Int],
                              tokenizer: GFTokenizer,
                              tools: [GFTokenizer.FunctionDefinition] = [],
                              reasoningEffort: ReasoningEffort = .default) throws -> Tokens {
        guard tokenizer.dialect == .inkling else {
            throw GFTokenizerError.invalidChatTemplate("the Inkling image prompt needs the Inkling tokenizer")
        }
        let (rendered, order) = try renderTemplate(messages: messages, imageTokenCounts: imageTokenCounts,
                                                   tools: tools, reasoningEffort: reasoningEffort)
        let template = tokenizer.encode(rendered, addBOS: false)
        guard template.filter({ $0 == imageTokenID }).count == order.count else {
            throw MultimodalPromptRendererError.placeholderMismatch
        }
        var ids: [Int32] = []
        var ranges: [Range<Int>] = []
        var next = 0
        for token in template {
            guard token == imageTokenID else {
                ids.append(token)
                continue
            }
            let count = imageTokenCounts[order[next]]!
            ranges.append(ids.count..<(ids.count + count))
            ids.append(contentsOf: repeatElement(imageTokenID, count: count))
            next += 1
        }
        return Tokens(rendered: rendered, tokenIDs: ids, imageRanges: ranges, imageOrder: order)
    }

    /// The template text with one placeholder per image, and the images in
    /// prompt order.
    static func renderTemplate(messages: [MultimodalMessage], imageTokenCounts: [UUID: Int],
                               tools: [GFTokenizer.FunctionDefinition],
                               reasoningEffort: ReasoningEffort) throws -> (String, [UUID]) {
        guard !messages.isEmpty else { throw MultimodalPromptRendererError.emptyMessages }
        var order: [UUID] = []
        let converted = try messages.map { message -> GFTokenizer.Message in
            var parts: [String] = []
            for part in message.content {
                switch part {
                case .text(let text):
                    // Typed text must never turn into an image token.
                    guard !text.contains(placeholder) else {
                        throw MultimodalPromptRendererError.reservedImageMarker
                    }
                    parts.append(text)
                case .image(let id):
                    guard message.role == .user else {
                        throw MultimodalPromptRendererError.imageOutsideUserMessage
                    }
                    guard let count = imageTokenCounts[id], count > 0 else {
                        throw MultimodalPromptRendererError.missingImage(id)
                    }
                    order.append(id)
                    parts.append(placeholder)
                }
            }
            guard !parts.isEmpty || !message.toolCalls.isEmpty else {
                throw MultimodalPromptRendererError.emptyContent
            }
            // Content renders as the template's array content: one section per
            // part, an empty text part included, even beside tool calls. String
            // content renders the same except that an empty string beside tool
            // calls has no section; callers pass that as no parts at all.
            return GFTokenizer.Message(
                role: message.role, content: parts.joined(),
                toolCalls: message.toolCalls, toolCallID: message.toolCallID, name: message.name,
                textParts: parts.isEmpty ? nil : parts)
        }
        guard Set(order).count == order.count else {
            throw MultimodalPromptRendererError.placeholderMismatch
        }
        if let unused = imageTokenCounts.keys.first(where: { !order.contains($0) }) {
            throw MultimodalPromptRendererError.unexpectedImage(unused)
        }

        let rendered = try InklingChatTemplate.render(messages: converted, tools: tools,
                                                      reasoningEffort: reasoningEffort, imageParts: true)
        return (rendered, order)
    }

    /// The prefill input: the image tokens keep their id in both streams (it
    /// is a valid embedding row), and each span carries its tower output.
    public static func render(messages: [MultimodalMessage],
                              featuresByID: [UUID: VisionFeatures],
                              tokenizer: GFTokenizer,
                              tools: [GFTokenizer.FunctionDefinition] = [],
                              reasoningEffort: ReasoningEffort = .default) throws -> MultimodalPrefillInput {
        guard featuresByID.values.allSatisfy({ $0.layout == .inkling2 }) else {
            throw MultimodalPrefillInputError.featureShapeMismatch
        }
        let tokens = try tokens(messages: messages,
                                imageTokenCounts: featuresByID.mapValues(\.tokenCount),
                                tokenizer: tokenizer, tools: tools, reasoningEffort: reasoningEffort)
        return try MultimodalPrefillInput(
            effectiveTokenIDs: tokens.tokenIDs,
            embeddingTokenIDs: tokens.tokenIDs,
            imageSpans: zip(tokens.imageRanges, tokens.imageOrder).map {
                MultimodalImageSpan(tokenRange: $0, features: featuresByID[$1]!)
            })
    }

    /// A user turn with images as a continuation onto an existing KV: the
    /// end-sampling token that closes the previous answer, then one user
    /// section per part, exactly as a full render lays out that turn.
    /// `openingConversation` renders it as the conversation's first turn,
    /// with the effort entry, instead.
    public static func continuation(parts: [MultimodalContinuationPart],
                                    imageTokenCounts: [Int],
                                    tokenizer: GFTokenizer,
                                    openingConversation: Bool,
                                    reasoningEffort: ReasoningEffort) throws -> MultimodalContinuationTokens {
        guard tokenizer.dialect == .inkling else {
            throw GFTokenizerError.invalidChatTemplate("the Inkling image prompt needs the Inkling tokenizer")
        }
        let imageCount = parts.filter { $0 == .image }.count
        guard imageCount == imageTokenCounts.count, imageCount > 0,
              imageTokenCounts.allSatisfy({ $0 > 0 }) else {
            throw MultimodalPromptRendererError.placeholderMismatch
        }
        if openingConversation {
            var ids: [UUID] = []
            var counts: [UUID: Int] = [:]
            let content = parts.map { part -> MultimodalContentPart in
                switch part {
                case .text(let text):
                    return .text(text)
                case .image:
                    let id = UUID()
                    counts[id] = imageTokenCounts[ids.count]
                    ids.append(id)
                    return .image(id: id)
                }
            }
            let rendered = try tokens(messages: [MultimodalMessage(role: .user, content: content)],
                                      imageTokenCounts: counts, tokenizer: tokenizer,
                                      reasoningEffort: reasoningEffort)
            return MultimodalContinuationTokens(effectiveTokenIDs: rendered.tokenIDs,
                                                embeddingTokenIDs: rendered.tokenIDs,
                                                imageTokenRanges: rendered.imageRanges)
        }
        typealias Marks = InklingSpecialTokens
        var text = ""
        for part in parts {
            switch part {
            case .text(let value):
                guard !value.contains(placeholder) else {
                    throw MultimodalPromptRendererError.reservedImageMarker
                }
                text += Marks.messageUserMark + Marks.contentTextMark + value + Marks.endMessageMark
            case .image:
                text += Marks.messageUserMark + Marks.contentImageMark + placeholder + Marks.endMessageMark
            }
        }
        let template = [tokenizer.endOfTurnID] + tokenizer.encode(text, addBOS: false)
        guard template.filter({ $0 == imageTokenID }).count == imageCount else {
            throw MultimodalPromptRendererError.placeholderMismatch
        }
        var ids: [Int32] = []
        var ranges: [Range<Int>] = []
        for token in template {
            guard token == imageTokenID else {
                ids.append(token)
                continue
            }
            let count = imageTokenCounts[ranges.count]
            ranges.append(ids.count..<(ids.count + count))
            ids.append(contentsOf: repeatElement(imageTokenID, count: count))
        }
        return MultimodalContinuationTokens(effectiveTokenIDs: ids, embeddingTokenIDs: ids,
                                            imageTokenRanges: ranges)
    }
}
