import Foundation

public enum MultimodalContentPart: Sendable, Equatable {
    case text(String)
    case image(id: UUID)
}

/// A continuation turn's content, before image token counts are known.
public enum MultimodalContinuationPart: Sendable, Equatable {
    case text(String)
    case image
}

/// Tokens for a continuation turn. Ranges are relative to this turn, which is
/// also the suffix handed to the runner, so they need no rebasing.
public struct MultimodalContinuationTokens: Sendable, Equatable {
    public let effectiveTokenIDs: [Int32]
    public let embeddingTokenIDs: [Int32]
    public let imageTokenRanges: [Range<Int>]
}

public struct MultimodalMessage: Sendable, Equatable {
    public let role: GFTokenizer.Role
    public let content: [MultimodalContentPart]
    public let toolCalls: [GFTokenizer.HistoricalToolCall]
    public let toolCallID: String?
    public let name: String?
    /// Thinking text of an earlier assistant turn (`GFTokenizer.Message`);
    /// only the Qwen4 template renders it.
    public let reasoning: String?

    public init(role: GFTokenizer.Role,
                content: [MultimodalContentPart],
                toolCalls: [GFTokenizer.HistoricalToolCall] = [],
                toolCallID: String? = nil,
                name: String? = nil,
                reasoning: String? = nil) {
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.toolCalls = toolCalls
        self.toolCallID = toolCallID
        self.name = name
    }
}

public enum MultimodalPromptRendererError: Error, Equatable {
    case emptyMessages
    case emptyContent
    case reservedImageMarker
    case missingImage(UUID)
    case unexpectedImage(UUID)
    case placeholderMismatch
    /// An image in a message other than a user message.
    case imageOutsideUserMessage
}

public enum MultimodalPromptRenderer {
    public static let placeholder = "<|image|>"
    public static let imageTokenID = Int32(258_880)
    public static let beginImageTokenID = Int32(255_999)
    public static let endImageTokenID = Int32(258_882)

    /// The tokens only an image or typed text can put into a user message,
    /// with the text each is spelled as.
    public static let imageMarkers = [
        (id: beginImageTokenID, text: "<|image>"),
        (id: imageTokenID, text: placeholder),
        (id: endImageTokenID, text: "<image|>"),
    ]

    /// The image rows of every whole Gemma run in `tokenIDs`: begin marker,
    /// one or more image tokens, end marker.
    public static func imageRuns(in tokenIDs: [Int32]) -> [Range<Int>] {
        framedImageRuns(in: tokenIDs, open: beginImageTokenID,
                        image: imageTokenID, close: endImageTokenID)
    }

    /// The image rows of every whole run in `tokenIDs`: an opening marker,
    /// one or more image tokens, a closing marker, and nothing else in
    /// between. A marker or image token on its own is not a run.
    static func framedImageRuns(in tokenIDs: [Int32], open: Int32, image: Int32,
                                close: Int32) -> [Range<Int>] {
        var runs: [Range<Int>] = []
        var index = 0
        while index < tokenIDs.count {
            guard tokenIDs[index] == open else {
                index += 1
                continue
            }
            var end = index + 1
            while end < tokenIDs.count, tokenIDs[end] == image { end += 1 }
            if end > index + 1, end < tokenIDs.count, tokenIDs[end] == close {
                runs.append(index + 1..<end)
            }
            index = end
        }
        return runs
    }

    public static func render(
        messages: [MultimodalMessage],
        featuresByID: [UUID: VisionFeatures],
        tokenizer: GFTokenizer,
        tools: [GFTokenizer.FunctionDefinition] = []
    ) throws -> MultimodalPrefillInput {
        let (templateTokens, order) = try template(
            messages: messages, imageIDs: Set(featuresByID.keys), tokenizer: tokenizer, tools: tools)
        let orderedImages = order.map { featuresByID[$0]! }

        var effective: [Int32] = []
        var embedding: [Int32] = []
        var spans: [MultimodalImageSpan] = []
        effective.reserveCapacity(
            templateTokens.count + orderedImages.reduce(0) { $0 + $1.tokenCount + 1 })
        embedding.reserveCapacity(effective.capacity)
        var imageIndex = 0
        for token in templateTokens {
            guard token == imageTokenID else {
                effective.append(token)
                embedding.append(token)
                continue
            }
            let features = orderedImages[imageIndex]
            effective.append(beginImageTokenID)
            embedding.append(beginImageTokenID)
            let lower = effective.count
            effective.append(contentsOf: repeatElement(imageTokenID, count: features.tokenCount))
            embedding.append(contentsOf: repeatElement(Int32(0), count: features.tokenCount))
            spans.append(MultimodalImageSpan(
                tokenRange: lower..<effective.count,
                features: features))
            effective.append(endImageTokenID)
            embedding.append(endImageTokenID)
            imageIndex += 1
        }
        return try MultimodalPrefillInput(
            effectiveTokenIDs: effective,
            embeddingTokenIDs: embedding,
            imageSpans: spans)
    }

    /// The tokenized template with one placeholder token per image, and the
    /// images in prompt order. Every image in `imageIDs` must be used.
    static func template(
        messages: [MultimodalMessage],
        imageIDs: Set<UUID>,
        tokenizer: GFTokenizer,
        tools: [GFTokenizer.FunctionDefinition]
    ) throws -> (tokenIDs: [Int32], order: [UUID]) {
        guard !messages.isEmpty else { throw MultimodalPromptRendererError.emptyMessages }
        var order: [UUID] = []
        let tokenizerMessages = try messages.map { message in
            guard !message.content.isEmpty || !message.toolCalls.isEmpty else {
                throw MultimodalPromptRendererError.emptyContent
            }
            var text = ""
            for part in message.content {
                switch part {
                case .text(let value):
                    guard !value.contains(placeholder) else {
                        throw MultimodalPromptRendererError.reservedImageMarker
                    }
                    text += value
                case .image(let id):
                    guard imageIDs.contains(id) else {
                        throw MultimodalPromptRendererError.missingImage(id)
                    }
                    text += placeholder
                    order.append(id)
                }
            }
            return GFTokenizer.Message(
                role: message.role,
                content: text,
                toolCalls: message.toolCalls,
                toolCallID: message.toolCallID,
                name: message.name)
        }
        if let unused = imageIDs.first(where: { !order.contains($0) }) {
            throw MultimodalPromptRendererError.unexpectedImage(unused)
        }

        let usesToolTemplate = !tools.isEmpty || tokenizerMessages.contains {
            $0.role == .developer || $0.role == .tool || !$0.toolCalls.isEmpty
        }
        let templateTokens: [Int32]
        if usesToolTemplate {
            templateTokens = try tokenizer.encodeToolChat(
                messages: tokenizerMessages,
                tools: tools)
        } else {
            let rendered = try tokenizer.applyChatTemplate(tokenizerMessages)
            templateTokens = tokenizer.encode(rendered, addBOS: false)
        }
        guard templateTokens.count(where: { $0 == imageTokenID }) == order.count else {
            throw MultimodalPromptRendererError.placeholderMismatch
        }
        return (templateTokens, order)
    }
}
