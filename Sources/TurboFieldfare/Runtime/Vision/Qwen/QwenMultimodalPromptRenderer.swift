import Foundation

/// The prompt of a Qwen 3.6 conversation with images, as its chat template
/// and processor build it: each image part renders as
/// `<|vision_start|><|image_pad|><|vision_end|>` in place, and the processor
/// repeats `<|image_pad|>` once per image token (rows × columns of the
/// merged grid). Image rows replace the embeddings of exactly those tokens.
///
/// The markers come only from typed image parts. Text that holds any of the
/// tokenizer's vision markers is refused, also when adjacent text parts
/// only form one together, and so are names, tool-call ids, tool calls and
/// tool declarations that hold one, whether or not the template keeps them.
/// After tokenization every marker must sit in exactly one start–pad–end
/// triple per image. Each image renders with its index between start and
/// pad, so a template that drops, repeats or reorders image-bearing
/// messages fails instead of pairing images with the wrong text; the index
/// is removed before the pad is expanded.
///
/// Qwen4 uses the same markers and the same expansion, but its template is
/// rendered in Swift with the markers as framing and all message text as data
/// (`Qwen4ChatTemplate`). Marker text there stays ordinary text, as in the
/// reference encoder, so none is refused and no index is needed.
public enum QwenMultimodalPromptRenderer {
    public static let visionStartID = Int32(248_053)
    public static let visionEndID = Int32(248_054)
    public static let visionPadID = Int32(248_055)
    public static let imageTokenID = Int32(248_056)
    public static let videoPadID = Int32(248_057)

    public static let placeholder = "<|vision_start|><|image_pad|><|vision_end|>"
    /// Marker text no typed text may contain.
    public static let reservedMarkers = [
        "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
    ]
    /// The five vision marker ids, all special tokens of the pinned tokenizer.
    static let markerIDs: Set<Int32> = [
        visionStartID, visionEndID, visionPadID, imageTokenID, videoPadID,
    ]

    public struct Tokens: Sendable, Equatable {
        public let tokenIDs: [Int32]
        /// One range of `imageTokenID`s per image, in prompt order.
        public let imageRanges: [Range<Int>]
        public let imageOrder: [UUID]
    }

    /// The image rows of every whole run in `tokenIDs`: a start marker, one
    /// or more image pads, an end marker, and nothing else in between. This
    /// is the only shape the template gives an image. A marker or pad on its
    /// own is not one: the model can generate it like any other token, and
    /// text may spell it out.
    public static func imageRuns(in tokenIDs: [Int32]) -> [Range<Int>] {
        MultimodalPromptRenderer.framedImageRuns(
            in: tokenIDs, open: visionStartID, image: imageTokenID, close: visionEndID)
    }

    /// The reserved-marker checks of `tokens(messages:...)` alone, without
    /// rendering: text runs between images, names, tool-call ids, tool calls
    /// and tool declarations. The server runs this before its prompt cache
    /// is consulted, so a request holding marker text is refused whether it
    /// would hit the cache or be rendered in full.
    public static func requireNoReservedMarker(
        messages: [MultimodalMessage],
        tools: [GFTokenizer.FunctionDefinition] = []
    ) throws {
        try requireNoMarker(in: tools)
        for message in messages {
            var run = ""
            for part in message.content {
                switch part {
                case .text(let text):
                    run += text
                case .image:
                    try requireNoMarker(run)
                    run = ""
                }
            }
            try requireNoMarker(run)
            try requireNoMarker(message.name ?? "")
            try requireNoMarker(message.toolCallID ?? "")
            for call in message.toolCalls {
                try requireNoMarker(call.id)
                try requireNoMarker(call.name)
                try requireNoMarker(call.argumentsJSON ?? "")
                try requireNoMarker(in: call.arguments)
            }
        }
    }

    /// Renders and tokenizes `messages` with the loaded tokenizer, choosing
    /// the template as the text path does: the tokenizer's Jinja template
    /// when there are tool declarations, tool calls, tool results or a
    /// developer message, the text template otherwise. `imageTokenCounts`
    /// gives each image's token count (`QwenImageGeometry.tokenCount`,
    /// 1 to 1,024).
    public static func tokens(messages: [MultimodalMessage],
                              imageTokenCounts: [UUID: Int],
                              tokenizer: GFTokenizer,
                              tools: [GFTokenizer.FunctionDefinition] = [],
                              reasoningEffort: ReasoningEffort = .default) throws -> Tokens {
        try requireQwen(tokenizer)
        guard !messages.isEmpty else { throw MultimodalPromptRendererError.emptyMessages }
        try requireAdmissible(Array(imageTokenCounts.values))
        if tokenizer.dialect == .qwen4 {
            return try qwen4Tokens(messages: messages, imageTokenCounts: imageTokenCounts,
                                   tokenizer: tokenizer, tools: tools, reasoningEffort: reasoningEffort)
        }
        try requireNoMarker(in: tools)
        var order: [UUID] = []
        let converted = try messages.map { message -> GFTokenizer.Message in
            var content = ""
            var run = ""
            for part in message.content {
                switch part {
                case .text(let text):
                    run += text
                case .image(let id):
                    guard message.role == .user else {
                        throw MultimodalPromptRendererError.imageOutsideUserMessage
                    }
                    guard imageTokenCounts[id] != nil else {
                        throw MultimodalPromptRendererError.missingImage(id)
                    }
                    // Each run of adjacent text once, also text the template drops.
                    try requireNoMarker(run)
                    content += run + indexedPlaceholder(order.count)
                    run = ""
                    order.append(id)
                }
            }
            try requireNoMarker(run)
            content += run
            try requireNoMarker(message.name ?? "")
            try requireNoMarker(message.toolCallID ?? "")
            for call in message.toolCalls {
                try requireNoMarker(call.id)
                try requireNoMarker(call.name)
                try requireNoMarker(call.argumentsJSON ?? "")
                try requireNoMarker(in: call.arguments)
            }
            return GFTokenizer.Message(role: message.role, content: content,
                                       toolCalls: message.toolCalls,
                                       toolCallID: message.toolCallID, name: message.name)
        }
        guard Set(order).count == order.count else {
            throw MultimodalPromptRendererError.placeholderMismatch
        }
        if let unused = imageTokenCounts.keys.first(where: { !order.contains($0) }) {
            throw MultimodalPromptRendererError.unexpectedImage(unused)
        }
        let usesToolTemplate = !tools.isEmpty || converted.contains {
            $0.role == .developer || $0.role == .tool || !$0.toolCalls.isEmpty
        }
        let template = usesToolTemplate
            ? try tokenizer.encodeToolChat(messages: converted, tools: tools)
            : try tokenizer.encodeChat(converted)
        let (ids, ranges) = try expand(template, counts: order.map { imageTokenCounts[$0]! },
                                       indices: try indexTokens(order.count, tokenizer: tokenizer))
        return Tokens(tokenIDs: ids, imageRanges: ranges, imageOrder: order)
    }

    private static func qwen4Tokens(messages: [MultimodalMessage],
                                    imageTokenCounts: [UUID: Int],
                                    tokenizer: GFTokenizer,
                                    tools: [GFTokenizer.FunctionDefinition],
                                    reasoningEffort: ReasoningEffort) throws -> Tokens {
        var order: [UUID] = []
        let converted = try messages.map { message -> GFTokenizer.Message in
            var text = ""
            var parts: [MultimodalContinuationPart] = []
            var hasImage = false
            for part in message.content {
                switch part {
                case .text(let value):
                    text += value
                    parts.append(.text(value))
                case .image(let id):
                    guard message.role == .user else {
                        throw MultimodalPromptRendererError.imageOutsideUserMessage
                    }
                    guard imageTokenCounts[id] != nil else {
                        throw MultimodalPromptRendererError.missingImage(id)
                    }
                    order.append(id)
                    parts.append(.image)
                    hasImage = true
                }
            }
            var converted = GFTokenizer.Message(
                role: message.role, content: text, toolCalls: message.toolCalls,
                toolCallID: message.toolCallID, name: message.name, reasoning: message.reasoning)
            if hasImage { converted.imageParts = parts }
            return converted
        }
        guard Set(order).count == order.count else {
            throw MultimodalPromptRendererError.placeholderMismatch
        }
        if let unused = imageTokenCounts.keys.first(where: { !order.contains($0) }) {
            throw MultimodalPromptRendererError.unexpectedImage(unused)
        }
        // The renderer writes user messages in their order, each once.
        let template = tokenizer.encode(try Qwen4ChatTemplate.render(
            messages: converted, tools: tools, reasoningEffort: reasoningEffort))
        let (ids, ranges) = try expand(template, counts: order.map { imageTokenCounts[$0]! })
        return Tokens(tokenIDs: ids, imageRanges: ranges, imageOrder: order)
    }

    /// The prefill input: the image tokens keep their id in both streams (it
    /// is a valid embedding row), and each span carries its tower output and
    /// grid.
    public static func render(messages: [MultimodalMessage],
                              featuresByID: [UUID: VisionFeatures],
                              tokenizer: GFTokenizer,
                              tools: [GFTokenizer.FunctionDefinition] = [],
                              reasoningEffort: ReasoningEffort = .default) throws -> MultimodalPrefillInput {
        let layout: VisionFeatureLayout = tokenizer.dialect == .qwen4 ? .qwen4 : .qwen36
        guard featuresByID.values.allSatisfy({ $0.layout == layout && $0.grid != nil }) else {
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
    /// sampled `<|im_end|>` that closes the previous answer, then the turn as
    /// a full render lays it out (`encodeTextContinuation` with the markers
    /// in place). `openingConversation` renders it as the conversation's
    /// first turn instead.
    public static func continuation(parts: [MultimodalContinuationPart],
                                    imageTokenCounts: [Int],
                                    tokenizer: GFTokenizer,
                                    openingConversation: Bool,
                                    reasoningEffort: ReasoningEffort = .default) throws -> MultimodalContinuationTokens {
        try requireQwen(tokenizer)
        let imageCount = parts.filter { $0 == .image }.count
        guard imageCount == imageTokenCounts.count, imageCount > 0 else {
            throw MultimodalPromptRendererError.placeholderMismatch
        }
        try requireAdmissible(imageTokenCounts)
        if tokenizer.dialect == .qwen4 {
            let effort = Qwen4ReasoningEffort(reasoningEffort)
            let template: [Int32]
            if openingConversation {
                var message = GFTokenizer.Message(role: .user, content: "")
                message.imageParts = parts
                template = try tokenizer.encodeChat([message], reasoningEffort: reasoningEffort)
            } else {
                template = [tokenizer.endOfTurnID]
                    + tokenizer.encode(Qwen4ChatTemplate.continuation(parts: parts, effort: effort))
            }
            let (ids, ranges) = try expand(template, counts: imageTokenCounts)
            return MultimodalContinuationTokens(effectiveTokenIDs: ids, embeddingTokenIDs: ids,
                                                imageTokenRanges: ranges)
        }
        var content = ""
        var run = ""
        var images = 0
        for part in parts {
            switch part {
            case .text(let text):
                run += text
            case .image:
                try requireNoMarker(run)
                content += run + indexedPlaceholder(images)
                run = ""
                images += 1
            }
        }
        try requireNoMarker(run)
        content += run
        let template = openingConversation
            ? try tokenizer.encodeChat([GFTokenizer.Message(role: .user, content: content)])
            : tokenizer.encodeTextContinuation(userContent: content)
        let (ids, ranges) = try expand(template, counts: imageTokenCounts,
                                       indices: try indexTokens(images, tokenizer: tokenizer))
        return MultimodalContinuationTokens(effectiveTokenIDs: ids, embeddingTokenIDs: ids,
                                            imageTokenRanges: ranges)
    }

    /// The placeholder of the image at `index` while rendering: its index
    /// sits between start and pad, where the special tokens on both sides
    /// keep it a separate piece of text.
    static func indexedPlaceholder(_ index: Int) -> String {
        "<|vision_start|>\(index)<|image_pad|><|vision_end|>"
    }

    /// The tokens of each image index: none empty, none a vision marker,
    /// no two alike (a tokenizer that normalized digits away could not tell
    /// the images apart).
    static func indexTokens(_ count: Int, tokenizer: GFTokenizer) throws -> [[Int32]] {
        let indices = try (0..<count).map { index in
            let ids = tokenizer.encode(String(index), addBOS: false)
            guard !ids.isEmpty, !ids.contains(where: markerIDs.contains) else {
                throw MultimodalPromptRendererError.placeholderMismatch
            }
            return ids
        }
        try requireDistinct(indices)
        return indices
    }

    private static func requireDistinct(_ indices: [[Int32]]) throws {
        guard Set(indices).count == indices.count else {
            throw MultimodalPromptRendererError.placeholderMismatch
        }
    }

    /// Expands the image triples to `counts[i]` image tokens each. With
    /// `indices`, triple `i` must carry `indices[i]` between start and pad,
    /// which is dropped; without, the triples are bare. Any other vision
    /// marker, a triple out of order, or a different number of triples, is
    /// refused.
    static func expand(_ template: [Int32], counts: [Int],
                       indices: [[Int32]]? = nil) throws -> ([Int32], [Range<Int>]) {
        try requireAdmissible(counts)
        guard indices == nil || indices?.count == counts.count else {
            throw MultimodalPromptRendererError.placeholderMismatch
        }
        if let indices { try requireDistinct(indices) }
        var ids: [Int32] = []
        var ranges: [Range<Int>] = []
        // At most 1,024 tokens per image, and no more images than markers.
        ids.reserveCapacity(template.count + counts.reduce(0, +))
        var i = 0
        while i < template.count {
            let token = template[i]
            if token == visionStartID {
                guard ranges.count < counts.count else {
                    throw MultimodalPromptRendererError.placeholderMismatch
                }
                let index = indices?[ranges.count] ?? []
                let pad = i + 1 + index.count
                guard pad + 1 < template.count, template[(i + 1)..<pad].elementsEqual(index),
                      template[pad] == imageTokenID, template[pad + 1] == visionEndID else {
                    throw MultimodalPromptRendererError.placeholderMismatch
                }
                ids.append(visionStartID)
                let lower = ids.count
                ids.append(contentsOf: repeatElement(imageTokenID, count: counts[ranges.count]))
                ranges.append(lower..<ids.count)
                ids.append(visionEndID)
                i = pad + 2
                continue
            }
            guard !markerIDs.contains(token) else {
                throw MultimodalPromptRendererError.placeholderMismatch
            }
            ids.append(token)
            i += 1
        }
        guard ranges.count == counts.count else {
            throw MultimodalPromptRendererError.placeholderMismatch
        }
        return (ids, ranges)
    }

    private static func requireNoMarker(_ text: String) throws {
        guard !reservedMarkers.contains(where: { text.contains($0) }) else {
            throw MultimodalPromptRendererError.reservedImageMarker
        }
    }

    private static func requireNoMarker(in value: JSONValue) throws {
        switch value {
        case .string(let text): try requireNoMarker(text)
        case .array(let items): for item in items { try requireNoMarker(in: item) }
        case .object(let members):
            for (key, member) in members {
                try requireNoMarker(key)
                try requireNoMarker(in: member)
            }
        case .integer, .unsignedInteger, .decimal, .number, .bool, .null: break
        }
    }

    private static func requireNoMarker(in tools: [GFTokenizer.FunctionDefinition]) throws {
        for tool in tools {
            try requireNoMarker(tool.name)
            try requireNoMarker(tool.description ?? "")
            try requireNoMarker(in: tool.parameters)
        }
    }

    /// Every count a tower can produce: 1 to `QwenImageGeometry.maximumTokens`.
    /// Bounding each one also bounds the expanded prompt.
    private static func requireAdmissible(_ counts: [Int]) throws {
        guard counts.allSatisfy({ (1...QwenImageGeometry.maximumTokens).contains($0) }) else {
            throw MultimodalPromptRendererError.placeholderMismatch
        }
    }

    private static func requireQwen(_ tokenizer: GFTokenizer) throws {
        guard tokenizer.dialect == .chatml || tokenizer.dialect == .qwen4 else {
            throw GFTokenizerError.invalidChatTemplate("the Qwen image prompt needs a Qwen tokenizer")
        }
    }
}
