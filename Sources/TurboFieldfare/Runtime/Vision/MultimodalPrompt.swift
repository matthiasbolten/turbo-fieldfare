import Foundation

/// The image prompt of the loaded family: Gemma 4's, Inkling 2's or the
/// Qwen renderer (Qwen 3.6 and Qwen4), chosen by the tokenizer's dialect.
public enum MultimodalPrompt {
    /// The full prompt with each image's features in place.
    /// `reasoningEffort` applies to Inkling and Qwen4; Gemma and Qwen 3.6
    /// render without thinking.
    public static func render(messages: [MultimodalMessage],
                              featuresByID: [UUID: VisionFeatures],
                              tokenizer: GFTokenizer,
                              tools: [GFTokenizer.FunctionDefinition] = [],
                              reasoningEffort: ReasoningEffort = .default) throws -> MultimodalPrefillInput {
        switch tokenizer.dialect {
        case .inkling:
            return try InklingMultimodalPromptRenderer.render(
                messages: messages, featuresByID: featuresByID, tokenizer: tokenizer,
                tools: tools, reasoningEffort: reasoningEffort)
        case .gemma:
            return try MultimodalPromptRenderer.render(
                messages: messages, featuresByID: featuresByID, tokenizer: tokenizer, tools: tools)
        case .chatml, .qwen4:
            return try QwenMultimodalPromptRenderer.render(
                messages: messages, featuresByID: featuresByID, tokenizer: tokenizer,
                tools: tools, reasoningEffort: reasoningEffort)
        }
    }

    /// The exact length of the prompt `render` makes, from the images' token
    /// counts alone, so a prompt can be refused before any image is encoded.
    /// Summing separately tokenized pieces is no substitute: tokens form
    /// across text parts but not across an image, and templates trim text.
    /// Refuses a count no image of the family can have.
    public static func tokenCount(messages: [MultimodalMessage],
                                  imageTokenCounts: [UUID: Int],
                                  tokenizer: GFTokenizer,
                                  tools: [GFTokenizer.FunctionDefinition] = [],
                                  reasoningEffort: ReasoningEffort = .default) throws -> Int {
        let layout: VisionFeatureLayout = switch tokenizer.dialect {
        case .gemma: .gemma4
        case .inkling: .inkling2
        case .chatml: .qwen36
        case .qwen4: .qwen4
        }
        guard imageTokenCounts.values.allSatisfy({ (1...layout.maximumTokensPerImage).contains($0) }) else {
            throw MultimodalPromptRendererError.placeholderMismatch
        }
        switch tokenizer.dialect {
        case .inkling:
            return try InklingMultimodalPromptRenderer.tokens(
                messages: messages, imageTokenCounts: imageTokenCounts, tokenizer: tokenizer,
                tools: tools, reasoningEffort: reasoningEffort).tokenIDs.count
        case .gemma:
            let (template, order) = try MultimodalPromptRenderer.template(
                messages: messages, imageIDs: Set(imageTokenCounts.keys), tokenizer: tokenizer, tools: tools)
            // Each placeholder becomes its image tokens between two markers.
            return template.count + order.reduce(0) { $0 + imageTokenCounts[$1]! + 1 }
        case .chatml, .qwen4:
            return try QwenMultimodalPromptRenderer.tokens(
                messages: messages, imageTokenCounts: imageTokenCounts, tokenizer: tokenizer,
                tools: tools, reasoningEffort: reasoningEffort).tokenIDs.count
        }
    }

    /// The text messages contain the dialect's image placeholder, which typed
    /// text must never carry. Nil for Qwen4, where typed marker text stays
    /// ordinary text.
    public static func placeholder(for dialect: ChatDialect) -> String? {
        switch dialect {
        case .inkling: InklingMultimodalPromptRenderer.placeholder
        case .gemma: MultimodalPromptRenderer.placeholder
        case .chatml: QwenMultimodalPromptRenderer.placeholder
        case .qwen4: nil
        }
    }
}
