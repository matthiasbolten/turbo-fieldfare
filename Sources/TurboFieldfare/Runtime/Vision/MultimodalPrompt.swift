import Foundation

/// The image prompt of the loaded family: Gemma 4's, Inkling 2's or
/// Qwen 3.6's renderer, chosen by the tokenizer's dialect.
public enum MultimodalPrompt {
    /// The full prompt with each image's features in place.
    /// `reasoningEffort` applies to Inkling; Gemma renders without thinking.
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
        case .chatml:
            return try QwenMultimodalPromptRenderer.render(
                messages: messages, featuresByID: featuresByID, tokenizer: tokenizer, tools: tools)
        case .qwen4:
            throw GFTokenizerError.invalidChatTemplate("this model has no image input")
        }
    }

    /// The text messages contain the dialect's image placeholder, which typed
    /// text must never carry.
    public static func placeholder(for dialect: ChatDialect) -> String? {
        switch dialect {
        case .inkling: InklingMultimodalPromptRenderer.placeholder
        case .gemma: MultimodalPromptRenderer.placeholder
        case .chatml: QwenMultimodalPromptRenderer.placeholder
        case .qwen4: nil
        }
    }
}
