import Foundation
import TurboFieldfare

/// The server's face of `VisionImageTokenBudget`: the shared arithmetic plus
/// the OpenAI-shaped rejection. The rule itself lives in the runtime so the
/// app and CLI cannot drift from it.
enum ServerImageTokenBudget {
    /// A rendered image placeholder becomes its projected image tokens plus
    /// the family's markers: two for Gemma (BOI, EOI), three for Inkling (its
    /// section's header, `<|content_image|>` and `<|end_message|>`).
    static func imageTokens(softTokenCounts: [Int],
                            layout: VisionFeatureLayout = .gemma4) -> Int {
        VisionImageTokenBudget.imageTokens(softTokenCounts: softTokenCounts, layout: layout)
    }

    /// Only the prompt is required to fit. The requested reply is deliberately
    /// not counted: the text path clamps `max_tokens` to the remaining context
    /// rather than refusing, and clients routinely ask for the whole context —
    /// pinned Pi 0.82.1 sends `max_tokens: 16384`, the entire default
    /// 16,384-token context, on every request. Counting it here rejected
    /// requests the text path would have served.
    static func fits(
        softTokenCounts: [Int],
        textTokens: Int,
        maxContext: Int,
        layout: VisionFeatureLayout = .gemma4
    ) -> Bool {
        VisionImageTokenBudget.fits(
            softTokenCounts: softTokenCounts,
            textTokens: textTokens,
            maxContext: maxContext,
            layout: layout)
    }

    /// Rejects an image request that cannot fit the context before any pixel is
    /// decoded or any tower runs, by the exact length of the full prompt.
    ///
    /// A request the image renderer refuses can still continue a cached
    /// conversation, which renders only the new turn. `continuesCache` says
    /// whether it does; its length is then only estimated here, from its text
    /// and its images. Otherwise the renderer's error is thrown now, before a
    /// streamed answer has its status.
    static func requireFit(_ request: ValidatedChatRequest, softTokens: [UUID: Int],
                           tokenizer: GFTokenizer, maxContext: Int,
                           layout: VisionFeatureLayout,
                           continuesCache: () -> Bool = { false }) throws {
        let counts = Array(softTokens.values)
        let textTokens: Int
        do {
            let total = try MultimodalPrompt.tokenCount(
                messages: request.multimodalMessages ?? [], imageTokenCounts: softTokens,
                tokenizer: tokenizer, tools: request.tools, reasoningEffort: request.reasoningEffort)
            textTokens = max(0, total - imageTokens(softTokenCounts: counts, layout: layout))
        } catch let error as MultimodalPromptRendererError {
            guard continuesCache() else { throw ServerModelSession.clientError(for: error) ?? error }
            textTokens = try ServerModelSession.renderPrompt(
                request, tokenizer: tokenizer, maxContext: maxContext).count
        }
        guard fits(softTokenCounts: counts, textTokens: textTokens,
                   maxContext: maxContext, layout: layout) else {
            throw rejection(imageCount: request.imageFiles.count, softTokenCounts: counts,
                            textTokens: textTokens, maxContext: maxContext, layout: layout)
        }
    }

    static func rejection(
        imageCount: Int,
        softTokenCounts: [Int],
        textTokens: Int,
        maxContext: Int,
        layout: VisionFeatureLayout = .gemma4
    ) -> ServerRequestError {
        let images = imageTokens(softTokenCounts: softTokenCounts, layout: layout)
        return ServerRequestError.invalid(
            message: "\(imageCount) image(s) need \(images) tokens; with "
                + "\(textTokens) text tokens that exceeds the "
                + "\(maxContext)-token context",
            param: "messages",
            code: "context_length_exceeded")
    }
}
