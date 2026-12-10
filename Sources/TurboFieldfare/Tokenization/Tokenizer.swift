import Foundation
import Tokenizers

public enum GFTokenizerError: Error, CustomStringConvertible {
    case missingSpecialToken(String)
    case invalidChatTemplate(String)
    case missingToolTemplate
    case unsupportedForDialect(String)
    /// The model directory needs its own tokenizer (only Gemma 4 has a
    /// pretrained fallback).
    case missingTokenizer(family: String)
    /// The tokenizer's chat dialect does not belong to the model family.
    case dialectMismatch(family: String, dialect: String)

    public var description: String {
        switch self {
        case .missingSpecialToken(let t): return "tokenizer missing required special token: \(t)"
        case .invalidChatTemplate(let detail): return "invalid chat messages: \(detail)"
        case .missingToolTemplate:
            return "installed tokenizer is missing chat_template.jinja; reinstall the model"
        case .unsupportedForDialect(let operation):
            return "operation is not supported for this tokenizer's chat dialect: \(operation)"
        case .missingTokenizer(let family):
            return "\(family) model has no tokenizer/ sidecar; reinstall the model"
        case .dialectMismatch(let family, let dialect):
            return "tokenizer uses the \(dialect) chat format, which does not belong to a \(family) model"
        }
    }
}

/// Chat framing dialect, resolved from the loaded tokenizer's special tokens.
///
/// `.inkling` is detected by `<|content_model_end_sampling|>` (Inkling 2),
/// `.chatml` by `<|im_end|>` (Qwen-style ChatML); everything else uses the
/// Gemma 4 contract. `.qwen4` shares ChatML's special tokens and is never
/// detected: a Qwen4 model directory adopts it (`adapted(to:)`), because
/// the Qwen4 tokenizer differs from Qwen 3.6's only in details.
public enum ChatDialect: String, Sendable {
    case gemma
    case chatml
    case inkling
    /// Qwen4: ChatML framing with a reasoning-effort system line, thinking
    /// open in the generation prompt and a `tool` role.
    case qwen4
}

/// Tokenizer wrapper for the supported model families (Gemma 4 and ChatML/Qwen).
///
/// Prefers tokenizer sidecars in a completed `.gturbo/tokenizer/` directory,
/// then falls back to the IT variant's Hugging Face Hub tokenizer cache. Exposes
/// typed accessors for the IDs the generator actually needs (BOS / EOS / pad /
/// end-of-turn) and adapts encode/decode to Int32 to match the buffer types
/// kernels consume.
///
/// TurboFieldfare owns the minimal chat framing because the upstream
/// `tokenizer_config.json` has no `chat_template`. Literal control-token text in
/// user content is accepted as a trusted-input research-runtime limitation.
public struct GFTokenizer: @unchecked Sendable {
    public static let modelID = "google/gemma-4-26B-A4B-it"
    public static let chatTemplateIdentity = "gemma4-it-text-no-tools-v1"
    public static let toolChatTemplateIdentity = "gemma4-it-tools-jinja-v1"

    public let dialect: ChatDialect
    /// Nominal BOS. For ChatML this is `<|endoftext|>` (the config's unused
    /// `bos_token_id`); it is never prepended — see `encode(_:addBOS:)`.
    public let bosID: Int32
    public let eosID: Int32
    public let padID: Int32
    public let endOfTurnID: Int32
    public let toolCallStartID: Int32
    public let toolCallEndID: Int32
    public let toolResponseID: Int32
    public let toolResponseEndID: Int32
    /// For ChatML these alias the `<think>` / `</think>` markers, the dialect's
    /// closest analog of Gemma's hidden-channel delimiters.
    public let channelStartID: Int32
    public let channelEndID: Int32
    /// ChatML `<think>` / `</think>` special-token IDs; nil for Gemma.
    public let thinkStartID: Int32?
    public let thinkEndID: Int32?
    public let stopTokenIDs: Set<Int32>
    public let vocabSize: Int
    /// Inkling 2 section markers; nil for other dialects. The shared fields
    /// alias them: EOS and end-of-turn are `<|content_model_end_sampling|>`,
    /// tool calls open with `<|content_invoke_tool_json|>` and every section
    /// closes with `<|end_message|>`.
    public let inklingTokens: InklingSpecialTokens?

    /// BOS actually prepended by `encode(_:addBOS:)`; nil for dialects that
    /// never use a BOS prefix (ChatML).
    private let bosPrefixID: Int32?

    @usableFromInline
    let tokenizer: any Tokenizer

    public static func load() async throws -> GFTokenizer {
        try await GFTokenizerLoadCoordinator.shared.load(.pretrained(modelID))
    }

    public static func load(from folder: URL) async throws -> GFTokenizer {
        let path = folder.standardizedFileURL.path
        return try await GFTokenizerLoadCoordinator.shared.load(
            .local(path, revision: localRevision(of: folder)))
    }

    /// Identity of a tokenizer folder's files (inode, size, modification
    /// time), so a replaced or repaired sidecar at the same path loads anew
    /// instead of returning the cached tokenizer.
    static func localRevision(of folder: URL, fileManager: FileManager = .default) -> String {
        ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"]
            .map { name -> String in
                let path = folder.appendingPathComponent(name).path
                guard let attrs = try? fileManager.attributesOfItem(atPath: path) else { return "-" }
                let inode = (attrs[.systemFileNumber] as? NSNumber)?.uint64Value ?? 0
                let size = (attrs[.size] as? NSNumber)?.uint64Value ?? 0
                let modified = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
                return "\(inode):\(size):\(modified)"
            }
            .joined(separator: "|")
    }

    public static func load(forModelDirectory modelDirectory: URL,
                            environment: [String: String] = ProcessInfo.processInfo.environment) async throws -> GFTokenizer {
        // The family decides which tokenizer is acceptable; an unreadable or
        // missing manifest fails here rather than falling back to the
        // pretrained Gemma tokenizer.
        let family = try ManifestReader.peekFamily(directoryURL: modelDirectory)
        let tokenizer: GFTokenizer
        if let folder = tokenizerFolder(forModelDirectory: modelDirectory, environment: environment) {
            tokenizer = try await load(from: folder)
        } else if family == .gemma4 {
            tokenizer = try await load()
        } else {
            throw GFTokenizerError.missingTokenizer(family: family.rawValue)
        }
        let adapted = tokenizer.adapted(to: family)
        try adapted.requireDialect(of: family)
        return adapted
    }

    /// This tokenizer with the dialect a model family refines it to: a
    /// ChatML tokenizer frames Qwen4 prompts with the Qwen4 template.
    /// Other combinations are returned unchanged (and fail `requireDialect`).
    public func adapted(to family: ModelFamily) -> GFTokenizer {
        guard family == .qwen4, dialect == .chatml else { return self }
        return GFTokenizer(self, dialect: .qwen4)
    }

    /// The chat dialect each model family is trained on.
    public static func dialect(of family: ModelFamily) -> ChatDialect {
        switch family {
        case .gemma4: .gemma
        case .qwen36: .chatml
        case .inkling2: .inkling
        case .qwen4: .qwen4
        }
    }

    /// Throws unless this tokenizer frames prompts for `family`; a tokenizer
    /// of another family changes prompt framing and stop ids.
    public func requireDialect(of family: ModelFamily) throws {
        guard dialect == Self.dialect(of: family) else {
            throw GFTokenizerError.dialectMismatch(family: family.rawValue, dialect: dialect.rawValue)
        }
    }

    public static func tokenizerFolder(forModelDirectory modelDirectory: URL,
                                       environment: [String: String] = ProcessInfo.processInfo.environment,
                                       fileManager: FileManager = .default) -> URL? {
        let sidecar = modelDirectory
            .standardizedFileURL
            .appendingPathComponent("tokenizer", isDirectory: true)
        if hasTokenizerJSON(in: sidecar, fileManager: fileManager) {
            return sidecar
        }

        guard let override = environment["TURBO_FIELDFARE_TOKENIZER_DIR"], !override.isEmpty else {
            return nil
        }
        let overrideURL = URL(fileURLWithPath: override).standardizedFileURL
        return hasTokenizerJSON(in: overrideURL, fileManager: fileManager) ? overrideURL : nil
    }

    static func loadUncached(pretrained modelID: String = Self.modelID) async throws -> GFTokenizer {
        let underlying = try await AutoTokenizer.from(pretrained: modelID)
        return try GFTokenizer(tokenizer: underlying)
    }

    static func loadUncached(from folder: URL) async throws -> GFTokenizer {
        let underlying = try await AutoTokenizer.from(modelFolder: folder)
        return try GFTokenizer(tokenizer: underlying)
    }

    private static func hasTokenizerJSON(in folder: URL, fileManager: FileManager) -> Bool {
        fileManager.fileExists(atPath: folder.appendingPathComponent("tokenizer.json").path)
    }

    public init(tokenizer: any Tokenizer) throws {
        self.tokenizer = tokenizer

        let dialect: ChatDialect
        if Self.specialTokenID(tokenizer, InklingSpecialTokens.endSamplingMark) != nil {
            dialect = .inkling
        } else if Self.specialTokenID(tokenizer, Self.imEndMark) != nil {
            dialect = .chatml
        } else {
            dialect = .gemma
        }
        let resolved: ResolvedSpecialTokens
        switch dialect {
        case .gemma: resolved = try Self.resolveGemmaTokens(tokenizer)
        case .chatml, .qwen4: resolved = try Self.resolveChatMLTokens(tokenizer)
        case .inkling: resolved = try Self.resolveInklingTokens(tokenizer)
        }

        self.dialect = dialect
        self.bosID = resolved.bosID
        self.bosPrefixID = resolved.bosPrefixID
        self.eosID = resolved.eosID
        self.padID = resolved.padID
        self.endOfTurnID = resolved.endOfTurnID
        self.toolCallStartID = resolved.toolCallStartID
        self.toolCallEndID = resolved.toolCallEndID
        self.toolResponseID = resolved.toolResponseID
        self.toolResponseEndID = resolved.toolResponseEndID
        self.channelStartID = resolved.channelStartID
        self.channelEndID = resolved.channelEndID
        self.thinkStartID = resolved.thinkStartID
        self.thinkEndID = resolved.thinkEndID
        self.stopTokenIDs = resolved.stopTokenIDs
        self.vocabSize = resolved.vocabSize
        self.inklingTokens = resolved.inkling
    }

    private init(_ other: GFTokenizer, dialect: ChatDialect) {
        self.tokenizer = other.tokenizer
        self.dialect = dialect
        self.bosID = other.bosID
        self.bosPrefixID = other.bosPrefixID
        self.eosID = other.eosID
        self.padID = other.padID
        self.endOfTurnID = other.endOfTurnID
        self.toolCallStartID = other.toolCallStartID
        self.toolCallEndID = other.toolCallEndID
        self.toolResponseID = other.toolResponseID
        self.toolResponseEndID = other.toolResponseEndID
        self.channelStartID = other.channelStartID
        self.channelEndID = other.channelEndID
        self.thinkStartID = other.thinkStartID
        self.thinkEndID = other.thinkEndID
        self.stopTokenIDs = other.stopTokenIDs
        self.vocabSize = other.vocabSize
        self.inklingTokens = other.inklingTokens
    }

    private struct ResolvedSpecialTokens {
        let bosID: Int32
        let bosPrefixID: Int32?
        let eosID: Int32
        let padID: Int32
        let endOfTurnID: Int32
        let toolCallStartID: Int32
        let toolCallEndID: Int32
        let toolResponseID: Int32
        let toolResponseEndID: Int32
        let channelStartID: Int32
        let channelEndID: Int32
        let thinkStartID: Int32?
        let thinkEndID: Int32?
        let stopTokenIDs: Set<Int32>
        let vocabSize: Int
        var inkling: InklingSpecialTokens? = nil
    }

    private static func resolveGemmaTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        guard let bos = tokenizer.bosTokenId else {
            throw GFTokenizerError.missingSpecialToken("<bos>")
        }
        guard let eos = tokenizer.eosTokenId else {
            throw GFTokenizerError.missingSpecialToken("<eos>")
        }
        guard let pad = tokenizer.convertTokenToId("<pad>") else {
            throw GFTokenizerError.missingSpecialToken("<pad>")
        }
        guard let eot = tokenizer.convertTokenToId("<turn|>") else {
            throw GFTokenizerError.missingSpecialToken("<turn|>")
        }
        guard let toolResponse = tokenizer.convertTokenToId("<|tool_response>") else {
            throw GFTokenizerError.missingSpecialToken("<|tool_response>")
        }
        guard let toolCallStart = tokenizer.convertTokenToId("<|tool_call>"),
              let toolCallEnd = tokenizer.convertTokenToId("<tool_call|>"),
              let toolResponseEnd = tokenizer.convertTokenToId("<tool_response|>"),
              let channelStart = tokenizer.convertTokenToId("<|channel>"),
              let channelEnd = tokenizer.convertTokenToId("<channel|>") else {
            throw GFTokenizerError.missingSpecialToken("Gemma tool/channel markers")
        }
        return ResolvedSpecialTokens(
            bosID: Int32(bos),
            bosPrefixID: Int32(bos),
            eosID: Int32(eos),
            padID: Int32(pad),
            endOfTurnID: Int32(eot),
            toolCallStartID: Int32(toolCallStart),
            toolCallEndID: Int32(toolCallEnd),
            toolResponseID: Int32(toolResponse),
            toolResponseEndID: Int32(toolResponseEnd),
            channelStartID: Int32(channelStart),
            channelEndID: Int32(channelEnd),
            thinkStartID: nil,
            thinkEndID: nil,
            stopTokenIDs: [Int32(eos), Int32(eot), Int32(toolResponse)],
            vocabSize: 262_144)
    }

    /// Resolves a token string to its ID, rejecting the unk-token fallback
    /// some tokenizers substitute for out-of-vocabulary strings.
    private static func specialTokenID(_ tokenizer: any Tokenizer, _ token: String) -> Int? {
        guard let id = tokenizer.convertTokenToId(token),
              tokenizer.convertIdToToken(id) == token else { return nil }
        return id
    }

    private static func resolveChatMLTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw GFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        // `<|im_start|>` is required even though no stored property holds it;
        // template rendering relies on the tokenizer recognizing its text.
        _ = try id(Self.imStartMark)
        let imEnd = try id(Self.imEndMark)
        let endOfText = try id("<|endoftext|>")
        let toolCallStart = try id("<tool_call>")
        let toolCallEnd = try id("</tool_call>")
        let toolResponse = try id("<tool_response>")
        let toolResponseEnd = try id("</tool_response>")
        let thinkStart = try id("<think>")
        let thinkEnd = try id("</think>")
        return ResolvedSpecialTokens(
            bosID: endOfText,
            bosPrefixID: nil,
            eosID: endOfText,
            padID: endOfText,
            endOfTurnID: imEnd,
            toolCallStartID: toolCallStart,
            toolCallEndID: toolCallEnd,
            toolResponseID: toolResponse,
            toolResponseEndID: toolResponseEnd,
            channelStartID: thinkStart,
            channelEndID: thinkEnd,
            thinkStartID: thinkStart,
            thinkEndID: thinkEnd,
            stopTokenIDs: [imEnd, endOfText],
            // The model's padded embedding/lm_head row count, not the
            // tokenizer's actual vocab (248 077) — logits buffers use this.
            vocabSize: 248_320)
    }

    private static func resolveInklingTokens(
        _ tokenizer: any Tokenizer
    ) throws -> ResolvedSpecialTokens {
        func id(_ token: String) throws -> Int32 {
            guard let value = specialTokenID(tokenizer, token) else {
                throw GFTokenizerError.missingSpecialToken(token)
            }
            return Int32(value)
        }
        typealias M = InklingSpecialTokens
        let tokens = InklingSpecialTokens(
            messageUser: try id(M.messageUserMark),
            messageModel: try id(M.messageModelMark),
            messageSystem: try id(M.messageSystemMark),
            messageTool: try id(M.messageToolMark),
            contentText: try id(M.contentTextMark),
            contentThinking: try id(M.contentThinkingMark),
            contentImage: try id(M.contentImageMark),
            contentToolError: try id(M.contentToolErrorMark),
            contentXML: try id(M.contentXMLMark),
            contentInvokeToolJSON: try id(M.contentInvokeToolJSONMark),
            contentInvokeToolText: try id(M.contentInvokeToolTextMark),
            endMessage: try id(M.endMessageMark),
            endSampling: try id(M.endSamplingMark),
            endOfText: try id(M.endOfTextMark))
        return ResolvedSpecialTokens(
            bosID: tokens.endOfText,
            bosPrefixID: nil,
            eosID: tokens.endSampling,
            padID: tokens.endOfText,
            endOfTurnID: tokens.endSampling,
            toolCallStartID: tokens.contentInvokeToolJSON,
            toolCallEndID: tokens.endMessage,
            toolResponseID: tokens.messageTool,
            toolResponseEndID: tokens.endMessage,
            channelStartID: tokens.contentThinking,
            channelEndID: tokens.endMessage,
            thinkStartID: nil,
            thinkEndID: nil,
            // The model never opens a user, system or tool turn itself; if it
            // starts one, the assistant turn is over.
            stopTokenIDs: [tokens.endSampling, tokens.endOfText,
                           tokens.messageUser, tokens.messageSystem, tokens.messageTool],
            // Padded embedding/lm_head rows; the real vocabulary is 200 058.
            vocabSize: 201_024,
            inkling: tokens)
    }

    /// Fresh section tracker for one Inkling assistant turn; nil for other
    /// dialects, whose decoded text needs no channel routing.
    public func makeChannelTracker() -> InklingChannelTracker? {
        inklingTokens.map(InklingChannelTracker.init(tokens:))
    }

    /// Encode UTF-8 text to token IDs. `addBOS = true` prepends `<bos>`.
    ///
    /// The library's `addSpecialTokens: true` flag is a no-op for the Gemma 4 IT
    /// tokenizer (its config has `add_bos_token = false`; BOS is expected to come
    /// from the chat template). We prepend manually so the kernel-facing API stays
    /// the same regardless of upstream defaults. ChatML has no BOS, so `addBOS`
    /// is a no-op for that dialect.
    public func encode(_ text: String, addBOS: Bool = true) -> [Int32] {
        let base = tokenizer.encode(text: text, addSpecialTokens: false).map(Int32.init)
        guard addBOS, let bosPrefixID else { return base }
        return [bosPrefixID] + base
    }

    /// Decode token IDs to text. `skipSpecialTokens` strips BOS/EOS/turn markers from the output.
    public func decode(_ ids: [Int32], skipSpecialTokens: Bool = true) -> String {
        tokenizer.decode(tokens: ids.map(Int.init), skipSpecialTokens: skipSpecialTokens)
    }

    // MARK: - Chat template

    public enum Role: String, Sendable { case system, developer, user, assistant, tool }
    public struct HistoricalToolCall: Sendable, Equatable {
        public let id: String
        public let name: String
        public let arguments: JSONValue
        /// The arguments as JSON text, when known. Inkling's template keeps
        /// the member order of nested objects, which `arguments` (a Swift
        /// dictionary) has lost.
        public let argumentsJSON: String?

        public init(id: String, name: String, arguments: JSONValue, argumentsJSON: String? = nil) {
            self.id = id
            self.name = name
            self.arguments = arguments
            self.argumentsJSON = argumentsJSON
        }

        /// Equal when the calls are: the JSON text's formatting is not part of
        /// the call (the server's semantic prompt-cache match relies on this).
        public static func == (lhs: Self, rhs: Self) -> Bool {
            lhs.id == rhs.id && lhs.name == rhs.name && lhs.arguments == rhs.arguments
        }
    }

    public struct FunctionDefinition: Sendable, Equatable {
        public let name: String
        /// Nil when the declaration has none. Qwen4 then omits the key; the
        /// other dialects render an empty text.
        public let description: String?
        public let parameters: JSONValue

        public init(name: String, description: String?, parameters: JSONValue) {
            self.name = name
            self.description = description
            self.parameters = parameters
        }
    }

    public struct Message: Sendable, Equatable {
        public let role: Role
        public let content: String?
        public let toolCalls: [HistoricalToolCall]
        public let toolCallID: String?
        public let name: String?
        /// The separate text parts of an array-valued message content, when
        /// the request had them; `content` holds them joined. Inkling renders
        /// each part as its own section, other dialects use `content`.
        public let textParts: [String]?
        /// Thinking text of an earlier assistant turn. Only the Qwen4
        /// template renders it (`<think>reasoning</think>`).
        public let reasoning: String?

        public init(role: Role, content: String) {
            self.role = role
            self.content = content
            self.toolCalls = []
            self.toolCallID = nil
            self.name = nil
            self.textParts = nil
            self.reasoning = nil
        }

        public init(role: Role,
                    content: String?,
                    toolCalls: [HistoricalToolCall] = [],
                    toolCallID: String? = nil,
                    name: String? = nil,
                    textParts: [String]? = nil,
                    reasoning: String? = nil) {
            self.role = role
            self.content = content
            self.toolCalls = toolCalls
            self.toolCallID = toolCallID
            self.name = name
            self.textParts = textParts
            self.reasoning = reasoning
        }
    }

    /// Text-only, no-tool rendering of the pinned checkpoint's bundled
    /// `chat_template.jinja`, with thinking disabled. Keeping this narrow makes
    /// unsupported tool/media behavior explicit instead of approximating it.
    private static let turnOpen    = "<|turn>"
    private static let turnClose   = "<turn|>"
    private static let bosMark     = "<bos>"
    private static let imStartMark = "<|im_start|>"
    private static let imEndMark   = "<|im_end|>"
    /// Generation prompt with thinking disabled, matching the Jinja template's
    /// `add_generation_prompt` + `enable_thinking=false` branch.
    private static let chatMLGenerationSuffix =
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    /// `reasoningEffort` applies to Inkling and Qwen4; Gemma and ChatML
    /// (Qwen 3.6) prompts always disable thinking.
    public func applyChatTemplate(_ messages: [Message],
                                  reasoningEffort: ReasoningEffort = .default) throws -> String {
        switch dialect {
        case .gemma: return try gemmaChatTemplate(messages)
        case .chatml: return try chatMLChatTemplate(messages)
        case .inkling:
            return try InklingChatTemplate.render(messages: messages, tools: [],
                                                  reasoningEffort: reasoningEffort)
        case .qwen4:
            return try Qwen4ChatTemplate.render(messages: messages, tools: [],
                                                reasoningEffort: reasoningEffort).text
        }
    }

    /// Token ids of the rendered chat prompt. Use this instead of encoding
    /// `applyChatTemplate`'s text: for Qwen4, control tokens written out in
    /// message text stay ordinary text.
    public func encodeChat(_ messages: [Message],
                           reasoningEffort: ReasoningEffort = .default) throws -> [Int32] {
        guard dialect == .qwen4 else {
            return encode(try applyChatTemplate(messages, reasoningEffort: reasoningEffort), addBOS: false)
        }
        return encode(try Qwen4ChatTemplate.render(messages: messages, tools: [],
                                                   reasoningEffort: reasoningEffort))
    }

    func encode(_ prompt: Qwen4ChatTemplate.Prompt) -> [Int32] {
        prompt.pieces.flatMap { $0.isEmpty ? [] : encode($0, addBOS: false) }
    }

    private func gemmaChatTemplate(_ messages: [Message]) throws -> String {
        var s = Self.bosMark
        for (index, message) in messages.enumerated() {
            guard let rawContent = message.content else {
                throw GFTokenizerError.invalidChatTemplate("text-only messages require content")
            }
            let content = rawContent.trimmingCharacters(in: .whitespacesAndNewlines)
            if message.role == .system && index != 0 {
                throw GFTokenizerError.invalidChatTemplate("system message must be first")
            }
            let role = message.role == .assistant ? "model" : message.role.rawValue
            s += Self.turnOpen + role + "\n" + content + Self.turnClose + "\n"
        }
        s += Self.turnOpen + "model\n<|channel>thought\n<channel|>"
        return s
    }

    private func chatMLChatTemplate(_ messages: [Message]) throws -> String {
        var s = ""
        for (index, message) in messages.enumerated() {
            guard let rawContent = message.content else {
                throw GFTokenizerError.invalidChatTemplate("text-only messages require content")
            }
            let content = rawContent.trimmingCharacters(in: .whitespacesAndNewlines)
            if message.role == .system && index != 0 {
                throw GFTokenizerError.invalidChatTemplate("system message must be first")
            }
            s += Self.imStartMark + message.role.rawValue + "\n" + content + Self.imEndMark + "\n"
        }
        s += Self.chatMLGenerationSuffix
        return s
    }

    public func encodeToolChat(messages: [Message],
                               tools: [FunctionDefinition],
                               reasoningEffort: ReasoningEffort = .default) throws -> [Int32] {
        if dialect == .inkling {
            // Rendered in Swift: the Jinja template relies on `{% generation %}`
            // and Python `tojson` options the bundled Jinja does not mirror.
            let rendered = try InklingChatTemplate.render(
                messages: messages, tools: tools, reasoningEffort: reasoningEffort)
            return encode(rendered, addBOS: false)
        }
        if dialect == .qwen4 {
            // Rendered in Swift for the same reasons (`{% generation %}`).
            return encode(try Qwen4ChatTemplate.render(
                messages: messages, tools: tools, reasoningEffort: reasoningEffort))
        }
        guard tokenizer.hasChatTemplate else {
            throw GFTokenizerError.missingToolTemplate
        }
        let upstreamMessages: [Tokenizers.Message] = try messages.map { message in
            var value: Tokenizers.Message = [
                "role": message.role.rawValue,
                "content": message.content,
            ]
            if !message.toolCalls.isEmpty {
                value["tool_calls"] = try message.toolCalls.map { call -> [String: any Sendable] in
                    [
                        "id": call.id,
                        "type": "function",
                        "function": [
                            "name": call.name,
                            "arguments": try call.arguments.jinjaSendableValue(),
                        ] as [String: any Sendable],
                    ]
                }
            }
            if let toolCallID = message.toolCallID { value["tool_call_id"] = toolCallID }
            if let name = message.name { value["name"] = name }
            return value
        }
        let upstreamTools: [ToolSpec] = try tools.map { tool in
            [
                "type": "function",
                "function": [
                    "name": tool.name,
                    "description": tool.description ?? "",
                    "parameters": try tool.parameters.jinjaSendableValue(),
                ] as [String: any Sendable],
            ]
        }
        return try tokenizer.applyChatTemplate(
            messages: upstreamMessages,
            chatTemplate: nil,
            addGenerationPrompt: true,
            truncation: false,
            maxLength: nil,
            tools: upstreamTools,
            additionalContext: ["enable_thinking": false]
        ).map(Int32.init)
    }

    /// `reasoningEffort` applies to Inkling and Qwen4; for Inkling the
    /// effort entry was already emitted with the first prompt.
    public func encodeTextContinuation(userContent: String,
                                       reasoningEffort: ReasoningEffort = .default) -> [Int32] {
        let content = userContent.trimmingCharacters(in: .whitespacesAndNewlines)
        switch dialect {
        case .gemma:
            return [endOfTurnID] + encode(
                "\n\(Self.turnOpen)user\n\(content)\(Self.turnClose)\n"
                    + "\(Self.turnOpen)model\n<|channel>thought\n<channel|>",
                addBOS: false)
        case .chatml:
            return [endOfTurnID] + encode(
                "\n\(Self.imStartMark)user\n\(content)\(Self.imEndMark)\n"
                    + Self.chatMLGenerationSuffix,
                addBOS: false)
        case .qwen4:
            // The Qwen4 template keeps user content as is.
            return [endOfTurnID] + encode(Qwen4ChatTemplate.continuation(
                userContent: userContent, effort: Qwen4ReasoningEffort(reasoningEffort)))
        case .inkling:
            // The template does not trim content; the effort entry was
            // already emitted before the first conversation message.
            return [endOfTurnID] + encode(
                InklingSpecialTokens.messageUserMark + InklingSpecialTokens.contentTextMark
                    + userContent + InklingSpecialTokens.endMessageMark,
                addBOS: false)
        }
    }

    public func encodeToolResultContinuation(
        cachedMessages: [Message],
        assistant: Message,
        incomingMessages: [Message],
        tools: [FunctionDefinition]
    ) throws -> [Int32] {
        // The ChatML template's `<think>` stripping depends on each assistant
        // turn's position relative to the last user query, so a re-rendered
        // prefix is not guaranteed to be a token prefix of the full render.
        // Callers (ServerPromptCache) fall back to prefix matching.
        guard dialect == .gemma else {
            throw GFTokenizerError.unsupportedForDialect("tool-result KV continuation")
        }
        let prefix = try encodeToolChat(
            messages: cachedMessages + [assistant],
            tools: tools)
        let full = try encodeToolChat(messages: incomingMessages, tools: tools)
        let callCount = assistant.toolCalls.count
        let starts = prefix.indices.filter { prefix[$0] == toolCallStartID }
        guard callCount > 0, starts.count >= callCount,
              let callEnd = prefix.lastIndex(of: toolCallEndID) else {
            throw GFTokenizerError.invalidChatTemplate(
                "cached assistant tool-call boundary is missing")
        }
        let callStart = starts[starts.count - callCount]
        let callSequence = Array(prefix[callStart...callEnd])
        let matches = full.subsequenceStartIndices(matching: callSequence)
        guard matches.count == 1 else {
            throw GFTokenizerError.invalidChatTemplate(
                "cached assistant tool-call boundary is ambiguous")
        }
        let suffixStart = matches[0] + callSequence.count
        let suffix = Array(full[suffixStart...])
        guard suffix.first == toolResponseID else {
            throw GFTokenizerError.invalidChatTemplate(
                "tool-result continuation does not begin at the KV boundary")
        }
        return suffix
    }
}

private extension Array where Element: Equatable {
    func subsequenceStartIndices(matching needle: [Element]) -> [Int] {
        guard !needle.isEmpty, needle.count <= count else { return [] }
        return indices.dropLast(needle.count - 1).filter { start in
            self[start..<(start + needle.count)].elementsEqual(needle)
        }
    }
}

private enum GFTokenizerLoadSource: Hashable {
    case pretrained(String)
    case local(String, revision: String)
}

private actor GFTokenizerLoadCoordinator {
    static let shared = GFTokenizerLoadCoordinator()

    private var tasks: [GFTokenizerLoadSource: Task<GFTokenizer, Error>] = [:]

    func load(_ source: GFTokenizerLoadSource) async throws -> GFTokenizer {
        if let task = tasks[source] {
            return try await task.value
        }

        // Keep the CPU-heavy tokenizer build off the coordinator actor; callers
        // share the task result instead of owning its cancellation.
        let task = Task.detached(priority: .userInitiated) { () throws -> GFTokenizer in
            switch source {
            case .pretrained(let modelID):
                return try await GFTokenizer.loadUncached(pretrained: modelID)
            case .local(let path, _):
                return try await GFTokenizer.loadUncached(from: URL(fileURLWithPath: path))
            }
        }
        tasks[source] = task

        do {
            return try await task.value
        } catch {
            tasks[source] = nil
            throw error
        }
    }
}
