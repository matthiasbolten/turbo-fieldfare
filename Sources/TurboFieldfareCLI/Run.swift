import Foundation
import Metal
import TurboFieldfare

/// One row of the `--messages-file` JSON.
private struct MessageJSON: Decodable {
    let role: String
    let content: MessageContentJSON
}

private enum MessageContentJSON: Decodable {
    case text(String)
    case parts([MessagePartJSON])

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let text = try? container.decode(String.self) {
            self = .text(text)
        } else {
            self = .parts(try container.decode([MessagePartJSON].self))
        }
    }
}

private struct MessagePartJSON: Decodable {
    let type: String
    let text: String?
    let path: String?
}

enum PromptInput {
    case raw(String)
    case messages([GFTokenizer.Message])
    case multimodal(messages: [MultimodalMessage], images: [UUID: URL])

    /// Whether this prompt carries images. `--messages-file` reaches the image
    /// path with `args.images` empty, so the runtime checks that depend on
    /// images ask the parsed input, not the flag list.
    var hasImages: Bool {
        if case .multimodal = self { return true }
        return false
    }

    var isRaw: Bool {
        if case .raw = self { return true }
        return false
    }
}

public struct RunResult: Equatable, Sendable {
    public let exitCode: Int32
    public init(exitCode: Int32) { self.exitCode = exitCode }
}

public func run(args: Args,
                stdout: FileHandle = .standardOutput,
                stderr: FileHandle = .standardError) async -> RunResult {
    if let scoreTokensFile = args.scoreTokensFile, let logitsOut = args.logitsOut {
        return await score(args: args, tokensFile: scoreTokensFile, logitsOut: logitsOut,
                           stderr: stderr)
    }
    do {

        let modelURL = URL(fileURLWithPath: args.model)
        let input = try parseInput(args: args)
        var selectedDevice: MTLDevice?
        if input.hasImages {
            guard let device = MetalContext.makeSystemDefaultDevice() else {
                return errored(stderr, "no Metal device", 1)
            }
            try VisionRuntime.requireSupportedDevice(device)
            selectedDevice = device
        }
        let tokenizer = try await GFTokenizer.load(forModelDirectory: modelURL)
        let architecture = try ArchConfig.forModelDirectory(modelURL)
        guard !input.hasImages || architecture.family.supportsImageInput else {
            return errored(stderr, "image input is only available for "
                           + "\(ModelFamily.imageInputFamilyNames), "
                           + "not \(architecture.family.rawValue)", 2)
        }
        guard args.maxContext <= architecture.maxPositionEmbeddings else {
            throw ArgsError.contextExceedsModel(
                requested: args.maxContext, maximum: architecture.maxPositionEmbeddings)
        }
        guard args.earlyExpertRead == .off || architecture.family.supportsEarlyExpertRead else {
            return errored(stderr, "--early-expert-read \(args.earlyExpertRead.rawValue) is not "
                           + "available for \(architecture.family.rawValue)", 2)
        }
        var promptIds: [Int32]
        var multimodalMessages: [MultimodalMessage]?
        var imageURLs: [UUID: URL] = [:]
        var effort = ReasoningEffort.default
        let levels = ReasoningEffort.levelNames(for: tokenizer.dialect)
        if let value = args.reasoningEffort, !levels.isEmpty, !input.isRaw {
            guard let parsed = ReasoningEffort(parsing: value, dialect: tokenizer.dialect) else {
                let numbers = tokenizer.dialect == .inkling ? ", or 0...0.99" : ""
                return errored(stderr, "--reasoning-effort \(value) is not a level of this model; "
                               + "use " + levels.joined(separator: ", ") + numbers, 2)
            }
            effort = parsed
        }
        switch input {
        case .raw(let text):
            multimodalMessages = nil
            promptIds = tokenizer.encode(text, addBOS: true)
        case .messages(let messages):
            multimodalMessages = nil
            promptIds = try tokenizer.encodeChat(messages, reasoningEffort: effort)
        case .multimodal(let messages, let images):
            multimodalMessages = messages
            imageURLs = images
            // Filled in after the tower runs; the renderer needs the projected
            // features to lay out the placeholder spans.
            promptIds = []
        }
        if multimodalMessages == nil {
            guard !promptIds.isEmpty else { return errored(stderr, "empty prompt", 2) }
        }
        guard multimodalMessages != nil || promptIds.count < args.maxContext else {
            return errored(
                stderr,
                "context overflow: prompt \(promptIds.count) reaches maxContext \(args.maxContext)",
                2)
        }
        func makeConfig(maxNewTokens: Int) -> GenerationConfig {
            GenerationConfig(
                maxNewTokens: maxNewTokens,
                temperature: args.temperature,
                topK: args.topK,
                topP: args.topP,
                repetitionPenalty: args.repetitionPenalty,
                seed: args.seed,
                stopStrings: args.stops,
                extraStopTokens: [])
        }
        // Hoisted above the `auto` estimate, which needs a device to read image
        // geometry. Planning never touches the GPU, but building the plan does
        // need the device the run will use.
        guard let device = selectedDevice ?? MetalContext.makeSystemDefaultDevice() else {
            return errored(stderr, "no Metal device", 1)
        }

        var effectiveArgs = args
        if args.resolvesPrefillChunkAuto {
            let promptTokens = input.hasImages
                ? try estimatedPromptTokens(input: input, tokenizer: tokenizer, device: device,
                                            family: architecture.family)
                : promptIds.count
            effectiveArgs.prefillChunkTokens =
                PrefillRuntimeConfig.autoChunkTokens(promptTokens: promptTokens)
            if !args.quiet {
                let line = "[prefill chunk auto: "
                    + "\(effectiveArgs.prefillChunkTokens) tokens for a "
                    + "\(promptTokens)-token prompt]\n"
                stderr.write(Data(line.utf8))
            }
        }
        let args = effectiveArgs
        let runtime = try args.resolvedRuntimeConfiguration(
            forceLogitsHead: !makeConfig(maxNewTokens: args.maxNew).isPureGreedy,
            imagePrompt: input.hasImages)
        // The CLI is the diagnostic surface: it says what the context will cost
        // and runs anyway, where the app hides the row and the server refuses.
        // Not gated on --quiet, which suppresses the timing footer, not a
        // warning that the run may swap or be killed.
        let hostMemory = ContextAdmission.hostMemoryBytes
        if case .needsMemory = ContextAdmission.availability(
            config: architecture,
            maxContext: args.maxContext,
            hostMemoryBytes: hostMemory, expertCacheSlots: runtime.expertCacheSlots) {
            let need = ContextAdmission.needDescription(
                config: architecture,
                maxContext: args.maxContext,
                hostMemoryBytes: hostMemory, expertCacheSlots: runtime.expertCacheSlots)
            stderr.write(Data("[memory: \(need) Continuing.]\n".utf8))
        }

        if !args.quiet,
           let notice = prefillCoercionNotice(
            hasImages: input.hasImages, config: runtime.prefillConfig) {
            stderr.write(Data((notice + "\n").utf8))
        }

        // An image prompt that cannot fit is decided by geometry, so decide it
        // before spending a model load and a GPU encode on it. The plan reads
        // metadata only, and the same plan is reused at encode time so each
        // image is opened and parsed once.
        var imagePlans: [UUID: VisionImagePlan] = [:]
        if let multimodalMessages {
            // Dictionary order depends on a per-process hash seed, so planning
            // straight from `imageURLs` named a different image on each run when
            // two were bad. The prompt's own part order is the stable one.
            let ordered = orderedImageIDs(messages: multimodalMessages, images: imageURLs)
            // The device from the guard above, not a fresh `MetalContext`:
            // building one compiles every shader module, and planning never
            // touches the GPU.
            let layout = architecture.family.visionFeatureLayout ?? .gemma4
            let gemmaPreprocessor = layout == .gemma4
                ? Gemma4ImagePreprocessor(device: device, config: VisionConfig()) : nil
            let inklingPreprocessor = layout == .inkling2
                ? InklingImagePreprocessor(device: device) : nil
            let qwenPreprocessor = layout == .qwen36
                ? QwenImagePreprocessor(device: device) : nil
            var projected = 0
            for id in ordered {
                guard let url = imageURLs[id] else { continue }
                if let gemmaPreprocessor {
                    let plan = try gemmaPreprocessor.plan(fileURL: url)
                    imagePlans[id] = plan
                    projected += plan.geometry.softTokenCount
                } else if let inklingPreprocessor {
                    // Headers only; images above the limit are scaled down.
                    projected += try inklingPreprocessor.geometry(fileURL: url).tokenCount
                } else if let qwenPreprocessor {
                    // Headers only, as the tower plans it.
                    projected += try qwenPreprocessor.geometry(fileURL: url).tokenCount
                }
                projected += VisionImageTokenBudget.markerTokensPerImage(for: layout)
            }
            // The text counts too. The tokenizer is already loaded, so this is
            // free and it closes the common case: a prompt whose text overflows
            // used to be refused only after the pack opened and every image had
            // been encoded. A lower bound - the template's framing tokens are
            // not counted - so it can only refuse what could never fit.
            for message in multimodalMessages {
                for part in message.content {
                    if case .text(let text) = part {
                        projected += tokenizer.encode(text, addBOS: false).count
                    }
                }
            }
            guard projected < args.maxContext else {
                return errored(
                    stderr,
                    "context overflow: prompt needs at least \(projected) tokens, "
                        + "which reaches maxContext \(args.maxContext)",
                    2)
            }
        }

        let context = try MetalContext()
        let model = try Model.load(
            directoryURL: modelURL,
            device: context.device,
            streamingMode: .pread(slotCount: runtime.expertCacheSlots),
            expertCachePolicy: runtime.modelExpertCachePolicy,
            integrityPolicy: .fullSha256)
        let runner = try makeForwardRunner(
            model: model,
            context: context,
            maxContext: args.maxContext,
            runtimeConfiguration: runtime)
        let scratch = try RawCompletionScratch(context: context,
                                               vocab: model.config.vocabSize,
                                               samplingVocab: model.config.samplingVocabSize,
                                               logitSoftcap: Float(model.config.finalLogitSoftcap))
        let multimodalInput: MultimodalPrefillInput?
        if let multimodalMessages {
            let vision = try openVisionTower(
                textModelURL: modelURL,
                context: context,
                visionPackURL: args.visionPack.map { URL(fileURLWithPath: $0) })
            var features: [UUID: VisionFeatures] = [:]
            features.reserveCapacity(imageURLs.count)
            let visionStarted = ContinuousClock.now
            for id in orderedImageIDs(messages: multimodalMessages, images: imageURLs) {
                guard let url = imageURLs[id] else { continue }
                try Task.checkCancellation()
                if let plan = imagePlans[id], let gemma = vision as? VisionRuntime {
                    features[id] = try gemma.encodeImage(
                        plan: plan,
                        languageModel: model,
                        residencyPolicy: args.visionResidency,
                        checkCancellation: { try Task.checkCancellation() })
                } else {
                    features[id] = try vision.encodeImage(
                        at: url,
                        languageModel: model,
                        residencyPolicy: args.visionResidency,
                        checkCancellation: { try Task.checkCancellation() })
                }
            }
            if !args.quiet {
                let duration = visionStarted.duration(to: .now)
                let seconds = Double(duration.components.seconds)
                    + Double(duration.components.attoseconds) / 1e18
                stderr.write(Data(
                    "[vision images=\(imageURLs.count) encode=\(String(format: "%.3f", seconds))s]\n".utf8))
            }
            let rendered = try MultimodalPrompt.render(
                messages: multimodalMessages,
                featuresByID: features,
                tokenizer: tokenizer,
                reasoningEffort: effort)
            promptIds = rendered.effectiveTokenIDs
            multimodalInput = rendered
            guard promptIds.count < args.maxContext else {
                return errored(
                    stderr,
                    "context overflow: prompt \(promptIds.count) reaches maxContext \(args.maxContext)",
                    2)
            }
        } else {
            multimodalInput = nil
        }
        let effectiveMaxNew = min(args.maxNew, args.maxContext - promptIds.count)
        let config = makeConfig(maxNewTokens: effectiveMaxNew)

        // Runner counters accumulate over prefill and decode; the first
        // token event marks the boundary (no decode step has run yet).
        var prefillCounters: ForwardRunnerCounters?
        let completed = try await withFinishedRequest(operation: {
            try await runRawCompletion(
                producer: runner,
                tokenizer: tokenizer,
                promptIds: promptIds,
                multimodalInput: multimodalInput,
                config: config,
                context: context,
                scratch: scratch,
                prefillConfig: runtime.prefillConfig) { progress in
                    switch progress {
                    case .prefill:
                        break
                    case .token(_, _, let delta):
                        if prefillCounters == nil { prefillCounters = runner.counters }
                        if !delta.isEmpty { stdout.write(Data(delta.utf8)) }
                    case .reasoning(let text):
                        // Thinking stays off stdout, which carries only the answer.
                        if !args.quiet { stderr.write(Data(text.utf8)) }
                    case .tail(let tail):
                        stdout.write(Data(tail.utf8))
                    }
                }
        }, finish: { try runner.finishRequest() })
        let stats = completed.value

        if ProcessInfo.processInfo.environment["TURBO_FIELDFARE_PHASES"] == "1" {
            let ms = { (n: UInt64) in String(format: "%.1f", Double(n) / 1e6) }
            let total = stats.decodeSeconds * 1000
            let end = runner.counters, start = prefillCounters ?? end
            var phases = ForwardRunnerCounters()
            phases.cb1Nanos = end.cb1Nanos &- start.cb1Nanos
            phases.ioNanos = end.ioNanos &- start.ioNanos
            phases.cb2Nanos = end.cb2Nanos &- start.cb2Nanos
            let accounted = Double(phases.cb1Nanos + phases.ioNanos
                                   + phases.cb2Nanos) / 1e6
            var lines = "\n[phases over \(stats.newTokens) tokens, decode "
            lines += String(format: "%.0f", total) + " ms]\n"
            lines += "  cb1 encode+commit: " + ms(phases.cb1Nanos) + " ms\n"
            lines += "  expert io await:   " + ms(phases.ioNanos) + " ms\n"
            lines += "  cb2 encode+commit: " + ms(phases.cb2Nanos) + " ms\n"
            lines += "  unaccounted (GPU waits): "
            lines += String(format: "%.1f", total - accounted) + " ms\n"
            stderr.write(Data(lines.utf8))
        }
        if !args.quiet {
            let tokensPerSecond = stats.decodeSeconds > 0
                ? Double(stats.newTokens) / stats.decodeSeconds
                : 0
            let footer = "\n[stop=\(String(describing: stats.reason)) prefill=\(stats.prefillTokens)tok/\(String(format: "%.2f", stats.prefillSeconds))s new=\(stats.newTokens)tok decode=\(String(format: "%.2f", stats.decodeSeconds))s tok/s=\(String(format: "%.3f", tokensPerSecond))]\n"
            stderr.write(Data(footer.utf8))
            stderr.write(Data(loadedRequestFooter(completed.timing).utf8))
            if let early = runner.earlyExpertReadStats {
                stderr.write(Data(earlyExpertReadFooter(early).utf8))
            }
        }
        return RunResult(exitCode: 0)
    } catch {
        if error is RequestCompletionFailure {
            // A demand failure and a later request drain can each contribute
            // cleanup context. Keep the complete chain before classifying it.
            stderr.write(Data("error: request cleanup: \(error)\n".utf8))
        }
        let primary = requestPrimaryError(error)
        if primary is CancellationError {
            stdout.write(Data("\n".utf8))
            return RunResult(exitCode: 130)
        }
        return errored(stderr, "\(primary)", requestFailureExitCode(primary))
    }
}

/// Teacher forcing: every id goes through `produce` (the decode path) at its
/// position, or with `--score-prefill` through the chunked prefill path, and
/// the FP16 logits after it are appended to `logitsOut`. The file appears
/// only after a complete run; a failed run leaves an existing file untouched.
private func score(args: Args, tokensFile: String, logitsOut: String,
                   stderr: FileHandle) async -> RunResult {
    let partial = logitsOut + ".partial"
    do {
        let data = try Data(contentsOf: URL(fileURLWithPath: tokensFile))
        let ids = try JSONDecoder().decode([Int32].self, from: data)
        guard !ids.isEmpty else { return errored(stderr, "empty --score-tokens", 2) }
        guard ids.count <= args.maxContext else {
            return errored(stderr, "context overflow: \(ids.count) tokens exceed maxContext \(args.maxContext)", 2)
        }
        guard MetalContext.makeSystemDefaultDevice() != nil else {
            return errored(stderr, "no Metal device", 1)
        }
        // The full logits head: the fused greedy head of Gemma 4 and Qwen 3.6
        // writes only the chosen token.
        let runtime = RuntimeConfiguration(
            expertCacheSlots: args.expertCacheSlots,
            rdadvisePolicy: args.rdadvisePolicy,
            prefillChunkTokens: args.prefillChunkTokens,
            forceLogitsHead: true)
        let context = try MetalContext()
        let model = try Model.load(
            directoryURL: URL(fileURLWithPath: args.model),
            device: context.device,
            streamingMode: .pread(slotCount: runtime.expertCacheSlots),
            expertCachePolicy: runtime.modelExpertCachePolicy,
            integrityPolicy: .fullSha256)
        let vocab = model.config.vocabSize
        if let bad = ids.first(where: { $0 < 0 || Int($0) >= vocab }) {
            return errored(stderr, "token id \(bad) is outside the vocabulary (\(vocab))", 2)
        }
        let runner = try makeForwardRunner(model: model, context: context,
                                           maxContext: args.maxContext,
                                           runtimeConfiguration: runtime)
        let inkling = runner as? InklingForwardRunner
        let qwen4 = runner as? Qwen4ForwardRunner
        if args.scorePrefill && inkling == nil && qwen4 == nil {
            return errored(stderr, "--score-prefill supports Inkling 2 Mini and Qwen4 only", 2)
        }
        guard let logits = context.device.makeBuffer(length: vocab * 2, options: .storageModeShared) else {
            return errored(stderr, "could not allocate the logits buffer", 1)
        }
        guard FileManager.default.createFile(atPath: partial, contents: nil),
              let out = FileHandle(forWritingAtPath: partial) else {
            return errored(stderr, "cannot write \(partial)", 1)
        }
        let start = Date()
        var path = "decode"
        do {
            defer { try? out.close() }
            if args.scorePrefill, let inkling {
                let chunk = min(runtime.prefillChunkTokens, inkling.chunkTokens)
                path = "prefill chunk=\(chunk)"
                try await inkling.scoreChunked(tokens: ids, startPosition: 0, chunkTokens: chunk) { bytes in
                    try out.write(contentsOf: Data(bytes))
                }
            } else if args.scorePrefill, let qwen4 {
                let chunk = min(runtime.prefillChunkTokens, qwen4.chunkCapacity)
                path = "prefill chunk=\(chunk)"
                try await qwen4.scoreChunked(tokens: ids, startPosition: 0, chunkTokens: chunk) { bytes in
                    try out.write(contentsOf: Data(bytes))
                }
            } else {
                for (position, id) in ids.enumerated() {
                    try Task.checkCancellation()
                    try await runner.produce(token: id, position: position, into: logits)
                    try out.write(contentsOf: Data(bytes: logits.contents(), count: vocab * 2))
                }
            }
        }
        if FileManager.default.fileExists(atPath: logitsOut) {
            _ = try FileManager.default.replaceItemAt(URL(fileURLWithPath: logitsOut),
                                                      withItemAt: URL(fileURLWithPath: partial))
        } else {
            try FileManager.default.moveItem(atPath: partial, toPath: logitsOut)
        }
        if !args.quiet {
            let seconds = Date().timeIntervalSince(start)
            let line = "[score path=\(path) tokens=\(ids.count) vocab=\(vocab) softcap=\(model.config.finalLogitSoftcap) "
                + "seconds=\(String(format: "%.2f", seconds))]\n"
            stderr.write(Data(line.utf8))
        }
        return RunResult(exitCode: 0)
    } catch is CancellationError {
        try? FileManager.default.removeItem(atPath: partial)
        return RunResult(exitCode: 130)
    } catch {
        try? FileManager.default.removeItem(atPath: partial)
        return errored(stderr, "\(error)", 1)
    }
}

/// The order the messages reference their images, so a repeated command plans
/// and encodes them the same way every run.
func orderedImageIDs(messages: [MultimodalMessage],
                     images: [UUID: URL]) -> [UUID] {
    var ordered: [UUID] = []
    var seen: Set<UUID> = []
    for message in messages {
        for part in message.content {
            if case .image(let id) = part, images[id] != nil, seen.insert(id).inserted {
                ordered.append(id)
            }
        }
    }
    for id in images.keys.sorted(by: { $0.uuidString < $1.uuidString })
    where !seen.contains(id) {
        ordered.append(id)
    }
    return ordered
}

/// The line to print when an image prompt overrides the requested prefill mode.
///
/// The override itself happens deep in `RawCompletion`, silently, while
/// `RUNTIME_CONTROLS.md` says `--prefill off` disables that path. A flag that is
/// ignored without a word is worse than one that is refused, so the CLI says it
/// before the model loads.

/// A prompt-length estimate good enough to choose a chunk size.
///
/// Deliberately cheap: it tokenises text and reads image geometry, and never
/// loads the model. Being a little low only costs one extra chunk.
func estimatedPromptTokens(
    input: PromptInput,
    tokenizer: GFTokenizer,
    device: MTLDevice,
    family: ModelFamily = .gemma4
) throws -> Int {
    switch input {
    case .raw(let text):
        return tokenizer.encode(text, addBOS: true).count
    case .messages(let messages):
        return tokenizer.encode(try tokenizer.applyChatTemplate(messages),
                                addBOS: false).count
    case .multimodal(let messages, let images):
        var total = 0
        for message in messages {
            for part in message.content {
                if case .text(let text) = part {
                    total += tokenizer.encode(text, addBOS: false).count
                }
            }
        }
        let layout = family.visionFeatureLayout ?? .gemma4
        for url in images.values {
            // Not `try?`: an image that cannot be planned would count as zero
            // soft tokens, so `auto` would size the chunk for the text alone and
            // put the multimodal prompt back on the many-chunk path this flag
            // exists to avoid. An unplannable image fails the run anyway, and
            // failing here says why, before the load.
            if layout == .inkling2 {
                total += try InklingImagePreprocessor(device: device).geometry(fileURL: url).tokenCount
            } else if layout == .qwen36 {
                total += try QwenImagePreprocessor(device: device).geometry(fileURL: url).tokenCount
            } else {
                total += try Gemma4ImagePreprocessor(device: device, config: VisionConfig())
                    .plan(fileURL: url).geometry.softTokenCount
            }
            total += VisionImageTokenBudget.markerTokensPerImage(for: layout)
        }
        return total
    }
}

func prefillCoercionNotice(
    hasImages: Bool, config: PrefillRuntimeConfig
) -> String? {
    guard hasImages, config.coercedForImagePrompt() != nil else { return nil }
    return "[prefill coerced to chunked: image prompts require it]"
}

func parseInput(args: Args) throws -> PromptInput {
    if let prompt = args.prompt {
        return .raw(prompt)
    }
    if let chatPrompt = args.chatPrompt {
        guard !args.images.isEmpty else {
            return .messages([GFTokenizer.Message(role: .user, content: chatPrompt)])
        }
        var images: [UUID: URL] = [:]
        var content: [MultimodalContentPart] = []
        for path in args.images {
            let id = UUID()
            images[id] = URL(fileURLWithPath: path)
            content.append(.image(id: id))
        }
        if !chatPrompt.isEmpty { content.append(.text(chatPrompt)) }
        return .multimodal(
            messages: [MultimodalMessage(role: .user, content: content)],
            images: images)
    }
    guard let path = args.messagesFile else {
        throw ArgsError.modeMissing
    }
    let url = URL(fileURLWithPath: path)
    let data = try Data(contentsOf: url)
    let rows = try JSONDecoder().decode([MessageJSON].self, from: data)
    let base = url.deletingLastPathComponent()
    var images: [UUID: URL] = [:]
    let messages: [MultimodalMessage] = try rows.map { row in
        guard let role = GFTokenizer.Role(rawValue: row.role) else {
            throw ArgsError.invalidValue(flag: "--messages-file", value: "unknown role: \(row.role)")
        }
        let parts: [MultimodalContentPart]
        switch row.content {
        case .text(let text):
            parts = [.text(text)]
        case .parts(let rows):
            parts = try rows.map { part in
                switch part.type {
                case "text":
                    guard let text = part.text else {
                        throw ArgsError.invalidValue(
                            flag: "--messages-file", value: "text part is missing text")
                    }
                    // Taking the text alone would answer as though the image
                    // had not been sent.
                    guard part.path == nil else {
                        throw ArgsError.invalidValue(
                            flag: "--messages-file",
                            value: "text part must not carry a path; use an image_file part")
                    }
                    return .text(text)
                case "image_file":
                    guard role == .user, let path = part.path else {
                        throw ArgsError.invalidValue(
                            flag: "--messages-file", value: "image_file requires a user role and path")
                    }
                    guard part.text == nil else {
                        throw ArgsError.invalidValue(
                            flag: "--messages-file",
                            value: "image_file part must not carry text; use a text part")
                    }
                    let id = UUID()
                    // Test the string, not a URL: `URL(fileURLWithPath:)`
                    // resolves against the process directory, so its `path` is
                    // always absolute and the relative branch never ran. A
                    // relative path belongs to the messages file's directory.
                    images[id] = path.hasPrefix("/")
                        ? URL(fileURLWithPath: path)
                        : base.appendingPathComponent(path)
                    return .image(id: id)
                default:
                    throw ArgsError.invalidValue(
                        flag: "--messages-file", value: "unknown content type: \(part.type)")
                }
            }
        }
        return MultimodalMessage(role: role, content: parts)
    }
    if images.isEmpty {
        return .messages(messages.map { message in
            GFTokenizer.Message(
                role: message.role,
                content: message.content.compactMap {
                    if case .text(let text) = $0 { text } else { nil }
                }.joined())
        })
    }
    return .multimodal(messages: messages, images: images)
}

/// An image prompt's token count follows from geometry, so an oversized one can
/// be refused in milliseconds instead of after a model load and a GPU encode.
func validatePromptSize(
    tokens: Int,
    args: Args,
    stderr: FileHandle
) -> RunResult? {
    guard tokens + args.maxNew <= args.maxContext else {
        return errored(
            stderr,
            "context overflow: prompt \(tokens) + maxNew \(args.maxNew) exceeds maxContext \(args.maxContext)",
            2)
    }
    return nil
}

private func errored(_ stderr: FileHandle, _ message: String, _ code: Int32) -> RunResult {
    stderr.write(Data("error: \(message)\n".utf8))
    return RunResult(exitCode: code)
}

/// Prefetch counters stay separate from the timing footer parsed by benchmark
/// tools. Counts are per decode forward; precision is the share of reads used.
func earlyExpertReadFooter(_ stats: EarlyExpertReadStats) -> String {
    func perForward(_ total: UInt64) -> String {
        guard stats.forwards > 0 else { return "n/a" }
        return String(format: "%.2f", Double(total) / Double(stats.forwards))
    }
    let precision = stats.precision.map { String(format: "%.3f", $0) } ?? "n/a"
    return "[early-read needed/tok=\(perForward(stats.misses))"
        + " loaded-early/tok=\(perForward(stats.used))"
        + " reads/tok=\(perForward(stats.reads))"
        + " precision=\(precision)]\n"
}

func requestFailureExitCode(_ error: any Error) -> Int32 {
    let primary = requestPrimaryError(error)
    if primary is CancellationError { return 130 }
    if primary is ArgsError { return 2 }
    if primary is VisionImageError { return 3 }
    if primary is VisionPackError { return 4 }
    return 1
}
