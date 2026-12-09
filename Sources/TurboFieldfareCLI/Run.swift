import Foundation
import Metal
import TurboFieldfare

private struct MessageJSON: Decodable {
    let role: String
    let content: String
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
        let tokenizer = try await GFTokenizer.load(forModelDirectory: modelURL)
        let promptIds: [Int32]
        if let rawPrompt = args.prompt {
            promptIds = tokenizer.encode(rawPrompt, addBOS: true)
        } else if let messagesFile = args.messagesFile {
            let data = try Data(contentsOf: URL(fileURLWithPath: messagesFile),
                                options: [.mappedIfSafe])
            let rows = try JSONDecoder().decode([MessageJSON].self, from: data)
            let messages = try rows.map { row -> GFTokenizer.Message in
                guard let role = GFTokenizer.Role(rawValue: row.role) else {
                    throw GFTokenizerError.invalidChatTemplate("unsupported role \(row.role)")
                }
                return GFTokenizer.Message(role: role, content: row.content)
            }
            var effort = ReasoningEffort.default
            let levels = ReasoningEffort.levelNames(for: tokenizer.dialect)
            if let value = args.reasoningEffort, !levels.isEmpty {
                guard let parsed = ReasoningEffort(parsing: value, dialect: tokenizer.dialect) else {
                    let numbers = tokenizer.dialect == .inkling ? ", or 0...0.99" : ""
                    return errored(stderr, "--reasoning-effort \(value) is not a level of this model; "
                                   + "use " + levels.joined(separator: ", ") + numbers, 2)
                }
                effort = parsed
            }
            let rendered = try tokenizer.applyChatTemplate(messages, reasoningEffort: effort)
            promptIds = tokenizer.encode(rendered, addBOS: false)
        } else {
            return errored(stderr, "one of --prompt or --messages-file is required", 2)
        }
        guard !promptIds.isEmpty else { return errored(stderr, "empty prompt", 2) }
        guard promptIds.count < args.maxContext else {
            return errored(
                stderr,
                "context overflow: prompt \(promptIds.count) reaches maxContext \(args.maxContext)",
                2)
        }
        let effectiveMaxNew = min(args.maxNew, args.maxContext - promptIds.count)
        let config = GenerationConfig(
            maxNewTokens: effectiveMaxNew,
            temperature: args.temperature,
            topK: args.topK,
            topP: args.topP,
            repetitionPenalty: args.repetitionPenalty,
            seed: args.seed,
            stopStrings: args.stops,
            extraStopTokens: [])
        let runtime = RuntimeConfiguration(
            expertCacheSlots: args.expertCacheSlots,
            rdadvisePolicy: RDAdvicePolicyMode.parse(args.rdadvise),
            forceLogitsHead: !config.isPureGreedy)

        guard MTLCreateSystemDefaultDevice() != nil else {
            return errored(stderr, "no Metal device", 1)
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
        // Runner counters accumulate over prefill and decode; the first
        // token event marks the boundary (no decode step has run yet).
        var prefillCounters: ForwardRunnerCounters?
        let stats = try await runRawCompletion(
            producer: runner,
            tokenizer: tokenizer,
            promptIds: promptIds,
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
        }
        return RunResult(exitCode: 0)
    } catch is CancellationError {
        stdout.write(Data("\n".utf8))
        return RunResult(exitCode: 130)
    } catch {
        return errored(stderr, "\(error)", 1)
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
        guard MTLCreateSystemDefaultDevice() != nil else {
            return errored(stderr, "no Metal device", 1)
        }
        // The full logits head: the fused greedy head of Gemma 4 and Qwen 3.6
        // writes only the chosen token.
        let runtime = RuntimeConfiguration(
            expertCacheSlots: args.expertCacheSlots,
            rdadvisePolicy: RDAdvicePolicyMode.parse(args.rdadvise),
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

private func errored(_ stderr: FileHandle, _ message: String, _ code: Int32) -> RunResult {
    stderr.write(Data("error: \(message)\n".utf8))
    return RunResult(exitCode: code)
}
