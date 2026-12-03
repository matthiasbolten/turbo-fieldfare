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
            let rendered = try tokenizer.applyChatTemplate(
                messages,
                reasoningEffort: args.reasoningEffort.flatMap(ReasoningEffort.init(parsing:)) ?? .default)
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
/// position, and the FP16 logits after it are appended to `logitsOut`.
private func score(args: Args, tokensFile: String, logitsOut: String,
                   stderr: FileHandle) async -> RunResult {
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
        let runtime = RuntimeConfiguration(
            expertCacheSlots: args.expertCacheSlots,
            rdadvisePolicy: RDAdvicePolicyMode.parse(args.rdadvise))
        let context = try MetalContext()
        let model = try Model.load(
            directoryURL: URL(fileURLWithPath: args.model),
            device: context.device,
            streamingMode: .pread(slotCount: runtime.expertCacheSlots),
            expertCachePolicy: runtime.modelExpertCachePolicy,
            integrityPolicy: .fullSha256)
        let runner = try makeForwardRunner(model: model, context: context,
                                           maxContext: args.maxContext,
                                           runtimeConfiguration: runtime)
        let vocab = model.config.vocabSize
        guard let logits = context.device.makeBuffer(length: vocab * 2, options: .storageModeShared) else {
            return errored(stderr, "could not allocate the logits buffer", 1)
        }
        guard FileManager.default.createFile(atPath: logitsOut, contents: nil),
              let out = FileHandle(forWritingAtPath: logitsOut) else {
            return errored(stderr, "cannot write \(logitsOut)", 1)
        }
        defer { try? out.close() }
        let start = Date()
        var path = "decode"
        if args.scorePrefill {
            guard let inkling = runner as? InklingForwardRunner else {
                return errored(stderr, "--score-prefill supports Inkling 2 Mini only", 2)
            }
            let chunk = min(runtime.prefillChunkTokens, inkling.chunkTokens)
            path = "prefill chunk=\(chunk)"
            guard let all = context.device.makeBuffer(length: ids.count * vocab * 2,
                                                      options: .storageModeShared) else {
                return errored(stderr, "could not allocate the logits buffer", 1)
            }
            try await inkling.scoreChunked(tokens: ids, startPosition: 0, chunkTokens: chunk, into: all)
            try out.write(contentsOf: Data(bytesNoCopy: all.contents(), count: ids.count * vocab * 2,
                                           deallocator: .none))
        } else {
            for (position, id) in ids.enumerated() {
                try Task.checkCancellation()
                try await runner.produce(token: id, position: position, into: logits)
                try out.write(contentsOf: Data(bytes: logits.contents(), count: vocab * 2))
            }
        }
        if !args.quiet {
            let seconds = Date().timeIntervalSince(start)
            let line = "[score path=\(path) tokens=\(ids.count) vocab=\(vocab) softcap=\(model.config.finalLogitSoftcap) "
                + "seconds=\(String(format: "%.2f", seconds))]\n"
            stderr.write(Data(line.utf8))
        }
        return RunResult(exitCode: 0)
    } catch is CancellationError {
        return RunResult(exitCode: 130)
    } catch {
        return errored(stderr, "\(error)", 1)
    }
}

private func errored(_ stderr: FileHandle, _ message: String, _ code: Int32) -> RunResult {
    stderr.write(Data("error: \(message)\n".utf8))
    return RunResult(exitCode: code)
}
