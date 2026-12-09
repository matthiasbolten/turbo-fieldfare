import Testing
@testable import TurboFieldfareCLICore

@Suite struct CLIArgumentsTests {
    @Test func reasoningEffortAcceptsTemplateLevels() throws {
        #expect(try Args.parse(["--model", "m", "--prompt", "hi"]).reasoningEffort == nil)
        let low = try Args.parse(["--model", "m", "--messages-file", "f.json", "--reasoning-effort", "low"])
        #expect(low.reasoningEffort == "low")
        let level = try Args.parse(["--model", "m", "--prompt", "hi", "--reasoning-effort", "0.4"])
        #expect(level.reasoningEffort == "0.4")
        let off = try Args.parse(["--model", "m", "--prompt", "hi", "--reasoning-effort", "off"])
        #expect(off.reasoningEffort == "off")
        #expect(throws: ArgsError.invalidValue(flag: "--reasoning-effort", value: "huge")) {
            try Args.parse(["--model", "m", "--prompt", "hi", "--reasoning-effort", "huge"])
        }
    }

    @Test func defaultsUseProductionGenerationValues() throws {
        let arguments = try Args.parse(["--model", "m.gturbo", "--prompt", "hi"])
        #expect(arguments.model == "m.gturbo")
        #expect(arguments.prompt == "hi")
        #expect(arguments.messagesFile == nil)
        #expect(arguments.maxNew == 1_024)
        #expect(arguments.maxContext == 4096)
        #expect(arguments.temperature == 0.2)
        #expect(arguments.topK == 64)
        #expect(arguments.topP == 0.95)
        #expect(arguments.repetitionPenalty == 1)
        #expect(arguments.seed == nil)
        #expect(arguments.stops.isEmpty)
        #expect(!arguments.quiet)
    }

    @Test func generationOptionsParseAndStopsRepeat() throws {
        let arguments = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--max-new", "32", "--max-context", "512",
            "--temperature", "0", "--top-k", "40", "--top-p", "0.95",
            "--repetition-penalty", "1.1", "--seed", "42",
            "--stop", "A", "--stop", "B", "--quiet",
        ])
        #expect(arguments.maxNew == 32)
        #expect(arguments.maxContext == 512)
        #expect(arguments.temperature == 0)
        #expect(arguments.topK == 40)
        #expect(arguments.topP == 0.95)
        #expect(arguments.repetitionPenalty == 1.1)
        #expect(arguments.seed == 42)
        #expect(arguments.stops == ["A", "B"])
        #expect(arguments.quiet)
    }

    @Test func topKZeroRequiresTopPToBeDisabled() throws {
        let disabled = try Args.parse([
            "--model", "m.gturbo", "--prompt", "hi",
            "--top-k", "0", "--top-p", "1",
        ])
        #expect(disabled.topK == nil)
        #expect(disabled.topP == 1)

        #expect(throws: ArgsError.self) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi", "--top-k", "0",
            ])
        }
    }

    @Test func topKAboveKernelLimitRejected() {
        #expect(throws: ArgsError.invalidValue(flag: "--top-k", value: "257")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi", "--top-k", "257",
            ])
        }
    }

    @Test func helpListsExactlyThePublicOptions() {
        let expected: Set<String> = [
            "--model", "--prompt", "--messages-file", "--max-new", "--max-context",
            "--temperature", "--top-k", "--top-p", "--repetition-penalty",
            "--seed", "--stop", "--quiet", "--help",
            "--rdadvise", "--expert-cache-slots", "--reasoning-effort",
            "--score-tokens", "--logits-out", "--score-prefill",
        ]
        let words = Args.usage.split { $0.isWhitespace || $0 == "(" || $0 == ")" }
        let options = Set(words.map(String.init).filter { $0.hasPrefix("--") })
        #expect(options == expected)
    }

    @Test func unsupportedSelectorsAreRejected() {
        for flag in ["--runtime-profile", "--experiment-id", "-h"] {
            #expect(throws: ArgsError.unknownFlag(flag)) {
                _ = try Args.parse(["--model", "m.gturbo", "--prompt", "hi", flag])
            }
        }
    }

    @Test func modelAndPromptAreRequired() {
        #expect(throws: ArgsError.requiredMissing("--model")) {
            _ = try Args.parse(["--prompt", "hi"])
        }
        #expect(throws: ArgsError.modeMissing) {
            _ = try Args.parse(["--model", "m.gturbo"])
        }
    }

    @Test func messagesFileSelectsChatMode() throws {
        let arguments = try Args.parse([
            "--model", "m.gturbo", "--messages-file", "chat.json",
        ])
        #expect(arguments.prompt == nil)
        #expect(arguments.messagesFile == "chat.json")
    }

    @Test func promptAndMessagesFileAreMutuallyExclusive() {
        #expect(throws: ArgsError.mutuallyExclusive("--prompt", "--messages-file")) {
            _ = try Args.parse([
                "--model", "m.gturbo", "--prompt", "hi",
                "--messages-file", "chat.json",
            ])
        }
    }

    @Test func scoringModeNeedsBothPathsAndNoPrompt() throws {
        let scoring = try Args.parse([
            "--model", "m", "--score-tokens", "ids.json", "--logits-out", "out.f16",
            "--max-context", "2048", "--expert-cache-slots", "32",
        ])
        #expect(scoring.scoreTokensFile == "ids.json")
        #expect(scoring.logitsOut == "out.f16")
        #expect(scoring.prompt == nil && scoring.messagesFile == nil)
        #expect(scoring.maxContext == 2048 && scoring.expertCacheSlots == 32)
        #expect(!scoring.scorePrefill)
        let prefill = try Args.parse([
            "--model", "m", "--score-tokens", "ids.json", "--logits-out", "out.f16", "--score-prefill",
        ])
        #expect(prefill.scorePrefill)
        #expect(throws: ArgsError.requiredMissing("--score-tokens")) {
            try Args.parse(["--model", "m", "--prompt", "hi", "--score-prefill"])
        }
        #expect(throws: ArgsError.requiredMissing("--logits-out")) {
            try Args.parse(["--model", "m", "--score-tokens", "ids.json"])
        }
        #expect(throws: ArgsError.requiredMissing("--score-tokens")) {
            try Args.parse(["--model", "m", "--prompt", "hi", "--logits-out", "out.f16"])
        }
        #expect(throws: ArgsError.mutuallyExclusive("--score-tokens", "--prompt")) {
            try Args.parse(["--model", "m", "--prompt", "hi",
                            "--score-tokens", "ids.json", "--logits-out", "out.f16"])
        }
    }
}
