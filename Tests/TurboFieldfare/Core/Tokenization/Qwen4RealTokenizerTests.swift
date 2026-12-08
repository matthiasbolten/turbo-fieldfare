import Foundation
import Testing
@testable import TurboFieldfare

/// Opt-in checks against the real Qwen4 tokenizer. Point
/// `TURBO_FIELDFARE_QWEN4_TOKENIZER_DIR` at a folder with the pinned pack's
/// `tokenizer.json` and `tokenizer_config.json` (an installed
/// `scratch/qwen4.gturbo/tokenizer` works).
enum Qwen4RealTokenizerFolder {
    static let url: URL? = ProcessInfo.processInfo
        .environment["TURBO_FIELDFARE_QWEN4_TOKENIZER_DIR"]
        .map { URL(fileURLWithPath: $0, isDirectory: true) }
}

@Suite("Qwen4 real tokenizer", .enabled(if: Qwen4RealTokenizerFolder.url != nil))
struct Qwen4RealTokenizerTests {
    struct HashGolden: Decodable {
        struct Case: Decodable {
            let text: String
            let input_ids: [Int32]
        }
        let cases: [String: Case]
    }

    let tok: GFTokenizer

    init() async throws {
        self.tok = try await GFTokenizer.load(from: try #require(Qwen4RealTokenizerFolder.url))
            .adapted(to: .qwen4)
    }

    @Test func specialTokensResolveToTheChatMLContract() {
        #expect(tok.dialect == .qwen4)
        #expect(tok.eosID == 248_044)
        #expect(tok.endOfTurnID == 248_046)
        #expect(tok.stopTokenIDs == [248_044, 248_046])
        #expect(tok.thinkStartID == 248_068)
        #expect(tok.thinkEndID == 248_069)
        #expect(tok.toolCallStartID == 248_058)
    }

    /// The Phase 0 hash goldens hold Transformers' token ids for a rendered
    /// chat, a plain prompt and a text with `<|endoftext|>` inside.
    @Test(arguments: ["chat", "plain", "with_endoftext"])
    func encodingMatchesTheReference(_ name: String) throws {
        let url = try #require(Bundle.module.url(forResource: "ngram-hash-golden", withExtension: "json",
                                                 subdirectory: "Fixtures/Qwen4"))
        let golden = try JSONDecoder().decode(HashGolden.self, from: Data(contentsOf: url))
        let item = try #require(golden.cases[name])
        #expect(tok.encode(item.text, addBOS: false) == item.input_ids)
    }

    /// `<think>` and the tool tags are special tokens in Qwen4: plain
    /// decoding drops them, so the text stream needs no extra filtering.
    @Test func thinkAndToolTagsAreSpecial() {
        let ids = tok.encode("<think>a</think>b<tool_call>c</tool_call>", addBOS: false)
        #expect(tok.decode(ids, skipSpecialTokens: true) == "abc")
    }
}
