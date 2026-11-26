import Foundation
import Testing
@testable import TurboFieldfare

/// Byte-level BPE (ChatML/Qwen and Inkling) splits a multi-byte UTF-8
/// character across tokens. Streaming must emit the character once it is
/// complete, never a replacement character for its first byte.
@Suite("Streaming detokenizer")
struct StreamingDetokenizerTests {
    @Test(arguments: ["InklingTokenizer", "ChatMLTokenizer"])
    func splitCharactersStreamWhole(fixture: String) async throws {
        let folder = try #require(Bundle.module.url(forResource: fixture, withExtension: nil,
                                                    subdirectory: "Fixtures"))
        let tok = try await GFTokenizer.load(from: folder)
        for text in ["é", "Grüße", "a€b", "🚀!"] {
            let ids = tok.encode(text, addBOS: false)
            var detok = GFDetokenizer(tokenizer: tok)
            var deltas: [String] = []
            for id in ids { deltas.append(detok.push(id)) }
            deltas.append(detok.flush())
            #expect(deltas.joined() == text, "\(fixture) \(text): ids \(ids) deltas \(deltas)")
            #expect(!deltas.joined().contains("\u{FFFD}"))
        }
    }
}
