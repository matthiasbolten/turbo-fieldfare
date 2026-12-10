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

    /// A scalar that extends an already emitted grapheme must still be
    /// emitted; the concatenated deltas equal the one-shot decode byte for byte.
    @Test(arguments: ["InklingTokenizer", "ChatMLTokenizer"])
    func graphemeExtendingScalarsAreNotLost(fixture: String) async throws {
        let folder = try #require(Bundle.module.url(forResource: fixture, withExtension: nil,
                                                    subdirectory: "Fixtures"))
        let tok = try await GFTokenizer.load(from: folder)
        for text in ["e\u{0301}x", "a\r\nb", "\u{1F1E9}\u{1F1EA}!", "ok\u{0301}\u{0302}",
                     "\u{0600}é", "\u{0600}\u{0600}€!"] {
            let ids = tok.encode(text, addBOS: false)
            var detok = GFDetokenizer(tokenizer: tok)
            var deltas: [String] = []
            for id in ids { deltas.append(detok.push(id)) }
            deltas.append(detok.flush())
            let oneShot = tok.tokenizer.decode(tokens: ids.map(Int.init), skipSpecialTokens: true)
            #expect(Array(deltas.joined().utf8) == Array(oneShot.utf8),
                    "\(fixture) \(text.unicodeScalars.map { String($0.value, radix: 16) }): deltas \(deltas)")
        }

        // Direct: the decoder output grows by scalars that merge graphemes.
        var detok = ByteLevelDetokenizer(tokenizer: tok.tokenizer)
        var out = ""
        for step in ["e", "e\u{0301}", "e\u{0301}\r", "e\u{0301}\r\n", "e\u{0301}\r\n\u{1F1E9}",
                     "e\u{0301}\r\n\u{1F1E9}\u{1F1EA}"] {
            out += detok.commitDelta(step)
        }
        #expect(Array(out.utf8) == Array("e\u{0301}\r\n\u{1F1E9}\u{1F1EA}".utf8))

        // A held replacement that forms one Character with the scalar before it.
        #expect(ByteLevelDetokenizer.withoutTrailingReplacement("a\u{0600}\u{FFFD}") == "a\u{0600}")
    }
}
