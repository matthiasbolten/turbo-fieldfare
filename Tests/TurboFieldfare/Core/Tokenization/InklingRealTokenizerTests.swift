import Foundation
import Testing
@testable import TurboFieldfare

/// Opt-in checks against the real Inkling 2 tokenizer. Point
/// `TURBO_FIELDFARE_INKLING_TOKENIZER_DIR` at a folder with the pinned
/// checkpoint's `tokenizer.json` and `tokenizer_config.json` (an installed
/// `scratch/inkling2.gturbo/tokenizer` works).
enum InklingRealTokenizerFolder {
    static let url: URL? = ProcessInfo.processInfo
        .environment["TURBO_FIELDFARE_INKLING_TOKENIZER_DIR"]
        .map { URL(fileURLWithPath: $0, isDirectory: true) }
}

@Suite("Inkling real tokenizer", .enabled(if: InklingRealTokenizerFolder.url != nil))
struct InklingRealTokenizerTests {
    static var folder: URL? { InklingRealTokenizerFolder.url }

    static let corpus: [String] = [
        "The capital of France is Paris.",
        "Ünïcödé: Grüße aus München, straße & Größe!",
        "func add(_ a: Int, _ b: Int) -> Int { return a + b } // 1234567",
        "日本語のテキストと한국어 텍스트, 中文。",
        "Emoji 👩🏽‍💻🚀 and   multiple   spaces\n\n\tTabs\r\nCRLF",
        "I'm sure they'll say we've done it; don't you think?",
        "<html><body class=\"x\">&nbsp;</body></html>",
        "3.14159 2,718 1e-9 0x1F 100000000",
    ]

    let tok: GFTokenizer

    init() async throws {
        self.tok = try await GFTokenizer.load(from: try #require(Self.folder))
    }

    @Test("Special tokens resolve to the Inkling contract")
    func specialTokens() throws {
        #expect(tok.dialect == .inkling)
        let marks = try #require(tok.inklingTokens)
        #expect(marks.endSampling == 200_006)
        #expect(marks.messageModel == 200_001)
        #expect(marks.contentInvokeToolJSON == 200_049)
        #expect(tok.encode("<|message_user|><|content_text|>", addBOS: false) == [200_000, 200_004])
    }

    @Test("Text round-trips through encode and decode")
    func roundTrip() {
        for text in Self.corpus {
            #expect(tok.decode(tok.encode(text, addBOS: false), skipSpecialTokens: false) == text)
        }
    }

    /// The pinned tokenizer sets `ignore_merges`: a pre-token that is itself
    /// a vocabulary entry encodes to that one token. swift-transformers
    /// always applies the merges; this counts where that diverges.
    @Test("Whole-vocabulary pre-tokens encode to one token")
    func ignoreMergesDivergence() throws {
        let config = try JSONSerialization.jsonObject(with: Data(contentsOf:
            try #require(Self.folder).appendingPathComponent("tokenizer.json"))) as! [String: Any]
        let pre = (config["pre_tokenizer"] as! [String: Any])["pretokenizers"] as! [[String: Any]]
        let pattern = ((pre[0]["pattern"] as! [String: Any])["Regex"] as! String)
        let regex = try NSRegularExpression(pattern: pattern)
        let byteMap = Self.byteLevelAlphabet()

        // The repository's own docs add a few thousand mixed prose/code pieces.
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let documents = ["README.md", "docs/SYSTEM_DESIGN.md", "docs/INKLING2_PLAN.md"].compactMap {
            try? String(contentsOf: root.appendingPathComponent($0), encoding: .utf8)
        }
        #expect(documents.count == 3)

        var checked = 0
        var divergent: [String] = []
        for text in Self.corpus + documents {
            let ns = text as NSString
            for match in regex.matches(in: text, range: NSRange(location: 0, length: ns.length)) {
                let piece = ns.substring(with: match.range)
                let mapped = String(String.UnicodeScalarView(piece.utf8.map { byteMap[Int($0)] }))
                guard let whole = tok.tokenizer.convertTokenToId(mapped),
                      tok.tokenizer.convertIdToToken(whole) == mapped else { continue }
                checked += 1
                if tok.encode(piece, addBOS: false) != [Int32(whole)] { divergent.append(piece) }
            }
        }
        #expect(checked > 0)
        #expect(divergent.isEmpty, "pre-tokens split despite a whole-token entry: \(divergent)")
    }

    /// GPT-2 byte-level alphabet: printable bytes map to themselves, the rest
    /// to U+0100 onwards.
    static func byteLevelAlphabet() -> [Unicode.Scalar] {
        var printable = Array(33...126) + Array(161...172) + Array(174...255)
        var scalars = printable
        var next = 256
        for byte in 0..<256 where !printable.contains(byte) {
            printable.append(byte)
            scalars.append(next)
            next += 1
        }
        var map = [Unicode.Scalar](repeating: " ", count: 256)
        for (byte, scalar) in zip(printable, scalars) { map[byte] = Unicode.Scalar(scalar)! }
        return map
    }
}
