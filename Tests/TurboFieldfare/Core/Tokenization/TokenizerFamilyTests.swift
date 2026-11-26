import Foundation
import Testing
@testable import TurboFieldfare

/// A model directory's tokenizer must belong to the model family: no silent
/// Gemma fallback for other families, no tokenizer of another dialect.
@Suite struct TokenizerFamilyTests {
    @Test func inklingModelTokenizerMustMatchItsFamily() async throws {
        let toy = try InklingToy.build()
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let sidecar = toy.model.appendingPathComponent("tokenizer", isDirectory: true)
        try? FileManager.default.removeItem(at: sidecar)

        await #expect {
            _ = try await GFTokenizer.load(forModelDirectory: toy.model, environment: [:])
        } throws: { error in
            if case GFTokenizerError.missingTokenizer(family: "inkling2") = error { return true }
            return false
        }

        try install(fixture: "ChatMLTokenizer", at: sidecar)
        await #expect {
            _ = try await GFTokenizer.load(forModelDirectory: toy.model, environment: [:])
        } throws: { error in
            if case GFTokenizerError.dialectMismatch(family: "inkling2", dialect: "chatml") = error { return true }
            return false
        }

        // Tokenizers are cached per folder, so the matching case uses its own install.
        let other = try InklingToy.build()
        defer { try? FileManager.default.removeItem(at: other.root) }
        let otherSidecar = other.model.appendingPathComponent("tokenizer", isDirectory: true)
        try? FileManager.default.removeItem(at: otherSidecar)
        try install(fixture: "InklingTokenizer", at: otherSidecar)
        let tokenizer = try await GFTokenizer.load(forModelDirectory: other.model, environment: [:])
        #expect(tokenizer.dialect == .inkling)
    }

    @Test func familiesMapToTheirDialects() {
        #expect(GFTokenizer.dialect(of: .gemma4) == .gemma)
        #expect(GFTokenizer.dialect(of: .qwen36) == .chatml)
        #expect(GFTokenizer.dialect(of: .inkling2) == .inkling)
    }

    private func install(fixture: String, at destination: URL) throws {
        let source = try #require(Bundle.module.url(forResource: fixture, withExtension: nil,
                                                    subdirectory: "Fixtures"))
        try FileManager.default.copyItem(at: source, to: destination)
    }
}
