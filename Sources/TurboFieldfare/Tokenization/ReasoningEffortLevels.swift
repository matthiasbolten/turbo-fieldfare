import Foundation

/// The thinking levels each chat dialect offers under its own names: what
/// the app's picker lists and what the CLI accepts for the loaded model.
/// Inkling has the seven template names (and numbers in `0...0.99`), Qwen4
/// its four template levels; Gemma and ChatML do not think.
public extension ReasoningEffort {
    /// The level names `dialect` offers, lowest first; empty when it has none.
    static func levelNames(for dialect: ChatDialect) -> [String] {
        switch dialect {
        case .inkling: namedLevels.map(\.name)
        case .qwen4: Qwen4ReasoningEffort.ordered.map(\.rawValue)
        case .gemma, .chatml: []
        }
    }

    /// The template default of `dialect`, as one of its own level names.
    static func defaultLevelName(for dialect: ChatDialect) -> String? {
        switch dialect {
        case .inkling: "high"
        case .qwen4: Qwen4ReasoningEffort(.default).rawValue
        case .gemma, .chatml: nil
        }
    }

    /// One of `dialect`'s own levels: a Qwen4 level name, or an Inkling name
    /// or number. Nil for anything else, and for dialects without levels.
    init?(parsing text: String, dialect: ChatDialect) {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        switch dialect {
        case .inkling:
            self.init(parsing: trimmed)
        case .qwen4:
            guard let level = Qwen4ReasoningEffort(rawValue: trimmed) else { return nil }
            self = level.effort
        case .gemma, .chatml:
            return nil
        }
    }

    /// What the server accepts for `dialect`: its own levels, plus the
    /// shared names and numbers that OpenAI clients send, which Qwen4 maps
    /// onto its four levels (`Qwen4ReasoningEffort.init(_:)`).
    init?(parsingRequest text: String, dialect: ChatDialect) {
        if let own = ReasoningEffort(parsing: text, dialect: dialect) {
            self = own
        } else {
            self.init(parsing: text)
        }
    }
}
