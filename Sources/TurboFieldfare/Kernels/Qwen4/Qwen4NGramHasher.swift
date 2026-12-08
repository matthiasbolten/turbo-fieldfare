import Foundation

/// Rows of the Qwen4 PLE n-gram tables per token, as Transformers'
/// `Qwen4MoeTextNGramEmbedding` hashes them (`Scripts/qwen4/ngram_hash.py`).
/// It keeps the two previous tokens, so decode feeds one token at a time and
/// prefill a chunk; `reset()` starts a new sequence.
///
/// For n-gram order n the mix is `t0 * m0 ^ t1 * m1 ^ ... ^ t(n-1) * m(n-1)`
/// with signed 64-bit wraparound, where `t_s` is the token `s` steps back. A
/// missing token, or one with an EOS strictly between it and the current
/// token, counts as EOS. Tables of 2-grams come first; each row is the mix
/// modulo the table's size, non-negative.
struct Qwen4NGramHasher {
    let multipliers: [Int64]
    let tableSizes: [Int64]
    let eos: Int32
    let tablesPerOrder: Int

    private var previous: Int32
    private var beforePrevious: Int32

    init(multipliers: [Int64], tableSizes: [Int], eos: Int32) {
        precondition(multipliers.count == 3, "Qwen4 PLE hashes 2- and 3-grams")
        precondition(!tableSizes.isEmpty && tableSizes.count % (multipliers.count - 1) == 0)
        self.multipliers = multipliers
        self.tableSizes = tableSizes.map(Int64.init)
        self.eos = eos
        self.tablesPerOrder = tableSizes.count / (multipliers.count - 1)
        previous = eos
        beforePrevious = eos
    }

    var tableCount: Int { tableSizes.count }

    mutating func reset() {
        previous = eos
        beforePrevious = eos
    }

    /// Table rows of `token` given the tokens fed before; then remembers it.
    mutating func rows(for token: Int32) -> [Int64] {
        var out = [Int64]()
        out.reserveCapacity(tableCount)
        append(token, into: &out)
        return out
    }

    /// Rows for consecutive tokens, `[tokens.count * tableCount]` row-major.
    mutating func rows(for tokens: [Int32]) -> [Int64] {
        var out = [Int64]()
        out.reserveCapacity(tokens.count * tableCount)
        for token in tokens { append(token, into: &out) }
        return out
    }

    private mutating func append(_ token: Int32, into out: inout [Int64]) {
        let back2 = previous == eos ? eos : beforePrevious
        let context = [token, previous, back2]
        var mixed = Int64(context[0]) &* multipliers[0]
        for n in 2...multipliers.count {
            mixed ^= Int64(context[n - 1]) &* multipliers[n - 1]
            let first = (n - 2) * tablesPerOrder
            for table in first..<(first + tablesPerOrder) {
                let size = tableSizes[table]
                let r = mixed % size
                out.append(r < 0 ? r + size : r)
            }
        }
        beforePrevious = previous
        previous = token
    }
}
