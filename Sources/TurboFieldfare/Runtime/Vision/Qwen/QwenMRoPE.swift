import Foundation

/// The rotary positions of a Qwen 3.6 prompt with images, as
/// `get_rope_index` of Transformers 5.24.1 (`Qwen3_5MoeModel`) assigns them.
///
/// Every token has a (t, h, w) position. A text token at KV index `k` has
/// `k + Δ` in all three, which makes MRoPE the plain 1D rotation there. The
/// tokens of an image with merged grid H×W starting at KV index `s` have
/// `(b, b + row, b + column)` with `b = s + Δ`. After the image the position
/// has advanced by `max(H, W)`, not by H·W, so `Δ` grows by
/// `max(H, W) − H·W` (it only ever falls).
///
/// The pinned model rotates 64 of 256 dimensions per head, 32 frequency pairs
/// with `mrope_section` [11, 11, 10], interleaved: pair `i` takes the row
/// position when `i mod 3 = 1`, the column when `i mod 3 = 2`, and the time
/// position otherwise. Those are exactly the counts of the three residues
/// over 32 pairs, so the rule needs no section table (the toy model's 4
/// pairs give [2, 1, 1] the same way).
enum QwenMRoPE {
    /// One image inside a token slice: its token range (relative to the
    /// slice) and merged grid.
    struct Image: Equatable {
        let range: Range<Int>
        let grid: VisionImageGrid
    }

    struct Positions: Equatable {
        /// Three per token, row-major: t, h, w.
        let thw: [Int]
        /// Δ after the last image that ends inside the slice, at each token
        /// boundary `0...count` (index `i` is the Δ for text starting at
        /// token `i`).
        let deltaAt: [Int]

        var count: Int { thw.count / 3 }
        var deltaAfter: Int { deltaAt[deltaAt.count - 1] }

        func position(_ token: Int) -> (t: Int, h: Int, w: Int) {
            (thw[3 * token], thw[3 * token + 1], thw[3 * token + 2])
        }
    }

    enum Failure: Error, Equatable {
        case invalidImage
        case positionOutOfRange
    }

    /// The positions of `tokenCount` tokens that start at KV index
    /// `startIndex` on a line whose current offset is `delta`. `images` must
    /// be sorted, disjoint, inside the slice, and each exactly as long as
    /// its grid.
    static func positions(tokenCount: Int, startIndex: Int, delta: Int,
                          images: [Image]) throws -> Positions {
        guard tokenCount >= 0, startIndex >= 0 else { throw Failure.positionOutOfRange }
        var thw = [Int](repeating: 0, count: 3 * tokenCount)
        var deltaAt = [Int](repeating: delta, count: tokenCount + 1)
        var current = delta
        var next = 0
        var token = 0
        func checked(_ value: Int) throws -> Int {
            guard value >= 0, value <= Int(UInt32.max) else { throw Failure.positionOutOfRange }
            return value
        }
        while token < tokenCount {
            if next < images.count, images[next].range.lowerBound == token {
                let image = images[next]
                let rows = image.grid.rows, columns = image.grid.columns
                guard rows > 0, columns > 0, image.grid.tokenCount == image.range.count,
                      image.range.upperBound <= tokenCount else {
                    throw Failure.invalidImage
                }
                let base = try checked(startIndex + token + current)
                for j in 0..<image.range.count {
                    let at = 3 * (token + j)
                    thw[at] = base
                    thw[at + 1] = try checked(base + j / columns)
                    thw[at + 2] = try checked(base + j % columns)
                    deltaAt[token + j] = current
                }
                current += max(rows, columns) - rows * columns
                token = image.range.upperBound
                deltaAt[token] = current
                next += 1
                continue
            }
            guard next >= images.count || images[next].range.lowerBound > token else {
                throw Failure.invalidImage
            }
            let p = try checked(startIndex + token + current)
            thw[3 * token] = p
            thw[3 * token + 1] = p
            thw[3 * token + 2] = p
            deltaAt[token] = current
            token += 1
            deltaAt[token] = current
        }
        guard next == images.count else { throw Failure.invalidImage }
        return Positions(thw: thw, deltaAt: deltaAt)
    }
}
