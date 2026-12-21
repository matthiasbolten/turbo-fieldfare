import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// MRoPE positions and rotation for Qwen 3.6 images (phase 4 of
/// docs/QWEN36_VISION_PLAN.md) against `Fixtures/Qwen36/prompts-golden.json`:
/// `get_rope_index` of Transformers 5.24.1 for every prompt case and both
/// continuations, and the rotated query rows of `mrope_cases` for the real
/// head (256, rotary 64, [11, 11, 10]) and the toy head (32, rotary 8,
/// [2, 1, 1]). Model-free; the goldens ship with the tests.
@Suite struct QwenMRoPETests {

    struct GoldenCase {
        let name: String
        let tokenCount: Int
        let images: [QwenMRoPE.Image]
        let positions: [[Int]]  // [t, h, w] rows of length tokenCount
        let delta: Int
        let kvTokens: Int?
        let raw: [String: Any]
    }

    static func cases() throws -> [GoldenCase] {
        let golden = try QwenInstalledTokenizer.golden()
        let all = (golden["cases"] as? [[String: Any]] ?? [])
            + (golden["continuation_cases"] as? [[String: Any]] ?? [])
        return try all.map { c in
            let name = try #require(c["name"] as? String)
            let ids = try #require(c["token_ids"] as? [Int])
            let spans = try #require(c["image_spans"] as? [[Int]])
            let grids = try #require(c["image_grids_merged"] as? [[Int]])
            let images = zip(spans, grids).map {
                QwenMRoPE.Image(range: $0[0]..<$0[1],
                                grid: VisionImageGrid(rows: $1[0], columns: $1[1]))
            }
            return GoldenCase(name: name,
                              tokenCount: ids.count,
                              images: images,
                              positions: try #require(c["positions_thw"] as? [[Int]]),
                              delta: try #require(c["delta"] as? Int),
                              kvTokens: c["kv_tokens"] as? Int,
                              raw: c)
        }
    }

    private static func rows(_ p: QwenMRoPE.Positions) -> [[Int]] {
        (0..<3).map { axis in (0..<p.count).map { p.thw[3 * $0 + axis] } }
    }

    @Test func positionsMatchGetRopeIndex() throws {
        let cases = try Self.cases()
        #expect(cases.count == 12)
        for c in cases {
            let p = try QwenMRoPE.positions(tokenCount: c.tokenCount, startIndex: 0,
                                            delta: 0, images: c.images)
            #expect(Self.rows(p) == c.positions, "\(c.name)")
            #expect(p.deltaAfter == c.delta, "\(c.name)")
            // delta = max position + 1 - tokens, the reference's definition.
            #expect((c.positions.flatMap { $0 }.max() ?? -1) + 1 - c.tokenCount == c.delta)
        }
    }

    /// The same 1,024 tokens as 16×64 and as 32×32: the grid, not the count,
    /// decides the positions and Δ.
    @Test func sameCountDifferentGridDiffers() throws {
        let c = try #require(try Self.cases().first { $0.name == "same-count-different-grid" })
        #expect(c.images.map(\.range.count) == [1024, 1024])
        let p = try QwenMRoPE.positions(tokenCount: c.tokenCount, startIndex: 0,
                                        delta: 0, images: c.images)
        // 16×64 advances by 64, 32×32 by 32.
        #expect(p.deltaAt[c.images[0].range.upperBound] == 64 - 1024)
        #expect(p.deltaAfter == (64 - 1024) + (32 - 1024))
        #expect(p.deltaAfter == c.delta)
    }

    /// Both continuations: the first turn up to `kv_tokens`, then the rest on
    /// top of the KV with the Δ the first turn left, give the positions of
    /// the whole sequence.
    @Test func continuationsResumeWithTheirDelta() throws {
        let continuations = try Self.cases().filter { $0.kvTokens != nil }
        #expect(continuations.map(\.name).sorted() == ["continuation-image", "continuation-text"])
        for c in continuations {
            let kv = try #require(c.kvTokens)
            let first = try QwenMRoPE.positions(
                tokenCount: kv, startIndex: 0, delta: 0,
                images: c.images.filter { $0.range.upperBound <= kv })
            let rest = try QwenMRoPE.positions(
                tokenCount: c.tokenCount - kv, startIndex: kv, delta: first.deltaAfter,
                images: c.images.filter { $0.range.lowerBound >= kv }.map {
                    QwenMRoPE.Image(range: ($0.range.lowerBound - kv)..<($0.range.upperBound - kv),
                                    grid: $0.grid)
                })
            let joined = (0..<3).map { Self.rows(first)[$0] + Self.rows(rest)[$0] }
            #expect(joined == c.positions, "\(c.name)")
            #expect(rest.deltaAfter == c.delta, "\(c.name)")
        }
    }

    /// A slice that starts inside the prompt: image token j of an image whose
    /// first token is at KV index s rotates at (s + Δ, s + Δ + ⌊j/W⌋,
    /// s + Δ + j mod W), and Δ is signed before the conversion.
    @Test func imageRowsFollowTheGrid() throws {
        let p = try QwenMRoPE.positions(
            tokenCount: 9, startIndex: 100, delta: -7,
            images: [QwenMRoPE.Image(range: 2..<8, grid: VisionImageGrid(rows: 2, columns: 3))])
        #expect(p.position(0) == (93, 93, 93))
        #expect(p.position(1) == (94, 94, 94))
        for j in 0..<6 {
            #expect(p.position(2 + j) == (95, 95 + j / 3, 95 + j % 3))
        }
        // max(2, 3) = 3 after the image: 95 + 3.
        #expect(p.position(8) == (98, 98, 98))
        #expect(p.deltaAt == [-7, -7, -7, -7, -7, -7, -7, -7, -10, -10])
    }

    @Test func rejectsImagesThatDoNotFit() {
        let grid = VisionImageGrid(rows: 2, columns: 2)
        let cases: [[QwenMRoPE.Image]] = [
            [QwenMRoPE.Image(range: 0..<3, grid: grid)],          // count ≠ grid
            [QwenMRoPE.Image(range: 4..<8, grid: grid)],          // past the slice
            [QwenMRoPE.Image(range: 0..<4, grid: grid),
             QwenMRoPE.Image(range: 2..<6, grid: grid)],          // overlapping
            [QwenMRoPE.Image(range: 2..<6, grid: grid),
             QwenMRoPE.Image(range: 0..<4, grid: grid)],          // out of order
            [QwenMRoPE.Image(range: 0..<0, grid: VisionImageGrid(rows: 0, columns: 0))],
        ]
        for images in cases {
            #expect(throws: QwenMRoPE.Failure.self) {
                try QwenMRoPE.positions(tokenCount: 6, startIndex: 0, delta: 0, images: images)
            }
        }
        #expect(throws: QwenMRoPE.Failure.positionOutOfRange) {
            try QwenMRoPE.positions(tokenCount: 2, startIndex: 0, delta: -1, images: [])
        }
    }

    // MARK: - Rotation

    /// The rotated rows of `mrope_cases` from the prefill MRoPE kernel, fed
    /// the golden positions. The kernel works in FP16, the reference in FP32.
    @Test(arguments: ["mrope_real", "mrope_toy"])
    func kernelMatchesGoldenRotation(variant: String) throws {
        let golden = try QwenInstalledTokenizer.golden()
        let names = try #require(golden["mrope_cases"] as? [String])
        #expect(names.count == 4)
        let ctx = try MetalContext()
        let rope = try PrefillRoPE(context: ctx, mrope: true)
        let byName = Dictionary(uniqueKeysWithValues: try Self.cases().map { ($0.name, $0) })
        for name in names {
            let c = try #require(byName[name])
            let spec = try #require(c.raw[variant] as? [String: Any])
            let headDim = try #require(spec["head_dim"] as? Int)
            let rotaryDim = try #require(spec["rotary_dim"] as? Int)
            let theta = try #require(spec["rope_theta"] as? Double)
            let section = try #require(spec["mrope_section"] as? [Int])
            // The kernel's residue rule is this section.
            let pairs = rotaryDim / 2
            #expect(section == [(pairs + 2) / 3, (pairs + 1) / 3, pairs / 3], "\(name)")
            let tokens = c.tokenCount
            let q = InklingHashedTensor.values(name: "q_\(name)_\(variant == "mrope_real" ? "real" : "toy")",
                                               count: tokens * headDim, offset: 0, scale: 1)
            let expected = try Self.floats(try #require(spec["q_rotated"] as? String))
            let rows = (spec["rows"] as? [Int]) ?? Array(0..<tokens)
            #expect(expected.count == rows.count * headDim, "\(name)")

            let halves = q.map { Float16($0) }
            let data = try #require(ctx.device.makeBuffer(
                bytes: halves, length: halves.count * 2, options: .storageModeShared))
            let thw = (0..<tokens).flatMap { r in (0..<3).map { UInt32(c.positions[$0][r]) } }
            let positions = try #require(ctx.device.makeBuffer(
                bytes: thw, length: thw.count * 4, options: .storageModeShared))
            let cb = try #require(ctx.queue.makeCommandBuffer())
            try rope.encodeMRoPENeoxSubdim(commandBuffer: cb, data: data, positions: positions,
                                           queryCount: UInt32(tokens), headDim: UInt32(headDim),
                                           numHeads: 1, rotaryDim: UInt32(rotaryDim),
                                           tokenStrideElements: UInt32(headDim), theta: Float(theta))
            cb.commit()
            cb.waitUntilCompleted()
            try checkCommandBufferError(cb)
            let out = data.contents().bindMemory(to: Float16.self, capacity: halves.count)
            var worst: Float = 0
            for (i, row) in rows.enumerated() {
                for d in 0..<headDim {
                    let got = Float(out[row * headDim + d])
                    let want = expected[i * headDim + d]
                    // A NaN would compare false and slip through `max`.
                    worst = got.isFinite && want.isFinite ? max(worst, abs(got - want)) : .infinity
                    if !worst.isFinite { break }
                }
            }
            // FP16 output rounding: half an ulp is 0.00049 on [0.5, 1) and
            // measured at most 0.000488 (21.12., M3 Max), so one ulp leaves
            // room for Metal's sin and cos at angles up to ~2,000 rad.
            #expect(worst <= 0.001, "\(name) \(variant): max |Δ| \(worst)")
        }
    }

    /// Rows with three equal positions rotate bit for bit as the text
    /// kernel rotates them, so a text row is the same under either.
    @Test func textRowsMatchTheTextKernelExactly() throws {
        let ctx = try MetalContext()
        let rope = try PrefillRoPE(context: ctx, mrope: true)
        let headDim = 256, rotaryDim = 64, heads = 2, tokens = 40, start = 1_000
        let values = InklingHashedTensor.values(name: "text-rows", count: tokens * heads * headDim,
                                                offset: 0, scale: 1).map { Float16($0) }
        func run(_ encode: (MTLCommandBuffer, MTLBuffer) throws -> Void) throws -> [Float16] {
            let data = try #require(ctx.device.makeBuffer(bytes: values, length: values.count * 2,
                                                          options: .storageModeShared))
            let cb = try #require(ctx.queue.makeCommandBuffer())
            try encode(cb, data)
            cb.commit()
            cb.waitUntilCompleted()
            try checkCommandBufferError(cb)
            return Array(UnsafeBufferPointer(
                start: data.contents().bindMemory(to: Float16.self, capacity: values.count),
                count: values.count))
        }
        let text = try run { cb, data in
            rope.encodeNeoxSubdim(commandBuffer: cb, data: data, startPosition: UInt32(start),
                                  queryCount: UInt32(tokens), headDim: UInt32(headDim),
                                  numHeads: UInt32(heads), rotaryDim: UInt32(rotaryDim),
                                  tokenStrideElements: UInt32(heads * headDim), theta: 10_000_000)
        }
        let thw = (0..<tokens).flatMap { r in [UInt32](repeating: UInt32(start + r), count: 3) }
        let positions = try #require(ctx.device.makeBuffer(bytes: thw, length: thw.count * 4,
                                                           options: .storageModeShared))
        let mrope = try run { cb, data in
            try rope.encodeMRoPENeoxSubdim(commandBuffer: cb, data: data, positions: positions,
                                       queryCount: UInt32(tokens), headDim: UInt32(headDim),
                                       numHeads: UInt32(heads), rotaryDim: UInt32(rotaryDim),
                                       tokenStrideElements: UInt32(heads * headDim),
                                       theta: 10_000_000)
        }
        #expect(text.map(\.bitPattern) == mrope.map(\.bitPattern))
        #expect(text.map(\.bitPattern) != values.map(\.bitPattern))
    }

    /// Without `mrope: true` the pipeline is not built, and asking for the
    /// rotation throws instead of leaving the rows unrotated.
    @Test func mropeWithoutItsPipelineThrows() throws {
        let ctx = try MetalContext()
        let rope = try PrefillRoPE(context: ctx)
        let data = try #require(ctx.device.makeBuffer(length: 64 * 2, options: .storageModeShared))
        let positions = try #require(ctx.device.makeBuffer(length: 12, options: .storageModeShared))
        let cb = try #require(ctx.queue.makeCommandBuffer())
        #expect(throws: MetalError.self) {
            try rope.encodeMRoPENeoxSubdim(commandBuffer: cb, data: data, positions: positions,
                                           queryCount: 1, headDim: 64, numHeads: 1, rotaryDim: 16,
                                           tokenStrideElements: 64, theta: 100)
        }
    }

    /// FP32 feature rows into an FP16 block: rounded to nearest (as
    /// `Float16(_:)` rounds), clamped to ±65,504, read and written at byte
    /// offsets, and nothing outside the target rows touched.
    @Test func floatRowsBecomeHalfRows() throws {
        let ctx = try MetalContext()
        let copy = try PrefillFloatRowsToHalf(context: ctx)
        let width = 8
        var source = InklingHashedTensor.values(name: "rows", count: 3 * width, offset: 0, scale: 4)
        source[width + 1] = 70_000
        source[width + 2] = -1e9
        source[width + 3] = 65_519      // rounds down to 65,504 in FP16
        source[2 * width + 4] = 0.1     // not exact in FP16
        let src = try #require(ctx.device.makeBuffer(bytes: source, length: source.count * 4,
                                                     options: .storageModeShared))
        let sentinel = Float16(-7.5)
        let target = [Float16](repeating: sentinel, count: 5 * width)
        let dst = try #require(ctx.device.makeBuffer(bytes: target, length: target.count * 2,
                                                     options: .storageModeShared))
        let cb = try #require(ctx.queue.makeCommandBuffer())
        // Source rows 1 and 2 into target rows 2 and 3.
        try copy.encode(commandBuffer: cb, source: src, sourceOffset: width * 4,
                        target: dst, targetOffset: 2 * width * 2, count: 2 * width)
        cb.commit()
        cb.waitUntilCompleted()
        try checkCommandBufferError(cb)
        let out = Array(UnsafeBufferPointer(start: dst.contents().bindMemory(to: Float16.self,
                                                                             capacity: target.count),
                                            count: target.count))
        for row in [0, 1, 4] {
            #expect(out[(row * width)..<((row + 1) * width)].allSatisfy { $0 == sentinel }, "row \(row)")
        }
        for i in 0..<(2 * width) {
            let expected = Float16(min(max(source[width + i], -65_504), 65_504))
            #expect(out[2 * width + i].bitPattern == expected.bitPattern, "element \(i)")
        }
        #expect(out[2 * width + 1] == 65_504)
        #expect(out[2 * width + 2] == -65_504)
        #expect(out[2 * width + 3] == 65_504)
        let finite = out.allSatisfy { $0.isFinite }
        #expect(finite)
    }

    static func floats(_ base64: String) throws -> [Float] {
        let data = try #require(Data(base64Encoded: base64))
        return data.withUnsafeBytes { raw in
            (0..<(data.count / 4)).map {
                Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 4 * $0,
                                                                         as: UInt32.self)))
            }
        }
    }
}
