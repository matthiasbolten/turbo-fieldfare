import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// Inkling 2 vision tower: each kernel against a float64 CPU reference, then
/// the whole toy tower against `Fixtures/Inkling2/toy-golden.json` (mlx-lm,
/// float32) state by state.
@Suite(.serialized) struct InklingVisionEncoderTests {
    let ctx: MetalContext
    let kernels: InklingVisionKernels

    init() throws {
        ctx = try MetalContext()
        kernels = try InklingVisionKernels(context: ctx)
    }

    // MARK: Kernels

    @Test func geluMatchesErfWithinAFewUlps() throws {
        let xs = stride(from: -12.0, through: 12.0, by: 1.0 / 512).map { Float($0) }
            + [0, -0.0, 0.927734375, -0.927734375, 0.9277344, 1e-20, -1e-20]
        let out = buffer(xs.count * 4)
        run { kernels.encodeGELU($0, input: floatBuffer(xs), output: out, count: xs.count) }
        let got = readFloat(out, xs.count)
        // Allowed: a few ulps of the result, plus a few ulps of 1 + erf scaled
        // by |x|/2 — float32 GELU loses that much to the cancellation in
        // 1 + erf(x) for x < 0, in mlx-lm as here.
        // max() drops NaN, so a non-finite output must fail on its own.
        let nonFinite = got.filter { !$0.isFinite }.count
        #expect(nonFinite == 0, "GELU produced \(nonFinite) non-finite values")
        var worst = 0.0
        for (x, g) in zip(xs, got) {
            let d = Double(x)
            let ref = 0.5 * d * (1 + erf(d / 2.0.squareRoot()))
            let allowed = 4 * 0x1p-24 * abs(ref) + 4 * 0x1p-24 * abs(d) / 2 + 1e-38
            worst = max(worst, abs(Double(g) - ref) / allowed)
        }
        #expect(worst <= 1, "worst error \(worst) of the allowed bound")
    }

    @Test func linearAccumulatesInFloat32() throws {
        let m = 70, n = 45, k = 100   // no multiple of any tile
        var rng = SeededRandom(seed: 11)
        let a = (0..<(m * k)).map { _ in bf16Round(Float.random(in: -2...2, using: &rng)) }
        let w = (0..<(n * k)).map { _ in bf16Round(Float.random(in: -1...1, using: &rng)) }
        let out = buffer(m * n * 4 + 64)
        run { kernels.encodeLinear($0, input: bf16Buffer(a), weight: (bf16Buffer(w), 0),
                                   output: out, m: m, n: n, k: k) }
        let got = readFloat(out, m * n + 16)
        for i in 0..<m { for j in 0..<n {
            var sum = 0.0, mag = 0.0
            for t in 0..<k { sum += Double(a[i * k + t]) * Double(w[j * k + t]); mag += abs(Double(a[i * k + t]) * Double(w[j * k + t])) }
            #expect(abs(Double(got[i * n + j]) - sum) <= 1e-6 * mag, "\(i),\(j)")
        } }
        #expect(got[(m * n)...].allSatisfy { $0 == 0 }, "wrote past the output")
    }

    @Test(arguments: [false, true])
    func layerNormMatchesFloat64(bf16Output: Bool) throws {
        let rows = 3, width = 200
        var rng = SeededRandom(seed: 12)
        let x = (0..<(rows * width)).map { _ in Float.random(in: -3...5, using: &rng) }
        let w = (0..<width).map { _ in bf16Round(Float.random(in: 0.5...1.5, using: &rng)) }
        let b = (0..<width).map { _ in bf16Round(Float.random(in: -0.5...0.5, using: &rng)) }
        let input = floatBuffer(x)
        let out = bf16Output ? buffer(rows * width * 2) : input   // float32 in place
        run { kernels.encodeLayerNorm($0, input: input, weight: (bf16Buffer(w), 0),
                                      bias: (bf16Buffer(b), 0), output: out,
                                      outputIsBF16: bf16Output, rows: rows, width: width,
                                      eps: 1e-5) }
        let got = bf16Output ? readBF16(out, rows * width) : readFloat(out, rows * width)
        for r in 0..<rows {
            let row = x[(r * width)..<((r + 1) * width)].map(Double.init)
            let mean = row.reduce(0, +) / Double(width)
            let variance = row.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Double(width)
            for e in 0..<width {
                let ref = (row[e] - mean) / (variance + 1e-5).squareRoot() * Double(w[e]) + Double(b[e])
                let tolerance = bf16Output ? abs(ref) * 0x1p-8 + 1e-6 : 2e-6 * max(1, abs(ref))
                #expect(abs(Double(got[r * width + e]) - ref) <= tolerance)
            }
        }
    }

    @Test func qkvBiasRoPEUsesColumnThenRowPairs() throws {
        let heads = 2, D = heads * 64, gridW = 4, merge = 2, rows = 1 + 2 * gridW
        var rng = SeededRandom(seed: 13)
        let q = (0..<(rows * D)).map { _ in Float.random(in: -1...1, using: &rng) }
        let k = (0..<(rows * D)).map { _ in Float.random(in: -1...1, using: &rng) }
        let v = (0..<(rows * D)).map { _ in Float.random(in: -1...1, using: &rng) }
        let bias = (0..<(3 * D)).map { _ in bf16Round(Float.random(in: -1...1, using: &rng)) }
        let qb = floatBuffer(q), kb = floatBuffer(k), vb = floatBuffer(v)
        let biasBuffer = bf16Buffer(bias)
        run { kernels.encodeQKVBiasRoPE($0, q: qb, k: kb, v: vb, qBias: (biasBuffer, 0),
                                        kBias: (biasBuffer, D * 2), vBias: (biasBuffer, D * 4),
                                        rows: rows, heads: heads, gridWidth: gridW,
                                        merge: merge, theta: 10_000) }
        let gq = readFloat(qb, rows * D), gk = readFloat(kb, rows * D), gv = readFloat(vb, rows * D)
        for row in 0..<rows {
            let (pr, pc) = row == 0 ? (-1, -1) : gridPosition(row - 1, gridW: gridW, merge: merge)
            for h in 0..<heads { for pair in 0..<32 {
                let position = Double(pair < 16 ? pc + 1 : pr + 1)
                let angle = position / pow(10_000, Double(2 * (pair % 16)) / 32)
                let e = h * 64 + 2 * pair, i = row * D + e
                for (input, got, b) in [(q, gq, 0), (k, gk, D)] {
                    let x0 = Double(input[i]) + Double(bias[b + e])
                    let x1 = Double(input[i + 1]) + Double(bias[b + e + 1])
                    #expect(abs(Double(got[i]) - (x0 * cos(angle) - x1 * sin(angle))) < 2e-6)
                    #expect(abs(Double(got[i + 1]) - (x1 * cos(angle) + x0 * sin(angle))) < 2e-6)
                }
                #expect(gv[i] == v[i] + bias[2 * D + e])
            } }
        }
    }

    @Test func attentionMatchesSoftmaxOverAllRows() throws {
        let rows = 77, heads = 2, D = heads * 64   // three key tiles, the last partial
        var rng = SeededRandom(seed: 14)
        let q = (0..<(rows * D)).map { _ in Float.random(in: -3...3, using: &rng) }
        let k = (0..<(rows * D)).map { _ in Float.random(in: -3...3, using: &rng) }
        let v = (0..<(rows * D)).map { _ in Float.random(in: -1...1, using: &rng) }
        let out = buffer(rows * D * 2)
        run { kernels.encodeAttention($0, q: floatBuffer(q), k: floatBuffer(k), v: floatBuffer(v),
                                      output: out, rows: rows, heads: heads) }
        let got = readBF16(out, rows * D)
        for h in 0..<heads { for i in 0..<rows {
            var scores = (0..<rows).map { j in
                (0..<64).reduce(0.0) { $0 + Double(q[i * D + h * 64 + $1]) * Double(k[j * D + h * 64 + $1]) } / 8
            }
            let top = scores.max()!
            scores = scores.map { exp($0 - top) }
            let total = scores.reduce(0, +)
            for d in 0..<64 {
                let ref = (0..<rows).reduce(0.0) { $0 + scores[$1] * Double(v[$1 * D + h * 64 + d]) } / total
                #expect(abs(Double(got[i * D + h * 64 + d]) - ref) <= abs(ref) * 0x1p-8 + 1e-5)
            }
        } }
    }

    @Test func embeddingInterpolatesThePositionTable() throws {
        // 3×2 blocks of 2×2 patches of 4 pixels; the 5×5 table is stretched
        // along one axis and squeezed along the other.
        let patch = 4, merge = 2, channels = 3, side = 5, width = 8
        let gridH = 6, gridW = 4, H = gridH * patch, W = gridW * patch
        var rng = SeededRandom(seed: 15)
        let pixels = (0..<(channels * H * W)).map { _ in Float.random(in: -1...1, using: &rng) }
        let table = (0..<(side * side * width)).map { _ in bf16Round(Float.random(in: -1...1, using: &rng)) }
        let cls = (0..<(2 * width)).map { _ in bf16Round(Float.random(in: -1...1, using: &rng)) }
        let patches = buffer(gridH * gridW * patch * patch * channels * 2)
        let initial = (0..<((gridH * gridW + 1) * width)).map { _ in Float.random(in: -1...1, using: &rng) }
        let hidden = floatBuffer(initial)
        let tableBuffer = bf16Buffer(table), clsBuffer = bf16Buffer(cls)
        run {
            kernels.encodePatchify($0, pixels: floatBuffer(pixels), patches: patches, height: H,
                                   width: W, patch: patch, merge: merge, channels: channels)
            kernels.encodeEmbedFinish($0, hidden: hidden, table: (tableBuffer, 0),
                                      cls: (clsBuffer, 0), clsPosition: (clsBuffer, width * 2),
                                      gridHeight: gridH, gridWidth: gridW, merge: merge,
                                      side: side, width: width)
        }
        let gotPatches = readBF16(patches, gridH * gridW * patch * patch * channels)
        let gotHidden = readFloat(hidden, (gridH * gridW + 1) * width)
        let patchDim = patch * patch * channels
        for i in 0..<(gridH * gridW) {
            let (r, c) = gridPosition(i, gridW: gridW, merge: merge)
            for py in 0..<patch { for px in 0..<patch { for ch in 0..<channels {
                let pixel = pixels[(ch * H + r * patch + py) * W + c * patch + px]
                #expect(gotPatches[i * patchDim + (py * patch + px) * channels + ch] == bf16Round(pixel))
            } } }
            func taps(_ index: Int, _ size: Int) -> [(Int, Double)] {
                let src = (Double(index) + 0.5) * Double(side) / Double(size) - 0.5
                return (0..<2).map { k in
                    let tap = floor(src) + Double(k)
                    return (min(max(Int(tap), 0), side - 1), max(1 - abs(src - tap), 0))
                }
            }
            for e in 0..<width {
                var position = 0.0
                for (tr, wr) in taps(r, gridH) { for (tc, wc) in taps(c, gridW) {
                    position += wr * wc * Double(table[(tr * side + tc) * width + e])
                } }
                let ref = Double(initial[(i + 1) * width + e]) + position
                #expect(abs(Double(gotHidden[(i + 1) * width + e]) - ref) < 2e-6)
            }
        }
        for e in 0..<width { #expect(gotHidden[e] == cls[e] + cls[width + e]) }
    }

    // MARK: Toy tower

    @Test func toyTowerMatchesTheGoldenInEveryState() throws {
        let golden = try ToyGolden.load()
        let encoder = try InklingVisionEncoder(context: ctx, config: golden.config)
        let weights = try HashedWeights(device: ctx.device, tensors: golden.tensors)
        for c in golden.cases {
            let (rows, cols) = (c.blocks[0], c.blocks[1])
            let block = golden.config.blockSize
            var states: [String: [Float]] = [:]
            let output = try encoder.encode(pixels: floatBuffer(c.pixels), height: rows * block,
                                            width: cols * block, weights: weights) { states[$0] = $1 }
            #expect(output.tokenCount == rows * cols)
            #expect(Set(states.keys) == Set(c.states.keys), "\(c.name)")
            for (name, ref) in c.states.sorted(by: { $0.key < $1.key }) {
                guard let got = states[name], got.count == ref.count else {
                    Issue.record("\(c.name) \(name): missing or wrong size"); continue
                }
                let d = distance(got, ref, width: name == "merger" ? golden.config.textHiddenSize
                                                                  : golden.config.hiddenSize)
                print("inkling-vision toy \(c.name) \(name): rel_rms \(d.relRMS) "
                      + "max_row_rel \(d.maxRowRel)")
                #expect(d.relRMS < 6e-3 && d.maxRowRel < 1.5e-2, "\(c.name) \(name) \(d)")
            }
        }
    }

    // MARK: Helpers

    private func run(_ body: (MTLCommandBuffer) -> Void) {
        let cb = ctx.queue.makeCommandBuffer()!
        body(cb)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.status == .completed, "\(String(describing: cb.error))")
    }

    private func buffer(_ bytes: Int) -> MTLBuffer {
        let b = ctx.device.makeBuffer(length: bytes, options: .storageModeShared)!
        memset(b.contents(), 0, bytes)
        return b
    }

    private func floatBuffer(_ values: [Float]) -> MTLBuffer {
        values.withUnsafeBytes { ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count,
                                                       options: .storageModeShared)! }
    }

    private func bf16Buffer(_ values: [Float]) -> MTLBuffer {
        let bits = values.map(bf16Bits)
        return bits.withUnsafeBytes { ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count,
                                                            options: .storageModeShared)! }
    }

    private func readFloat(_ b: MTLBuffer, _ count: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: b.contents().bindMemory(to: Float.self, capacity: count),
                                  count: count))
    }

    private func readBF16(_ b: MTLBuffer, _ count: Int) -> [Float] {
        let p = b.contents().bindMemory(to: UInt16.self, capacity: count)
        return (0..<count).map { Float(bitPattern: UInt32(p[$0]) << 16) }
    }
}

// MARK: - Shared helpers

private func bf16Bits(_ x: Float) -> UInt16 {
    let bits = x.bitPattern
    return UInt16((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16)
}

private func bf16Round(_ x: Float) -> Float { Float(bitPattern: UInt32(bf16Bits(x)) << 16) }

private func gridPosition(_ i: Int, gridW: Int, merge: Int) -> (Int, Int) {
    let blocksW = gridW / merge
    return (i / (merge * merge * blocksW) * merge + i / merge % merge,
            i / (merge * merge) % blocksW * merge + i % merge)
}

private struct Distance: CustomStringConvertible {
    let relRMS: Double
    let maxRowRel: Double
    var description: String { "rel_rms \(relRMS), max_row_rel \(maxRowRel)" }
}

private func distance(_ test: [Float], _ ref: [Float], width: Int) -> Distance {
    var diff = 0.0, norm = 0.0, worstRow = 0.0
    for row in 0..<(ref.count / width) {
        var rowDiff = 0.0, rowNorm = 0.0
        for e in (row * width)..<((row + 1) * width) {
            let d = Double(test[e]) - Double(ref[e])
            rowDiff += d * d
            rowNorm += Double(ref[e]) * Double(ref[e])
        }
        diff += rowDiff
        norm += rowNorm
        worstRow = max(worstRow, (rowDiff / max(rowNorm, 1e-300)).squareRoot())
    }
    let rms = (diff / max(norm, 1e-300)).squareRoot()
    return Distance(relRMS: rms.isFinite ? rms : .infinity,
                    maxRowRel: worstRow.isFinite ? worstRow : .infinity)
}

/// `Scripts/inkling2/vision_hash.py`: integer hash → BF16-exact values.
enum InklingHashedTensor {
    static func values(name: String, count: Int, offset: Float, scale: Float) -> [Float] {
        var seed: UInt32 = 0x811C_9DC5
        for byte in name.utf8 { seed = (seed ^ UInt32(byte)) &* 0x0100_0193 }
        return (0..<count).map { i in
            var h = seed ^ (UInt32(truncatingIfNeeded: i) &* 0x9E37_79B9)
            h ^= h >> 16; h &*= 0x85EB_CA6B; h ^= h >> 13; h &*= 0xC2B2_AE35; h ^= h >> 16
            let u = Float(h >> 8) * 0x1p-23 - 1
            return bf16Round(offset + scale * u)
        }
    }
}

private final class HashedWeights: InklingVisionWeights {
    private var buffers: [String: MTLBuffer] = [:]

    init(device: MTLDevice, tensors: [String: ToyGolden.Tensor]) throws {
        for (name, t) in tensors {
            let values = InklingHashedTensor.values(name: name, count: t.shape.reduce(1, *),
                                                    offset: t.offset, scale: t.scale)
            let sum = values.reduce(0.0) { $0 + Double($1) }
            #expect(sum == t.sum, "hash of \(name)")
            let bits = values.map(bf16Bits)
            buffers[name] = bits.withUnsafeBytes {
                device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
            }
        }
    }

    func tensor(_ name: String) throws -> (buffer: MTLBuffer, offset: Int, bytes: Int) {
        guard let b = buffers[name] else { throw InklingVisionError.missingTensor(name) }
        return (b, 0, b.length)
    }
}

private struct ToyGolden {
    struct Tensor { let shape: [Int]; let offset: Float; let scale: Float; let sum: Double }
    struct Case { let name: String; let blocks: [Int]; let pixels: [Float]; let states: [String: [Float]] }

    let config: InklingVisionConfig
    let tensors: [String: Tensor]
    let cases: [Case]

    static func load() throws -> ToyGolden {
        let dir = try #require(Bundle.module.url(forResource: "Inkling2", withExtension: nil))
        let data = try Data(contentsOf: dir.appendingPathComponent("toy-golden.json"))
        let json = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let args = try #require(json["vision_args"] as? [String: Any])
        func int(_ key: String) throws -> Int { try #require(args[key] as? Int) }
        func double(_ key: String) throws -> Double { try #require(args[key] as? Double) }
        let hidden = try int("hidden_size")
        let config = InklingVisionConfig(
            hiddenSize: hidden, numLayers: try int("num_hidden_layers"),
            numHeads: try int("num_attention_heads"), patchSize: try int("native_patch_size"),
            mergeSize: try int("adapter_merge_size"), positionGridSize: try int("posemb_grid_size"),
            intermediateSize: Int(Double(hidden) * (try double("mlp_ratio"))),
            projectionHiddenSize: try int("projection_hidden_dim"),
            textHiddenSize: try #require(json["text_hidden_size"] as? Int),
            layerNormEpsilon: Float(try double("layer_norm_eps")),
            ropeTheta: Float(try double("rope_theta")))
        var tensors: [String: Tensor] = [:]
        for (name, value) in try #require(json["tensors"] as? [String: [String: Any]]) {
            tensors[name] = Tensor(shape: try #require(value["shape"] as? [Int]),
                                   offset: Float(try #require(value["offset"] as? Double)),
                                   scale: Float(try #require(value["scale"] as? Double)),
                                   sum: try #require(value["sum"] as? Double))
        }
        func floats(_ b64: Any?) throws -> [Float] {
            let text = try #require(b64 as? String)
            let raw = try #require(Data(base64Encoded: text))
            return raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        var cases: [Case] = []
        for c in try #require(json["cases"] as? [[String: Any]]) {
            var states: [String: [Float]] = [:]
            for (name, s) in try #require(c["states"] as? [String: [String: Any]]) {
                states[name] = try floats(s["data"])
            }
            cases.append(Case(name: try #require(c["name"] as? String),
                              blocks: try #require(c["blocks"] as? [Int]),
                              pixels: try floats(c["pixel_values_chw"]), states: states))
        }
        return ToyGolden(config: config, tensors: tensors, cases: cases)
    }
}
