import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// GPU kernels of `inkling.metal` against straight-line CPU references of
/// the mlx-lm Inkling 2 math. FP8/FP4 values are decoded here from their bit
/// fields (not MLX's half reinterpretation), so the two decoders cross-check.
@Suite(.serialized) struct InklingKernelTests {
    let ctx: MetalContext
    let kernels: InklingKernels

    init() throws {
        ctx = try MetalContext()
        kernels = try InklingKernels(context: ctx)
    }

    // MARK: - Routed experts

    @Test(arguments: [ExpertQuantFormat.Mode.nvfp4, .mxfp8])
    func expertGateUpAndDown(mode: ExpertQuantFormat.Mode) throws {
        let d = 128, f = 64, slots = 3
        var rng = SeededRandom(seed: mode == .nvfp4 ? 11 : 12)
        let nvfp4 = mode == .nvfp4
        let format = nvfp4
            ? ExpertQuantFormat(mode: .nvfp4, bits: 4, groupSize: 16)
            : ExpertQuantFormat(mode: .mxfp8, bits: 8, groupSize: 32)

        // Blob layout as the installer writes it: 64-byte aligned sub-tensors.
        func bytes(rows: Int, cols: Int) -> (weights: Int, scales: Int) {
            nvfp4 ? (rows * cols / 2, rows * cols / 16) : (rows * cols, rows * cols / 32)
        }
        let gu = bytes(rows: 2 * f, cols: d), dn = bytes(rows: d, cols: f)
        var cursor = 0
        func place(_ size: Int) -> Int { let at = cursor; cursor = (cursor + size + 63) / 64 * 64; return at }
        let offsets = InklingExpertOffsets(
            gateUpWeights: UInt32(place(gu.weights)), gateUpScales: UInt32(place(gu.scales)),
            gateUpGlobalScale: UInt32(place(4)),
            downWeights: UInt32(place(dn.weights)), downScales: UInt32(place(dn.scales)),
            downGlobalScale: UInt32(place(4)))
        let blobSize = cursor

        var blobs: [[UInt8]] = []
        var buffers: [(buffer: MTLBuffer, offset: Int)] = []
        for _ in 0..<slots {
            var blob = [UInt8](repeating: 0, count: blobSize)
            func fill(_ at: UInt32, _ count: Int, _ make: () -> UInt8) {
                for i in 0..<count { blob[Int(at) + i] = make() }
            }
            if nvfp4 {
                fill(offsets.gateUpWeights, gu.weights) { rng.byte() }
                fill(offsets.downWeights, dn.weights) { rng.byte() }
                // E4M3 scales around 0.02 ... 1 (exponent field 2 ... 7).
                fill(offsets.gateUpScales, gu.scales) { UInt8.random(in: 0x10...0x3F, using: &rng) }
                fill(offsets.downScales, dn.scales) { UInt8.random(in: 0x10...0x3F, using: &rng) }
            } else {
                // E4M3 weights without the NaN codes; E8M0 scales near 2^-6 ... 2^0.
                fill(offsets.gateUpWeights, gu.weights) { rng.byte() & 0xF7 }
                fill(offsets.downWeights, dn.weights) { rng.byte() & 0xF7 }
                fill(offsets.gateUpScales, gu.scales) { UInt8.random(in: 121...127, using: &rng) }
                fill(offsets.downScales, dn.scales) { UInt8.random(in: 121...127, using: &rng) }
            }
            for at in [offsets.gateUpGlobalScale, offsets.downGlobalScale] {
                let g = Float.random(in: 200...3000, using: &rng)
                withUnsafeBytes(of: g) { for (i, b) in $0.enumerated() { blob[Int(at) + i] = b } }
            }
            blobs.append(blob)
            // Blobs sit at a nonzero offset inside a larger buffer.
            let buffer = try #require(ctx.device.makeBuffer(length: blobSize + 16_384,
                                                             options: .storageModeShared))
            buffer.contents().advanced(by: 16_384).copyMemory(from: blob, byteCount: blobSize)
            buffers.append((buffer, 16_384))
        }

        let x = (0..<d).map { _ in Float.random(in: -1...1, using: &rng) }.map(halfRound)
        let weights = (0..<slots).map { _ in Float.random(in: 0.1...2, using: &rng) }
        let xBuf = halfBuffer(x)
        let acts = try #require(ctx.device.makeBuffer(length: slots * f * 2, options: .storageModeShared))
        let wBuf = floatBuffer(weights)
        let out = try #require(ctx.device.makeBuffer(length: d * 4, options: .storageModeShared))

        run { cb in
            kernels.encodeExpertGateUp(commandBuffer: cb, format: format, slots: buffers,
                                       offsets: offsets, x: xBuf, acts: acts, d: d, f: f,
                                       gateSoftcap: 4, upSoftcap: 25)
            kernels.encodeExpertDown(commandBuffer: cb, format: format, slots: buffers,
                                     offsets: offsets, acts: acts, weights: wBuf, out: out,
                                     d: d, f: f)
        }

        // CPU reference.
        func row(_ blob: [UInt8], w: UInt32, s: UInt32, g: UInt32, r: Int, n: Int, input: [Float]) -> Float {
            var acc: Float = 0
            if nvfp4 {
                for c in 0..<(n / 16) {
                    var dot: Float = 0
                    for i in 0..<16 {
                        let byte = blob[Int(w) + r * n / 2 + c * 8 + i / 2]
                        let nibble = i % 2 == 0 ? byte & 0x0F : byte >> 4
                        dot += Self.e2m1(nibble) * input[c * 16 + i]
                    }
                    acc += Self.e4m3(blob[Int(s) + r * n / 16 + c]) * dot
                }
                let global = blob.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: Int(g), as: Float.self) }
                return acc * global / (448 * 6)
            }
            for c in 0..<(n / 32) {
                var dot: Float = 0
                for i in 0..<32 { dot += Self.e4m3(blob[Int(w) + r * n + c * 32 + i]) * input[c * 32 + i] }
                acc += Self.e8m0(blob[Int(s) + r * n / 32 + c]) * dot
            }
            return acc
        }
        var expectedActs: [[Float]] = []
        for slot in 0..<slots {
            expectedActs.append((0..<f).map { j in
                let g = row(blobs[slot], w: offsets.gateUpWeights, s: offsets.gateUpScales,
                            g: offsets.gateUpGlobalScale, r: 2 * j, n: d, input: x)
                let u = row(blobs[slot], w: offsets.gateUpWeights, s: offsets.gateUpScales,
                            g: offsets.gateUpGlobalScale, r: 2 * j + 1, n: d, input: x)
                return halfRound(tanhf(g / 4) * 4 * (1 / (1 + expf(-g))) * tanhf(u / 25) * 25)
            })
        }
        let gotActs = readHalf(acts, count: slots * f)
        for slot in 0..<slots {
            expectClose(Array(gotActs[(slot * f)..<((slot + 1) * f)]), expectedActs[slot],
                        rel: 2e-3, abs: 2e-3)
        }
        let expectedOut = (0..<d).map { r in
            (0..<slots).reduce(Float(0)) { sum, slot in
                sum + weights[slot] * row(blobs[slot], w: offsets.downWeights, s: offsets.downScales,
                                          g: offsets.downGlobalScale, r: r, n: f,
                                          input: Array(gotActs[(slot * f)..<((slot + 1) * f)]))
            }
        }
        expectClose(readFloat(out, count: d), expectedOut, rel: 1e-4, abs: 1e-4)
    }

    // MARK: - Router

    @Test func routerSelectsTopKBySigmoidPlusBias() throws {
        let e = 40, d = 64, k = 8
        var rng = SeededRandom(seed: 21)
        let w = (0..<(e * d)).map { _ in Float.random(in: -0.3...0.3, using: &rng) }
        let bias = (0..<e).map { _ in Float.random(in: -0.2...0.2, using: &rng) }
        let x = (0..<d).map { _ in Float.random(in: -1...1, using: &rng) }.map(halfRound)
        let logits = try #require(ctx.device.makeBuffer(length: e * 4, options: .storageModeShared))
        let indices = try #require(ctx.device.makeBuffer(length: k * 4, options: .storageModeShared))
        let weights = try #require(ctx.device.makeBuffer(length: k * 4, options: .storageModeShared))
        run { cb in
            kernels.encodeRouter(commandBuffer: cb, w: floatBuffer(w), wOffset: 0,
                                 bias: floatBuffer(bias), biasOffset: 0, x: halfBuffer(x),
                                 logits: logits, indices: indices, weights: weights,
                                 experts: e, d: d, topK: k, routeScale: 8)
        }
        let scores = (0..<e).map { i in
            1 / (1 + expf(-(0..<d).reduce(Float(0)) { $0 + w[i * d + $1] * x[$1] }))
        }
        let order = (0..<e).sorted { a, b in
            let sa = scores[a] + bias[a], sb = scores[b] + bias[b]
            return sa != sb ? sa > sb : a < b
        }
        let top = Array(order.prefix(k))
        let total = top.reduce(Float(0)) { $0 + scores[$1] }
        let got = indices.contents().bindMemory(to: UInt32.self, capacity: k)
        #expect((0..<k).map { Int(got[$0]) } == top)
        expectClose(readFloat(weights, count: k), top.map { scores[$0] / total * 8 },
                    rel: 1e-5, abs: 1e-6)
    }

    // MARK: - Norms, clipping, KV store

    @Test func rmsNorms() throws {
        let d = 200
        var rng = SeededRandom(seed: 31)
        let x = (0..<(2 * d)).map { _ in Float.random(in: -3...3, using: &rng) }
        let gamma = (0..<d).map { _ in Float.random(in: 0.5...1.5, using: &rng) }.map(bf16Round)
        let toHalf = try #require(ctx.device.makeBuffer(length: 2 * d * 2, options: .storageModeShared))
        let toFloat = try #require(ctx.device.makeBuffer(length: 2 * d * 4, options: .storageModeShared))
        let xBuf = floatBuffer(x)
        run { cb in
            kernels.encodeRMSNormToHalf(commandBuffer: cb, x: xBuf, gamma: (bf16Buffer(gamma), 0),
                                        out: toHalf, d: d, rows: 2, eps: 1e-6)
            kernels.encodeRMSNorm(commandBuffer: cb, x: xBuf, out: toFloat, d: d, rows: 2, eps: 1e-6)
        }
        var weighted: [Float] = [], plain: [Float] = []
        for r in 0..<2 {
            let rowValues = Array(x[(r * d)..<((r + 1) * d)])
            let inv = 1 / sqrtf(rowValues.reduce(0) { $0 + $1 * $1 } / Float(d) + 1e-6)
            plain += rowValues.map { $0 * inv }
            weighted += zip(rowValues, gamma).map { $0 * inv * $1 }
        }
        expectClose(readHalf(toHalf, count: 2 * d), weighted, rel: 2e-3, abs: 1e-3)
        expectClose(readFloat(toFloat, count: 2 * d), plain, rel: 1e-5, abs: 1e-6)
    }

    @Test(arguments: [Float(0.5), 1000])
    func l2ClipWithScaleAndTau(threshold: Float) throws {
        let heads = 3, dim = 96
        var rng = SeededRandom(seed: 41)
        let x = (0..<(heads * dim)).map { _ in Float.random(in: -1...1, using: &rng) }.map(halfRound)
        let scale = (0..<(heads * dim)).map { _ in Float.random(in: 0.5...2, using: &rng) }.map(bf16Round)
        let out = try #require(ctx.device.makeBuffer(length: heads * dim * 4, options: .storageModeShared))
        run { cb in
            kernels.encodeL2Clip(commandBuffer: cb, x: halfBuffer(x), scale: (bf16Buffer(scale), 0),
                                 out: out, heads: heads, dim: dim, threshold: threshold, taus: [1.25])
        }
        var expected: [Float] = []
        for h in 0..<heads {
            let v = (0..<dim).map { x[h * dim + $0] * scale[h * dim + $0] }
            let norm = sqrtf(v.reduce(0) { $0 + $1 * $1 })
            let factor = min(threshold / (norm + 1e-6), 1) * 1.25
            expected += v.map { $0 * factor }
        }
        expectClose(readFloat(out, count: heads * dim), expected, rel: 1e-5, abs: 1e-6)
    }

    @Test func kvStoreClipsKeysAndNormalizesValues() throws {
        let heads = 2, dim = 64, capacity = 5, slot = 3
        var rng = SeededRandom(seed: 51)
        let k = (0..<(heads * dim)).map { _ in Float.random(in: -4...4, using: &rng) }
        let v = (0..<(heads * dim)).map { _ in Float.random(in: -4...4, using: &rng) }
        let kc = try #require(ctx.device.makeBuffer(length: heads * capacity * dim * 2, options: .storageModeShared))
        let vc = try #require(ctx.device.makeBuffer(length: heads * capacity * dim * 2, options: .storageModeShared))
        run { cb in
            kernels.encodeKVStore(commandBuffer: cb, k: floatBuffer(k), v: floatBuffer(v),
                                  kCache: kc, vCache: vc, kvHeads: heads, dim: dim,
                                  capacity: capacity, p0: slot, threshold: 10, eps: 1e-6)
        }
        let kAll = readHalf(kc, count: heads * capacity * dim)
        let vAll = readHalf(vc, count: heads * capacity * dim)
        for h in 0..<heads {
            let kh = Array(k[(h * dim)..<((h + 1) * dim)]), vh = Array(v[(h * dim)..<((h + 1) * dim)])
            let kf = min(10 / (sqrtf(kh.reduce(0) { $0 + $1 * $1 }) + 1e-6), 1)
            let vf = 1 / sqrtf(vh.reduce(0) { $0 + $1 * $1 } / Float(dim) + 1e-6)
            let base = (h * capacity + slot) * dim
            expectClose(Array(kAll[base..<(base + dim)]), kh.map { $0 * kf }, rel: 2e-3, abs: 1e-3)
            expectClose(Array(vAll[base..<(base + dim)]), vh.map { $0 * vf }, rel: 2e-3, abs: 1e-3)
        }
    }

    // MARK: - Short convolutions

    @Test(arguments: [false, true])
    func staticShortConvOverSteps(floatInput: Bool) throws {
        let c = 48, k = 4, steps = 6
        var rng = SeededRandom(seed: floatInput ? 62 : 61)
        let w = (0..<(c * k)).map { _ in Float.random(in: -1...1, using: &rng) }.map(bf16Round)
        let wBuf = bf16Buffer(w)
        let state = floatBuffer([Float](repeating: 0, count: (k - 1) * c))
        let out = try #require(ctx.device.makeBuffer(length: c * 4, options: .storageModeShared))
        var history = [[Float]](repeating: [Float](repeating: 0, count: c), count: k - 1)
        for _ in 0..<steps {
            var x = (0..<c).map { _ in Float.random(in: -2...2, using: &rng) }
            if !floatInput { x = x.map(halfRound) }
            let xBuf = floatInput ? floatBuffer(x) : halfBuffer(x)
            run { cb in
                kernels.encodeShortConvStatic(commandBuffer: cb, x: xBuf, inputIsFloat: floatInput,
                                              w: wBuf, wOffset: 0, state: state, out: out,
                                              channels: c, kernel: k)
            }
            let window = history + [x]
            let expected = (0..<c).map { ch in
                ((0..<k).reduce(Float(0)) { $0 + w[ch * k + $1] * window[$1][ch] } + x[ch]) / sqrtf(Float(k + 1))
            }
            expectClose(readFloat(out, count: c), expected, rel: 1e-5, abs: 1e-5)
            history = Array(window.dropFirst())
        }
    }

    @Test func dynamicShortConvOverSteps() throws {
        let c = 64, k = 4, heads = 2, steps = 5
        var rng = SeededRandom(seed: 71)
        let staticW = (0..<(k * c)).map { _ in Float.random(in: -1...1, using: &rng) }.map(bf16Round)
        let sBuf = bf16Buffer(staticW)
        let state = floatBuffer([Float](repeating: 0, count: (k - 1) * c))
        let out = try #require(ctx.device.makeBuffer(length: c * 4, options: .storageModeShared))
        var history = [[Float]](repeating: [Float](repeating: 0, count: c), count: k - 1)
        for _ in 0..<steps {
            let x = (0..<c).map { _ in Float.random(in: -2...2, using: &rng) }.map(halfRound)
            let dyn = (0..<(heads * k)).map { _ in Float.random(in: -0.5...0.5, using: &rng) }.map(halfRound)
            run { cb in
                kernels.encodeShortConvDynamic(commandBuffer: cb, x: halfBuffer(x),
                                               staticW: sBuf, staticWOffset: 0, dyn: halfBuffer(dyn),
                                               state: state, out: out, channels: c, kernel: k, heads: heads)
            }
            let window = history + [x]   // oldest ... current
            let expected = (0..<c).map { ch -> Float in
                let h = ch / (c / heads)
                let conv = (0..<k).reduce(Float(0)) { acc, lag in
                    acc + (staticW[lag * c + ch] + dyn[h * k + lag]) * window[k - 1 - lag][ch]
                }
                return (conv + x[ch]) / sqrtf(Float(2 * k + 1))
            }
            expectClose(readFloat(out, count: c), expected, rel: 1e-5, abs: 1e-5)
            history = Array(window.dropFirst())
        }
    }

    // MARK: - Depth attention and message gate

    @Test func depthAttentionOverSources() throws {
        let n = 4, q = 3, d = 96
        var rng = SeededRandom(seed: 81)
        let sources = (0..<(n * d)).map { _ in Float.random(in: -2...2, using: &rng) }
        let queries = (0..<(q * d)).map { _ in Float.random(in: -1...1, using: &rng) }
        let out = try #require(ctx.device.makeBuffer(length: q * d * 4, options: .storageModeShared))
        run { cb in
            kernels.encodeDepthAttention(commandBuffer: cb, sources: floatBuffer(sources), count: n,
                                         queries: floatBuffer(queries), queriesOffset: 0, queryCount: q,
                                         out: out, d: d)
        }
        var expected: [Float] = []
        for j in 0..<q {
            let logits = (0..<n).map { i in
                (0..<d).reduce(Float(0)) { $0 + sources[i * d + $1] * queries[j * d + $1] } / sqrtf(Float(d))
            }
            let m = logits.max()!
            let ex = logits.map { expf($0 - m) }
            let z = ex.reduce(0, +)
            expected += (0..<d).map { dd in (0..<n).reduce(Float(0)) { $0 + ex[$1] / z * sources[$1 * d + dd] } }
        }
        expectClose(readFloat(out, count: q * d), expected, rel: 1e-5, abs: 1e-5)
    }

    @Test func messageGateMixesStates() throws {
        let d = 96, rank = 16
        var rng = SeededRandom(seed: 91)
        let h = (0..<d).map { _ in Float.random(in: -3...3, using: &rng) }
        let m = (0..<d).map { _ in Float.random(in: -3...3, using: &rng) }
        let down = (0..<(rank * 2 * d)).map { _ in Float.random(in: -0.2...0.2, using: &rng) }.map(bf16Round)
        let forget = (0..<(d * rank)).map { _ in Float.random(in: -0.5...0.5, using: &rng) }
        let message = (0..<(d * rank)).map { _ in Float.random(in: -0.5...0.5, using: &rng) }
        let states = try #require(ctx.device.makeBuffer(length: rank * 4, options: .storageModeShared))
        let out = try #require(ctx.device.makeBuffer(length: d * 4, options: .storageModeShared))
        run { cb in
            kernels.encodeMessageGate(commandBuffer: cb, h: floatBuffer(h), m: floatBuffer(m),
                                      down: (bf16Buffer(down), 0), forget: (floatBuffer(forget), 0),
                                      message: (floatBuffer(message), 0), states: states, out: out,
                                      d: d, rank: rank, eps: 1e-6)
        }
        // Activations and states are rounded to BF16 on the GPU (nearest-even).
        func rms(_ v: [Float]) -> [Float] {
            let inv = 1 / sqrtf(v.reduce(0) { $0 + $1 * $1 } / Float(v.count) + 1e-6)
            return v.map { bf16Nearest($0 * inv) }
        }
        let input = rms(h) + rms(m)
        let s = (0..<rank).map { r in
            bf16Nearest((0..<(2 * d)).reduce(Float(0)) { $0 + down[r * 2 * d + $1] * input[$1] })
        }
        let expected = (0..<d).map { i -> Float in
            let fg = tanhf((0..<rank).reduce(Float(0)) { $0 + forget[i * rank + $1] * s[$1] })
            let mg = tanhf((0..<rank).reduce(Float(0)) { $0 + message[i * rank + $1] * s[$1] })
            return (1 - fg) * h[i] + mg * m[i]
        }
        expectClose(readFloat(out, count: d), expected, rel: 1e-3, abs: 1e-3)
    }

    // MARK: - Attention

    @Test(arguments: [(capacity: 8, position: 11, window: 8),        // sliding ring
                      (capacity: 16, position: 9, window: 0),        // linear cache
                      (capacity: 1024, position: 900, window: 0),    // split keys (7 splits)
                      (capacity: 512, position: 1300, window: 512)], // split sliding ring (4)
          [false, true])                                                // concurrent shared encoder
    func relativeAttentionDecode(_ shape: (capacity: Int, position: Int, window: Int),
                                 concurrent: Bool) throws {
        let (capacity, position, window) = shape
        let qHeads = 4, kvHeads = 2, dim = 64, dRel = 6, buckets = 5
        var rng = SeededRandom(seed: UInt64(100 + capacity))
        let numKeys = window > 0 ? min(position + 1, window) : position + 1
        let q = (0..<(qHeads * dim)).map { _ in Float.random(in: -1...1, using: &rng) }
        let kc = (0..<(kvHeads * capacity * dim)).map { _ in Float.random(in: -1...1, using: &rng) }.map(halfRound)
        let vc = (0..<(kvHeads * capacity * dim)).map { _ in Float.random(in: -1...1, using: &rng) }.map(halfRound)
        let rel = (0..<(qHeads * dRel)).map { _ in Float.random(in: -1...1, using: &rng) }
        let proj = (0..<(dRel * buckets)).map { _ in Float.random(in: -1...1, using: &rng) }.map(bf16Round)
        let sinks = (0..<qHeads).map { _ in Float.random(in: -1...2, using: &rng) }.map(halfRound)
        let gate = (0..<(qHeads * dim)).map { _ in Float.random(in: -2...2, using: &rng) }.map(halfRound)
        let bias = try #require(ctx.device.makeBuffer(length: qHeads * buckets * 4, options: .storageModeShared))
        let out = try #require(ctx.device.makeBuffer(length: qHeads * dim * 2, options: .storageModeShared))
        let scale = 1 / sqrtf(Float(dim))
        // The decode runner encodes both on one concurrent encoder; the
        // barriers must order bias -> partial -> combine there.
        run { cb in
            if concurrent { kernels.beginSharedEncoder(cb, concurrent: true) }
            kernels.encodeRelativeBias(commandBuffer: cb, rel: floatBuffer(rel), proj: bf16Buffer(proj),
                                       projOffset: 0, bias: bias, heads: qHeads, dRel: dRel, buckets: buckets)
            kernels.encodeAttention(commandBuffer: cb, q: floatBuffer(q),
                                    kCache: halfBuffer(kc), vCache: halfBuffer(vc),
                                    bias: bias, sinks: halfBuffer(sinks), gate: halfBuffer(gate),
                                    out: out, qHeads: qHeads, kvHeads: kvHeads, headDim: dim,
                                    capacity: capacity, p0: position, window: window,
                                    buckets: buckets, scale: scale)
            if concurrent { kernels.endSharedEncoder() }
        }
        var expected: [Float] = []
        for h in 0..<qHeads {
            let kvh = h / (qHeads / kvHeads)
            let biasRow = (0..<buckets).map { r in (0..<dRel).reduce(Float(0)) { $0 + rel[h * dRel + $1] * proj[$1 * buckets + r] } }
            var logits: [Float] = []
            var slots: [Int] = []
            for j in 0..<numKeys {
                let slot = (position - j) % capacity
                slots.append(slot)
                let base = (kvh * capacity + slot) * dim
                var s = (0..<dim).reduce(Float(0)) { $0 + q[h * dim + $1] * kc[base + $1] } * scale
                if j < buckets { s += biasRow[j] }
                logits.append(s)
            }
            let mx = max(logits.max()!, sinks[h])
            let ex = logits.map { expf($0 - mx) }
            let z = ex.reduce(0, +) + expf(sinks[h] - mx)
            for e in 0..<dim {
                let o = (0..<numKeys).reduce(Float(0)) { $0 + ex[$1] / z * vc[(kvh * capacity + slots[$1]) * dim + e] }
                expected.append(o / (1 + expf(-gate[h * dim + e])))
            }
        }
        expectClose(readHalf(out, count: qHeads * dim), expected, rel: 3e-3, abs: 1e-3)
    }

    // MARK: - Layer-graph helpers

    @Test func maskAddAndHalfConversion() throws {
        let logits = halfBuffer([1, 2, 3, 4, 5, 6])
        let a = floatBuffer([1, 2, 3]), b = floatBuffer([0.5, -2, 10])
        let half = try #require(ctx.device.makeBuffer(length: 6, options: .storageModeShared))
        run { cb in
            kernels.encodeMaskPaddedLogits(commandBuffer: cb, logits: logits, unpadded: 4, vocab: 6)
            kernels.encodeAdd(commandBuffer: cb, a: a, b: b, out: a, count: 3)
            kernels.encodeToHalf(commandBuffer: cb, x: a, out: half, count: 3)
        }
        let masked = readHalf(logits, count: 6)
        #expect(Array(masked.prefix(4)) == [1, 2, 3, 4])
        #expect(masked[4] == -.infinity && masked[5] == -.infinity)
        #expect(readFloat(a, count: 3) == [1.5, 0, 13])
        #expect(readHalf(half, count: 3) == [1.5, 0, 13])
    }

    // MARK: - FP8 / FP4 decoding from the bit fields

    static func e2m1(_ nibble: UInt8) -> Float {
        let magnitude: [Float] = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
        let v = magnitude[Int(nibble & 7)]
        return nibble & 8 != 0 ? -v : v
    }

    static func e4m3(_ b: UInt8) -> Float {
        let sign: Float = b & 0x80 != 0 ? -1 : 1
        let e = Int((b >> 3) & 0x0F), m = Float(b & 0x07)
        return sign * (e == 0 ? powf(2, -6) * (m / 8) : powf(2, Float(e - 7)) * (1 + m / 8))
    }

    static func e8m0(_ b: UInt8) -> Float { powf(2, Float(Int(b) - 127)) }

    // MARK: - Helpers

    private func run(_ body: (MTLCommandBuffer) -> Void) {
        let cb = ctx.queue.makeCommandBuffer()!
        body(cb)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.status == .completed, "command buffer error: \(String(describing: cb.error))")
    }

    private func floatBuffer(_ values: [Float]) -> MTLBuffer {
        ctx.device.makeBuffer(bytes: values, length: max(values.count, 1) * 4, options: .storageModeShared)!
    }

    private func halfBuffer(_ values: [Float]) -> MTLBuffer {
        let halves = values.map { Float16($0) }
        return ctx.device.makeBuffer(bytes: halves, length: max(halves.count, 1) * 2, options: .storageModeShared)!
    }

    private func bf16Buffer(_ values: [Float]) -> MTLBuffer {
        let bits = values.map { UInt16(truncatingIfNeeded: $0.bitPattern >> 16) }
        return ctx.device.makeBuffer(bytes: bits, length: max(bits.count, 1) * 2, options: .storageModeShared)!
    }

    private func readFloat(_ buffer: MTLBuffer, count: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: buffer.contents().bindMemory(to: Float.self, capacity: count), count: count))
    }

    private func readHalf(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let p = buffer.contents().bindMemory(to: Float16.self, capacity: count)
        return (0..<count).map { Float(p[$0]) }
    }

    private func expectClose(_ got: [Float], _ expected: [Float], rel: Float, abs absTol: Float,
                             sourceLocation: SourceLocation = #_sourceLocation) {
        #expect(got.count == expected.count, sourceLocation: sourceLocation)
        var worst: (index: Int, got: Float, want: Float)?
        for (i, (g, e)) in zip(got, expected).enumerated()
        where !(abs(g - e) <= absTol + rel * abs(e)) {
            worst = (i, g, e)
            break
        }
        #expect(worst == nil, "first mismatch \(String(describing: worst))", sourceLocation: sourceLocation)
    }
}

private func halfRound(_ x: Float) -> Float { Float(Float16(x)) }

/// BF16 by truncation, matching how the tests upload BF16 tensors.
private func bf16Round(_ x: Float) -> Float { Float(bitPattern: x.bitPattern & 0xFFFF_0000) }

/// BF16 with round-to-nearest-even, as Metal's float-to-bfloat conversion.
private func bf16Nearest(_ x: Float) -> Float {
    let bits = x.bitPattern
    let rounded = bits &+ 0x7FFF &+ ((bits >> 16) & 1)
    return Float(bitPattern: rounded & 0xFFFF_0000)
}

/// Deterministic SplitMix64 for reproducible test data.
struct SeededRandom: RandomNumberGenerator {
    private var state: UInt64
    init(seed: UInt64) { state = seed &+ 0x9E37_79B9_7F4A_7C15 }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func byte() -> UInt8 { UInt8(truncatingIfNeeded: next()) }
}
