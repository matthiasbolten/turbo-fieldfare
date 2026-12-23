import Foundation
import Metal
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareRepackCore

/// Qwen 3.6 vision tower (plan, phase 2): each kernel against a float64 CPU
/// reference on the path the encoder uses, the patch layout against the
/// window order and Transformers' float32 taps, then the toy tower against
/// `Fixtures/Qwen36/toy-golden.json` (Transformers 5.24.1, float32) with the
/// phase 0 limits, evaluated in Double, and the errors those limits must catch.
@Suite(.serialized) struct QwenVisionEncoderTests {
    let ctx: MetalContext
    let kernels: QwenVisionKernels

    init() throws {
        ctx = try MetalContext()
        kernels = try QwenVisionKernels(context: ctx)
    }

    // MARK: Kernels

    /// From both stored orders to (py, px, channel): (T, y, x, C) and
    /// Qwen4's (C, T, y, x).
    @Test(arguments: [false, true])
    func foldAddsTheTemporalSlicesInFloat32(channelsFirst: Bool) throws {
        let outputs = 7, frames = 2, side = 4, channels = 3, patchDim = side * side * channels
        var rng = SeededRandom(seed: 3)
        let w = (0..<(outputs * frames * patchDim)).map { _ in
            qwenBF16Round(Float.random(in: -1...1, using: &rng) * Float.random(in: 0.001...4, using: &rng))
        }
        let out = buffer(outputs * patchDim * 4 + 64)
        try run { try kernels.encodeFoldPatchWeight($0, weight: (bf16Buffer(w), 0), folded: out,
                                                    outputs: outputs, frames: frames, patchDim: patchDim,
                                                    channelsFirst: channelsFirst ? channels : nil) }
        let got = readFloat(out, outputs * patchDim + 16)
        var changedByBF16 = 0
        for o in 0..<outputs { for k in 0..<patchDim {
            let cell = k / channels, channel = k % channels
            func element(_ t: Int) -> Float {
                w[o * frames * patchDim + (channelsFirst
                    ? (channel * frames + t) * side * side + cell : t * patchDim + k)]
            }
            let sum = element(0) + element(1)
            #expect(got[o * patchDim + k] == sum, "\(o),\(k)")
            if qwenBF16Round(sum) != sum { changedByBF16 += 1 }
        } }
        #expect(changedByBF16 > 0, "the folded values must not all be BF16-exact")
        #expect(got[(outputs * patchDim)...].allSatisfy { $0 == 0 }, "wrote past the output")
    }

    @Test func patchEmbedReadsWindowPatchesInFloat32() throws {
        let gridH = 4, gridW = 6, patch = 4, channels = 3, d = 20
        let height = gridH * patch, width = gridW * patch, k = patch * patch * channels
        let layout = QwenPatchLayout.window(gridHeight: gridH, gridWidth: gridW, merge: 2, side: 5)
        var rng = SeededRandom(seed: 5)
        // Not BF16-exact: a kernel that rounds the pixels or weights fails.
        let pixels = (0..<(channels * height * width)).map { _ in Float.random(in: -1...1, using: &rng) }
        let folded = (0..<(d * k)).map { _ in Float.random(in: -0.5...0.5, using: &rng) }
        let bias = (0..<d).map { _ in qwenBF16Round(Float.random(in: -1...1, using: &rng)) }
        let rows = gridH * gridW
        let out = buffer(rows * d * 4 + 64)
        try run { try kernels.encodePatchEmbed($0, pixels: floatBuffer(pixels), gather: uintBuffer(layout.gather),
                                               folded: floatBuffer(folded), bias: (bf16Buffer(bias), 0),
                                               hidden: out, m: rows, d: d, height: height, width: width,
                                               patch: patch, channels: channels) }
        let got = readFloat(out, rows * d + 16)
        for n in 0..<rows {
            let (r, c) = qwenWindowPosition(n, gridW: gridW, merge: 2)
            for o in 0..<d {
                var sum = Double(bias[o]), mag = abs(Double(bias[o]))
                for py in 0..<patch { for px in 0..<patch { for ch in 0..<channels {
                    let p = Double(pixels[(ch * height + r * patch + py) * width + c * patch + px])
                    let w = Double(folded[o * k + (py * patch + px) * channels + ch])
                    sum += p * w; mag += abs(p * w)
                } } }
                #expect(abs(Double(got[n * d + o]) - sum) <= 1e-6 * mag, "\(n),\(o)")
            }
        }
        #expect(got[(rows * d)...].allSatisfy { $0 == 0 }, "wrote past the output")
    }

    @Test func layoutIsWindowOrderWithTransformersTapsFromZero() throws {
        // Transformers 5.24.1: src = index·(side − 1)/(size − 1) in float32.
        // For side 48, 16 rows, index 3 that is 9.3999996185, not the
        // 9.4000005722 of a rounded linspace step.
        let taps = QwenPatchLayout.axisTaps(count: 16, side: 48)[3]
        #expect(taps[0].0 == 9 && taps[1].0 == 10)
        #expect(taps[1].1 == Float(3) * Float(47) / Float(15) - 9)
        #expect(taps[1].1 < 0.4)
        for (gridH, gridW, side) in [(4, 6, 5), (6, 2, 5), (2, 2, 48), (20, 32, 48), (64, 2, 48), (2, 128, 48)] {
            let layout = QwenPatchLayout.window(gridHeight: gridH, gridWidth: gridW, merge: 2, side: side)
            #expect(layout.gather.count == 2 * gridH * gridW)
            // Independent float32 recomputation of the axis taps.
            func axis(_ i: Int, _ count: Int) -> [(Int, Float)] {
                let src = Float(i) * Float(side - 1) / Float(max(count - 1, 1))
                let f = src.rounded(.down)
                return [(min(Int(f), side - 1), max(1 - abs(src - f), 0)),
                        (min(Int(f) + 1, side - 1), max(1 - abs(src - f - 1), 0))]
            }
            for n in 0..<(gridH * gridW) {
                let (r, c) = qwenWindowPosition(n, gridW: gridW, merge: 2)
                #expect(layout.gather[2 * n] == UInt32(r) && layout.gather[2 * n + 1] == UInt32(c))
                // Rotary positions are the grid cell itself, from zero.
                #expect(layout.rotary[2 * n] == Float(r) && layout.rotary[2 * n + 1] == Float(c))
                var t = 0
                for (ri, rw) in axis(r, gridH) { for (ci, cw) in axis(c, gridW) {
                    #expect(layout.tapIndex[4 * n + t] == UInt32(ri * side + ci), "\(n) tap \(t)")
                    #expect(layout.tapWeight[4 * n + t] == rw * cw, "\(n) weight \(t)")
                    t += 1
                } }
                // And close to the exact align-corners weights in Double.
                let total = (0..<4).reduce(0.0) { $0 + Double(layout.tapWeight[4 * n + $1]) }
                #expect(abs(total - 1) <= 1e-6)
            }
        }
    }

    @Test func positionAddsTheFourWeightedTaps() throws {
        let gridH = 6, gridW = 4, side = 5, d = 24
        let layout = QwenPatchLayout.window(gridHeight: gridH, gridWidth: gridW, merge: 2, side: side)
        let rows = gridH * gridW
        var rng = SeededRandom(seed: 7)
        let table = (0..<(side * side * d)).map { _ in qwenBF16Round(Float.random(in: -2...2, using: &rng)) }
        let start = (0..<(rows * d)).map { _ in Float.random(in: -1...1, using: &rng) }
        let hidden = floatBuffer(start)
        try run { try kernels.encodeAddPosition($0, hidden: hidden, table: (bf16Buffer(table), 0),
                                                tapIndex: uintBuffer(layout.tapIndex),
                                                tapWeight: floatBuffer(layout.tapWeight), m: rows, d: d) }
        let got = readFloat(hidden, rows * d)
        for n in 0..<rows { for e in 0..<d {
            var sum = Double(start[n * d + e]), mag = abs(sum)
            for t in 0..<4 {
                let v = Double(table[Int(layout.tapIndex[4 * n + t]) * d + e]) * Double(layout.tapWeight[4 * n + t])
                sum += v; mag += abs(v)
            }
            #expect(abs(Double(got[n * d + e]) - sum) <= 1e-6 * mag + 1e-30, "\(n),\(e)")
        } }
    }

    @Test func qkvRoPEPairsHalvesRowThenColumn() throws {
        let heads = 2, hd = 72, d = heads * hd
        let positions: [(Float, Float)] = [(0, 0), (0, 1), (1, 0), (3, 5), (47, 12), (9, 47), (31, 31)]
        let m = positions.count
        var rng = SeededRandom(seed: 9)
        let qkv = (0..<(m * 3 * d)).map { _ in Float.random(in: -2...2, using: &rng) }
        let bias = (0..<(3 * d)).map { _ in qwenBF16Round(Float.random(in: -0.5...0.5, using: &rng)) }
        let q = buffer(m * d * 4), k = buffer(m * d * 4), v = buffer(m * d * 4)
        try run { try kernels.encodeQKVRoPE($0, qkv: floatBuffer(qkv), bias: (bf16Buffer(bias), 0),
                                            position: floatBuffer(positions.flatMap { [$0.0, $0.1] }),
                                            q: q, k: k, v: v, m: m, heads: heads, theta: 10_000) }
        let got = [readFloat(q, m * d), readFloat(k, m * d), readFloat(v, m * d)]
        for (row, (r, c)) in positions.enumerated() {
            for part in 0..<3 { for h in 0..<heads { for i in 0..<36 {
                let base = row * 3 * d + part * d + h * hd
                let x0 = Double(qkv[base + i]) + Double(bias[part * d + h * hd + i])
                let x1 = Double(qkv[base + i + 36]) + Double(bias[part * d + h * hd + i + 36])
                var y0 = x0, y1 = x1
                if part < 2 {
                    let pos = i < 18 ? Double(r) : Double(c)
                    let angle = pos * pow(10_000, -Double(2 * (i % 18)) / 36)
                    y0 = x0 * cos(angle) - x1 * sin(angle)
                    y1 = x1 * cos(angle) + x0 * sin(angle)
                }
                let at = row * d + h * hd + i
                let tol = 4e-6 * (abs(x0) + abs(x1)) + 1e-7
                #expect(abs(Double(got[part][at]) - y0) <= tol, "part \(part) row \(row) head \(h) i \(i)")
                #expect(abs(Double(got[part][at + 36]) - y1) <= tol, "part \(part) row \(row) head \(h) i \(i + 36)")
            } } }
        }
    }

    @Test func attentionMatchesSoftmaxOverAllRows() throws {
        let rows = 70, heads = 2, hd = 72, d = heads * hd
        var rng = SeededRandom(seed: 13)
        let q = (0..<(rows * d)).map { _ in Float.random(in: -3...3, using: &rng) }
        let k = (0..<(rows * d)).map { _ in Float.random(in: -3...3, using: &rng) }
        let v = (0..<(rows * d)).map { _ in Float.random(in: -2...2, using: &rng) }
        let out = buffer(rows * d * 2 + 64)
        try run { try kernels.encodeAttention($0, q: floatBuffer(q), k: floatBuffer(k), v: floatBuffer(v),
                                              output: out, rows: rows, heads: heads) }
        let got = readBF16(out, rows * d + 32)
        let scale = 1 / Double(hd).squareRoot()
        for h in 0..<heads { for i in 0..<rows {
            var scores = (0..<rows).map { j in
                (0..<hd).reduce(0.0) { $0 + Double(q[i * d + h * hd + $1]) * Double(k[j * d + h * hd + $1]) } * scale
            }
            let top = scores.max()!
            scores = scores.map { exp($0 - top) }
            let total = scores.reduce(0, +)
            for e in 0..<hd {
                let ref = (0..<rows).reduce(0.0) { $0 + scores[$1] * Double(v[$1 * d + h * hd + e]) } / total
                #expect(abs(Double(got[i * d + h * hd + e]) - ref) <= abs(ref) / 128 + 1e-4, "\(h),\(i),\(e)")
            }
        } }
        #expect(got[(rows * d)...].allSatisfy { $0 == 0 }, "wrote past the output")
    }

    /// The blocks' fused bias + tanh GELU with BF16 output, and the merger's
    /// fused bias + erf GELU: each within half a BF16 step of its float64
    /// reference (plus the float32 cancellation in 1 + tanh or 1 + erf for
    /// x < 0), and each far off the other variant's reference.
    @Test(arguments: [false, true])
    func biasGELUMatchesItsVariant(erf useErf: Bool) throws {
        let width = 64
        var rng = SeededRandom(seed: useErf ? 23 : 19)
        let bias = (0..<width).map { _ in qwenBF16Round(Float.random(in: -0.5...0.5, using: &rng)) }
        let xs = stride(from: -10.0, through: 10.0, by: 1.0 / 64).map { Float($0) }
        let rows = (xs.count + width - 1) / width
        let input = (0..<(rows * width)).map { $0 < xs.count ? xs[$0] : 0 }
        let out = buffer(rows * width * 2)
        try run { cb in
            if useErf {
                try kernels.encodeBiasGELUErf(cb, input: floatBuffer(input), bias: (bf16Buffer(bias), 0),
                                              output: out, rows: rows, width: width)
            } else {
                try kernels.encodeBiasGELUTanh(cb, input: floatBuffer(input), bias: (bf16Buffer(bias), 0),
                                               output: out, rows: rows, width: width)
            }
        }
        let got = readBF16(out, rows * width)
        func tanhGELU(_ x: Double) -> Double { 0.5 * x * (1 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))) }
        func erfGELU(_ x: Double) -> Double { 0.5 * x * (1 + erf(x / 2.0.squareRoot())) }
        var worst = 0.0, otherMisses = 0
        for i in 0..<(rows * width) {
            let x = Double(input[i] + bias[i % width])
            let ref = useErf ? erfGELU(x) : tanhGELU(x)
            let other = useErf ? tanhGELU(x) : erfGELU(x)
            let allowed = abs(ref) * 0x1p-8 * 1.01 + 8 * 0x1p-24 * abs(x) / 2 + 1e-30
            worst = max(worst, abs(Double(got[i]) - ref) / allowed)
            if abs(Double(got[i]) - other) > allowed { otherMisses += 1 }
        }
        #expect(got.allSatisfy { $0.isFinite })
        #expect(worst <= 1, "worst error \(worst) of the allowed bound")
        #expect(otherMisses > 100, "the other GELU variant would pass too (\(otherMisses) misses)")
    }

    /// The encoder's LayerNorm (BF16 output) with ε = 1e-6 on rows of
    /// variance about 3e-9, where ε = 1e-5 would shrink the output threefold.
    @Test func layerNormUsesEpsilon1e6OnLowVarianceRows() throws {
        let eps = QwenVisionConfig.qwen36.layerNormEpsilon
        #expect(eps == 1e-6)
        let rows = 3, width = 1_152
        var rng = SeededRandom(seed: 17)
        let x = (0..<(rows * width)).map { _ in Float.random(in: -1e-4...1e-4, using: &rng) }
        let w = (0..<width).map { _ in qwenBF16Round(Float.random(in: 0.5...1.5, using: &rng)) }
        let b = (0..<width).map { _ in qwenBF16Round(Float.random(in: -0.1...0.1, using: &rng)) }
        let out = buffer(rows * width * 2)
        try run { try kernels.encodeLayerNorm($0, input: floatBuffer(x), weight: (bf16Buffer(w), 0),
                                              bias: (bf16Buffer(b), 0), output: out,
                                              rows: rows, width: width, eps: eps) }
        let got = readBF16(out, rows * width)
        var wrongEpsMisses = 0
        for r in 0..<rows {
            let row = x[(r * width)..<((r + 1) * width)].map(Double.init)
            let mean = row.reduce(0, +) / Double(width)
            let variance = row.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(width)
            for e in 0..<width {
                let ref = (row[e] - mean) / (variance + 1e-6).squareRoot() * Double(w[e]) + Double(b[e])
                let wrong = (row[e] - mean) / (variance + 1e-5).squareRoot() * Double(w[e]) + Double(b[e])
                let allowed = abs(ref) * 0x1p-8 * 1.02 + 1e-6
                #expect(abs(Double(got[r * width + e]) - ref) <= allowed, "\(r),\(e)")
                if abs(Double(got[r * width + e]) - wrong) > allowed { wrongEpsMisses += 1 }
            }
        }
        #expect(wrongEpsMisses > rows * width / 2)
    }

    @Test func linearRefusesAnInputWithoutItsZeroedTail() throws {
        let m = 3, n = 8, k = 100
        let weight = buffer(n * k * 2), output = buffer(m * n * 4)
        let cb = try #require(ctx.queue.makeCommandBuffer())
        #expect(throws: QwenVisionError.self) {
            try kernels.encodeLinear(cb, input: buffer(m * k * 2), weight: (weight, 0),
                                     output: output, m: m, n: n, k: k)
        }
        try kernels.encodeLinear(cb, input: buffer((m * k + 64) * 2), weight: (weight, 0),
                                 output: output, m: m, n: n, k: k)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.status == .completed)
    }

    // MARK: Toy tower

    @Test func toyTowerStaysWithinThePhase2Limits() throws {
        let golden = try QwenToyGolden.load()
        let result = try runToy(golden, .none)
        #expect(result.tokens == golden.states["merger"]!.count / golden.config.outHiddenSize)
        #expect(Set(result.states.keys) == Set(golden.states.keys))
        for (name, ref) in golden.states.sorted(by: { $0.key < $1.key }) {
            let got = try #require(result.states[name], "\(name) missing")
            try #require(got.count == ref.count, "\(name) size")
            let d = RowDistance(got, ref, width: golden.width(of: name))
            print("qwen-vision toy \(name): \(d)")
            if let limit = golden.limits[name] {
                #expect(limit.admits(d), "\(name) \(d)")
            }
        }
        // Position adds a float32 interpolation of the BF16 table: the
        // patch-embedding limits hold there too.
        let position = RowDistance(result.states["position"]!, golden.states["position"]!,
                                   width: golden.config.hiddenSize)
        #expect(golden.limits["patch_embed"]!.admits(position), "position \(position)")
    }

    /// The deliberate errors phase 0 showed the toy limits catch
    /// (`vision_numpy_check.py --mutate`), each made where phase 0 makes it
    /// and each required to fail at the state it first changes; a merger
    /// error must leave the patch embedding within its limits. Adjacent RoPE
    /// pairs, positions from one, the LayerNorm ε and the erf GELU in the
    /// blocks stay within the toy limits (phase 0); the kernel tests above
    /// catch them.
    @Test(arguments: QwenToyMutation.allCases)
    func toyLimitsCatch(_ mutation: QwenToyMutation) throws {
        let golden = try QwenToyGolden.load()
        let result = try runToy(golden, mutation)
        func distance(_ name: String) -> RowDistance {
            RowDistance(result.states[name]!, golden.states[name]!, width: golden.width(of: name))
        }
        let failing = mutation.failsAt
        let d = distance(failing)
        print("qwen-vision toy mutation \(mutation): \(failing) \(d)")
        #expect(!golden.limits[failing]!.admits(d), "\(mutation) passed the \(failing) limits")
        if failing == "merger" {
            let patch = distance("patch_embed")
            #expect(golden.limits["patch_embed"]!.admits(patch), "\(mutation) changed the patch embedding")
        }
        if mutation == .mergeWindowSwap {
            // Everything before the merger is the unmutated run, bit for bit.
            let baseline = try runToy(golden, .none)
            for name in result.states.keys where name != "merger" {
                #expect(result.states[name]!.map(\.bitPattern) == baseline.states[name]!.map(\.bitPattern),
                        "\(name) changed")
            }
        }
    }

    private func runToy(_ golden: QwenToyGolden, _ mutation: QwenToyMutation)
        throws -> (states: [String: [Float]], tokens: Int) {
        let config = golden.config
        let encoder = try QwenVisionEncoder(context: ctx, config: config)
        let weights = try QwenHashedWeights(device: ctx.device, tensors: golden.tensors)
        let folded = try encoder.foldPatchWeight(weights: weights)
        if mutation == .bf16Fold {
            let p = folded.buffer.contents().bindMemory(to: Float.self, capacity: folded.buffer.length / 4)
            for i in 0..<(config.hiddenSize * config.patchDimension) { p[i] = qwenBF16Round(p[i]) }
        }
        var states: [String: [Float]] = [:]
        var tokens = 0
        for image in golden.images {
            let gridH = image.blocks[0] * config.mergeSize, gridW = image.blocks[1] * config.mergeSize
            var pixels = image.pixels
            if mutation == .bf16Pixels { pixels = pixels.map(qwenBF16Round) }
            let hooks = mutation.hooks(gridH: gridH, gridW: gridW, merge: config.mergeSize,
                                       side: config.positionGridSize)
            var imageMerger: [Float] = []
            let output = try encoder.encode(pixels: floatBuffer(pixels), height: gridH * config.patchSize,
                                            width: gridW * config.patchSize, weights: weights,
                                            folded: folded, hooks: hooks) { name, values in
                if name == "merger" { imageMerger = values } else { states[name, default: []] += values }
            }
            // Phase 0 copies or swaps rows 0 and 1 of each image's merger output.
            let o = config.outHiddenSize
            if mutation == .neighbourRowCopy {
                for e in 0..<o { imageMerger[o + e] = imageMerger[e] }
            } else if mutation == .neighbourRowSwap {
                for e in 0..<o { imageMerger.swapAt(e, o + e) }
            }
            states["merger", default: []] += imageMerger
            tokens += output.tokenCount
        }
        return (states, tokens)
    }

    // MARK: Validation

    @Test func processorConfigParsesOnlyTheRealTowerShape() throws {
        let canonical = QwenVisionProcessorConfig.canonicalData(for: .qwen36)
        #expect(try QwenVisionPack.processorConfig(data: canonical, pins: .qwen36) == .qwen36)
        let qwen4 = QwenVisionProcessorConfig.canonicalData(for: .qwen4)
        #expect(try QwenVisionPack.processorConfig(data: qwen4, pins: .qwen4) == .qwen4)
        #expect(throws: VisionPackError.self) { try QwenVisionPack.processorConfig(data: qwen4, pins: .qwen36) }
        #expect(throws: VisionPackError.self) { try QwenVisionPack.processorConfig(data: canonical, pins: .qwen4) }
        let text = try #require(String(data: canonical, encoding: .utf8))
        for (from, to) in [("\"depth\" : 27", "\"depth\" : 26"),
                           ("\"depth\" : 27", "\"depth\" : 27.5"),
                           ("\"depth\" : 27", "\"depth\" : true"),
                           ("\"gelu_pytorch_tanh\"", "\"gelu\""),
                           ("\"model_type\" : \"qwen3_5_moe\"", "\"model_type\" : \"qwen3_vl\""),
                           ("\"deepstack_visual_indexes\" : [\n\n    ]", "\"deepstack_visual_indexes\" : [8]"),
                           ("\"num_channels\" : 3", "\"num_channels\" : 4"),
                           ("\"temporal_patch_size\" : 2,\n  \"vision_config\"",
                            "\"temporal_patch_size\" : 1,\n  \"vision_config\""),
                           ("\"rope_theta\" : 10000", "\"rope_theta\" : 1000000"),
                           ("\"layer_norm_eps\" : 9.9999999999999995e-07", "\"layer_norm_eps\" : 1e-05"),
                           ("\"processor\" : \"qwen36\"", "\"processor\" : \"inkling2\"")] {
            #expect(text.contains(from), "\(from)")
            let changed = Data(text.replacingOccurrences(of: from, with: to).utf8)
            #expect(throws: VisionPackError.self, "\(to)") { try QwenVisionPack.processorConfig(data: changed, pins: .qwen36) }
        }
    }

    @Test func processorFileMustBeTheCanonicalBytes() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen-vision-config-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("processor_config.json")
        let canonical = QwenVisionProcessorConfig.canonicalData(for: .qwen36)
        try canonical.write(to: url)
        #expect(try QwenVisionPack.readProcessorFile(url, pins: .qwen36) == canonical)
        // Same meaning, other bytes; one byte longer; truncated.
        for changed in [Data(String(decoding: canonical, as: UTF8.self)
                                .replacingOccurrences(of: "  ", with: "\t").utf8),
                        canonical + Data(" ".utf8), canonical.prefix(canonical.count - 1)] {
            try changed.write(to: url)
            #expect(throws: VisionPackError.self) { try QwenVisionPack.readProcessorFile(url, pins: .qwen36) }
        }
    }

    @Test func configValidationRefusesWithoutTrapping() throws {
        var cases: [QwenVisionConfig] = []
        for change in 0..<7 {
            var c = QwenVisionConfig.qwen36
            switch change {
            case 0: c.layerNormEpsilon = .nan
            case 1: c.layerNormEpsilon = 0
            case 2: c.ropeTheta = .infinity
            case 3: c.ropeTheta = 0
            case 4: c.numHeads = Int.max
            case 5: c.hiddenSize = 1_000
            default: c.maxTokens = Int.max / 2
            }
            cases.append(c)
        }
        for c in cases {
            #expect(throws: QwenVisionError.self, "\(c)") { _ = try QwenVisionEncoder(context: ctx, config: c) }
        }
    }

    @Test func encoderRejectsBadImagesWeightsAndLayouts() throws {
        let golden = try QwenToyGolden.load()
        var small = golden.config
        small.maxTokens = 4
        let encoder = try QwenVisionEncoder(context: ctx, config: small)
        let weights = try QwenHashedWeights(device: ctx.device, tensors: golden.tensors)
        let folded = try encoder.foldPatchWeight(weights: weights)
        let block = small.blockSize
        let pixels = buffer(3 * (3 * block) * (2 * block) * 4)
        func fails(_ expected: QwenVisionError? = nil, _ label: String,
                   _ body: () throws -> Void) {
            do {
                try body()
                Issue.record("\(label) did not throw")
            } catch let error as QwenVisionError {
                if let expected { #expect(error == expected, "\(label)") }
            } catch {
                Issue.record("\(label) threw \(error)")
            }
        }
        for (h, w) in [(0, block), (block, block + 4), (Int.max - Int.max % block, block)] {
            fails(nil, "\(h)×\(w)") {
                _ = try encoder.encode(pixels: pixels, height: h, width: w, weights: weights, folded: folded)
            }
        }
        // 3×2 blocks: 6 tokens, above the cap of 4.
        fails(nil, "above the token cap") {
            _ = try encoder.encode(pixels: pixels, height: 3 * block, width: 2 * block,
                                   weights: weights, folded: folded)
        }
        fails(nil, "pixel buffer too small") {
            _ = try encoder.encode(pixels: buffer(16), height: block, width: 2 * block,
                                   weights: weights, folded: folded)
        }
        // A folded weight from other weights, or from a tower of another shape.
        let other = try QwenHashedWeights(device: ctx.device, tensors: golden.tensors)
        fails(.foreignFoldedWeight, "folded from other weights") {
            _ = try encoder.encode(pixels: pixels, height: block, width: 2 * block,
                                   weights: other, folded: folded)
        }
        let full = try QwenVisionEncoder(context: ctx, config: golden.config)
        fails(.foreignFoldedWeight, "folded for another shape") {
            _ = try full.encode(pixels: pixels, height: block, width: 2 * block,
                                weights: weights, folded: folded)
        }
        // A layout one value too long.
        var layout = QwenPatchLayout.window(gridHeight: 2 * small.mergeSize, gridWidth: small.mergeSize,
                                            merge: small.mergeSize, side: small.positionGridSize)
        layout.gather.append(0)
        fails(nil, "odd gather") {
            _ = try encoder.encode(pixels: pixels, height: 2 * block, width: block, weights: weights,
                                   folded: folded, hooks: QwenEncoderTestHooks(layout: layout))
        }
        // A tensor whose declared size does not fit its buffer.
        let short = QwenShortWeights(weights)
        fails(.invalidTensorRange("patch_embed.proj.weight"), "short tensor") {
            _ = try encoder.foldPatchWeight(weights: short)
        }
        // Folded from weights that are gone: nothing else can take their place.
        var gone: QwenShortWeights? = QwenShortWeights(weights)
        let orphan = QwenFoldedPatchWeight(buffer: folded.buffer, config: small, source: gone!)
        #expect(orphan.source === gone)
        gone = nil
        #expect(orphan.source == nil)
        fails(.foreignFoldedWeight, "orphaned folded weight") {
            _ = try encoder.encode(pixels: pixels, height: 2 * block, width: block,
                                   weights: weights, folded: orphan)
        }
        // Weights in the other patch order: the same size, so only the
        // declared order tells.
        var reordered = small
        reordered.patchWeightOrder = .channelsFirst
        let foreign = try QwenVisionEncoder(context: ctx, config: reordered)
        fails(.unsupportedConfig("the patch embedding is stored in another order than this encoder reads"),
              "patch order") {
            _ = try foreign.foldPatchWeight(weights: weights)
        }
    }

    // MARK: Helpers

    private func run(_ body: (MTLCommandBuffer) throws -> Void) throws {
        let cb = try #require(ctx.queue.makeCommandBuffer())
        try body(cb)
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

    private func uintBuffer(_ values: [UInt32]) -> MTLBuffer {
        values.withUnsafeBytes { ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count,
                                                       options: .storageModeShared)! }
    }

    private func bf16Buffer(_ values: [Float]) -> MTLBuffer {
        let bits = values.map(qwenBF16Bits)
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

// MARK: - Toy golden and mutations

/// Errors the toy limits must catch (plan, phase 0), made as
/// `Scripts/qwen36/vision_numpy_check.py` makes them.
enum QwenToyMutation: String, CaseIterable, CustomTestStringConvertible {
    case none
    case rasterOrder, halfPixel, swapAxes, bf16Pixels, bf16Fold
    case mergeWindowSwap, neighbourRowCopy, neighbourRowSwap

    static var allCases: [QwenToyMutation] { [.rasterOrder, .halfPixel, .swapAxes, .bf16Pixels,
                                              .bf16Fold, .mergeWindowSwap, .neighbourRowCopy,
                                              .neighbourRowSwap] }
    var testDescription: String { rawValue }

    /// The first state the error changes, where the limits must catch it.
    var failsAt: String {
        switch self {
        case .rasterOrder, .bf16Pixels, .bf16Fold: "patch_embed"
        default: "merger"
        }
    }

    func hooks(gridH: Int, gridW: Int, merge: Int, side: Int) -> QwenEncoderTestHooks {
        var layout = QwenPatchLayout.window(gridHeight: gridH, gridWidth: gridW, merge: merge, side: side)
        switch self {
        case .rasterOrder:
            // The patches in raster order; positions and rotation stay in
            // window order.
            layout.gather = (0..<(gridH * gridW)).flatMap { [UInt32($0 / gridW), UInt32($0 % gridW)] }
        case .swapAxes:
            for n in 0..<(gridH * gridW) { layout.rotary.swapAt(2 * n, 2 * n + 1) }
        case .halfPixel:
            // Transformers with align_corners=False: src = (i + ½)·side/size − ½.
            func axis(_ i: Int, _ count: Int) -> [(Int, Float)] {
                let src = (Float(i) + 0.5) * Float(side) / Float(count) - 0.5
                let f = src.rounded(.down)
                return (0..<2).map { k in
                    (min(max(Int(f) + k, 0), side - 1), max(1 - abs(src - f - Float(k)), 0))
                }
            }
            layout.tapIndex = []
            layout.tapWeight = []
            for n in 0..<(gridH * gridW) {
                for (ri, rw) in axis(Int(layout.gather[2 * n]), gridH) {
                    for (ci, cw) in axis(Int(layout.gather[2 * n + 1]), gridW) {
                        layout.tapIndex.append(UInt32(ri * side + ci))
                        layout.tapWeight.append(rw * cw)
                    }
                }
            }
        case .mergeWindowSwap:
            return QwenEncoderTestHooks(mergerWindowOrder: [0, 2, 1, 3])
        default:
            return QwenEncoderTestHooks()
        }
        return QwenEncoderTestHooks(layout: layout)
    }
}

struct QwenToyGolden {
    struct Tensor { let count: Int; let offset: Float; let scale: Float; let sum: Double }
    struct Image { let name: String; let blocks: [Int]; let pixels: [Float] }
    struct Limit {
        let relRMS: Double, minRowCosine: Double, maxRowRel: Double
        func admits(_ d: RowDistance) -> Bool {
            d.relRMS <= relRMS && d.minCosine >= minRowCosine && d.maxRowRel <= maxRowRel
        }
    }

    let config: QwenVisionConfig
    let tensors: [String: Tensor]
    let images: [Image]
    let states: [String: [Float]]
    let limits: [String: Limit]

    func width(of state: String) -> Int {
        state == "merger" ? config.outHiddenSize : config.hiddenSize
    }

    static func load() throws -> QwenToyGolden {
        let dir = try #require(Bundle.module.url(forResource: "Qwen36", withExtension: nil))
        let data = try Data(contentsOf: dir.appendingPathComponent("toy-golden.json"))
        let json = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let v = try #require(json["vision_config"] as? [String: Any])
        func int(_ key: String) throws -> Int { try #require(v[key] as? Int, "\(key)") }
        let positions = try int("num_position_embeddings")
        let side = Int(Double(positions).squareRoot())
        try #require(side * side == positions)
        let rope = try #require(v["rope_parameters"] as? [String: Any])
        try #require(v["hidden_act"] as? String == "gelu_pytorch_tanh")
        let config = QwenVisionConfig(
            hiddenSize: try int("hidden_size"), numLayers: try int("depth"),
            numHeads: try int("num_heads"), patchSize: try int("patch_size"),
            temporalPatchSize: try int("temporal_patch_size"), mergeSize: try int("spatial_merge_size"),
            positionGridSize: side, intermediateSize: try int("intermediate_size"),
            outHiddenSize: try int("out_hidden_size"), channels: try int("in_channels"),
            layerNormEpsilon: 1e-6, ropeTheta: Float(try #require(rope["rope_theta"] as? Double)))
        var tensors: [String: Tensor] = [:]
        for (name, value) in try #require(json["tensors"] as? [String: [String: Any]]) {
            let shape = try #require(value["shape_mlx"] as? [Int])
            tensors[name] = Tensor(count: shape.reduce(1, *),
                                   offset: Float(try #require(value["offset"] as? Double)),
                                   scale: Float(try #require(value["scale"] as? Double)),
                                   sum: try #require(value["sum"] as? Double))
        }
        func floats(_ b64: Any?) throws -> [Float] {
            let text = try #require(b64 as? String)
            let raw = try #require(Data(base64Encoded: text))
            return raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        var images: [Image] = []
        for image in try #require(json["images"] as? [[String: Any]]) {
            images.append(Image(name: try #require(image["name"] as? String),
                                blocks: try #require(image["blocks"] as? [Int]),
                                pixels: try floats(image["pixel_values_chw"])))
        }
        var states: [String: [Float]] = [:]
        for (name, s) in try #require(json["states"] as? [String: [String: Any]]) {
            states[name] = try floats(s["data"])
        }
        var limits: [String: Limit] = [:]
        for (name, l) in try #require(json["phase2_limits"] as? [String: [String: Double]]) {
            limits[name] = Limit(relRMS: try #require(l["rel_rms"]),
                                 minRowCosine: try #require(l["min_row_cosine"]),
                                 maxRowRel: try #require(l["max_row_rel"]))
        }
        return QwenToyGolden(config: config, tensors: tensors, images: images,
                             states: states, limits: limits)
    }
}

/// `Scripts/qwen36/vision_hash.py`, which is Inkling's hash: BF16-exact
/// weights rebuilt from name, offset and scale, in the MLX layout.
final class QwenHashedWeights: QwenVisionWeights {
    let patchWeightOrder = QwenVisionConfig.PatchWeightOrder.channelsLast
    private var buffers: [String: MTLBuffer] = [:]

    init(device: MTLDevice, tensors: [String: QwenToyGolden.Tensor]) throws {
        for (name, t) in tensors {
            let values = InklingHashedTensor.values(name: name, count: t.count,
                                                    offset: t.offset, scale: t.scale)
            // The golden's sum is float64 in another order: equal to 1e-12 of the magnitude.
            let sum = values.reduce(0.0) { $0 + Double($1) }
            let magnitude = values.reduce(0.0) { $0 + abs(Double($1)) }
            #expect(abs(sum - t.sum) <= 1e-12 * magnitude, "hash of \(name)")
            let bits = values.map(qwenBF16Bits)
            buffers[name] = bits.withUnsafeBytes {
                device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
            }
        }
    }

    func tensor(_ name: String) throws -> (buffer: MTLBuffer, offset: Int, bytes: Int) {
        guard let b = buffers[name] else { throw QwenVisionError.missingTensor(name) }
        return (b, 0, b.length)
    }
}

/// Declares each tensor's real size but hands out a 16-byte buffer.
final class QwenShortWeights: QwenVisionWeights {
    private let base: QwenVisionWeights
    var patchWeightOrder: QwenVisionConfig.PatchWeightOrder { base.patchWeightOrder }
    init(_ base: QwenVisionWeights) { self.base = base }

    func tensor(_ name: String) throws -> (buffer: MTLBuffer, offset: Int, bytes: Int) {
        let t = try base.tensor(name)
        let tiny = t.buffer.device.makeBuffer(length: 16, options: .storageModeShared)!
        return (tiny, 0, t.bytes)
    }
}

func qwenBF16Bits(_ x: Float) -> UInt16 {
    let bits = x.bitPattern
    return UInt16((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16)
}

func qwenBF16Round(_ x: Float) -> Float { Float(bitPattern: UInt32(qwenBF16Bits(x)) << 16) }

/// Grid (row, column) of sequence row `i` in window order.
func qwenWindowPosition(_ i: Int, gridW: Int, merge: Int) -> (Int, Int) {
    let blocksW = gridW / merge
    return (i / (merge * merge * blocksW) * merge + i / merge % merge,
            i / (merge * merge) % blocksW * merge + i % merge)
}
