import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// Chunk (multi-row) forms of the Inkling kernels: each must equal its
/// single-row form applied row by row.
@Suite(.serialized) struct InklingChunkKernelTests {
    let ctx: MetalContext
    let kernels: InklingKernels

    init() throws {
        ctx = try MetalContext()
        kernels = try InklingKernels(context: ctx)
    }

    @Test(arguments: [false, true])
    func shortConvRowsEqualSequentialSteps(dynamic: Bool) throws {
        let c = 64, k = 4, heads = 2, rows = 5
        var rng = SeededRandom(seed: dynamic ? 202 : 201)
        let w = (0..<(c * k)).map { _ in Float.random(in: -1...1, using: &rng) }
        let x = (0..<(rows * c)).map { _ in Float.random(in: -2...2, using: &rng) }
        let dyn = (0..<(rows * heads * k)).map { _ in Float.random(in: -0.5...0.5, using: &rng) }
        let wBuf = bf16Buffer(w)
        let initial = (0..<((k - 1) * c)).map { _ in Float.random(in: -1...1, using: &rng) }

        // Chunk.
        let chunkState = floatBuffer(initial)
        let chunkOut = buffer(rows * c * 4)
        run { cb in
            if dynamic {
                kernels.encodeShortConvDynamic(commandBuffer: cb, x: halfBuffer(x), staticW: wBuf,
                                               staticWOffset: 0, dyn: halfBuffer(dyn), state: chunkState,
                                               out: chunkOut, channels: c, kernel: k, heads: heads, rows: rows)
            } else {
                kernels.encodeShortConvStatic(commandBuffer: cb, x: halfBuffer(x), inputIsFloat: false,
                                              w: wBuf, wOffset: 0, state: chunkState, out: chunkOut,
                                              channels: c, kernel: k, rows: rows)
            }
        }
        // Row by row.
        let stepState = floatBuffer(initial)
        var stepped: [Float] = []
        for r in 0..<rows {
            let out = buffer(c * 4)
            let xr = Array(x[(r * c)..<((r + 1) * c)])
            let dr = Array(dyn[(r * heads * k)..<((r + 1) * heads * k)])
            run { cb in
                if dynamic {
                    kernels.encodeShortConvDynamic(commandBuffer: cb, x: halfBuffer(xr), staticW: wBuf,
                                                   staticWOffset: 0, dyn: halfBuffer(dr), state: stepState,
                                                   out: out, channels: c, kernel: k, heads: heads)
                } else {
                    kernels.encodeShortConvStatic(commandBuffer: cb, x: halfBuffer(xr), inputIsFloat: false,
                                                  w: wBuf, wOffset: 0, state: stepState, out: out,
                                                  channels: c, kernel: k)
                }
            }
            stepped += readFloat(out, count: c)
        }
        #expect(readFloat(chunkOut, count: rows * c) == stepped)
        #expect(readFloat(chunkState, count: (k - 1) * c) == readFloat(stepState, count: (k - 1) * c))
    }

    @Test(arguments: [(window: 4, p0: 6), (window: 0, p0: 3)])
    func attentionRowsEqualSingleRows(window: Int, p0: Int) throws {
        let qHeads = 4, kvHeads = 2, dim = 64, rows = 5, buckets = 5
        let capacity = window > 0 ? window + rows - 1 : 16
        var rng = SeededRandom(seed: UInt64(300 + window))
        // Cache holding positions up to p0 + rows - 1 in slot p % capacity.
        let kc = (0..<(kvHeads * capacity * dim)).map { _ in Float.random(in: -1...1, using: &rng) }
        let vc = (0..<(kvHeads * capacity * dim)).map { _ in Float.random(in: -1...1, using: &rng) }
        let q = (0..<(rows * qHeads * dim)).map { _ in Float.random(in: -1...1, using: &rng) }
        let bias = (0..<(rows * qHeads * buckets)).map { _ in Float.random(in: -1...1, using: &rng) }
        let sinks = (0..<(rows * qHeads)).map { _ in Float.random(in: -1...1, using: &rng) }
        let gate = (0..<(rows * qHeads * dim)).map { _ in Float.random(in: -2...2, using: &rng) }
        let kBuf = halfBuffer(kc), vBuf = halfBuffer(vc)
        let chunk = buffer(rows * qHeads * dim * 2)
        run { cb in
            kernels.encodeAttention(commandBuffer: cb, q: floatBuffer(q), kCache: kBuf, vCache: vBuf,
                                    bias: floatBuffer(bias), sinks: halfBuffer(sinks), gate: halfBuffer(gate),
                                    out: chunk, qHeads: qHeads, kvHeads: kvHeads, headDim: dim,
                                    capacity: capacity, p0: p0, rows: rows, window: window,
                                    buckets: buckets, scale: 0.125)
        }
        var single: [Float] = []
        for r in 0..<rows {
            let out = buffer(qHeads * dim * 2)
            func part(_ v: [Float], _ n: Int) -> MTLBuffer { floatBuffer(Array(v[(r * n)..<((r + 1) * n)])) }
            func partHalf(_ v: [Float], _ n: Int) -> MTLBuffer { halfBuffer(Array(v[(r * n)..<((r + 1) * n)])) }
            run { cb in
                kernels.encodeAttention(commandBuffer: cb, q: part(q, qHeads * dim), kCache: kBuf, vCache: vBuf,
                                        bias: part(bias, qHeads * buckets), sinks: partHalf(sinks, qHeads),
                                        gate: partHalf(gate, qHeads * dim), out: out,
                                        qHeads: qHeads, kvHeads: kvHeads, headDim: dim,
                                        capacity: capacity, p0: p0 + r, window: window,
                                        buckets: buckets, scale: 0.125)
            }
            single += readHalf(out, count: qHeads * dim)
        }
        #expect(readHalf(chunk, count: rows * qHeads * dim) == single)
    }

    @Test func routerRowsEqualSingleRows() throws {
        let e = 40, d = 64, k = 8, rows = 3
        var rng = SeededRandom(seed: 401)
        let w = floatBuffer((0..<(e * d)).map { _ in Float.random(in: -0.3...0.3, using: &rng) })
        let bias = floatBuffer((0..<e).map { _ in Float.random(in: -0.2...0.2, using: &rng) })
        let x = (0..<(rows * d)).map { _ in Float.random(in: -1...1, using: &rng) }
        let indices = buffer(rows * k * 4), weights = buffer(rows * k * 4)
        run { cb in
            kernels.encodeRouter(commandBuffer: cb, w: w, wOffset: 0, bias: bias, biasOffset: 0,
                                 x: halfBuffer(x), logits: buffer(rows * e * 4), indices: indices,
                                 weights: weights, experts: e, d: d, topK: k, routeScale: 8, rows: rows)
        }
        for r in 0..<rows {
            let i1 = buffer(k * 4), w1 = buffer(k * 4)
            run { cb in
                kernels.encodeRouter(commandBuffer: cb, w: w, wOffset: 0, bias: bias, biasOffset: 0,
                                     x: halfBuffer(Array(x[(r * d)..<((r + 1) * d)])), logits: buffer(e * 4),
                                     indices: i1, weights: w1, experts: e, d: d, topK: k, routeScale: 8)
            }
            #expect(readU32(indices, count: rows * k)[(r * k)..<((r + 1) * k)] == readU32(i1, count: k)[...])
            #expect(readFloat(weights, count: rows * k)[(r * k)..<((r + 1) * k)] == readFloat(w1, count: k)[...])
        }
    }

    /// The second shape gives the NVFP4 kernels several, uneven passes per
    /// lane (33 gate/up and 11 down chunks) and a last threadgroup only
    /// partly filled with down rows (3 * 528 rows, 32 per threadgroup).
    /// MXFP8 needs multiples of 32 there (544 and 160).
    @Test(arguments: [ExpertQuantFormat.Mode.nvfp4, .mxfp8], [false, true])
    func groupedExpertsEqualPerTokenExperts(mode: ExpertQuantFormat.Mode, wide: Bool) throws {
        let nvfp4 = mode == .nvfp4
        let d = wide ? (nvfp4 ? 528 : 544) : 128, f = wide ? (nvfp4 ? 176 : 160) : 64
        let k = wide ? 1 : 2, rows = 3, pool = 4
        let format = mode == .nvfp4
            ? ExpertQuantFormat(mode: .nvfp4, bits: 4, groupSize: 16)
            : ExpertQuantFormat(mode: .mxfp8, bits: 8, groupSize: 32)
        var rng = SeededRandom(seed: mode == .nvfp4 ? 501 : 502)
        // Blob layout: gate_up weights, scales, global | down weights, scales, global.
        let nv = mode == .nvfp4
        let guW = nv ? 2 * f * d / 2 : 2 * f * d, guS = nv ? 2 * f * d / 16 : 2 * f * d / 32
        let dnW = nv ? d * f / 2 : d * f, dnS = nv ? d * f / 16 : d * f / 32
        var cursor = 0
        func place(_ n: Int) -> Int { let at = cursor; cursor = (cursor + n + 63) / 64 * 64; return at }
        let offsets = InklingExpertOffsets(
            gateUpWeights: UInt32(place(guW)), gateUpScales: UInt32(place(guS)),
            gateUpGlobalScale: UInt32(place(4)), downWeights: UInt32(place(dnW)),
            downScales: UInt32(place(dnS)), downGlobalScale: UInt32(place(4)))
        let blobs: [MTLBuffer] = (0..<pool).map { _ in
            var bytes = [UInt8](repeating: 0, count: cursor)
            for i in 0..<cursor { bytes[i] = UInt8.random(in: 0...255, using: &rng) & (nv ? 0xFF : 0xF7) }
            for (at, n) in [(offsets.gateUpScales, guS), (offsets.downScales, dnS)] {
                for i in 0..<n { bytes[Int(at) + i] = nv ? UInt8.random(in: 0x10...0x3F, using: &rng)
                                                         : UInt8.random(in: 121...125, using: &rng) }
            }
            for at in [offsets.gateUpGlobalScale, offsets.downGlobalScale] {
                withUnsafeBytes(of: Float(500)) { for (i, b) in $0.enumerated() { bytes[Int(at) + i] = b } }
            }
            return ctx.device.makeBuffer(bytes: bytes, length: bytes.count, options: .storageModeShared)!
        }
        let choices = wide ? [[2], [1], [3]] : [[2, 0], [1, 2], [3, 1]]
        let routeWeights = (0..<(rows * k)).map { _ in Float.random(in: 0.2...2, using: &rng) }
        let x = (0..<(rows * d)).map { _ in Float.random(in: -1...1, using: &rng) }

        // Grouped: the distinct experts in one table.
        let distinct = wide ? [2, 1, 3] : [2, 0, 1, 3]
        var pairs: [UInt32] = []
        for (g, e) in choices.flatMap({ $0 }).enumerated() {
            pairs += [UInt32(g), UInt32(distinct.firstIndex(of: e)!)]
        }
        let assign = ctx.device.makeBuffer(bytes: pairs, length: pairs.count * 4, options: .storageModeShared)!
        let acts = buffer(rows * k * f * 2), partial = buffer(rows * k * d * 4), out = buffer(rows * d * 4)
        let slots = distinct.map { (buffer: blobs[$0], offset: 0) }
        run { cb in
            kernels.encodeExpertGroupedGateUp(commandBuffer: cb, format: format, slots: slots, offsets: offsets,
                                              x: halfBuffer(x), acts: acts, assignments: assign,
                                              assignmentsOffset: 0, count: rows * k, d: d, f: f, k: k,
                                              gateSoftcap: 4, upSoftcap: 25)
            kernels.encodeExpertGroupedDown(commandBuffer: cb, format: format, slots: slots, offsets: offsets,
                                            acts: acts, weights: floatBuffer(routeWeights), partial: partial,
                                            assignments: assign, assignmentsOffset: 0, count: rows * k,
                                            d: d, f: f, k: k)
            kernels.encodeMoEReduce(commandBuffer: cb, partial: partial, out: out, d: d, k: k, rows: rows)
        }
        // Per token with the decode kernels.
        var expected: [Float] = []
        for r in 0..<rows {
            let a1 = buffer(k * f * 2), o1 = buffer(d * 4)
            run { cb in
                let tokenSlots = choices[r].map { (buffer: blobs[$0], offset: 0) }
                kernels.encodeExpertGateUp(commandBuffer: cb, format: format, slots: tokenSlots, offsets: offsets,
                                           x: halfBuffer(Array(x[(r * d)..<((r + 1) * d)])), acts: a1,
                                           d: d, f: f, gateSoftcap: 4, upSoftcap: 25)
                kernels.encodeExpertDown(commandBuffer: cb, format: format, slots: tokenSlots, offsets: offsets,
                                         acts: a1, weights: floatBuffer(Array(routeWeights[(r * k)..<((r + 1) * k)])),
                                         out: o1, d: d, f: f)
            }
            expected += readFloat(o1, count: d)
        }
        // The NVFP4 grouped kernels split rows over 16 (gate/up) or 8 (down)
        // lanes, so their FP32 sums run in another order than the per-token
        // kernels; an activation can then round to a neighbouring FP16 value.
        // That stays near 1e-4 relative, while a skipped chunk would be 1e-2.
        let got = readFloat(out, count: rows * d)
        let tolerance: Float = nvfp4 && wide ? 1e-4 : 1e-5
        for (g, e) in zip(got, expected) {
            #expect(abs(g - e) <= tolerance * max(1, abs(e)), "grouped \(g) vs per-token \(e)")
        }
    }

    // MARK: - Helpers

    private func run(_ body: (MTLCommandBuffer) -> Void) {
        let cb = ctx.queue.makeCommandBuffer()!
        body(cb)
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.status == .completed, "command buffer error: \(String(describing: cb.error))")
    }

    private func buffer(_ bytes: Int) -> MTLBuffer {
        ctx.device.makeBuffer(length: bytes, options: .storageModeShared)!
    }

    private func floatBuffer(_ values: [Float]) -> MTLBuffer {
        ctx.device.makeBuffer(bytes: values, length: values.count * 4, options: .storageModeShared)!
    }

    private func halfBuffer(_ values: [Float]) -> MTLBuffer {
        let halves = values.map { Float16($0) }
        return ctx.device.makeBuffer(bytes: halves, length: halves.count * 2, options: .storageModeShared)!
    }

    private func bf16Buffer(_ values: [Float]) -> MTLBuffer {
        let bits = values.map { UInt16(truncatingIfNeeded: $0.bitPattern >> 16) }
        return ctx.device.makeBuffer(bytes: bits, length: bits.count * 2, options: .storageModeShared)!
    }

    private func readFloat(_ buffer: MTLBuffer, count: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: buffer.contents().bindMemory(to: Float.self, capacity: count), count: count))
    }

    private func readHalf(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let p = buffer.contents().bindMemory(to: Float16.self, capacity: count)
        return (0..<count).map { Float(p[$0]) }
    }

    private func readU32(_ buffer: MTLBuffer, count: Int) -> [UInt32] {
        Array(UnsafeBufferPointer(start: buffer.contents().bindMemory(to: UInt32.self, capacity: count), count: count))
    }
}
