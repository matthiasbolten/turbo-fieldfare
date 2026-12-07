import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// Decode-shaped timing of the routed-expert kernels at Inkling 2 Mini's
/// sizes (D 2304, F 1152, 8 experts per token). A diagnostic, not a test:
/// it runs only with `TURBO_FIELDFARE_INKLING_EXPERT_BENCH=1` and prints GPU
/// time and effective read bandwidth. The expert pool (about 0.9 GB for
/// NVFP4) is larger than the system cache, so the weights come from DRAM as
/// in a real decode.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["TURBO_FIELDFARE_INKLING_EXPERT_BENCH"] == "1"))
struct InklingExpertKernelBenchmark {
    let ctx: MetalContext
    let kernels: InklingKernels

    init() throws {
        ctx = try MetalContext()
        kernels = try InklingKernels(context: ctx)
    }

    @Test(arguments: [ExpertQuantFormat.Mode.nvfp4, .mxfp8])
    func decodeExpertKernels(mode: ExpertQuantFormat.Mode) throws {
        let d = 2304, f = 1152, k = 8, sets = mode == .nvfp4 ? 24 : 12
        let nv = mode == .nvfp4
        let format = nv ? ExpertQuantFormat(mode: .nvfp4, bits: 4, groupSize: 16)
                        : ExpertQuantFormat(mode: .mxfp8, bits: 8, groupSize: 32)
        let guW = nv ? 2 * f * d / 2 : 2 * f * d, guS = nv ? 2 * f * d / 16 : 2 * f * d / 32
        let dnW = nv ? d * f / 2 : d * f, dnS = nv ? d * f / 16 : d * f / 32
        var cursor = 0
        func place(_ n: Int) -> Int { let at = cursor; cursor = (cursor + n + 63) / 64 * 64; return at }
        let offsets = InklingExpertOffsets(
            gateUpWeights: UInt32(place(guW)), gateUpScales: UInt32(place(guS)),
            gateUpGlobalScale: UInt32(place(4)), downWeights: UInt32(place(dnW)),
            downScales: UInt32(place(dnS)), downGlobalScale: UInt32(place(4)))
        let stride = (cursor + 16_383) / 16_384 * 16_384
        // One arena like the slot buffers; every expert gets valid scales.
        var rng = SeededRandom(seed: 77)
        var template = [UInt8](repeating: 0, count: cursor)
        for i in 0..<cursor { template[i] = UInt8.random(in: 0...255, using: &rng) & (nv ? 0xFF : 0xF7) }
        for (at, n) in [(offsets.gateUpScales, guS), (offsets.downScales, dnS)] {
            for i in 0..<n { template[Int(at) + i] = nv ? UInt8.random(in: 0x10...0x3F, using: &rng)
                                                        : UInt8.random(in: 121...125, using: &rng) }
        }
        for at in [offsets.gateUpGlobalScale, offsets.downGlobalScale] {
            withUnsafeBytes(of: Float(500)) { for (i, b) in $0.enumerated() { template[Int(at) + i] = b } }
        }
        let arena = try #require(ctx.device.makeBuffer(length: sets * k * stride, options: .storageModeShared))
        for e in 0..<(sets * k) {
            template.withUnsafeBytes { arena.contents().advanced(by: e * stride).copyMemory(from: $0.baseAddress!, byteCount: cursor) }
        }
        var pairs: [UInt32] = []
        for g in 0..<k { pairs += [UInt32(g), UInt32(g)] }
        let assign = try #require(ctx.device.makeBuffer(bytes: pairs, length: pairs.count * 4, options: .storageModeShared))
        let x = (0..<d).map { _ in Float16(Float.random(in: -1...1, using: &rng)) }
        let xBuf = try #require(ctx.device.makeBuffer(bytes: x, length: d * 2, options: .storageModeShared))
        let routeWeights = [Float](repeating: 0.125, count: k)
        let wBuf = try #require(ctx.device.makeBuffer(bytes: routeWeights, length: k * 4, options: .storageModeShared))
        let acts = try #require(ctx.device.makeBuffer(length: k * f * 2, options: .storageModeShared))
        let partial = try #require(ctx.device.makeBuffer(length: k * d * 4, options: .storageModeShared))
        let out = try #require(ctx.device.makeBuffer(length: d * 4, options: .storageModeShared))
        func slots(_ set: Int) -> [(buffer: MTLBuffer, offset: Int)] {
            (0..<k).map { (buffer: arena, offset: (set * k + $0) * stride) }
        }

        enum Part: String, CaseIterable { case gateUp = "gate_up", down, both }
        let rounds = 8
        // Decode splits a visit into cache hits and misses; with 32 slots the
        // miss group usually holds one or two experts.
        let runs: [(Part, Int)] = Part.allCases.map { ($0, k) } + [(.both, 1), (.both, 2), (.both, 4), (.both, 6)]
        for (part, count) in runs {
            var times: [Double] = []
            for _ in 0..<(rounds + 1) {
                let cb = try #require(ctx.queue.makeCommandBuffer())
                kernels.beginSharedEncoder(cb)
                for set in 0..<sets {
                    if part != .down {
                        kernels.encodeExpertGroupedGateUp(
                            commandBuffer: cb, format: format, slots: slots(set), offsets: offsets,
                            x: xBuf, acts: acts, assignments: assign, assignmentsOffset: 0, count: count,
                            d: d, f: f, k: k, gateSoftcap: 4, upSoftcap: 25)
                    }
                    if part != .gateUp {
                        kernels.encodeExpertGroupedDown(
                            commandBuffer: cb, format: format, slots: slots(set), offsets: offsets,
                            acts: acts, weights: wBuf, partial: partial, assignments: assign,
                            assignmentsOffset: 0, count: count, d: d, f: f, k: k)
                    }
                    if part == .both {
                        kernels.encodeMoEReduce(commandBuffer: cb, partial: partial, out: out, d: d, k: k, rows: 1)
                    }
                }
                kernels.endSharedEncoder()
                cb.commit()
                cb.waitUntilCompleted()
                #expect(cb.status == .completed)
                times.append(cb.gpuEndTime - cb.gpuStartTime)
            }
            times.removeFirst()   // warmup
            times.sort()
            let median = times[times.count / 2] / Double(sets)
            let bytes = Double(count) * Double(part == .gateUp ? guW + guS : part == .down ? dnW + dnS : guW + guS + dnW + dnS)
            print(String(format: "[expert-bench %@ %@ x%d] %.1f us per visit, %.0f GB/s (min %.1f, max %.1f us)",
                         nv ? "nvfp4" : "mxfp8", part.rawValue, count, median * 1e6, bytes / median / 1e9,
                         times.first! / Double(sets) * 1e6, times.last! / Double(sets) * 1e6))
        }
    }
}
