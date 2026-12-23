import Accelerate
import Foundation
import Metal
import Testing
@testable import TurboFieldfare
import TurboFieldfareFormat

/// The real Qwen towers from the installed packs against Transformers'
/// float32 runs (`Scripts/qwen36/vision_reference.py tower`,
/// `Scripts/qwen4/vision_reference.py`). Each needs its text model, its
/// companion and the reference states under `scratch/`, and is left out
/// without them.
@Suite(.serialized, .enabled(if: !QwenRealTowerInputs.installed.isEmpty))
struct QwenVisionRealTowerTests {
    /// Phase 2 limits at the merger (plan, phase 0): about twice the planned
    /// arithmetic's worst distance from float32 over the three crops.
    static let maxRelRMS = 0.025
    static let minRowCosine = 0.95
    static let maxRowRel = 0.46

    @Test(arguments: QwenRealTowerInputs.installed)
    func mergerStaysWithinThePhase2Limits(tower: QwenRealTowerInputs) throws {
        let ctx = try MetalContext()
        let pack = try QwenVisionPack.open(
            textModelURL: URL(fileURLWithPath: tower.textModel), context: ctx)
        #expect(pack.config == tower.config)
        let encoder = try QwenVisionEncoder(context: ctx, config: pack.config)
        let folded = try pack.foldedPatchWeight(using: encoder)
        #expect(folded.bytes == 1_152 * 768 * 4)
        for crop in tower.crops {
            let file = try SafetensorsFile(path: "\(tower.reference)/tower-\(crop).safetensors")
            let (pixels, height, width) = try QwenRealTowerInputs.pixels(file)
            let pixelBuffer = try #require(pixels.withUnsafeBytes {
                ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
            })
            var states: [String: [Float]] = [:]
            let watched: Set<String> = ["patch_embed", "position", "block_0", "block_13", "block_26", "merger"]
            let output = try encoder.encode(pixels: pixelBuffer, height: height, width: width,
                                            weights: pack, folded: folded) { name, values in
                if watched.contains(name) { states[name] = values }
            }
            for name in ["patch_embed", "position", "block_0", "block_13", "block_26", "merger"] {
                let width = name == "merger" ? 2_048 : 1_152
                let ours = try #require(states[name])
                let fp32 = try file.floats("fp32.\(name)")
                let planned = try file.floats("metal.\(name)")
                let d = RowDistance(ours, fp32, width: width)
                let p = RowDistance(planned, fp32, width: width)
                let o = RowDistance(ours, planned, width: width)
                print(String(format: "qwen-vision real \(tower.name) %@ %@: ours rel_rms %.4f min_cos %.5f max_row_rel %.4f"
                             + " | planned (CPU) %.4f %.5f %.4f | ours vs planned %.4f %.5f %.4f",
                             crop, name, d.relRMS, d.minCosine, d.maxRowRel,
                             p.relRMS, p.minCosine, p.maxRowRel, o.relRMS, o.minCosine, o.maxRowRel))
                if name == "merger" {
                    #expect(output.tokenCount * 2_048 == fp32.count)
                    #expect(d.relRMS <= Self.maxRelRMS, "\(crop) \(d)")
                    #expect(d.minCosine >= Self.minRowCosine, "\(crop) \(d)")
                    #expect(d.maxRowRel <= Self.maxRowRel, "\(crop) \(d)")
                    let (row, margin) = QwenRealTowerInputs.ownRowMargin(ours, fp32, width: width)
                    print(String(format: "qwen-vision real \(tower.name) %@ merger: smallest own-row margin %.4f at row %d",
                                 crop, margin, row))
                    #expect(margin > 0, "\(crop): row \(row) is closer to another reference row")
                }
            }
            // Timed without observation: 29 command buffers (embedding, 27
            // blocks, merger), each waited for; GPU time is their sum.
            let start = DispatchTime.now().uptimeNanoseconds
            let timed = try encoder.encode(pixels: pixelBuffer, height: height, width: width,
                                           weights: pack, folded: folded)
            let wall = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
            let first = try #require(states["merger"])
            let again = Array(UnsafeBufferPointer(
                start: timed.buffer.contents().bindMemory(to: Float.self, capacity: first.count),
                count: first.count))
            #expect(again.map(\.bitPattern) == first.map(\.bitPattern),
                    "\(crop): a second run differs")
            print("qwen-vision real \(tower.name) \(crop): \(timed.tokenCount) tokens, summed GPU "
                  + String(format: "%.1f ms, wall %.1f ms", Double(timed.gpuNanoseconds) / 1e6, wall))
        }
    }
}

struct QwenRealTowerInputs: Sendable, CustomTestStringConvertible {
    let name: String
    let config: QwenVisionConfig
    let crops: [String]
    var textModel: String { "scratch/\(name).gturbo" }
    var pack: String { "scratch/\(name).vision.gturbo" }
    var reference: String { "scratch/\(name)-vision-ref" }
    var testDescription: String { name }

    static let installed = [
        QwenRealTowerInputs(name: "qwen36", config: .qwen36, crops: ["224x224", "640x480", "1280x800"]),
        QwenRealTowerInputs(name: "qwen4", config: .qwen4, crops: ["224x224", "640x480"]),
    ].filter(\.exist)

    var exist: Bool {
        FileManager.default.fileExists(atPath: textModel + "/manifest.json")
            && FileManager.default.fileExists(atPath: pack + "/manifest.json")
            && crops.allSatisfy {
                FileManager.default.fileExists(atPath: "\(reference)/tower-\($0).safetensors")
            }
    }

    /// The reference's `pixel_values` (window-ordered patches, each
    /// (C, T, 16, 16)) back as one float32 (C, H, W) image. Both temporal
    /// copies must agree: a still image repeats its frame.
    static func pixels(_ file: SafetensorsFile) throws -> ([Float], height: Int, width: Int) {
        let patches = try file.floats("pixel_values")
        let shape = try file.shape("pixel_values")
        let (grid, _) = try file.range("grid_thw")
        try #require(grid == "I32")
        let thw = file.data[try file.range("grid_thw").range].withUnsafeBytes {
            Array($0.bindMemory(to: Int32.self)).map(Int.init)
        }
        try #require(thw.count == 3 && thw[0] == 1 && shape == [thw[1] * thw[2], 3 * 2 * 16 * 16])
        let gridH = thw[1], gridW = thw[2], height = gridH * 16, width = gridW * 16
        var image = [Float](repeating: .nan, count: 3 * height * width)
        for n in 0..<(gridH * gridW) {
            let (r, c) = qwenWindowPosition(n, gridW: gridW, merge: 2)
            for ch in 0..<3 { for py in 0..<16 { for px in 0..<16 {
                let v0 = patches[n * 1_536 + ((ch * 2) * 16 + py) * 16 + px]
                let v1 = patches[n * 1_536 + ((ch * 2 + 1) * 16 + py) * 16 + px]
                try #require(v0 == v1, "temporal copies differ at patch \(n)")
                image[(ch * height + r * 16 + py) * width + c * 16 + px] = v0
            } } }
        }
        try #require(image.allSatisfy { $0.isFinite })
        return (image, height, width)
    }

    /// For every row, cosine to its own reference row minus the best cosine
    /// to any other; returns the row with the smallest margin.
    static func ownRowMargin(_ test: [Float], _ ref: [Float], width: Int) -> (row: Int, margin: Double) {
        let rows = ref.count / width
        func unit(_ v: [Float], _ r: Int) -> [Double] {
            let slice = v[(r * width)..<((r + 1) * width)].map(Double.init)
            let norm = slice.reduce(0) { $0 + $1 * $1 }.squareRoot()
            return slice.map { $0 / norm }
        }
        let t = (0..<rows).flatMap { unit(test, $0) }, f = (0..<rows).flatMap { unit(ref, $0) }
        // cosines[i·rows + j] = test row i · reference row j.
        var cosines = [Double](repeating: 0, count: rows * rows)
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(rows), Int32(rows), Int32(width),
                    1, t, Int32(width), f, Int32(width), 0, &cosines, Int32(rows))
        var worst = (row: 0, margin: Double.infinity)
        for i in 0..<rows {
            var own = 0.0, other = -Double.infinity
            for j in 0..<rows {
                let cosine = cosines[i * rows + j]
                if i == j { own = cosine } else { other = max(other, cosine) }
            }
            let margin = rows > 1 ? own - other : own
            if !(margin >= worst.margin) { worst = (i, margin) }
        }
        return worst
    }
}
