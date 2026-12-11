import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// The real Inkling 2 tower against mlx-lm's float32 run (Phase 1,
/// `Scripts/inkling2/vision_reference.py tower`). Needs the mlx checkpoint in
/// `scratch/inkling2-mlx` and the reference states in
/// `scratch/inkling2-vision-ref`; skipped without them.
@Suite(.serialized, .enabled(if: InklingRealTowerInputs.exist))
struct InklingVisionRealTowerTests {
    static let checkpoint = InklingRealTowerInputs.checkpoint
    static let reference = InklingRealTowerInputs.reference
    static let crops = InklingRealTowerInputs.crops

    /// Phase 2 limits at the merger (plan, Phase 1): about twice mlx-lm's
    /// worst BF16 deviation from float32 over the three crops.
    static let maxRelRMS = 0.075
    static let minRowCosine = 0.985
    static let maxRowRel = 0.24

    @Test func mergerStaysWithinThePhase2Limits() throws {
        let ctx = try MetalContext()
        let weights = try CheckpointWeights(device: ctx.device, directory: Self.checkpoint)
        let encoder = try InklingVisionEncoder(context: ctx)
        for crop in Self.crops {
            let file = try SafetensorsFile(path: "\(Self.reference)/tower-\(crop).safetensors")
            let pixels = try file.floats("pixel_values")
            let shape = try file.shape("pixel_values")
            let pixelBuffer = try #require(pixels.withUnsafeBytes {
                ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count,
                                      options: .storageModeShared)
            })
            var states: [String: [Float]] = [:]
            let watched: Set<String> = ["layer_0", "layer_11", "layer_22", "merger"]
            let output = try encoder.encode(pixels: pixelBuffer, height: shape[1], width: shape[2],
                                            weights: weights) { name, values in
                if watched.contains(name) { states[name] = values }
            }
            for name in ["layer_0", "layer_11", "layer_22", "merger"] {
                let fp32 = try file.floats("fp32.\(name)")
                let mlx = try file.floats("bf16.\(name)")
                let width = name == "merger" ? 2_304 : 1_024
                let ours = try #require(states[name])
                let d = RowDistance(ours, fp32, width: width)
                let m = RowDistance(mlx, fp32, width: width)
                print(String(format: "inkling-vision real %@ %@: ours rel_rms %.4f min_cos %.5f "
                             + "max_row_rel %.4f | mlx bf16 rel_rms %.4f min_cos %.5f max_row_rel %.4f",
                             crop, name, d.relRMS, d.minCosine, d.maxRowRel,
                             m.relRMS, m.minCosine, m.maxRowRel))
                if name == "merger" {
                    #expect(output.tokenCount * 2_304 == fp32.count)
                    #expect(d.relRMS <= Self.maxRelRMS, "\(crop) \(d)")
                    #expect(d.minCosine >= Self.minRowCosine, "\(crop) \(d)")
                    #expect(d.maxRowRel <= Self.maxRowRel, "\(crop) \(d)")
                }
            }
            print("inkling-vision real \(crop): \(output.tokenCount) tokens, GPU "
                  + String(format: "%.1f ms", Double(output.gpuNanoseconds) / 1e6))
        }
    }
}

/// The installed pack (`--vision-source scratch/inkling2-mlx`) gives the
/// same tower as the checkpoint, and each family refuses the other's pack.
@Suite(.serialized, .enabled(if: InklingRealTowerInputs.packExists))
struct InklingVisionPackTests {
    @Test func packWeightsGiveTheCheckpointResult() throws {
        let ctx = try MetalContext()
        let pack = try InklingVisionPack.open(
            textModelURL: URL(fileURLWithPath: InklingRealTowerInputs.textModel), context: ctx)
        #expect(pack.config == .inkling2Mini)
        let checkpoint = try CheckpointWeights(device: ctx.device,
                                               directory: InklingRealTowerInputs.checkpoint)
        let encoder = try InklingVisionEncoder(context: ctx)
        let file = try SafetensorsFile(
            path: "\(InklingRealTowerInputs.reference)/tower-landscape-330x170.safetensors")
        let pixels = try file.floats("pixel_values")
        let shape = try file.shape("pixel_values")
        let buffer = try #require(pixels.withUnsafeBytes {
            ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
        })
        func run(_ weights: InklingVisionWeights) throws -> [Float] {
            let out = try encoder.encode(pixels: buffer, height: shape[1], width: shape[2],
                                         weights: weights)
            let p = out.buffer.contents().bindMemory(to: Float.self, capacity: out.tokenCount * 2_304)
            return Array(UnsafeBufferPointer(start: p, count: out.tokenCount * 2_304))
        }
        let fromPack = try run(pack)
        #expect(fromPack == (try run(checkpoint)))
        let d = RowDistance(fromPack, try file.floats("fp32.merger"), width: 2_304)
        #expect(d.relRMS <= InklingVisionRealTowerTests.maxRelRMS
                && d.maxRowRel <= InklingVisionRealTowerTests.maxRowRel, "\(d)")
    }

    @Test func eachFamilyRefusesTheOthersPack() throws {
        let ctx = try MetalContext()
        let inklingText = URL(fileURLWithPath: InklingRealTowerInputs.textModel)
        let inklingPack = URL(fileURLWithPath: InklingRealTowerInputs.pack)
        // The Gemma store refuses the Inkling pack by its kind, before any
        // tensor is read.
        #expect(throws: VisionPackError.wrongModelFamily(
            expected: "gemma4_vision_companion", actual: "inkling2_vision_companion")) {
            _ = try VisionWeightStore.open(
                directoryURL: inklingPack, compatibleTextSourceSnapshotHash: "x",
                compatibleTextManifestSha256: String(repeating: "0", count: 64))
        }
        let gemmaText = URL(fileURLWithPath: "scratch/gemma4.gturbo")
        if FileManager.default.fileExists(atPath: gemmaText.path) {
            // Gemma's runtime with the Inkling pack, and the Inkling reader
            // with Gemma's text model, both fail closed.
            #expect(throws: (any Error).self) {
                _ = try VisionRuntime.open(textModelURL: gemmaText, context: ctx,
                                           visionPackURL: inklingPack)
            }
            #expect(throws: (any Error).self) {
                _ = try InklingVisionPack.open(textModelURL: gemmaText, context: ctx)
            }
            let gemmaPack = URL(fileURLWithPath: "scratch/gemma4.vision.gturbo")
            if FileManager.default.fileExists(atPath: gemmaPack.path) {
                #expect(throws: (any Error).self) {
                    _ = try InklingVisionPack.open(textModelURL: inklingText, context: ctx,
                                                   visionPackURL: gemmaPack)
                }
            }
        }
    }
}

enum InklingRealTowerInputs {
    static let textModel = "scratch/inkling2.gturbo"
    static let pack = "scratch/inkling2.vision.gturbo"
    static var packExists: Bool {
        exist && FileManager.default.fileExists(atPath: pack + "/manifest.json")
            && FileManager.default.fileExists(atPath: textModel + "/manifest.json")
    }
    static let checkpoint = "scratch/inkling2-mlx"
    static let reference = "scratch/inkling2-vision-ref"
    static let crops = ["square-200", "landscape-330x170", "photo-640x480"]
    static var exist: Bool {
        FileManager.default.fileExists(atPath: checkpoint + "/model.safetensors.index.json")
            && crops.allSatisfy {
                FileManager.default.fileExists(atPath: "\(reference)/tower-\($0).safetensors")
            }
    }
}

struct RowDistance: CustomStringConvertible {
    let relRMS: Double
    let minCosine: Double
    let maxRowRel: Double

    init(_ test: [Float], _ ref: [Float], width: Int) {
        precondition(test.count == ref.count && ref.count % width == 0)
        var diff = 0.0, norm = 0.0, worstRow = 0.0, cosine = 1.0
        for row in 0..<(ref.count / width) {
            var rowDiff = 0.0, rowNorm = 0.0, testNorm = 0.0, dot = 0.0
            for e in (row * width)..<((row + 1) * width) {
                let t = Double(test[e]), r = Double(ref[e])
                rowDiff += (t - r) * (t - r)
                rowNorm += r * r
                testNorm += t * t
                dot += t * r
            }
            diff += rowDiff
            norm += rowNorm
            worstRow = max(worstRow, (rowDiff / rowNorm).squareRoot())
            cosine = min(cosine, dot / (rowNorm * testNorm).squareRoot())
        }
        let rms = (diff / norm).squareRoot()
        // NaN fails every limit.
        relRMS = rms.isFinite ? rms : .infinity
        maxRowRel = worstRow.isFinite ? worstRow : .infinity
        minCosine = cosine.isFinite ? cosine : -.infinity
    }

    var description: String { "rel_rms \(relRMS), min_cos \(minCosine), max_row_rel \(maxRowRel)" }
}

/// Minimal reader for the reference files and the checkpoint shard.
struct SafetensorsFile {
    let data: Data
    let header: [String: [String: Any]]
    let base: Int

    init(path: String) throws {
        data = try Data(contentsOf: URL(fileURLWithPath: path), options: .alwaysMapped)
        let length = data.prefix(8).withUnsafeBytes { Int($0.loadUnaligned(as: UInt64.self).littleEndian) }
        let json = try JSONSerialization.jsonObject(with: data.subdata(in: 8..<(8 + length)))
        var entries = try #require(json as? [String: Any])
        entries["__metadata__"] = nil
        header = entries.compactMapValues { $0 as? [String: Any] }
        base = 8 + length
    }

    func shape(_ name: String) throws -> [Int] {
        try #require(header[name]?["shape"] as? [Int])
    }

    func range(_ name: String) throws -> (dtype: String, range: Range<Int>) {
        let entry = try #require(header[name])
        let offsets = try #require(entry["data_offsets"] as? [Int])
        return (try #require(entry["dtype"] as? String), (base + offsets[0])..<(base + offsets[1]))
    }

    func floats(_ name: String) throws -> [Float] {
        let (dtype, range) = try range(name)
        try #require(dtype == "F32")
        return data[range].withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
}

/// The 422 vision tensors of the mlx checkpoint, copied into one buffer.
final class CheckpointWeights: InklingVisionWeights {
    private let buffer: MTLBuffer
    private var entries: [String: (offset: Int, bytes: Int)] = [:]

    init(device: MTLDevice, directory: String) throws {
        let indexData = try Data(contentsOf: URL(fileURLWithPath: directory + "/model.safetensors.index.json"))
        let index = try #require(try JSONSerialization.jsonObject(with: indexData) as? [String: Any])
        let map = try #require(index["weight_map"] as? [String: String])
        let prefix = "model.vision_tower."
        let shards = Set(map.filter { $0.key.hasPrefix(prefix) }.values)
        var pieces: [(name: String, file: SafetensorsFile, range: Range<Int>)] = []
        for shard in shards.sorted() {
            let file = try SafetensorsFile(path: directory + "/" + shard)
            for name in file.header.keys where name.hasPrefix(prefix) {
                let (dtype, range) = try file.range(name)
                try #require(dtype == "BF16", "\(name) is \(dtype)")
                pieces.append((String(name.dropFirst(prefix.count)), file, range))
            }
        }
        let total = pieces.reduce(0) { $0 + ($1.range.count + 15) / 16 * 16 }
        buffer = try #require(device.makeBuffer(length: total, options: .storageModeShared))
        var offset = 0
        for piece in pieces {
            piece.file.data[piece.range].withUnsafeBytes {
                (buffer.contents() + offset).copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
            entries[piece.name] = (offset, piece.range.count)
            offset += (piece.range.count + 15) / 16 * 16
        }
    }

    func tensor(_ name: String) throws -> (buffer: MTLBuffer, offset: Int, bytes: Int) {
        guard let e = entries[name] else { throw InklingVisionError.missingTensor(name) }
        return (buffer, e.offset, e.bytes)
    }
}
