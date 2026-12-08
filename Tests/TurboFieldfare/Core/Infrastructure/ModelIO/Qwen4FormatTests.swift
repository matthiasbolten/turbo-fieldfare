import Foundation
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareRepackCore

/// The installer (TurboFieldfareRepackCore) and the runtime describe Qwen4
/// independently; these tests pin that what one writes the other accepts.
@Suite struct Qwen4FormatTests {

    @Test func installerProductionManifestValidatesAgainstRuntimeBaseline() throws {
        let dir = try writeInstallerManifest()
        defer { try? FileManager.default.removeItem(at: dir) }

        #expect(try ManifestReader.peekFamily(directoryURL: dir) == .qwen4)
        let manifest = try ManifestReader.load(directoryURL: dir, expecting: .qwen4_35B_A3B)
        #expect(manifest.arch.qwen4 == ArchConfig.qwen4_35B_A3B.qwen4)
        #expect(ArchConfig.knownArchitectures[.qwen4] == .qwen4_35B_A3B)
        let ple = try #require(manifest.ple)
        #expect(ple.layer == 1)
        #expect(ple.tables.count == 16)
        #expect(ple.tables[0].rows == 10_000_019)
        #expect(ple.tables[0].weightsRowBytes == 64)
        #expect(ple.tables[0].scalesRowBytes == 4)
        #expect(manifest.arch.qwen4?.ngramMultipliers
                == [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071])
    }

    @Test func qwen4BlockMismatchIsRejected() throws {
        let dir = try writeInstallerManifest { root in
            var arch = root["arch"] as! [String: Any]
            var q = arch["qwen4"] as! [String: Any]
            q["indexerBudget"] = 1024
            arch["qwen4"] = q
            root["arch"] = arch
        }
        defer { try? FileManager.default.removeItem(at: dir) }
        do {
            _ = try ManifestReader.load(directoryURL: dir, expecting: .qwen4_35B_A3B)
            Issue.record("expected a qwen4 arch mismatch")
        } catch let ModelError.archMismatch(field, _, _) {
            #expect(field == "qwen4")
        }
    }

    @Test(arguments: ["missing-ple", "missing-file", "size", "rows", "overlap", "outside",
                      "quantized-router"])
    func brokenQwen4ManifestIsRejected(_ problem: String) throws {
        let dir = try writeInstallerManifest { root in
            var ple = root["ple"] as! [String: Any]
            var tables = ple["tables"] as! [[String: Any]]
            var files = root["files"] as! [String: Any]
            switch problem {
            case "missing-ple": root.removeValue(forKey: "ple"); return
            case "missing-file": files.removeValue(forKey: "ple.bin")
            case "size": ple["size"] = (ple["size"] as! NSNumber).uint64Value + 16_384
            case "rows": tables[3]["rows"] = 10_000_000
            case "overlap": tables[1]["weightsOffset"] = tables[0]["biasesOffset"]
            case "outside": tables[15]["biasesOffset"] = ple["size"]
            default:
                var quant = root["quant"] as! [String: [String: Any]]
                quant["router"] = ["weightBits": 8, "scheme": "affine", "scaleType": "BF16",
                                   "biasType": "BF16", "groupSize": 64]
                root["quant"] = quant
            }
            ple["tables"] = tables
            root["ple"] = ple
            root["files"] = files
        }
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(throws: ModelError.self) {
            _ = try ManifestReader.load(directoryURL: dir, expecting: .qwen4_35B_A3B)
        }
    }

    // MARK: - Helpers

    /// The installer's own manifest for the production architecture, with
    /// no payload and a `ple` section laid out as the planner does
    /// (page-aligned weights, scales and biases regions per table).
    private func writeInstallerManifest(
        mutate: (inout [String: Any]) -> Void = { _ in }
    ) throws -> URL {
        let arch = ArchInfo.productionQwen4
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-format-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let resident = ResidentFilePlan(path: dir.appendingPathComponent("model_weights.bin").path,
                                        entries: [], stringTable: [], stringTableOffsets: [],
                                        indexSize: 0, residentSize: 0)
        let plan = RepackPlan(arch: arch, baseMode: "affine", baseGroupSize: 64,
                              bitsOverrideCount: 0, resident: resident, layers: [],
                              matchedModelID: nil, excludedMultimodalTensorNames: [])
        let zero = String(repeating: "0", count: 64)
        var files: [(relativePath: String, info: GTurboJSON.FileEntry)] = [
            ("model_weights.bin", .init(size: 0, sha256: zero)),
            ("packed_experts/layout.json", .init(size: 0, sha256: zero)),
        ]
        for layer in 0..<arch.numLayers {
            files.append((String(format: "packed_experts/layer_%02d.bin", layer),
                          .init(size: 0, sha256: zero)))
        }
        let (ple, pleSize) = Self.productionPLE(arch.qwen4!)
        files.append(("ple.bin", .init(size: pleSize, sha256: zero)))
        let data = try GTurboJSON.encodeManifest(
            plan: plan, modelID: "qwen4-35b-a3b-4bit", sourceSnapshotHash: "sha256:0",
            files: files, expertsPerLayer: arch.numExperts, numLayers: arch.numLayers,
            expertStride: 1_769_472,
            bitWidths: .init(embedding: 4, attention: 4, router: 16, sharedExpert: 4, routedExpert: 4))
        var root = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        root["ple"] = ple
        mutate(&root)
        try JSONSerialization.data(withJSONObject: root, options: [.sortedKeys])
            .write(to: dir.appendingPathComponent("manifest.json"))
        return dir
    }

    private static func productionPLE(_ q: Qwen4ArchInfo) -> ([String: Any], UInt64) {
        let page: UInt64 = 16_384
        func up(_ v: UInt64) -> UInt64 { (v + page - 1) / page * page }
        var cursor: UInt64 = 0
        var tables: [[String: Any]] = []
        for (k, rows) in q.ngramTableSizes.enumerated() {
            let w = UInt64(rows * q.ngramTableDim / 2)
            let s = UInt64(rows * q.ngramTableDim / 64 * 2)
            let wOff = cursor, sOff = up(wOff + w), bOff = up(sOff + s)
            cursor = up(bOff + s)
            tables.append([
                "table": k, "rows": rows, "columns": q.ngramTableDim, "bits": 4, "groupSize": 64,
                "weightsOffset": wOff, "weightsSize": w,
                "scalesOffset": sOff, "scalesSize": s,
                "biasesOffset": bOff, "biasesSize": s,
            ])
        }
        return (["file": "ple.bin", "layer": q.pleLayer, "size": cursor, "tables": tables], cursor)
    }
}
