import Foundation
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareRepackCore

/// The installer (TurboFieldfareRepackCore) and the runtime describe Inkling 2
/// independently; these tests pin that what one writes the other accepts.
@Suite struct InklingFormatTests {

    @Test func installerProductionManifestValidatesAgainstRuntimeBaseline() throws {
        let dir = try writeInstallerManifest(arch: ArchInfo.productionInkling2)
        defer { try? FileManager.default.removeItem(at: dir) }

        #expect(try ManifestReader.peekFamily(directoryURL: dir) == .inkling2)
        let manifest = try ManifestReader.load(directoryURL: dir, expecting: .inkling2Mini)
        #expect(manifest.arch.inkling == ArchConfig.inkling2Mini.inkling)
        #expect(manifest.arch.inkling?.qkL2ClipThreshold == 22.627416997969522)
        #expect(ArchConfig.knownArchitectures[.inkling2] == .inkling2Mini)
    }

    @Test func inklingBlockMismatchIsRejected() throws {
        let dir = try writeInstallerManifest(arch: ArchInfo.productionInkling2) { arch in
            var inkling = arch["inkling"] as! [String: Any]
            inkling["loopNumPasses"] = 2
            arch["inkling"] = inkling
        }
        defer { try? FileManager.default.removeItem(at: dir) }
        do {
            _ = try ManifestReader.load(directoryURL: dir, expecting: .inkling2Mini)
            Issue.record("expected an inkling arch mismatch")
        } catch let ModelError.archMismatch(field, _, _) {
            #expect(field == "inkling")
        }
    }

    @Test func inklingManifestRequiresInklingQuantSchemes() throws {
        let dir = try writeInstallerManifest(arch: ArchInfo.productionInkling2,
                                             routedScheme: "affine")
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(throws: ModelError.self) {
            _ = try ManifestReader.load(directoryURL: dir, expecting: .inkling2Mini)
        }
    }

    @Test func gemmaBaselineRejectsAnInklingBlock() throws {
        let (dir, toy) = try ManifestReaderTests.writeToyManifest(
            archOverrides: ["inkling": ArchInfo.productionInkling2.inkling!.manifestDictionary])
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(throws: ModelError.self) {
            _ = try ManifestReader.load(directoryURL: dir, expecting: toy)
        }
    }

    @Test func loopedCoreDoublesLayerVisits() {
        let inkling = ArchConfig.inkling2Mini.inkling!
        #expect(inkling.layerVisitCount(numLayers: 24) == 48)
    }

    @Test func layoutReaderParsesPerLayerStrideAndQuant() throws {
        let dir = try writeLayout(layers: [
            ["expertStride": 16_384, "quant": ["mode": "nvfp4", "bits": 4, "groupSize": 16]],
            ["expertStride": 32_768, "quant": ["mode": "mxfp8", "bits": 8, "groupSize": 32]],
        ], topStride: 32_768)
        defer { try? FileManager.default.removeItem(at: dir) }

        let layout = try PackedExpertsLayoutReader.load(directoryURL: dir)
        #expect(layout.expertStride == 32_768)
        #expect(layout.expertStride(layer: 0) == 16_384)
        #expect(layout.expertStride(layer: 1) == 32_768)
        #expect(layout.layers[0].quant == ExpertQuantFormat(mode: .nvfp4, bits: 4, groupSize: 16))
        #expect(layout.layers[1].quant == ExpertQuantFormat(mode: .mxfp8, bits: 8, groupSize: 32))
    }

    @Test func legacyLayoutDefaultsToTopLevelStrideAndAffine() throws {
        let dir = try writeLayout(layers: [[:], [:]], topStride: 16_384)
        defer { try? FileManager.default.removeItem(at: dir) }
        let layout = try PackedExpertsLayoutReader.load(directoryURL: dir)
        #expect(layout.layers.allSatisfy { $0.expertStride == 16_384 })
        #expect(layout.layers.allSatisfy { $0.quant == .legacyAffine4 })
    }

    @Test(arguments: [
        "unknown-mode",
        "stride-above-top",
    ])
    func layoutReaderRejectsInvalidPerLayerFields(_ problem: String) throws {
        let layer: [String: Any] = problem == "unknown-mode"
            ? ["quant": ["mode": "int3", "bits": 3, "groupSize": 64]]
            : ["expertStride": 65_536]
        let dir = try writeLayout(layers: [layer, [:]], topStride: 16_384)
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(throws: ModelError.self) {
            _ = try PackedExpertsLayoutReader.load(directoryURL: dir)
        }
    }

    // MARK: - Helpers

    /// Encode a manifest with the installer's own writer for `arch` and no
    /// payload, so the runtime reads exactly the installer's key names.
    private func writeInstallerManifest(
        arch: ArchInfo,
        routedScheme: String? = nil,
        mutateArch: (inout [String: Any]) -> Void = { _ in }
    ) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("inkling-format-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let resident = ResidentFilePlan(path: dir.appendingPathComponent("model_weights.bin").path,
                                        entries: [], stringTable: [], stringTableOffsets: [],
                                        indexSize: 0, residentSize: 0)
        let plan = RepackPlan(arch: arch, baseMode: "affine", baseGroupSize: 64,
                              bitsOverrideCount: 0, resident: resident, layers: [],
                              matchedModelID: nil, excludedMultimodalTensorNames: [])
        var files: [(relativePath: String, info: GTurboJSON.FileEntry)] = [
            ("model_weights.bin", .init(size: 0, sha256: String(repeating: "0", count: 64))),
            ("packed_experts/layout.json", .init(size: 0, sha256: String(repeating: "0", count: 64))),
        ]
        for layer in 0..<arch.numLayers {
            files.append((String(format: "packed_experts/layer_%02d.bin", layer),
                          .init(size: 0, sha256: String(repeating: "0", count: 64))))
        }
        let data = try GTurboJSON.encodeManifest(
            plan: plan, modelID: "inkling-2-mini-4bit", sourceSnapshotHash: "sha256:0",
            files: files, expertsPerLayer: arch.numExperts, numLayers: arch.numLayers,
            expertStride: 8_224_768,
            bitWidths: .init(embedding: 4, attention: 4, router: 8, sharedExpert: 8, routedExpert: 4))
        var root = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        var archDict = root["arch"] as! [String: Any]
        mutateArch(&archDict)
        root["arch"] = archDict
        if let routedScheme {
            var quant = root["quant"] as! [String: [String: Any]]
            quant["routedExpert"]?["scheme"] = routedScheme
            root["quant"] = quant
        }
        try JSONSerialization.data(withJSONObject: root, options: [.sortedKeys])
            .write(to: dir.appendingPathComponent("manifest.json"))
        return dir
    }

    /// Two-layer, one-expert layout.json; `layers[i]` adds per-layer fields.
    private func writeLayout(layers: [[String: Any]], topStride: UInt64) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("inkling-layout-\(UUID().uuidString)", isDirectory: true)
        let experts = dir.appendingPathComponent("packed_experts", isDirectory: true)
        try FileManager.default.createDirectory(at: experts, withIntermediateDirectories: true)
        var layerEntries: [[String: Any]] = []
        for (index, extra) in layers.enumerated() {
            var entry: [String: Any] = [
                "layer": index,
                "file": String(format: "layer_%02d.bin", index),
                "experts": [[
                    "expert": 0,
                    "offset": 0,
                    "size": (extra["expertStride"] as? Int).map(UInt64.init) ?? topStride,
                    "tensors": ["down": ["offset": 0, "size": 16, "dtype": "U32", "shape": [4, 4]]],
                ]],
            ]
            for (key, value) in extra { entry[key] = value }
            layerEntries.append(entry)
        }
        let root: [String: Any] = [
            "expertStride": topStride,
            "numLayers": layers.count,
            "expertsPerLayer": 1,
            "layers": layerEntries,
        ]
        try JSONSerialization.data(withJSONObject: root, options: [.sortedKeys])
            .write(to: experts.appendingPathComponent("layout.json"))
        return dir
    }
}
