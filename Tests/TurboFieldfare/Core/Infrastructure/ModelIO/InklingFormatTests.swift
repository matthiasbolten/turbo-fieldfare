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

    @Test(arguments: ["bits", "global-scale", "offsets"])
    func layoutReaderRejectsUnusableMicroscaledLayers(_ problem: String) throws {
        let quant: [String: Any] = problem == "bits"
            ? ["mode": "nvfp4", "bits": 8, "groupSize": 16]
            : ["mode": "nvfp4", "bits": 4, "groupSize": 16]
        let dir = try writeLayout(layers: [["expertStride": 16_384, "quant": quant]], topStride: 16_384,
                                  experts: 2, omitGlobalScale: problem == "global-scale",
                                  shiftSecondExpert: problem == "offsets")
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(throws: ModelError.self) { _ = try PackedExpertsLayoutReader.load(directoryURL: dir) }
    }

    @Test func layoutReaderIndexesLayersByID() throws {
        let nv: [String: Any] = ["expertStride": 16_384, "quant": ["mode": "nvfp4", "bits": 4, "groupSize": 16]]
        let mx: [String: Any] = ["expertStride": 32_768, "quant": ["mode": "mxfp8", "bits": 8, "groupSize": 32]]
        let swapped = try writeLayout(layers: [mx, nv], topStride: 32_768, layerIDs: [1, 0])
        defer { try? FileManager.default.removeItem(at: swapped) }
        let layout = try PackedExpertsLayoutReader.load(directoryURL: swapped)
        #expect(layout.layers.map(\.layer) == [0, 1])
        #expect(layout.layers[0].quant.mode == .nvfp4)
        #expect(layout.layers[1].quant.mode == .mxfp8)

        let duplicate = try writeLayout(layers: [nv, nv], topStride: 16_384, layerIDs: [0, 0])
        defer { try? FileManager.default.removeItem(at: duplicate) }
        #expect(throws: ModelError.self) { _ = try PackedExpertsLayoutReader.load(directoryURL: duplicate) }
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

    /// Sub-tensors of a microscaled expert at 64-byte offsets.
    private static func microscaledTensors(globalScale: Bool, shift: Int = 0) -> [String: Any] {
        var roles = ["gate_up", "gate_up_scales", "down", "down_scales"]
        if globalScale { roles += ["gate_up_global_scale", "down_global_scale"] }
        var tensors: [String: Any] = [:]
        for (i, role) in roles.enumerated() {
            tensors[role] = ["offset": i * 64 + shift, "size": 32, "dtype": "U8", "shape": [32]]
        }
        return tensors
    }

    /// Layout.json with one layer per entry of `layers` and `experts`
    /// experts each; `layers[i]` adds per-layer fields, and microscaled
    /// layers get their sub-tensors (`shiftSecondExpert` moves expert 1's).
    private func writeLayout(layers: [[String: Any]], topStride: UInt64, experts: Int = 1,
                             omitGlobalScale: Bool = false, shiftSecondExpert: Bool = false,
                             layerIDs: [Int]? = nil) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("inkling-layout-\(UUID().uuidString)", isDirectory: true)
        let packedDir = dir.appendingPathComponent("packed_experts", isDirectory: true)
        try FileManager.default.createDirectory(at: packedDir, withIntermediateDirectories: true)
        var layerEntries: [[String: Any]] = []
        for (index, extra) in layers.enumerated() {
            let stride = (extra["expertStride"] as? Int).map(UInt64.init) ?? topStride
            let mode = (extra["quant"] as? [String: Any])?["mode"] as? String
            let expertEntries: [[String: Any]] = (0..<experts).map { e in
                let tensors: [String: Any] = mode == nil || mode == "affine"
                    ? ["down": ["offset": 0, "size": 16, "dtype": "U32", "shape": [4, 4]]]
                    : Self.microscaledTensors(globalScale: mode == "nvfp4" && !omitGlobalScale,
                                              shift: shiftSecondExpert && e == 1 ? 64 : 0)
                return ["expert": e, "offset": UInt64(e) * stride, "size": stride, "tensors": tensors]
            }
            let id = layerIDs?[index] ?? index
            var entry: [String: Any] = [
                "layer": id,
                "file": String(format: "layer_%02d.bin", id),
                "experts": expertEntries,
            ]
            for (key, value) in extra { entry[key] = value }
            layerEntries.append(entry)
        }
        let root: [String: Any] = [
            "expertStride": topStride,
            "numLayers": layers.count,
            "expertsPerLayer": experts,
            "layers": layerEntries,
        ]
        try JSONSerialization.data(withJSONObject: root, options: [.sortedKeys])
            .write(to: packedDir.appendingPathComponent("layout.json"))
        return dir
    }
}
