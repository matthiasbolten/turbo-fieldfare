import Foundation
import TurboFieldfareFormat

/// On-disk page alignment unit for `.gturbo` files. Fixed at 16 KB regardless
/// of host page size — the format is the contract, not the kernel.
enum Layout {
    static let pageBytes = GTurboFormatV1.alignmentBytes
}

// MARK: - Plan data types

struct ResidentEntry: Sendable {
    let name: String
    /// dtype byte for IndexEntry: 0 = U32, 1 = BF16, 2 = FP16, 3 = FP32.
    let dtype: UInt8
    /// Logical shape after dequant (max rank 4; trailing zeros).
    let logicalShape4: [UInt32]
    /// File offset where the (packed) weight bytes start.
    let fileOffset: UInt64
    /// Size in bytes of the weight bytes.
    let sizeBytes: UInt64
    /// Offset where BF16 scales start (0 if none).
    let scaleOffset: UInt64
    let scaleSize: UInt64
    /// Offset where BF16 biases start (0 if none).
    let biasOffset: UInt64
    let biasSize: UInt64
    /// Quantization spec (nil for unquantized scalars/norms).
    let quantSpec: QuantSpec?

    /// Source tensors that supply this entry's bytes.
    let sourceWeight: SourceTensor
    let sourceScales: SourceTensor?
    let sourceBiases: SourceTensor?
}

struct ResidentFilePlan: Sendable {
    let path: String
    let entries: [ResidentEntry]
    let stringTable: [UInt8]
    let stringTableOffsets: [UInt32]   // per-entry offsets into the table
    let indexSize: UInt64              // header + entries + table + padding
    let residentSize: UInt64           // tensor payload region
    var totalSize: UInt64 { indexSize + residentSize }
}

/// How one layer's routed experts are quantized. Gemma and Qwen experts are
/// MLX affine (BF16 scales + biases per group of 64); Inkling 2 keeps the
/// source checkpoint's microscaling formats.
struct ExpertQuantFormat: Sendable, Equatable {
    /// "affine" | "nvfp4" | "mxfp8"
    let mode: String
    let bits: Int
    let groupSize: Int

    static func affine(bits: Int, groupSize: Int) -> ExpertQuantFormat {
        ExpertQuantFormat(mode: "affine", bits: bits, groupSize: groupSize)
    }
    /// E2M1 weights, E4M3 scale per 16 weights, FP32 global scale per expert.
    static let nvfp4 = ExpertQuantFormat(mode: "nvfp4", bits: 4, groupSize: 16)
    /// E4M3 weights, E8M0 scale per 32 weights.
    static let mxfp8 = ExpertQuantFormat(mode: "mxfp8", bits: 8, groupSize: 32)
}

struct PerExpertTensorSlice: Sendable {
    let role: String                   // "gate" | "up" | "down" | "gate_up"
    let component: String              // "weights" | "scales" | "biases" | "global_scale"
    let dtype: UInt8                   // 0=U32, 1=BF16, 3=F32, 4=U8
    let logicalShape: [UInt64]         // per-expert logical shape
    let offsetInExpertBlob: UInt64     // within each expert blob
    let sizeInExpertBlob: UInt64
    /// For each expert e (0..<expertsPerLayer): source byte offset & size.
    let sourceOffsetPerExpert: UInt64  // stride per expert in source
    let sourceTensor: SourceTensor
    let bitsForWeights: Int?           // 4 for routed expert weight; nil for scales/biases
}

struct LayerFilePlan: Sendable {
    let layerIndex: Int
    let path: String
    let expertsPerLayer: Int
    let expertStride: UInt64
    /// Gemma/Qwen: 9 entries (gate/up/down × weights/scales/biases).
    /// Inkling: gate_up/down × weights/scales, plus global_scale for NVFP4.
    let subTensors: [PerExpertTensorSlice]
    let quant: ExpertQuantFormat
    var fileSize: UInt64 { UInt64(expertsPerLayer) * expertStride }

    func physicalRank(for logicalExpert: Int) -> Int {
        logicalExpert
    }

    init(layerIndex: Int,
                path: String,
                expertsPerLayer: Int,
                expertStride: UInt64,
                subTensors: [PerExpertTensorSlice],
                quant: ExpertQuantFormat = .affine(bits: 4, groupSize: 64)) {
        self.layerIndex = layerIndex
        self.path = path
        self.expertsPerLayer = expertsPerLayer
        self.expertStride = expertStride
        self.subTensors = subTensors
        self.quant = quant
    }
}

/// One Qwen4 n-gram table inside `ple.bin`: MLX affine weights, then BF16
/// scales, then BF16 biases, each region starting on a 16 KB page. The rows
/// keep the source order, so every region is a plain range copy.
struct PLETablePlan: Sendable {
    let table: Int
    let rows: Int
    /// Logical columns per row (the n-gram head dimension).
    let columns: Int
    let bits: Int
    let groupSize: Int
    let weightsOffset: UInt64
    let weightsSize: UInt64
    let scalesOffset: UInt64
    let scalesSize: UInt64
    let biasesOffset: UInt64
    let biasesSize: UInt64
    let sourceWeights: SourceTensor
    let sourceScales: SourceTensor
    let sourceBiases: SourceTensor
}

/// `ple.bin`: the Qwen4 PLE n-gram tables (11.5 GB for the production
/// model), streamed row by row at run time like the routed experts.
struct PLEFilePlan: Sendable {
    static let fileName = "ple.bin"
    let path: String
    /// 0-based decoder layer that owns the tables.
    let layer: Int
    let tables: [PLETablePlan]
    let fileSize: UInt64
}

struct RepackPlan: Sendable {
    let arch: ArchInfo
    let baseMode: String                  // "affine"
    let baseGroupSize: Int                // 64
    let bitsOverrideCount: Int
    let resident: ResidentFilePlan
    let layers: [LayerFilePlan]
    let matchedModelID: String?
    let excludedMultimodalTensorNames: [String]
    /// Source byte ranges of the excluded tensors; downloads never span them.
    var excludedSourceRanges: [SourceByteRange] = []
    /// Qwen4 only: the PLE n-gram tables.
    var ple: PLEFilePlan? = nil

    /// Every payload file the install writes, besides the manifest and
    /// metadata sidecars: `model_weights.bin`, the populated layer files and
    /// (Qwen4) `ple.bin`. Paths are relative to the output directory.
    var payloadFiles: [(relativePath: String, path: String, size: UInt64)] {
        var files: [(relativePath: String, path: String, size: UInt64)] = [
            ("model_weights.bin", resident.path, resident.totalSize)
        ]
        for layer in layers where layer.expertsPerLayer > 0 {
            files.append(("packed_experts/" + (layer.path as NSString).lastPathComponent,
                          layer.path, layer.fileSize))
        }
        if let ple {
            files.append((PLEFilePlan.fileName, ple.path, ple.fileSize))
        }
        return files
    }

    var payloadBytes: UInt64 {
        payloadFiles.reduce(UInt64(0)) { $0 + $1.size }
    }

    /// Largest per-layer expert stride. The manifest and the top-level
    /// `layout.json -> expertStride` record it; layers with a different
    /// stride carry their own.
    var maxExpertStride: UInt64 {
        layers.map(\.expertStride).max() ?? 0
    }

    /// True when every populated layer uses the same stride and MLX affine
    /// experts, i.e. the layout needs no per-layer fields (Gemma, Qwen).
    var hasUniformExpertLayers: Bool {
        let populated = layers.filter { $0.expertsPerLayer > 0 }
        guard let first = populated.first else { return true }
        return populated.allSatisfy {
            $0.expertStride == first.expertStride && $0.quant.mode == "affine"
        }
    }
}

/// `[start, end)` bytes of one shard.
struct SourceByteRange: Sendable, Equatable {
    let shard: String
    let start: UInt64
    let end: UInt64
}

// MARK: - Planner

struct VisionPackPlan: Sendable {
    struct Entry: Sendable {
        let source: SourceTensor
        let executionPosition: Int
        let fileOffset: UInt64
        let quantSpec: QuantSpec?
        /// Affine group size, pinned to 64 by `planVisionCompanion`.
        let groupSize: Int
    }

    let entries: [Entry]
    let weightsFileSize: UInt64
    let sourcePayloadBytes: UInt64
}

enum RepackPlanner {

    static func planVisionCompanion(
        meta: IndexLoader.SourceMetadata,
        shardHeaders: [Safetensors.Header],
        kind: VisionCompanionKind = .gemma4
    ) throws -> VisionPackPlan {
        guard meta.baseBits == 4, meta.baseGroupSize == 64,
              meta.baseMode.lowercased() == "affine" else {
            throw RepackError.configurationInvalid(
                detail: "vision companion requires MLX affine 4-bit group-64 source metadata")
        }

        let expected = visionExpectation(kind)
        let tensors = shardHeaders.flatMap(\.tensors).filter { expected.selects($0.name) }
        guard tensors.count == expected.count else {
            throw RepackError.configurationInvalid(
                detail: "expected \(expected.count) vision tensors, found \(tensors.count)")
        }
        let sourceBytes = tensors.reduce(UInt64(0)) { $0 + $1.sizeBytes }
        guard sourceBytes == expected.bytes else {
            throw RepackError.configurationInvalid(
                detail: "expected \(expected.bytes) vision bytes, found \(sourceBytes)")
        }
        if kind != .gemma4, let other = tensors.first(where: { $0.dtype != .bf16 }) {
            throw RepackError.configurationInvalid(
                detail: "vision tensor \(other.name) is not BF16")
        }
        // Names, data types and shapes as in the pinned revision, not only
        // their count and total size.
        if let identity = kind.qwenIdentity {
            let layout = QwenVisionPackIdentity.layoutSHA256(of: tensors)
            guard layout == identity.layoutSHA256 else {
                throw RepackError.configurationInvalid(
                    detail: "\(identity.pins.displayName) vision tensors differ from the pinned revision "
                        + "(layout sha256 \(layout))")
            }
        }

        let ordered = tensors.sorted { expected.key($0.name) < expected.key($1.name) }
        var offset: UInt64 = 0
        var entries: [VisionPackPlan.Entry] = []
        entries.reserveCapacity(ordered.count)
        for (position, tensor) in ordered.enumerated() {
            offset = visionAlignUp(offset, to: GTurboVisionFormatV1.alignmentBytes)
            let quantSpec: QuantSpec?
            if tensor.dtype == .u32 {
                let spec = IndexLoader.quantSpec(forTensor: tensor.name, meta: meta)
                // Group size is not carried per tensor in this tree; the base
                // group was already pinned to 64 above.
                guard spec.bits == 4 else {
                    throw RepackError.configurationInvalid(
                        detail: "unsupported vision quantization for \(tensor.name)")
                }
                quantSpec = spec
            } else {
                guard tensor.dtype == .bf16 else {
                    throw RepackError.configurationInvalid(
                        detail: "unsupported vision dtype for \(tensor.name)")
                }
                quantSpec = nil
            }
            entries.append(.init(source: tensor,
                                 executionPosition: position,
                                 fileOffset: offset,
                                 quantSpec: quantSpec,
                                 groupSize: meta.baseGroupSize))
            offset += tensor.sizeBytes
        }
        return VisionPackPlan(entries: entries,
                              weightsFileSize: offset,
                              sourcePayloadBytes: sourceBytes)
    }

    private struct VisionExpectation {
        let selects: (String) -> Bool
        let count: Int
        let bytes: UInt64
        let key: (String) -> String
    }

    private static func visionExpectation(_ kind: VisionCompanionKind) -> VisionExpectation {
        switch kind {
        case .gemma4:
            return VisionExpectation(selects: isMultimodalTensorName, count: 358,
                                     bytes: 1_140_925_536, key: visionExecutionKey)
        case .inkling2:
            // mlx-community/Inkling-2-Mini-4bit: the whole tower in BF16, in
            // the last shard. Order: embeddings, pre-norm, layers, merger.
            return VisionExpectation(
                selects: { $0.hasPrefix(inklingVisionPrefix) }, count: 422,
                bytes: 636_512_256, key: inklingVisionExecutionKey)
        case .qwen36, .qwen4:
            // The tower in BF16: Qwen 3.6 in shard 1 between text tensors,
            // Qwen4 (mlx-community/Qwen4-35B-A3B-4bit) in two shards.
            let identity: QwenVisionPackIdentity = kind == .qwen36 ? .qwen36 : .qwen4
            return VisionExpectation(
                selects: { $0.hasPrefix(identity.pins.tensorPrefix) },
                count: QwenVisionPackIdentity.tensorCount,
                bytes: QwenVisionPackIdentity.sourceBytes,
                key: identity.executionKey)
        }
    }

    static let inklingVisionPrefix = "model.vision_tower."

    private static func inklingVisionExecutionKey(_ name: String) -> String {
        let local = String(name.dropFirst(inklingVisionPrefix.count))
        if local.hasPrefix("embeddings.") { return "0000/\(local)" }
        if local.hasPrefix("pre_layernorm.") { return "0500/\(local)" }
        if local.hasPrefix("layers."), let layer = Int(local.split(separator: ".")[1]) {
            return String(format: "1000/%03d/%@", layer, local)
        }
        if local.hasPrefix("merger.") { return "2000/\(local)" }
        return "9999/\(local)"
    }

    private static func visionExecutionKey(_ name: String) -> String {
        if name.hasPrefix("vision_tower.patch_embedder.") {
            return "0000/\(name)"
        }
        if let layer = layerIndex(in: name), name.hasPrefix("vision_tower.encoder.layers.") {
            return String(format: "1000/%03d/%@", layer, name)
        }
        if name == "vision_tower.std_bias" || name == "vision_tower.std_scale" {
            return "2000/\(name)"
        }
        if name.hasPrefix("embed_vision.") {
            return "3000/\(name)"
        }
        return "9999/\(name)"
    }

    private static func visionAlignUp(_ value: UInt64, to alignment: UInt64) -> UInt64 {
        ((value + alignment - 1) / alignment) * alignment
    }

    /// Classify a tensor name. Routed-expert tensors split off the LM bucket.
    enum Bucket: Equatable {
        case lmResident
        case routedExpert(role: String, layer: Int)   // role = "gate"|"up"|"down"
        /// Qwen4 PLE n-gram table `table` of decoder layer `layer`.
        case pleTable(table: Int, layer: Int)
        case excludedMultimodal
        case unknown
    }

    /// Map a source tensor name to the `.gturbo` namespace. Gemma and Qwen
    /// sources already use `language_model.model.*` / `language_model.lm_head.*`;
    /// mlx-lm's Inkling conversion writes `model.language_model.*` and a bare
    /// `lm_head.*`.
    /// mlx-lm's Qwen4 text pack writes `model.*` and a bare `lm_head.*`.
    static func canonicalName(_ name: String, family: RepackModelFamily) -> String {
        switch family {
        case .gemma4, .qwen36:
            return name
        case .inkling2:
            if name.hasPrefix("model.language_model.") {
                return "language_model.model." + name.dropFirst("model.language_model.".count)
            }
            if name.hasPrefix("lm_head.") {
                return "language_model." + name
            }
            return name
        case .qwen4:
            if name.hasPrefix("model.") || name.hasPrefix("lm_head.") {
                return "language_model." + name
            }
            return name
        }
    }

    /// Companion tensors ride along with their `.weight` base.
    static func isCompanionTensorName(_ name: String) -> Bool {
        name.hasSuffix(".scales") || name.hasSuffix(".biases")
            || name.hasSuffix(".global_scale")
    }

    /// Routed-expert roles every populated layer must provide.
    static func routedExpertRoles(family: RepackModelFamily) -> [String] {
        switch family {
        case .gemma4, .qwen36, .qwen4: ["gate", "up", "down"]
        case .inkling2:                ["gate_up", "down"]
        }
    }

    static func classify(_ name: String, numLayers: Int,
                         family: RepackModelFamily) -> Bucket {
        if name.hasPrefix("language_model.") {
            if family == .qwen4, let table = pleTableIndex(in: name),
               let layer = layerIndex(in: name), layer >= 0 && layer < numLayers {
                return .pleTable(table: table, layer: layer)
            }
            // Routed expert?
            if let role = routedExpertRole(in: name, family: family),
               let layer = layerIndex(in: name),
               layer >= 0 && layer < numLayers {
                return .routedExpert(role: role, layer: layer)
            }
            return .lmResident
        }
        if isMultimodalTensorName(name) {
            return .excludedMultimodal
        }
        return .unknown
    }

    /// `...ple.ple_embedding.ngram_embedding.<k>.weight` -> k.
    static let pleTableContainer = ".ple.ple_embedding.ngram_embedding."

    private static func pleTableIndex(in name: String) -> Int? {
        guard let r = name.range(of: pleTableContainer) else { return nil }
        let tail = name[r.upperBound...]
        guard let dot = tail.firstIndex(of: ".") else { return nil }
        return Int(tail[tail.startIndex..<dot])
    }

    private static func routedExpertRole(in name: String,
                                         family: RepackModelFamily) -> String? {
        let routedContainer: String
        switch family {
        case .gemma4:   routedContainer = ".experts.switch_glu."
        case .qwen36, .qwen4: routedContainer = ".mlp.switch_mlp."
        case .inkling2:       routedContainer = ".mlp.experts."
        }
        guard name.contains(routedContainer) else { return nil }
        if family == .inkling2 {
            if name.contains(".gate_up_proj.") { return "gate_up" }
            if name.contains(".down_proj.")    { return "down" }
            return nil
        }
        if name.contains(".gate_proj.") { return "gate" }
        if name.contains(".up_proj.")   { return "up" }
        if name.contains(".down_proj.") { return "down" }
        return nil
    }

    private static func layerIndex(in name: String) -> Int? {
        // matches "...layers.<N>...."
        guard let r = name.range(of: ".layers.") else { return nil }
        let tail = name[r.upperBound...]
        guard let dot = tail.firstIndex(of: ".") else { return nil }
        return Int(tail[tail.startIndex..<dot])
    }

    /// Build the plan from parsed shard headers + source metadata.
    /// - throws: classification + companion + override count failures.
    static func plan(meta: IndexLoader.SourceMetadata,
                            arch: ArchInfo,
                            shardHeaders: [Safetensors.Header],
                            outputDir: String) throws -> RepackPlan {

        // Companion tensors may live in different shards, so resolve them
        // through one global registry.
        // Keyed by canonical (`.gturbo`) name; each SourceTensor keeps its
        // source name for quantization lookups.
        var registry: [String: SourceTensor] = [:]
        registry.reserveCapacity(meta.weightMap.count)
        var excludedMultimodalNames: [String] = []
        var excludedRanges: [SourceByteRange] = []
        for h in shardHeaders {
            for t in h.tensors {
                if isMultimodalTensorName(t.name) {
                    excludedMultimodalNames.append(t.name)
                    excludedRanges.append(SourceByteRange(shard: t.shardPath, start: t.absoluteOffset,
                                                          end: t.absoluteOffset + t.sizeBytes))
                    continue
                }
                let canonical = canonicalName(t.name, family: arch.family)
                if registry[canonical] != nil {
                    throw RepackError.configurationInvalid(detail:
                        "two source tensors map to \(canonical)")
                }
                registry[canonical] = t
            }
        }

        // Source allowlisting owns exact fingerprint validation. Preserve the
        // declared override count for the output manifest audit.
        let bitsOverrideCount = meta.bitsOverrides.count

        var lmResidentBases: [String] = []
        var routedByLayerAndRole: [Int: [String: String]] = [:]
        var pleTables: [Int: (layer: Int, name: String)] = [:]
        for (name, _) in registry {
            if isCompanionTensorName(name) { continue }
            let b = classify(name, numLayers: arch.numLayers, family: arch.family)
            switch b {
            case .lmResident:                   lmResidentBases.append(name)
            case .routedExpert(let role, let layer):
                var byRole = routedByLayerAndRole[layer] ?? [:]
                if byRole[role] != nil {
                    throw RepackError.configurationInvalid(detail:
                        "two routed-expert tensors for layer \(layer) role \(role)")
                }
                byRole[role] = name
                routedByLayerAndRole[layer] = byRole
            case .pleTable(let table, let layer):
                if pleTables[table] != nil {
                    throw RepackError.configurationInvalid(detail:
                        "two PLE tables with index \(table)")
                }
                pleTables[table] = (layer, name)
            case .excludedMultimodal:           continue
            case .unknown:                      throw RepackError.unknownTensorPrefix(name: name)
            }
        }

        // Sort deterministically. The LM order follows a fixed template.
        lmResidentBases.sort(by: lmResidentOrdering(family: arch.family))
        excludedMultimodalNames.sort()

        let residentPath = (outputDir as NSString).appendingPathComponent("model_weights.bin")
        let resident = try planResidentFile(path: residentPath,
                                            baseNames: lmResidentBases,
                                            registry: registry, meta: meta)

        let layersDir = (outputDir as NSString).appendingPathComponent("packed_experts")
        var layerPlans: [LayerFilePlan] = []
        layerPlans.reserveCapacity(arch.numLayers)
        let requiredRoles = routedExpertRoles(family: arch.family)
        for layer in 0..<arch.numLayers {
            let bundle = routedByLayerAndRole[layer] ?? [:]
            let path = (layersDir as NSString)
                .appendingPathComponent("layer_\(String(format: "%02d", layer)).bin")
            // Synthetic snapshots may legitimately have no routed experts.
            if bundle.isEmpty {
                layerPlans.append(LayerFilePlan(layerIndex: layer,
                                                path: path,
                                                expertsPerLayer: 0,
                                                expertStride: 0,
                                                subTensors: []))
                continue
            }
            let names = requiredRoles.compactMap { bundle[$0] }
            guard names.count == requiredRoles.count, bundle.count == requiredRoles.count else {
                throw RepackError.configurationInvalid(detail:
                    "layer \(layer) routed-expert bundle incomplete: \(bundle)")
            }
            let lp: LayerFilePlan
            switch arch.family {
            case .gemma4, .qwen36, .qwen4:
                lp = try planLayerFile(path: path, layer: layer,
                                       gateName: names[0], upName: names[1], downName: names[2],
                                       registry: registry, meta: meta, arch: arch)
            case .inkling2:
                lp = try planMicroscaledLayerFile(path: path, layer: layer,
                                                  gateUpName: names[0], downName: names[1],
                                                  registry: registry, arch: arch)
            }
            layerPlans.append(lp)
        }

        let matched = SourceFingerprint.modelID(forIndexSha256: meta.indexSha256Hex)

        var ple: PLEFilePlan?
        if arch.family == .qwen4 {
            ple = try planPLEFile(path: (outputDir as NSString)
                                      .appendingPathComponent(PLEFilePlan.fileName),
                                  tables: pleTables, registry: registry, meta: meta, arch: arch)
        } else if !pleTables.isEmpty {
            throw RepackError.configurationInvalid(detail:
                "PLE tables in a \(arch.family.rawValue) checkpoint")
        }

        return RepackPlan(arch: arch,
                          baseMode: meta.baseMode,
                          baseGroupSize: meta.baseGroupSize,
                          bitsOverrideCount: bitsOverrideCount,
                          resident: resident,
                          layers: layerPlans,
                          matchedModelID: matched,
                          excludedMultimodalTensorNames: excludedMultimodalNames,
                          excludedSourceRanges: excludedRanges,
                          ple: ple)
    }

    private static func isMultimodalTensorName(_ name: String) -> Bool {
        name.hasPrefix("vision_tower.") ||
            name.hasPrefix("embed_vision.") ||
            name.hasPrefix("audio_tower.") ||
            name.hasPrefix("model.vision_tower.") ||
            name.hasPrefix("model.visual.")
    }

    // MARK: - Resident planning

    private static func planResidentFile(path: String,
                                         baseNames: [String],
                                         registry: [String: SourceTensor],
                                         meta: IndexLoader.SourceMetadata) throws
                                        -> ResidentFilePlan {
        let entryCount = baseNames.count

        var stringTable: [UInt8] = []
        var offsets: [UInt32] = []
        offsets.reserveCapacity(entryCount)
        for n in baseNames {
            offsets.append(UInt32(stringTable.count))
            stringTable.append(contentsOf: n.utf8)
        }

        // Index size includes the fixed header, fixed-width entries, and the
        // string table, padded to a 16 KB page boundary.
        let rawIdx = UInt64(GTurboBinary.indexHeaderBytes
            + entryCount * GTurboBinary.indexEntryBytes
            + stringTable.count)
        let indexSize = roundUpToPage(rawIdx)

        var fileCursor = indexSize
        var entries: [ResidentEntry] = []
        entries.reserveCapacity(entryCount)

        for name in baseNames {
            guard let weight = registry[name] else {
                throw RepackError.missingTensor(name: name)
            }
            let dtype = ietnyDtype(weight.dtype)
            let isQuantizedPacked = (weight.dtype == .u32) && name.hasSuffix(".weight")

            if isQuantizedPacked {
                let base = String(name.dropLast(".weight".count))
                guard let scales = registry[base + ".scales"] else {
                    throw RepackError.missingScalesCompanion(name: name)
                }
                guard let biases = registry[base + ".biases"] else {
                    throw RepackError.missingBiasesCompanion(name: name)
                }
                if scales.dtype != .bf16 || biases.dtype != .bf16 {
                    throw RepackError.dtypeMismatch(name: name,
                        detail: "expected BF16 scales/biases, got \(scales.dtype)/\(biases.dtype)")
                }
                let spec = IndexLoader.quantSpec(forTensor: weight.name, meta: meta)
                let logical = logicalShape(forPackedSource: weight.shape, bits: spec.bits)

                let wOff = fileCursor
                let wSize = weight.sizeBytes
                let sOff = wOff + wSize
                let sSize = scales.sizeBytes
                let bOff = sOff + sSize
                let bSize = biases.sizeBytes
                fileCursor = bOff + bSize

                entries.append(ResidentEntry(
                    name: name, dtype: GTurboFormatV1.DType.u32.rawValue,
                    logicalShape4: padTo4(logical),
                    fileOffset: wOff, sizeBytes: wSize,
                    scaleOffset: sOff, scaleSize: sSize,
                    biasOffset: bOff, biasSize: bSize,
                    quantSpec: spec,
                    sourceWeight: weight, sourceScales: scales, sourceBiases: biases))
            } else {
                // Unquantized (BF16 norm / scalar) — no companions.
                let off = fileCursor
                let size = weight.sizeBytes
                fileCursor = off + size

                entries.append(ResidentEntry(
                    name: name, dtype: dtype,
                    logicalShape4: padTo4(weight.shape),
                    fileOffset: off, sizeBytes: size,
                    scaleOffset: 0, scaleSize: 0,
                    biasOffset: 0, biasSize: 0,
                    quantSpec: nil,
                    sourceWeight: weight, sourceScales: nil, sourceBiases: nil))
            }
        }

        let residentSize = fileCursor - indexSize

        return ResidentFilePlan(path: path,
                                entries: entries,
                                stringTable: stringTable,
                                stringTableOffsets: offsets,
                                indexSize: indexSize,
                                residentSize: residentSize)
    }

    // MARK: - Layer planning

    private static func planLayerFile(path: String, layer: Int,
                                      gateName: String, upName: String, downName: String,
                                      registry: [String: SourceTensor],
                                      meta: IndexLoader.SourceMetadata,
                                      arch: ArchInfo) throws -> LayerFilePlan {
        let expertCount = arch.numExperts
        let roles: [(role: String, name: String)] = [
            ("gate", gateName), ("up", upName), ("down", downName)
        ]
        var subs: [PerExpertTensorSlice] = []
        subs.reserveCapacity(9)
        var blobCursor: UInt64 = 0

        for (role, name) in roles {
            guard let w = registry[name] else { throw RepackError.missingTensor(name: name) }
            if w.dtype != .u32 || w.shape.count != 3 || Int(w.shape[0]) != expertCount {
                throw RepackError.shapeMismatch(name: name,
                    detail: "expected U32 rank-3 with leading \(expertCount), got \(w.dtype) \(w.shape)")
            }
            let base = name.hasSuffix(".weight") ? String(name.dropLast(".weight".count)) : name
            guard let s = registry[base + ".scales"] else { throw RepackError.missingScalesCompanion(name: name) }
            guard let b = registry[base + ".biases"] else { throw RepackError.missingBiasesCompanion(name: name) }
            if s.dtype != .bf16 || b.dtype != .bf16 {
                throw RepackError.dtypeMismatch(name: name,
                    detail: "expected BF16 scales/biases, got \(s.dtype)/\(b.dtype)")
            }

            let perExpertWeightSize = w.sizeBytes / UInt64(expertCount)
            let perExpertScaleSize  = s.sizeBytes / UInt64(expertCount)
            let perExpertBiasSize   = b.sizeBytes / UInt64(expertCount)
            if perExpertWeightSize * UInt64(expertCount) != w.sizeBytes ||
               perExpertScaleSize  * UInt64(expertCount) != s.sizeBytes ||
               perExpertBiasSize   * UInt64(expertCount) != b.sizeBytes {
                throw RepackError.shapeMismatch(name: name,
                    detail: "source bytes not evenly divisible by \(expertCount) experts")
            }

            let spec = IndexLoader.quantSpec(forTensor: w.name, meta: meta)
            let perExpertSourceShape = Array(w.shape.dropFirst())
            let logicalPerExpert = logicalShape(forPackedSource: perExpertSourceShape, bits: spec.bits)
            let scalesLogical = Array(s.shape.dropFirst())
            let biasesLogical = Array(b.shape.dropFirst())

            let wSlice = PerExpertTensorSlice(
                role: role, component: "weights", dtype: GTurboFormatV1.DType.u32.rawValue,
                logicalShape: logicalPerExpert,
                offsetInExpertBlob: blobCursor, sizeInExpertBlob: perExpertWeightSize,
                sourceOffsetPerExpert: perExpertWeightSize, sourceTensor: w,
                bitsForWeights: spec.bits)
            blobCursor += perExpertWeightSize
            let sSlice = PerExpertTensorSlice(
                role: role, component: "scales", dtype: GTurboFormatV1.DType.bf16.rawValue,
                logicalShape: scalesLogical,
                offsetInExpertBlob: blobCursor, sizeInExpertBlob: perExpertScaleSize,
                sourceOffsetPerExpert: perExpertScaleSize, sourceTensor: s,
                bitsForWeights: nil)
            blobCursor += perExpertScaleSize
            let bSlice = PerExpertTensorSlice(
                role: role, component: "biases", dtype: GTurboFormatV1.DType.bf16.rawValue,
                logicalShape: biasesLogical,
                offsetInExpertBlob: blobCursor, sizeInExpertBlob: perExpertBiasSize,
                sourceOffsetPerExpert: perExpertBiasSize, sourceTensor: b,
                bitsForWeights: nil)
            blobCursor += perExpertBiasSize

            subs.append(wSlice); subs.append(sSlice); subs.append(bSlice)
        }

        let expertStride = roundUpToPage(blobCursor)
        let routedBits = subs.first?.bitsForWeights ?? meta.baseBits
        return LayerFilePlan(layerIndex: layer, path: path,
                             expertsPerLayer: expertCount,
                             expertStride: expertStride,
                             subTensors: subs,
                             quant: .affine(bits: routedBits, groupSize: meta.baseGroupSize))
    }

    /// Alignment of each sub-tensor inside an Inkling expert blob, so FP32
    /// global scales and vectorized GPU loads never straddle a boundary.
    static let microscaledSliceAlignment: UInt64 = 64

    /// Inkling 2 routed experts keep the source checkpoint's microscaling
    /// formats, which `config.json -> quantization` does not describe. The
    /// format follows from the packed shapes: per output row, U32 weight
    /// words `Wc` and U8 scale bytes `Sc` relate as
    ///   NVFP4 (4-bit, scale per 16): `Wc = in/8`, `Sc = in/16` -> `Wc/Sc = 2`,
    ///          plus a `[E]` FP32 `global_scale`;
    ///   MXFP8 (8-bit, scale per 32): `Wc = in/4`, `Sc = in/32` -> `Wc/Sc = 8`,
    ///          without a global scale.
    /// `gate_up_proj` rows interleave gate (even) and up (odd) and are kept
    /// in source order.
    private static func planMicroscaledLayerFile(path: String, layer: Int,
                                                 gateUpName: String, downName: String,
                                                 registry: [String: SourceTensor],
                                                 arch: ArchInfo) throws -> LayerFilePlan {
        let expertCount = arch.numExperts
        let roles: [(role: String, name: String, rows: Int, columns: Int)] = [
            ("gate_up", gateUpName, 2 * arch.moeIntermediateSize, arch.hiddenSize),
            ("down", downName, arch.hiddenSize, arch.moeIntermediateSize),
        ]
        var subs: [PerExpertTensorSlice] = []
        var layerFormat: ExpertQuantFormat?
        var blobCursor: UInt64 = 0

        func appendSlice(role: String, component: String, tensor: SourceTensor,
                         logicalShape: [UInt64], bits: Int?) throws {
            let perExpert = tensor.sizeBytes / UInt64(expertCount)
            guard perExpert * UInt64(expertCount) == tensor.sizeBytes else {
                throw RepackError.shapeMismatch(name: tensor.name,
                    detail: "source bytes not evenly divisible by \(expertCount) experts")
            }
            blobCursor = alignUp(blobCursor, to: microscaledSliceAlignment)
            subs.append(PerExpertTensorSlice(
                role: role, component: component,
                dtype: ietnyDtype(tensor.dtype),
                logicalShape: logicalShape,
                offsetInExpertBlob: blobCursor, sizeInExpertBlob: perExpert,
                sourceOffsetPerExpert: perExpert, sourceTensor: tensor,
                bitsForWeights: bits))
            blobCursor += perExpert
        }

        for (role, name, rows, columns) in roles {
            guard let w = registry[name] else { throw RepackError.missingTensor(name: name) }
            let base = String(name.dropLast(".weight".count))
            guard let s = registry[base + ".scales"] else {
                throw RepackError.missingScalesCompanion(name: name)
            }
            if registry[base + ".biases"] != nil {
                throw RepackError.configurationInvalid(detail:
                    "\(name): microscaled experts have no biases")
            }
            let expected = "[\(expertCount), \(rows), *]"
            guard w.dtype == .u32, w.shape.count == 3,
                  Int(w.shape[0]) == expertCount, Int(w.shape[1]) == rows else {
                throw RepackError.shapeMismatch(name: name,
                    detail: "expected U32 \(expected), got \(w.dtype) \(w.shape)")
            }
            guard s.dtype == .u8, s.shape.count == 3,
                  s.shape[0] == w.shape[0], s.shape[1] == w.shape[1], s.shape[2] > 0 else {
                throw RepackError.dtypeMismatch(name: name,
                    detail: "expected U8 scales \(expected), got \(s.dtype) \(s.shape)")
            }
            let global = registry[base + ".global_scale"]
            let format: ExpertQuantFormat
            switch (w.shape[2] / s.shape[2], w.shape[2] % s.shape[2], global != nil) {
            case (2, 0, true):  format = .nvfp4
            case (8, 0, false): format = .mxfp8
            default:
                throw RepackError.shapeMismatch(name: name,
                    detail: "weights \(w.shape) / scales \(s.shape) (global scale: \(global != nil)) "
                        + "match neither NVFP4 nor MXFP8")
            }
            let logicalColumns = Int(w.shape[2]) * (32 / format.bits)
            guard logicalColumns == columns,
                  Int(s.shape[2]) * format.groupSize == columns else {
                throw RepackError.shapeMismatch(name: name,
                    detail: "\(format.mode) input width \(logicalColumns) != \(columns)")
            }
            if let layerFormat, layerFormat != format {
                throw RepackError.configurationInvalid(detail:
                    "layer \(layer) mixes \(layerFormat.mode) and \(format.mode) experts")
            }
            layerFormat = format

            try appendSlice(role: role, component: "weights", tensor: w,
                            logicalShape: [UInt64(rows), UInt64(columns)], bits: format.bits)
            try appendSlice(role: role, component: "scales", tensor: s,
                            logicalShape: Array(s.shape.dropFirst()), bits: nil)
            if let global {
                guard global.dtype == .fp32, global.shape == [UInt64(expertCount)] else {
                    throw RepackError.dtypeMismatch(name: base + ".global_scale",
                        detail: "expected F32 [\(expertCount)], got \(global.dtype) \(global.shape)")
                }
                try appendSlice(role: role, component: "global_scale", tensor: global,
                                logicalShape: [1], bits: nil)
            }
        }

        return LayerFilePlan(layerIndex: layer, path: path,
                             expertsPerLayer: expertCount,
                             expertStride: roundUpToPage(blobCursor),
                             subTensors: subs,
                             quant: layerFormat!)
    }

    // MARK: - PLE tables (Qwen4)

    /// Plans `ple.bin`. Every table must be present, belong to the PLE layer,
    /// have the row count of its prime and MLX affine 4-bit rows of
    /// `ngramTableDim` columns.
    private static func planPLEFile(path: String,
                                    tables: [Int: (layer: Int, name: String)],
                                    registry: [String: SourceTensor],
                                    meta: IndexLoader.SourceMetadata,
                                    arch: ArchInfo) throws -> PLEFilePlan {
        guard let q = arch.qwen4 else {
            throw RepackError.configurationInvalid(detail: "qwen4 family without qwen4 arch facts")
        }
        guard Set(tables.keys) == Set(0..<q.ngramTableCount) else {
            throw RepackError.configurationInvalid(detail:
                "expected PLE tables 0..<\(q.ngramTableCount), found \(tables.keys.sorted())")
        }
        var cursor: UInt64 = 0
        var plans: [PLETablePlan] = []
        for k in 0..<q.ngramTableCount {
            let (layer, name) = tables[k]!
            guard layer == q.pleLayer else {
                throw RepackError.configurationInvalid(detail:
                    "PLE table \(k) is on layer \(layer), config says \(q.pleLayer)")
            }
            guard let w = registry[name] else { throw RepackError.missingTensor(name: name) }
            let base = String(name.dropLast(".weight".count))
            guard let s = registry[base + ".scales"] else { throw RepackError.missingScalesCompanion(name: name) }
            guard let b = registry[base + ".biases"] else { throw RepackError.missingBiasesCompanion(name: name) }
            let spec = IndexLoader.quantSpec(forTensor: w.name, meta: meta)
            guard spec.bits == 4, meta.baseGroupSize == 64 else {
                throw RepackError.configurationInvalid(detail:
                    "PLE table \(k) is \(spec.bits)-bit with group size \(meta.baseGroupSize); "
                        + "the runtime reads 4-bit tables with group size 64")
            }
            let rows = q.ngramTableSizes[k]
            let words = q.ngramTableDim * spec.bits / 32
            let groups = q.ngramTableDim / meta.baseGroupSize
            guard meta.baseMode == "affine", w.dtype == .u32,
                  w.shape == [UInt64(rows), UInt64(words)] else {
                throw RepackError.shapeMismatch(name: name,
                    detail: "expected U32 [\(rows), \(words)] (\(spec.bits)-bit affine), got \(w.dtype) \(w.shape)")
            }
            for (companion, t) in [("scales", s), ("biases", b)] {
                guard t.dtype == .bf16, t.shape == [UInt64(rows), UInt64(groups)] else {
                    throw RepackError.dtypeMismatch(name: base + "." + companion,
                        detail: "expected BF16 [\(rows), \(groups)], got \(t.dtype) \(t.shape)")
                }
            }
            let wOff = cursor
            let sOff = roundUpToPage(wOff + w.sizeBytes)
            let bOff = roundUpToPage(sOff + s.sizeBytes)
            cursor = roundUpToPage(bOff + b.sizeBytes)
            plans.append(PLETablePlan(
                table: k, rows: rows, columns: q.ngramTableDim,
                bits: spec.bits, groupSize: meta.baseGroupSize,
                weightsOffset: wOff, weightsSize: w.sizeBytes,
                scalesOffset: sOff, scalesSize: s.sizeBytes,
                biasesOffset: bOff, biasesSize: b.sizeBytes,
                sourceWeights: w, sourceScales: s, sourceBiases: b))
        }
        return PLEFilePlan(path: path, layer: q.pleLayer, tables: plans, fileSize: cursor)
    }

    // MARK: - Helpers

    private static func ietnyDtype(_ d: SourceTensor.Dtype) -> UInt8 {
        switch d { case .u32: 0; case .bf16: 1; case .fp16: 2; case .fp32: 3; case .u8: 4 }
    }

    private static func alignUp(_ v: UInt64, to alignment: UInt64) -> UInt64 {
        ((v + alignment - 1) / alignment) * alignment
    }

    private static func roundUpToPage(_ v: UInt64) -> UInt64 {
        let p = Layout.pageBytes
        return ((v + p - 1) / p) * p
    }

    private static func padTo4(_ s: [UInt64]) -> [UInt32] {
        var out: [UInt32] = []
        out.reserveCapacity(4)
        for v in s.prefix(4) { out.append(UInt32(v)) }
        while out.count < 4 { out.append(0) }
        return out
    }

    /// Logical shape of a packed quantized tensor whose source is `[D0,..,Dn-1, Dn/factor]`.
    private static func logicalShape(forPackedSource source: [UInt64], bits: Int) -> [UInt64] {
        let factor = UInt64(32 / bits)
        guard !source.isEmpty else { return source }
        var out = source
        out[out.count - 1] = source[source.count - 1] * factor
        return out
    }

    /// Stable order for the resident LM tensor list. Embedding first, then
    /// per-layer groups in layer index order, then the final norm (and, for
    /// families with an untied head, `lm_head` last).
    private static func lmResidentOrdering(family: RepackModelFamily)
        -> (String, String) -> Bool {
        // Compute a sort key per name; we order by (group rank, layer, slot rank, name).
        func key(_ n: String) -> (Int, Int, Int, String) {
            if n == "language_model.model.embed_tokens.weight" { return (0, 0, 0, n) }
            if n == "language_model.model.norm.weight"          { return (3, 0, 0, n) }
            if n == "language_model.lm_head.weight"             { return (4, 0, 0, n) }
            if let li = layerIndex(in: n) {
                let slot: Int
                switch family {
                case .gemma4:   slot = slotRank(in: n)
                case .qwen36:   slot = qwenSlotRank(in: n)
                case .inkling2: slot = inklingSlotRank(in: n)
                case .qwen4:    slot = qwen4SlotRank(in: n)
                }
                return (1, li, slot, n)
            }
            return (2, 0, 0, n)
        }
        return { a, b in
            let ka = key(a), kb = key(b)
            if ka.0 != kb.0 { return ka.0 < kb.0 }
            if ka.1 != kb.1 { return ka.1 < kb.1 }
            if ka.2 != kb.2 { return ka.2 < kb.2 }
            return ka.3 < kb.3
        }
    }

    /// Within-layer slot order for the Qwen 3.6 family: full-attention
    /// projections/norms, then the gated-DeltaNet linear-attention bundle,
    /// then router, shared-expert gate and MLP, then the two layer norms.
    private static func qwenSlotRank(in n: String) -> Int {
        if n.contains(".self_attn.q_proj.weight")   { return 0 }
        if n.contains(".self_attn.k_proj.weight")   { return 1 }
        if n.contains(".self_attn.v_proj.weight")   { return 2 }
        if n.contains(".self_attn.o_proj.weight")   { return 3 }
        if n.contains(".self_attn.q_norm.weight")   { return 4 }
        if n.contains(".self_attn.k_norm.weight")   { return 5 }
        if n.contains(".linear_attn.in_proj_qkv.weight") { return 6 }
        if n.contains(".linear_attn.in_proj_z.weight")   { return 7 }
        if n.contains(".linear_attn.in_proj_a.weight")   { return 8 }
        if n.contains(".linear_attn.in_proj_b.weight")   { return 9 }
        if n.contains(".linear_attn.conv1d.weight")      { return 10 }
        if n.hasSuffix(".linear_attn.A_log")             { return 11 }
        if n.hasSuffix(".linear_attn.dt_bias")           { return 12 }
        if n.contains(".linear_attn.norm.weight")        { return 13 }
        if n.contains(".linear_attn.out_proj.weight")    { return 14 }
        if n.contains(".mlp.gate.weight")                { return 15 }
        if n.contains(".mlp.shared_expert_gate.weight")  { return 16 }
        if n.contains(".mlp.shared_expert.gate_proj.weight") { return 17 }
        if n.contains(".mlp.shared_expert.up_proj.weight")   { return 18 }
        if n.contains(".mlp.shared_expert.down_proj.weight") { return 19 }
        if n.hasSuffix(".input_layernorm.weight")        { return 20 }
        if n.hasSuffix(".post_attention_layernorm.weight") { return 21 }
        return 100
    }

    /// Within-layer slot order for Qwen4, following the decoder layer's
    /// dataflow: PLE, the attention hyper-connection, attention with its
    /// indexer or the gated-DeltaNet bundle, then the MLP hyper-connection,
    /// router and shared expert. The first matching suffix wins.
    private static let qwen4SlotSuffixes: [String] = [
        ".ple.key_proj.weight",
        ".ple.value_proj.weight",
        ".ple.norm_key.weight",
        ".ple.norm_query.weight",
        ".ple.norm_conv.weight",
        ".ple.conv1d.weight",
        ".attn_hyper_connection.hc_norm.weight",
        ".attn_hyper_connection.input_mix_weight_down.weight",
        ".attn_hyper_connection.input_mix_weight_up.weight",
        ".self_attn.indexer.index_qk_proj.weight",
        ".self_attn.indexer.q_layernorm.weight",
        ".self_attn.indexer.k_layernorm.weight",
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
        ".self_attn.q_norm.weight",
        ".self_attn.k_norm.weight",
        ".linear_attn.in_proj_qkv.weight",
        ".linear_attn.in_proj_z.weight",
        ".linear_attn.in_proj_a.weight",
        ".linear_attn.in_proj_b.weight",
        ".linear_attn.conv1d.weight",
        ".linear_attn.A_log",
        ".linear_attn.dt_bias",
        ".linear_attn.norm.weight",
        ".linear_attn.out_proj.weight",
        ".mlp_hyper_connection.hc_norm.weight",
        ".mlp_hyper_connection.input_mix_weight_down.weight",
        ".mlp_hyper_connection.input_mix_weight_up.weight",
        ".mlp.gate.weight",
        ".mlp.shared_expert_gate.weight",
        ".mlp.shared_expert.gate_proj.weight",
        ".mlp.shared_expert.up_proj.weight",
        ".mlp.shared_expert.down_proj.weight",
    ]

    private static func qwen4SlotRank(in n: String) -> Int {
        qwen4SlotSuffixes.firstIndex { n.hasSuffix($0) } ?? 100
    }

    /// Within-layer slot order for Inkling 2, following the decoder layer's
    /// dataflow: attention input (norms, depth-attention query, loop message
    /// gates), attention projections and their clip/bias/conv parameters,
    /// the post-attention conv, then the MLP input and router. The first
    /// matching suffix wins, so the q/k/v norms precede the plain one.
    private static let inklingSlotSuffixes: [String] = [
        ".q_input_layernorm.weight",
        ".k_input_layernorm.weight",
        ".v_input_layernorm.weight",
        ".input_layernorm.weight",
        ".attention_input.query",
        ".q_message_gate.down_proj.weight",
        ".q_message_gate.forget_gate_proj.weight",
        ".q_message_gate.message_gate_proj.weight",
        ".k_message_gate.down_proj.weight",
        ".k_message_gate.forget_gate_proj.weight",
        ".k_message_gate.message_gate_proj.weight",
        ".v_message_gate.down_proj.weight",
        ".v_message_gate.forget_gate_proj.weight",
        ".v_message_gate.message_gate_proj.weight",
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.r_proj.weight",
        ".self_attn.gate_proj.weight",
        ".self_attn.sink_proj.weight",
        ".self_attn.o_proj.weight",
        ".self_attn.q_l2_clip.scale",
        ".self_attn.rel_l2_clip.scale",
        ".self_attn.rel_logits_proj.proj",
        ".self_attn.k_sconv.conv1d.weight",
        ".self_attn.k_sconv.static_weight",
        ".self_attn.k_sconv.weight_proj.weight",
        ".self_attn.v_sconv.conv1d.weight",
        ".self_attn.v_sconv.static_weight",
        ".self_attn.v_sconv.weight_proj.weight",
        ".post_attention_convolution.conv1d.weight",
        ".mlp_input.query",
        ".mlp_message_gate.down_proj.weight",
        ".mlp_message_gate.forget_gate_proj.weight",
        ".mlp_message_gate.message_gate_proj.weight",
        ".post_attention_layernorm.weight",
        ".mlp.gate.weight",
        ".mlp.gate.e_score_correction_bias",
        ".post_mlp_convolution.conv1d.weight",
    ]

    private static func inklingSlotRank(in n: String) -> Int {
        inklingSlotSuffixes.firstIndex { n.hasSuffix($0) } ?? 100
    }

    /// Within-layer slot order. Mirrors the per-layer description in the
    /// architecture doc.
    private static func slotRank(in n: String) -> Int {
        if n.contains(".self_attn.q_proj.weight") { return 0 }
        if n.contains(".self_attn.k_proj.weight") { return 1 }
        if n.contains(".self_attn.v_proj.weight") { return 2 }
        if n.contains(".self_attn.o_proj.weight") { return 3 }
        if n.contains(".self_attn.q_norm.weight") { return 4 }
        if n.contains(".self_attn.k_norm.weight") { return 5 }
        if n.contains(".router.proj.weight")      { return 6 }
        if n.contains(".router.scale")            { return 7 }
        if n.contains(".router.per_expert_scale") { return 8 }
        if n.contains(".mlp.gate_proj.weight")    { return 9 }
        if n.contains(".mlp.up_proj.weight")      { return 10 }
        if n.contains(".mlp.down_proj.weight")    { return 11 }
        if n.hasSuffix(".input_layernorm.weight") { return 12 }
        if n.hasSuffix(".post_attention_layernorm.weight") { return 13 }
        if n.hasSuffix(".pre_feedforward_layernorm.weight") { return 14 }
        if n.hasSuffix(".pre_feedforward_layernorm_2.weight") { return 15 }
        if n.hasSuffix(".post_feedforward_layernorm.weight") { return 16 }
        if n.hasSuffix(".post_feedforward_layernorm_1.weight") { return 17 }
        if n.hasSuffix(".post_feedforward_layernorm_2.weight") { return 18 }
        if n.hasSuffix(".layer_scalar")           { return 19 }
        return 100
    }
}
