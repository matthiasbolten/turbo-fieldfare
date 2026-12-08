import Foundation

/// JSON encoders for `manifest.json` and `packed_experts/layout.json`. The
/// files are small (kilobytes), so we use Foundation's `JSONSerialization`
/// rather than streaming.
enum GTurboJSON {

    static let magic = "GTURBO"
    static let versionMajor = 1
    static let versionMinor = 0

    struct FileEntry {
        let size: UInt64
        let sha256: String
    }

    struct QuantBitWidths {
        var embedding: Int
        var attention: Int
        var router: Int
        var sharedExpert: Int
        var routedExpert: Int
    }

    static func encodeManifest(plan: RepackPlan,
                                      modelID: String,
                                      sourceSnapshotHash: String,
                                      files: [(relativePath: String, info: FileEntry)],
                                      expertsPerLayer: Int,
                                      numLayers: Int,
                                      expertStride: UInt64,
                                      bitWidths: QuantBitWidths) throws -> Data {
        let arch = plan.arch
        var archDict: [String: Any] = [
            "hiddenSize": arch.hiddenSize,
            "ffnIntermediate": arch.intermediateSize,
            "moeIntermediateSize": arch.moeIntermediateSize,
            "numHeads": arch.numHeads,
            "numKVHeads": arch.numKVHeads,
            "numFullKVHeads": arch.numFullKVHeads,
            "headDim": arch.headDim,
            "fullHeadDim": arch.fullHeadDim,
            "vocabSize": arch.vocabSize,
            "slidingWindow": arch.slidingWindow,
            "finalLogitSoftcap": arch.finalLogitSoftcap,
            "ropeTheta": arch.ropeTheta,
            "fullRopeTheta": arch.fullRopeTheta,
            "partialRotaryFactor": arch.partialRotaryFactor,
            "numLayers": arch.numLayers,
            "numExperts": arch.numExperts,
            "topKExperts": arch.topKExperts,
            "tieWordEmbeddings": arch.tieWordEmbeddings,
            "attentionKEqV": arch.attentionKEqV,
            "hiddenActivation": arch.hiddenActivation,
            "fullAttentionLayerMask": arch.fullAttentionLayerMask.map { Int($0) }
        ]
        // Family extension fields. Gemma manifests omit them (byte-identical
        // to the pre-family format); the reader treats absence as the Gemma
        // defaults.
        if arch.family != .gemma4 {
            archDict["family"] = arch.family.rawValue
            archDict["attnOutputGate"] = arch.attnOutputGate
            archDict["attentionScale"] = arch.attentionScale
            archDict["embeddingScaledBySqrtHidden"] = arch.embeddingScaledBySqrtHidden
            archDict["routerScaled"] = arch.routerScaled
            archDict["ffnSandwichNorms"] = arch.ffnSandwichNorms
            archDict["sharedExpertGated"] = arch.sharedExpertGated
            archDict["ropeNeoxSubdim"] = arch.ropeNeoxSubdim
            archDict["linearNumKHeads"] = arch.linearNumKHeads
            archDict["linearNumVHeads"] = arch.linearNumVHeads
            archDict["linearKeyHeadDim"] = arch.linearKeyHeadDim
            archDict["linearValueHeadDim"] = arch.linearValueHeadDim
            archDict["linearConvKernelSize"] = arch.linearConvKernelSize
        }
        if let inkling = arch.inkling {
            archDict["inkling"] = inkling.manifestDictionary
        }
        if let qwen4 = arch.qwen4 {
            archDict["qwen4"] = qwen4.manifestDictionary
        }
        let quantBits = [
            "embedding": bitWidths.embedding,
            "attention": bitWidths.attention,
            "router": bitWidths.router,
            "sharedExpert": bitWidths.sharedExpert,
            "routedExpert": bitWidths.routedExpert,
        ]
        var quantDict: [String: Any] = [:]
        for (slot, bits) in quantBits {
            quantDict[slot] = [
                "weightBits": bits,
                "scheme": plan.baseMode,
                "scaleType": "BF16",
                "biasType": "BF16",
                "groupSize": plan.baseGroupSize
            ]
        }
        if arch.family == .inkling2 {
            // FP32 router, no shared expert, and routed experts whose
            // per-layer microscaling format lives in layout.json.
            quantDict["router"] = unquantizedSlot(bits: 32)
            quantDict["sharedExpert"] = unquantizedSlot(bits: 0)
            quantDict["routedExpert"] = [
                "weightBits": bitWidths.routedExpert,
                "scheme": perLayerScheme,
                "scaleType": perLayerScheme,
                "biasType": "none",
                "groupSize": 0
            ]
        }

        if arch.family == .qwen4 {
            // The router stays in the checkpoint's BF16.
            quantDict["router"] = unquantizedSlot(bits: 16)
        }

        var filesDict: [String: Any] = [:]
        for (path, info) in files {
            filesDict[path] = ["size": info.size, "sha256": info.sha256]
        }

        var manifest: [String: Any] = [
            "magic": GTurboJSON.magic,
            "versionMajor": GTurboJSON.versionMajor,
            "versionMinor": GTurboJSON.versionMinor,
            "flags": [
                "streamingPresent": true,
                "turboQuantKV": false,
                "aneSharedExpert": false
            ],
            "modelID": modelID,
            "sourceSnapshotHash": sourceSnapshotHash,
            "arch": archDict,
            "quant": quantDict,
            "files": filesDict,
            "expertsPerLayer": expertsPerLayer,
            "numLayers": numLayers,
            "expertStride": expertStride,
            "bitWidthOverridesHonored": plan.bitsOverrideCount
        ]
        if let ple = plan.ple {
            manifest["ple"] = pleDictionary(ple)
        }
        return try JSONSerialization.data(withJSONObject: manifest,
            options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
    }

    /// `manifest.json -> ple`: where each Qwen4 n-gram table lives in
    /// `ple.bin`. Rows are `columns` MLX affine values (`bits`, BF16 scale and
    /// bias per `groupSize`); row r of table k starts at
    /// `weightsOffset + r * weightsSize / rows` (likewise scales and biases).
    static func pleDictionary(_ ple: PLEFilePlan) -> [String: Any] {
        [
            "file": PLEFilePlan.fileName,
            "layer": ple.layer,
            "size": ple.fileSize,
            "tables": ple.tables.map { t -> [String: Any] in
                [
                    "table": t.table,
                    "rows": t.rows,
                    "columns": t.columns,
                    "bits": t.bits,
                    "groupSize": t.groupSize,
                    "weightsOffset": t.weightsOffset,
                    "weightsSize": t.weightsSize,
                    "scalesOffset": t.scalesOffset,
                    "scalesSize": t.scalesSize,
                    "biasesOffset": t.biasesOffset,
                    "biasesSize": t.biasesSize,
                ]
            },
        ]
    }

    /// `quant.routedExpert.scheme` when each layer's format is recorded in
    /// `layout.json -> layers[].quant`.
    static let perLayerScheme = "per-layer"

    private static func unquantizedSlot(bits: Int) -> [String: Any] {
        ["weightBits": bits, "scheme": "none", "scaleType": "none",
         "biasType": "none", "groupSize": 0]
    }

    static func layoutDtypeName(_ dtype: UInt8) -> String {
        switch dtype {
        case 0: "U32"
        case 1: "BF16"
        case 2: "F16"
        case 3: "F32"
        case 4: "U8"
        default: "UNKNOWN"
        }
    }

    /// `expertStride` is the top-level (maximum) stride. When layers differ
    /// in stride or are not MLX affine, each layer also records its own
    /// `expertStride` and `quant` (`mode`, `bits`, `groupSize`); uniform
    /// affine layouts (Gemma, Qwen) stay byte-identical to the original format.
    static func encodeLayout(plan: RepackPlan,
                                    expertStride: UInt64) throws -> Data {
        let arch = plan.arch
        let perLayerFields = !plan.hasUniformExpertLayers
        var layersArr: [[String: Any]] = []
        layersArr.reserveCapacity(plan.layers.count)
        for lp in plan.layers {
            let layerFile = (lp.path as NSString).lastPathComponent
            var experts: [[String: Any]] = []
            experts.reserveCapacity(lp.expertsPerLayer)
            for e in 0..<lp.expertsPerLayer {
                let base = UInt64(e) * lp.expertStride
                var tensors: [String: Any] = [:]
                for slice in lp.subTensors {
                    let key: String
                    switch slice.component {
                    case "weights": key = slice.role
                    case "scales":  key = slice.role + "_scales"
                    case "biases":  key = slice.role + "_biases"
                    default:        key = slice.role + "_" + slice.component
                    }
                    var t: [String: Any] = [
                        "offset": slice.offsetInExpertBlob,
                        "size":   slice.sizeInExpertBlob,
                        "dtype":  layoutDtypeName(slice.dtype),
                        "shape":  slice.logicalShape.map { Int($0) }
                    ]
                    if let bits = slice.bitsForWeights { t["bits"] = bits }
                    tensors[key] = t
                }
                let expertEntry: [String: Any] = [
                    "expert": e,
                    "offset": base,
                    "size":   lp.expertStride,
                    "tensors": tensors
                ]
                experts.append(expertEntry)
            }
            var layerEntry: [String: Any] = [
                "layer": lp.layerIndex,
                "file":  layerFile,
                "experts": experts
            ]
            if perLayerFields && lp.expertsPerLayer > 0 {
                layerEntry["expertStride"] = lp.expertStride
                layerEntry["quant"] = [
                    "mode": lp.quant.mode,
                    "bits": lp.quant.bits,
                    "groupSize": lp.quant.groupSize
                ]
            }
            layersArr.append(layerEntry)
        }
        let obj: [String: Any] = [
            "expertStride": expertStride,
            "numLayers": arch.numLayers,
            "expertsPerLayer": plan.layers.first?.expertsPerLayer ?? 0,
            "layers": layersArr
        ]
        return try JSONSerialization.data(withJSONObject: obj,
            options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
    }
}
