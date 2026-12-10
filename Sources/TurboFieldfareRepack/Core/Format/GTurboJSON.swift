import Foundation
import TurboFieldfareFormat

/// JSON encoders for `manifest.json` and `packed_experts/layout.json`. The
/// files are small (kilobytes), so we use Foundation's `JSONSerialization`
/// rather than streaming.
enum GTurboJSON {

    static let magic = GTurboFormatV1.magic
    static let versionMajor = GTurboFormatV1.versionMajor
    static let versionMinor = GTurboFormatV1.versionMinor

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
        let bitWidthsByQuantSlot = [
            "embedding": bitWidths.embedding,
            "attention": bitWidths.attention,
            "router": bitWidths.router,
            "sharedExpert": bitWidths.sharedExpert,
            "routedExpert": bitWidths.routedExpert,
        ]
        let gemma = arch.family == .gemma4
        let wireArch = GTurboManifestArchV1(
            hiddenSize: arch.hiddenSize,
            ffnIntermediate: arch.intermediateSize,
            moeIntermediateSize: arch.moeIntermediateSize,
            numHeads: arch.numHeads,
            numKVHeads: arch.numKVHeads,
            numFullKVHeads: arch.numFullKVHeads,
            headDim: arch.headDim,
            fullHeadDim: arch.fullHeadDim,
            vocabSize: arch.vocabSize,
            slidingWindow: arch.slidingWindow,
            finalLogitSoftcap: arch.finalLogitSoftcap,
            ropeTheta: arch.ropeTheta,
            fullRopeTheta: arch.fullRopeTheta,
            partialRotaryFactor: arch.partialRotaryFactor,
            numLayers: arch.numLayers,
            numExperts: arch.numExperts,
            topKExperts: arch.topKExperts,
            tieWordEmbeddings: arch.tieWordEmbeddings,
            attentionKEqV: arch.attentionKEqV,
            hiddenActivation: arch.hiddenActivation,
            fullAttentionLayerMask: arch.fullAttentionLayerMask.map(Int.init),
            // Gemma manifests omit the family fields (byte-identical to the
            // pre-family format); the reader treats absence as Gemma defaults.
            family: gemma ? nil : arch.family.rawValue,
            attnOutputGate: gemma ? nil : arch.attnOutputGate,
            attentionScale: gemma ? nil : arch.attentionScale,
            embeddingScaledBySqrtHidden: gemma ? nil : arch.embeddingScaledBySqrtHidden,
            routerScaled: gemma ? nil : arch.routerScaled,
            ffnSandwichNorms: gemma ? nil : arch.ffnSandwichNorms,
            sharedExpertGated: gemma ? nil : arch.sharedExpertGated,
            ropeNeoxSubdim: gemma ? nil : arch.ropeNeoxSubdim,
            linearNumKHeads: gemma ? nil : arch.linearNumKHeads,
            linearNumVHeads: gemma ? nil : arch.linearNumVHeads,
            linearKeyHeadDim: gemma ? nil : arch.linearKeyHeadDim,
            linearValueHeadDim: gemma ? nil : arch.linearValueHeadDim,
            linearConvKernelSize: gemma ? nil : arch.linearConvKernelSize,
            inkling: try arch.inkling.map {
                try GTurboJSONValueV1(jsonObject: $0.manifestDictionary, field: "manifest.arch.inkling")
            },
            qwen4: try arch.qwen4.map {
                try GTurboJSONValueV1(jsonObject: $0.manifestDictionary, field: "manifest.arch.qwen4")
            })
        func slot(_ name: String) throws -> GTurboManifestQuantSlotV1 {
            guard let weightBits = bitWidthsByQuantSlot[name] else {
                throw RepackError.configurationInvalid(
                    detail: "missing manifest quant slot bit width for \(name)")
            }
            return GTurboManifestQuantSlotV1(
                weightBits: weightBits,
                scheme: plan.baseMode,
                scaleType: "BF16",
                biasType: "BF16",
                groupSize: plan.baseGroupSize)
        }
        let unquantized = { (bits: Int) in
            GTurboManifestQuantSlotV1(weightBits: bits, scheme: "none", scaleType: "none",
                                      biasType: "none", groupSize: 0)
        }
        var router = try slot("router")
        var sharedExpert = try slot("sharedExpert")
        var routedExpert = try slot("routedExpert")
        if arch.family == .inkling2 {
            // FP32 router, no shared expert, and routed experts whose
            // per-layer microscaling format lives in layout.json.
            router = unquantized(32)
            sharedExpert = unquantized(0)
            routedExpert = GTurboManifestQuantSlotV1(
                weightBits: bitWidths.routedExpert, scheme: perLayerScheme,
                scaleType: perLayerScheme, biasType: "none", groupSize: 0)
        }
        if arch.family == .qwen4 {
            // The router stays in the checkpoint's BF16.
            router = unquantized(16)
        }
        let quant = GTurboManifestQuantV1(
            embedding: try slot("embedding"),
            attention: try slot("attention"),
            router: router,
            sharedExpert: sharedExpert,
            routedExpert: routedExpert)
        var wireFiles: [String: GTurboManifestFileV1] = [:]
        wireFiles.reserveCapacity(files.count)
        for file in files {
            guard wireFiles.updateValue(
                GTurboManifestFileV1(size: file.info.size, sha256: file.info.sha256),
                forKey: file.relativePath) == nil else {
                throw RepackError.configurationInvalid(
                    detail: "duplicate manifest file entry \(file.relativePath)")
            }
        }
        return try GTurboManifestCodec.encode(GTurboManifestV1(
            flags: [
                "streamingPresent": true,
                "turboQuantKV": false,
                "aneSharedExpert": false,
            ],
            modelID: modelID,
            sourceSnapshotHash: sourceSnapshotHash,
            arch: wireArch,
            quant: quant,
            files: wireFiles,
            expertsPerLayer: expertsPerLayer,
            numLayers: numLayers,
            expertStride: expertStride,
            bitWidthOverridesHonored: plan.bitsOverrideCount,
            ple: plan.ple.map(pleEntry)))
    }

    /// `manifest.json -> ple`: where each Qwen4 n-gram table lives in `ple.bin`.
    static func pleEntry(_ ple: PLEFilePlan) -> GTurboPLEV1 {
        GTurboPLEV1(
            file: PLEFilePlan.fileName, layer: ple.layer, size: ple.fileSize,
            tables: ple.tables.map { t in
                GTurboPLETableV1(
                    table: t.table, rows: t.rows, columns: t.columns,
                    bits: t.bits, groupSize: t.groupSize,
                    weightsOffset: t.weightsOffset, weightsSize: t.weightsSize,
                    scalesOffset: t.scalesOffset, scalesSize: t.scalesSize,
                    biasesOffset: t.biasesOffset, biasesSize: t.biasesSize)
            })
    }

    /// `quant.routedExpert.scheme` when each layer's format is recorded in
    /// `layout.json -> layers[].quant`.
    static let perLayerScheme = "per-layer"

    static func layoutDtypeName(_ dtype: UInt8, tensor: String) throws -> String {
        switch dtype {
        case 0: return "U32"
        case 1: return "BF16"
        case 3: return "F32"
        case 4: return "U8"
        default:
            throw RepackError.configurationInvalid(
                detail: "unsupported packed expert dtype \(dtype) for \(tensor)")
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
        var layers: [GTurboLayerV1] = []
        layers.reserveCapacity(plan.layers.count)
        for lp in plan.layers {
            let layerFile = (lp.path as NSString).lastPathComponent
            var experts: [GTurboExpertV1] = []
            experts.reserveCapacity(lp.expertsPerLayer)
            for e in 0..<lp.expertsPerLayer {
                let physicalRank = lp.physicalRank(for: e)
                let base = UInt64(physicalRank) * lp.expertStride
                var tensors: [String: GTurboSubTensorV1] = [:]
                for slice in lp.subTensors {
                    let key: String
                    switch slice.component {
                    case "weights": key = slice.role
                    case "scales":  key = slice.role + "_scales"
                    case "biases":  key = slice.role + "_biases"
                    default:        key = slice.role + "_" + slice.component
                    }
                    let shape = try slice.logicalShape.enumerated().map { index, value in
                        guard value <= UInt64(UInt32.max) else {
                            throw RepackError.configurationInvalid(
                                detail: "packed expert shape[\(index)] exceeds UInt32")
                        }
                        return UInt32(value)
                    }
                    let previous = tensors.updateValue(GTurboSubTensorV1(
                        offset: slice.offsetInExpertBlob,
                        size: slice.sizeInExpertBlob,
                        dtype: try layoutDtypeName(slice.dtype, tensor: key),
                        shape: shape,
                        bits: slice.bitsForWeights), forKey: key)
                    guard previous == nil else {
                        throw RepackError.configurationInvalid(
                            detail: "duplicate packed expert tensor key \(key)")
                    }
                }
                experts.append(GTurboExpertV1(
                    expert: e,
                    physicalRank: nil,
                    offset: base,
                    size: lp.expertStride,
                    tensors: tensors))
            }
            let recordsFormat = perLayerFields && lp.expertsPerLayer > 0
            layers.append(GTurboLayerV1(
                layer: lp.layerIndex,
                file: layerFile,
                experts: experts,
                expertStride: recordsFormat ? lp.expertStride : nil,
                quant: recordsFormat
                    ? GTurboLayerQuantV1(mode: lp.quant.mode, bits: lp.quant.bits,
                                         groupSize: lp.quant.groupSize)
                    : nil))
        }
        return try GTurboPackedExpertsLayoutCodec.encode(
            GTurboPackedExpertsLayoutV1(
                expertStride: expertStride,
                numLayers: arch.numLayers,
                expertsPerLayer: plan.layers.first?.expertsPerLayer ?? 0,
                layers: layers))
    }
}
