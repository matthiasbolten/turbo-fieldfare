import Foundation

package struct GTurboSubTensorV1: Codable, Equatable, Sendable {
    package let offset: UInt64
    package let size: UInt64
    package let dtype: String
    package let shape: [UInt32]
    package let bits: Int?

    package init(offset: UInt64, size: UInt64, dtype: String,
                 shape: [UInt32], bits: Int?) {
        self.offset = offset
        self.size = size
        self.dtype = dtype
        self.shape = shape
        self.bits = bits
    }
}

package struct GTurboExpertV1: Codable, Equatable, Sendable {
    package let expert: Int?
    package let physicalRank: Int?
    package let offset: UInt64
    package let size: UInt64
    package let tensors: [String: GTurboSubTensorV1]

    package init(expert: Int?, physicalRank: Int?, offset: UInt64, size: UInt64,
                 tensors: [String: GTurboSubTensorV1]) {
        self.expert = expert
        self.physicalRank = physicalRank
        self.offset = offset
        self.size = size
        self.tensors = tensors
    }
}

/// How one layer's routed experts are quantized.
package struct GTurboLayerQuantV1: Codable, Hashable, Sendable {
    /// "affine", "nvfp4" or "mxfp8".
    package let mode: String
    package let bits: Int
    package let groupSize: Int

    package init(mode: String, bits: Int, groupSize: Int) {
        self.mode = mode
        self.bits = bits
        self.groupSize = groupSize
    }
}

package struct GTurboLayerV1: Codable, Equatable, Sendable {
    package let layer: Int
    package let file: String
    package let experts: [GTurboExpertV1]
    /// Present when layers differ in stride or are not MLX affine (Inkling 2);
    /// otherwise the top-level stride applies and the layer is affine.
    package let expertStride: UInt64?
    package let quant: GTurboLayerQuantV1?

    package init(layer: Int, file: String, experts: [GTurboExpertV1],
                 expertStride: UInt64? = nil, quant: GTurboLayerQuantV1? = nil) {
        self.layer = layer
        self.file = file
        self.experts = experts
        self.expertStride = expertStride
        self.quant = quant
    }
}

package struct GTurboPackedExpertsLayoutV1: Codable, Equatable, Sendable {
    /// The largest per-layer stride (every layer's for uniform layouts).
    package let expertStride: UInt64
    package let numLayers: Int
    package let expertsPerLayer: Int
    package let layers: [GTurboLayerV1]

    package init(expertStride: UInt64, numLayers: Int, expertsPerLayer: Int,
                 layers: [GTurboLayerV1]) {
        self.expertStride = expertStride
        self.numLayers = numLayers
        self.expertsPerLayer = expertsPerLayer
        self.layers = layers
    }

    package func stride(of layer: GTurboLayerV1) -> UInt64 {
        layer.expertStride ?? expertStride
    }
}

package enum GTurboPackedExpertsLayoutCodec {
    package static func decode(_ data: Data) throws -> GTurboPackedExpertsLayoutV1 {
        let layout: GTurboPackedExpertsLayoutV1
        do { layout = try JSONDecoder().decode(GTurboPackedExpertsLayoutV1.self, from: data) }
        catch { throw GTurboFormatError.invalid(field: "packed_experts/layout.json", reason: "\(error)") }
        try GTurboV1StructuralValidator.validate(layout)
        return layout
    }

    package static func encode(_ layout: GTurboPackedExpertsLayoutV1) throws -> Data {
        try GTurboV1StructuralValidator.validate(layout)
        let encoder = JSONEncoder()
        do {
            let object = try JSONSerialization.jsonObject(with: encoder.encode(layout))
            return try JSONSerialization.data(
                withJSONObject: object,
                options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
        } catch {
            throw GTurboFormatError.invalid(
                field: "packed_experts/layout.json", reason: "\(error)")
        }
    }
}

package enum GTurboV1StructuralValidator {
    /// Upper bound for layer and expert counts read from disk.
    package static let maximumCount = 1 << 16

    package static func validate(_ layout: GTurboPackedExpertsLayoutV1) throws {
        guard layout.numLayers > 0, layout.expertsPerLayer > 0,
              layout.numLayers <= maximumCount, layout.expertsPerLayer <= maximumCount,
              layout.expertStride > 0,
              layout.expertStride % GTurboFormatV1.alignmentBytes == 0,
              layout.layers.count == layout.numLayers else {
            throw GTurboFormatError.invalid(field: "layout", reason: "invalid dimensions or stride")
        }
        var layerIDs = Set<Int>()
        var layerFiles = Set<String>()
        for layer in layout.layers {
            guard layer.layer >= 0, layer.layer < layout.numLayers,
                  layerIDs.insert(layer.layer).inserted else {
                throw GTurboFormatError.invalid(field: "layout.layers", reason: "duplicate or invalid layer")
            }
            try GTurboPathValidator.validateBasename(layer.file,
                                                      field: "layout.layers[\(layer.layer)].file")
            let fileKey = GTurboPathValidator.appleFilesystemKey(layer.file)
            guard fileKey != "layout.json" else {
                throw GTurboFormatError.invalid(
                    field: "layout.layers[\(layer.layer)].file",
                    reason: "reserved packed-expert filename")
            }
            guard layerFiles.insert(fileKey).inserted else {
                throw GTurboFormatError.invalid(
                    field: "layout.layers[\(layer.layer)].file",
                    reason: "duplicate layer filename")
            }
            guard layer.experts.count == layout.expertsPerLayer else {
                throw GTurboFormatError.invalid(field: "layout.layers[\(layer.layer)].experts",
                                                reason: "wrong expert count")
            }
            let stride = layout.stride(of: layer)
            guard stride > 0, stride <= layout.expertStride,
                  stride % GTurboFormatV1.alignmentBytes == 0 else {
                throw GTurboFormatError.invalid(
                    field: "layout.layers[\(layer.layer)].expertStride", reason: "invalid stride")
            }
            let dtypes: Set<String>
            switch layer.quant?.mode {
            case nil, "affine": dtypes = ["U32", "BF16"]
            case "nvfp4", "mxfp8": dtypes = ["U32", "U8", "F32"]
            default:
                throw GTurboFormatError.invalid(
                    field: "layout.layers[\(layer.layer)].quant", reason: "unknown mode")
            }
            var logicalIDs = Set<Int>()
            var physicalRanks = Set<Int>()
            var offsets = Set<UInt64>()
            let hasExplicitLogicalIDs = layer.experts.map(\.expert)
            guard hasExplicitLogicalIDs.allSatisfy({ $0 == nil })
                    || hasExplicitLogicalIDs.allSatisfy({ $0 != nil }) else {
                throw GTurboFormatError.invalid(
                    field: "layout.layers[\(layer.layer)].experts",
                    reason: "expert ids must be either all explicit or all positional")
            }
            for (position, expert) in layer.experts.enumerated() {
                let logical = expert.expert ?? position
                let physical = expert.physicalRank ?? logical
                guard logical >= 0, logical < layout.expertsPerLayer,
                      physical >= 0, physical < layout.expertsPerLayer,
                      logicalIDs.insert(logical).inserted,
                      physicalRanks.insert(physical).inserted,
                      offsets.insert(expert.offset).inserted else {
                    throw GTurboFormatError.invalid(field: "layout.layers[\(layer.layer)].experts",
                                                    reason: "duplicate or invalid expert mapping")
                }
                let expectedOffset = try gturboCheckedMultiply(UInt64(physical), stride,
                                                               field: "expert.offset")
                guard expert.offset == expectedOffset, expert.size == stride else {
                    throw GTurboFormatError.invalid(field: "expert[\(logical)]",
                                                    reason: "offset or size does not match physical rank")
                }
                var tensorRanges: [(start: UInt64, end: UInt64, name: String)] = []
                for (name, tensor) in expert.tensors {
                    guard dtypes.contains(tensor.dtype),
                          !name.isEmpty, tensor.size > 0,
                          !tensor.shape.isEmpty,
                          tensor.shape.allSatisfy({ $0 > 0 }),
                          tensor.bits.map({ $0 > 0 && $0 <= 32 }) ?? true else {
                        throw GTurboFormatError.invalid(field: "expert[\(logical)].tensors.\(name)",
                                                        reason: "invalid dtype or shape")
                    }
                    let end = try gturboCheckedAdd(tensor.offset, tensor.size,
                                                   field: "tensor.\(name).range")
                    guard end <= expert.size else {
                        throw GTurboFormatError.invalid(field: "expert[\(logical)].tensors.\(name)",
                                                        reason: "range exceeds expert blob")
                    }
                    tensorRanges.append((tensor.offset, end, name))
                }
                let sortedRanges = tensorRanges.sorted {
                    $0.start == $1.start ? $0.end < $1.end : $0.start < $1.start
                }
                for pair in zip(sortedRanges, sortedRanges.dropFirst())
                    where pair.0.end > pair.1.start {
                    throw GTurboFormatError.invalid(
                        field: "expert[\(logical)].tensors",
                        reason: "overlapping ranges \(pair.0.name) and \(pair.1.name)")
                }
            }
        }
    }

    package static func crossValidate(manifest: GTurboManifestV1,
                                      layout: GTurboPackedExpertsLayoutV1) throws {
        try crossValidate(
            manifestNumLayers: manifest.numLayers,
            manifestExpertsPerLayer: manifest.expertsPerLayer,
            manifestExpertStride: manifest.expertStride,
            manifestFileSizes: manifest.files.mapValues(\.size),
            layout: layout)
    }

    package static func crossValidate(
        manifestNumLayers: Int,
        manifestExpertsPerLayer: Int,
        manifestExpertStride: UInt64,
        manifestFileSizes: [String: UInt64],
        layout: GTurboPackedExpertsLayoutV1
    ) throws {
        guard manifestNumLayers == layout.numLayers,
              manifestExpertsPerLayer == layout.expertsPerLayer,
              manifestExpertStride == layout.expertStride else {
            throw GTurboFormatError.invalid(field: "manifest/layout",
                                            reason: "dimension mismatch")
        }
        for layer in layout.layers {
            let expectedLayerSize = try gturboCheckedMultiply(UInt64(layout.expertsPerLayer),
                                                              layout.stride(of: layer),
                                                              field: "layout.layerSize")
            let path = "packed_experts/\(layer.file)"
            guard manifestFileSizes[path] == expectedLayerSize else {
                throw GTurboFormatError.invalid(field: "manifest.files.\(path)",
                                                reason: "missing or wrong layer size")
            }
        }
    }
}
