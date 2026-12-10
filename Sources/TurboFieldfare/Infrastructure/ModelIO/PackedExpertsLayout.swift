import Foundation
import TurboFieldfareFormat

struct SubTensorEntry: Sendable, Equatable {
    let offset: UInt64    // relative to the expert blob's start
    let size: UInt64
    let dtype: String     // "U32" | "BF16"
    let shape: [UInt32]
    let bits: Int?        // weight bit width override (4 or 8), if applicable
}

struct ExpertEntry: Sendable {
    /// Logical routed-expert id used by the model/router.
    let expert: Int
    /// Physical rank inside the layer file. Old identity layouts use
    /// `physicalRank == expert`.
    let physicalRank: Int
    /// Absolute byte offset of this expert blob's start inside its layer file.
    let offset: UInt64
    /// Total bytes consumed by this expert blob (== `expertStride`).
    let size: UInt64
    /// Sub-tensors keyed by role (gate / up / down / shared) and component
    /// (raw, `_scales`, `_biases`).
    let subTensors: [String: SubTensorEntry]

    init(expert: Int,
                physicalRank: Int? = nil,
                offset: UInt64,
                size: UInt64,
                subTensors: [String: SubTensorEntry]) {
        self.expert = expert
        self.physicalRank = physicalRank ?? expert
        self.offset = offset
        self.size = size
        self.subTensors = subTensors
    }
}

/// How one layer's routed experts are quantized.
public struct ExpertQuantFormat: Sendable, Equatable {
    public enum Mode: String, Sendable {
        /// MLX affine: packed ints with BF16 scale + bias per group.
        case affine
        /// E2M1 weights, E4M3 scale per 16, FP32 global scale per expert.
        case nvfp4
        /// E4M3 weights, E8M0 scale per 32.
        case mxfp8
    }
    public let mode: Mode
    public let bits: Int
    public let groupSize: Int

    /// What layouts without a per-layer `quant` entry (Gemma, Qwen) use.
    public static let legacyAffine4 = ExpertQuantFormat(mode: .affine, bits: 4, groupSize: 64)

    /// Sub-tensors every expert of a microscaled layer must carry.
    var requiredRoles: [String] {
        switch mode {
        case .affine: []
        case .nvfp4: ["gate_up", "gate_up_scales", "gate_up_global_scale",
                      "down", "down_scales", "down_global_scale"]
        case .mxfp8: ["gate_up", "gate_up_scales", "down", "down_scales"]
        }
    }

    /// The bit width and group size the kernels implement for the mode.
    var isSupported: Bool {
        switch mode {
        case .affine: true
        case .nvfp4: bits == 4 && groupSize == 16
        case .mxfp8: bits == 8 && groupSize == 32
        }
    }
}

struct LayerLayout: Sendable {
    let layer: Int
    let file: String          // basename, e.g. "layer_00.bin"
    let experts: [ExpertEntry]
    /// Bytes per expert blob in this layer's file.
    let expertStride: UInt64
    let quant: ExpertQuantFormat

    /// `expertStride` defaults to the blob size the experts declare.
    init(layer: Int, file: String, experts: [ExpertEntry],
         expertStride: UInt64? = nil, quant: ExpertQuantFormat = .legacyAffine4) {
        self.layer = layer
        self.file = file
        self.experts = experts
        self.expertStride = expertStride ?? experts.first?.size ?? 0
        self.quant = quant
    }
}

struct PackedExpertsLayout: Sendable {
    /// Largest per-layer stride (equal to every layer's for uniform layouts).
    let expertStride: UInt64
    let numLayers: Int
    let expertsPerLayer: Int
    let layers: [LayerLayout]

    /// Resolve `(layer, expert)` -> `ExpertEntry`. O(1).
    func expert(layer: Int, expert: Int) -> ExpertEntry {
        return layers[layer].experts[expert]
    }

    func expertStride(layer: Int) -> UInt64 {
        layers[layer].expertStride
    }
}

enum PackedExpertsLayoutReader {
    // 64 MiB: Qwen 3.6's 40 layers x 256 experts x 9 sub-tensors produce a
    // ~22 MB layout.json; Gemma's is ~5 MB.
    static let defaultMaxBytes: UInt64 = 64 * 1024 * 1024

    static func load(directoryURL: URL,
                            maxBytes: UInt64 = defaultMaxBytes) throws -> PackedExpertsLayout {
        try load(directoryURL: directoryURL, manifest: nil, maxBytes: maxBytes)
    }

    package static func load(directoryURL: URL,
                             manifest: Manifest,
                             maxBytes: UInt64 = defaultMaxBytes) throws -> PackedExpertsLayout {
        try load(directoryURL: directoryURL, manifest: Optional(manifest), maxBytes: maxBytes)
    }

    private static func load(directoryURL: URL,
                             manifest: Manifest?,
                             maxBytes: UInt64) throws -> PackedExpertsLayout {
        let directory = try GTurboModelDirectory(rootURL: directoryURL)
        let data = try directory.readMetadata(
            "packed_experts/layout.json", maxBytes: maxBytes)
        return try decode(data: data, manifest: manifest)
    }

    package static func decode(data: Data,
                               manifest: Manifest?) throws -> PackedExpertsLayout {
        let wire: GTurboPackedExpertsLayoutV1
        do {
            wire = try GTurboPackedExpertsLayoutCodec.decode(data)
            if let manifest {
                try GTurboV1StructuralValidator.crossValidate(
                    manifestNumLayers: manifest.numLayers,
                    manifestExpertsPerLayer: manifest.expertsPerLayer,
                    manifestExpertStride: manifest.expertStride,
                    manifestFileSizes: manifest.files.mapValues(\.size),
                    layout: wire)
            }
        } catch {
            throw ModelError.indexCorrupt(detail: "layout.json: \(error)")
        }
        let layers = try wire.layers.sorted { $0.layer < $1.layer }.map { layer -> LayerLayout in
            let experts = layer.experts.enumerated().map { position, expert -> ExpertEntry in
                let logical = expert.expert ?? position
                return ExpertEntry(
                    expert: logical,
                    physicalRank: expert.physicalRank,
                    offset: expert.offset,
                    size: expert.size,
                    subTensors: expert.tensors.mapValues {
                        SubTensorEntry(offset: $0.offset, size: $0.size,
                                       dtype: $0.dtype, shape: $0.shape,
                                       bits: $0.bits)
                    })
            }.sorted { $0.expert < $1.expert }
            let quant: ExpertQuantFormat
            if let entry = layer.quant {
                guard let mode = ExpertQuantFormat.Mode(rawValue: entry.mode) else {
                    throw ModelError.indexCorrupt(
                        detail: "layout.json: layer \(layer.layer) quant is invalid")
                }
                quant = ExpertQuantFormat(mode: mode, bits: entry.bits, groupSize: entry.groupSize)
            } else {
                quant = .legacyAffine4
            }
            let stride = wire.stride(of: layer)
            try validateMicroscaled(layer: layer.layer, experts: experts,
                                    quant: quant, stride: stride)
            return LayerLayout(layer: layer.layer, file: layer.file, experts: experts,
                               expertStride: stride, quant: quant)
        }
        return PackedExpertsLayout(expertStride: wire.expertStride,
                                   numLayers: wire.numLayers,
                                   expertsPerLayer: wire.expertsPerLayer,
                                   layers: layers)
    }

    /// Microscaled (NVFP4 / MXFP8) layers: supported bit width and group,
    /// every required sub-tensor present inside the stride, and the same
    /// sub-tensor offsets in every expert (kernels read expert 0's).
    private static func validateMicroscaled(layer: Int, experts: [ExpertEntry],
                                            quant: ExpertQuantFormat, stride: UInt64) throws {
        guard quant.mode != .affine else { return }
        guard quant.isSupported else {
            throw ModelError.indexCorrupt(
                detail: "layout.json: layer \(layer) \(quant.mode.rawValue) with \(quant.bits) bits "
                    + "and group \(quant.groupSize) is not supported")
        }
        guard let reference = experts.first?.subTensors else {
            throw ModelError.indexCorrupt(detail: "layout.json: layer \(layer) has no experts")
        }
        for role in quant.requiredRoles {
            guard let entry = reference[role], entry.size > 0,
                  case let (end, overflow) = entry.offset.addingReportingOverflow(entry.size),
                  !overflow, end <= stride else {
                throw ModelError.indexCorrupt(
                    detail: "layout.json: layer \(layer) \(quant.mode.rawValue) expert lacks a valid \(role)")
            }
        }
        for expert in experts where expert.subTensors != reference {
            throw ModelError.indexCorrupt(
                detail: "layout.json: layer \(layer) expert \(expert.expert) sub-tensor offsets differ")
        }
    }
}
