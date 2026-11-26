import Foundation

struct SubTensorEntry: Sendable, Equatable {
    let offset: UInt64    // relative to the expert blob's start
    let size: UInt64

    init(offset: UInt64, size: UInt64 = 0) {
        self.offset = offset
        self.size = size
    }
}

struct ExpertEntry: Sendable {
    /// Logical routed-expert id used by the model/router.
    let expert: Int
    /// Absolute byte offset of this expert blob's start inside its layer file.
    let offset: UInt64
    /// Total bytes consumed by this expert blob (== `expertStride`).
    let size: UInt64
    /// Sub-tensors keyed by role (gate / up / down / shared) and component
    /// (raw, `_scales`, `_biases`).
    let subTensors: [String: SubTensorEntry]

    init(expert: Int,
                offset: UInt64,
                size: UInt64,
                subTensors: [String: SubTensorEntry]) {
        self.expert = expert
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

    init(layer: Int, file: String, experts: [ExpertEntry],
         expertStride: UInt64, quant: ExpertQuantFormat = .legacyAffine4) {
        self.layer = layer
        self.file = file
        self.experts = experts
        self.expertStride = expertStride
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
        let url = directoryURL
            .appendingPathComponent("packed_experts")
            .appendingPathComponent("layout.json")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw ModelError.missingFile(name: "packed_experts/layout.json")
        }
        let size = try metadataFileSize(url)
        guard size <= maxBytes else {
            throw ModelError.indexCorrupt(
                detail: "layout.json size \(size) exceeds metadata cap \(maxBytes)")
        }
        let data = try Data(contentsOf: url)
        let root: [String: Any]
        do {
            root = try (JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        } catch {
            throw ModelError.indexCorrupt(detail: "layout.json: \(error)")
        }
        guard
            let expertStride = (root["expertStride"] as? NSNumber)?.uint64Value,
            let numLayers = root["numLayers"] as? Int,
            let expertsPerLayer = root["expertsPerLayer"] as? Int,
            let layersArr = root["layers"] as? [[String: Any]]
        else {
            throw ModelError.indexCorrupt(detail: "layout.json: missing top-level keys")
        }
        // Bounded before anything is allocated from them.
        guard (0...Self.maximumCount).contains(numLayers),
              (0...Self.maximumCount).contains(expertsPerLayer),
              layersArr.count <= numLayers,
              expertsPerLayer == 0 || expertStride > 0 else {
            throw ModelError.indexCorrupt(detail:
                "layout.json: \(numLayers) layers x \(expertsPerLayer) experts is out of range")
        }

        var layers: [LayerLayout] = []
        layers.reserveCapacity(layersArr.count)
        for layerObj in layersArr {
            guard
                let layerIdx = layerObj["layer"] as? Int,
                let file = layerObj["file"] as? String,
                let expertsArr = layerObj["experts"] as? [[String: Any]]
            else {
                throw ModelError.indexCorrupt(detail: "layout.json: malformed layer entry")
            }
            var experts = [ExpertEntry?](repeating: nil, count: expertsPerLayer)
            for expertObj in expertsArr {
                guard
                    let offset = (expertObj["offset"] as? NSNumber)?.uint64Value,
                    let size = (expertObj["size"] as? NSNumber)?.uint64Value,
                    let tensorsObj = expertObj["tensors"] as? [String: [String: Any]]
                else {
                    throw ModelError.indexCorrupt(detail: "layout.json: malformed expert entry")
                }
                var subTensors: [String: SubTensorEntry] = [:]
                for (role, t) in tensorsObj {
                    guard
                        let toff = (t["offset"] as? NSNumber)?.uint64Value,
                        let tsize = (t["size"] as? NSNumber)?.uint64Value,
                        t["dtype"] is String,
                        t["shape"] is [Int]
                    else {
                        throw ModelError.indexCorrupt(detail: "layout.json: malformed tensor \(role)")
                    }
                    if let bits = t["bits"], !(bits is Int) {
                        throw ModelError.indexCorrupt(detail: "layout.json: malformed tensor bits \(role)")
                    }
                    subTensors[role] = SubTensorEntry(offset: toff, size: tsize)
                }
                let expertID = expertObj["expert"] as? Int ?? experts.compactMap { $0 }.count
                guard expertID >= 0 && expertID < expertsPerLayer else {
                    throw ModelError.indexCorrupt(detail: "layout.json: expert id out of range")
                }
                guard experts[expertID] == nil else {
                    throw ModelError.indexCorrupt(detail: "layout.json: duplicate expert \(expertID)")
                }
                let physicalRank = expertObj["physicalRank"] as? Int
                if let physicalRank,
                   (physicalRank < 0 || physicalRank >= expertsPerLayer) {
                    throw ModelError.indexCorrupt(detail: "layout.json: physicalRank out of range")
                }
                experts[expertID] = ExpertEntry(expert: expertID,
                                                offset: offset,
                                                size: size,
                                                subTensors: subTensors)
            }
            guard experts.allSatisfy({ $0 != nil }) else {
                throw ModelError.indexCorrupt(detail: "layout.json: missing expert entries")
            }
            let layerStride: UInt64
            if let value = layerObj["expertStride"] {
                guard let stride = (value as? NSNumber)?.uint64Value,
                      stride > 0, stride <= expertStride else {
                    throw ModelError.indexCorrupt(
                        detail: "layout.json: layer \(layerIdx) expertStride is invalid")
                }
                layerStride = stride
            } else {
                layerStride = expertStride
            }
            let quant: ExpertQuantFormat
            if let value = layerObj["quant"] {
                guard let q = value as? [String: Any],
                      let rawMode = q["mode"] as? String,
                      let mode = ExpertQuantFormat.Mode(rawValue: rawMode),
                      let bits = q["bits"] as? Int,
                      let groupSize = q["groupSize"] as? Int else {
                    throw ModelError.indexCorrupt(
                        detail: "layout.json: layer \(layerIdx) quant is invalid")
                }
                quant = ExpertQuantFormat(mode: mode, bits: bits, groupSize: groupSize)
            } else {
                quant = .legacyAffine4
            }
            let layerExperts = experts.map { $0! }
            // Every logical expert owns its own stride-sized blob: the
            // offsets are a permutation of the layer file's slots, so no two
            // experts can read the same weights.
            let slots = Set(layerExperts.map(\.offset))
            guard slots.count == layerExperts.count,
                  layerExperts.allSatisfy({ $0.size == layerStride && $0.offset % layerStride == 0
                                            && $0.offset / layerStride < UInt64(layerExperts.count) }) else {
                throw ModelError.indexCorrupt(
                    detail: "layout.json: layer \(layerIdx) expert blobs are not one stride-sized slot each")
            }
            try validateMicroscaled(layer: layerIdx, experts: layerExperts,
                                    quant: quant, stride: layerStride)
            layers.append(LayerLayout(layer: layerIdx,
                                      file: file,
                                      experts: layerExperts,
                                      expertStride: layerStride,
                                      quant: quant))
        }

        // Consumers index `layers` by layer number.
        layers.sort { $0.layer < $1.layer }
        for (position, layer) in layers.enumerated() where layer.layer != position {
            throw ModelError.indexCorrupt(
                detail: "layout.json: layer ids must be unique and start at 0 (found \(layer.layer) at \(position))")
        }
        guard layers.count <= numLayers else {
            throw ModelError.indexCorrupt(detail: "layout.json: more layers than numLayers")
        }

        return PackedExpertsLayout(expertStride: expertStride,
                                   numLayers: numLayers,
                                   expertsPerLayer: expertsPerLayer,
                                   layers: layers)
    }

    /// Upper bound for layer and expert counts read from disk.
    static let maximumCount = 1 << 16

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

    private static func metadataFileSize(_ url: URL) throws -> UInt64 {
        let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
        guard let number = attrs[.size] as? NSNumber else {
            throw ModelError.indexCorrupt(detail: "layout.json: file size unavailable")
        }
        return number.uint64Value
    }
}
