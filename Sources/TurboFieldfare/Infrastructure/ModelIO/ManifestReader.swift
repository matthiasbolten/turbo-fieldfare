import Foundation
import TurboFieldfareFormat

public struct ManifestFileEntry: Decodable, Equatable, Sendable {
    public let size: UInt64
    public let sha256: String
}

public struct ManifestArch: Decodable, Equatable, Sendable {
    public let hiddenSize: Int
    public let ffnIntermediate: Int
    public let moeIntermediateSize: Int
    public let numHeads: Int
    public let numKVHeads: Int
    public let numFullKVHeads: Int
    public let headDim: Int
    public let fullHeadDim: Int
    public let vocabSize: Int
    public let slidingWindow: Int
    public let finalLogitSoftcap: Double
    public let ropeTheta: Double
    public let fullRopeTheta: Double
    public let partialRotaryFactor: Double
    public let numLayers: Int
    public let numExperts: Int
    public let topKExperts: Int
    public let tieWordEmbeddings: Bool
    public let attentionKEqV: Bool
    public let hiddenActivation: String
    public let fullAttentionLayerMask: [Int]

    // Family extensions. Optional so legacy Gemma manifests decode unchanged;
    // absent values validate against the Gemma defaults in `ArchConfig`.
    public let family: String?
    public let attnOutputGate: Bool?
    public let attentionScale: Double?
    public let embeddingScaledBySqrtHidden: Bool?
    public let routerScaled: Bool?
    public let ffnSandwichNorms: Bool?
    public let sharedExpertGated: Bool?
    public let ropeNeoxSubdim: Bool?
    public let linearNumKHeads: Int?
    public let linearNumVHeads: Int?
    public let linearKeyHeadDim: Int?
    public let linearValueHeadDim: Int?
    public let linearConvKernelSize: Int?
    /// Inkling 2 only.
    public let inkling: InklingConfig?
    /// Qwen4 only.
    public let qwen4: Qwen4Config?
}

/// One Qwen4 n-gram table in `ple.bin`: `rows` rows of `columns` MLX affine
/// values, with the weights, BF16 scales and BF16 biases in three regions.
public struct ManifestPLETable: Decodable, Equatable, Sendable {
    public let table: Int
    public let rows: Int
    public let columns: Int
    public let bits: Int
    public let groupSize: Int
    public let weightsOffset: UInt64
    public let weightsSize: UInt64
    public let scalesOffset: UInt64
    public let scalesSize: UInt64
    public let biasesOffset: UInt64
    public let biasesSize: UInt64

    /// Bytes of one row in each region.
    public var weightsRowBytes: UInt64 { UInt64(columns * bits / 8) }
    public var scalesRowBytes: UInt64 { UInt64(columns / groupSize * 2) }
}

/// `manifest.json -> ple` (Qwen4): the n-gram tables of the PLE layer.
public struct ManifestPLE: Decodable, Equatable, Sendable {
    public let file: String
    public let layer: Int
    public let size: UInt64
    public let tables: [ManifestPLETable]
}

public struct ManifestQuantSlot: Decodable, Equatable, Sendable {
    public let weightBits: Int
    public let scheme: String
    public let scaleType: String
    public let biasType: String
    public let groupSize: Int
}

public struct ManifestQuant: Decodable, Equatable, Sendable {
    public let embedding: ManifestQuantSlot
    public let attention: ManifestQuantSlot
    public let router: ManifestQuantSlot
    public let sharedExpert: ManifestQuantSlot
    public let routedExpert: ManifestQuantSlot
}

public struct Manifest: Decodable, Equatable, Sendable {
    public let magic: String
    public let versionMajor: Int
    public let versionMinor: Int
    public let flags: [String: Bool]
    public let modelID: String
    public let sourceSnapshotHash: String?
    public let arch: ManifestArch
    public let quant: ManifestQuant?
    public let files: [String: ManifestFileEntry]
    public let expertsPerLayer: Int
    public let numLayers: Int
    public let expertStride: UInt64
    /// Qwen4 only.
    public let ple: ManifestPLE?
}

public enum ManifestReader {
    public static let defaultMaxBytes: UInt64 = 4 * 1024 * 1024

    /// Recognized flag keys. Anything else in `manifest.flags` is an error.
    public static let knownFlags: Set<String> = GTurboFormatV1.knownFlags

    /// Fixed required entries. Packed-layer filenames come from layout.json and
    /// are cross-validated only after that document is decoded.
    public static let requiredFiles: [String] = [
        "model_weights.bin",
        "packed_experts/layout.json",
    ]

    public static func load(directoryURL: URL,
                            expecting: ArchConfig,
                            maxBytes: UInt64 = defaultMaxBytes) throws -> Manifest {
        let directory = try GTurboModelDirectory(rootURL: directoryURL)
        let data: Data
        do {
            data = try directory.readMetadata("manifest.json", maxBytes: maxBytes)
        } catch ModelError.missingFile {
            throw ModelError.partialInstall(path: directoryURL.path)
        }
        return try decode(data: data, expecting: expecting)
    }

    package static func decode(data: Data,
                               expecting: ArchConfig) throws -> Manifest {
        let manifest: Manifest
        do {
            let wire = try GTurboManifestCodec.decodeUnchecked(data)
            guard wire.magic == GTurboFormatV1.magic else {
                throw ModelError.notAGTurboDirectory
            }
            guard wire.versionMajor == GTurboFormatV1.versionMajor,
                  wire.versionMinor >= 0 else {
                throw ModelError.unsupportedVersion(major: wire.versionMajor,
                                                    minor: wire.versionMinor)
            }
            for key in wire.flags.keys where !GTurboFormatV1.knownFlags.contains(key) {
                throw ModelError.unknownFlag(name: key)
            }
            if wire.expertStride % GTurboFormatV1.alignmentBytes != 0 {
                throw ModelError.expertStrideNotPageAligned(
                    stride: wire.expertStride,
                    pageSize: Int(GTurboFormatV1.alignmentBytes))
            }
            try GTurboManifestCodec.validate(wire)
            manifest = try Manifest(wire: wire)
        } catch let error as ModelError {
            throw error
        } catch {
            throw ModelError.indexCorrupt(detail: "manifest.json: \(error)")
        }

        try validate(manifest, against: expecting)
        return manifest
    }

    static func validate(_ m: Manifest,
                         against expected: ArchConfig) throws {
        if m.flags["turboQuantKV"] == true {
            throw ModelError.indexCorrupt(
                detail: "manifest requests removed TurboQuant KV runtime support")
        }
        try validateArch(m.arch, expected: expected)
        if let quant = m.quant {
            try validateQuant(quant, family: expected.family)
        } else if isProductionArch(expected) {
            throw ModelError.indexCorrupt(detail: "manifest.quant is required for the production architecture")
        }
        for f in requiredFiles {
            if m.files[f] == nil { throw ModelError.missingFile(name: f) }
        }
        if expected.family == .qwen4 {
            try validatePLE(m, expected: expected)
        } else if m.ple != nil {
            throw ModelError.indexCorrupt(detail: "manifest.ple is only valid for qwen4")
        }
    }

    /// Qwen4: `ple.bin` must be listed, and every n-gram table must match the
    /// configured row count and width and fit inside the file without overlap.
    static func validatePLE(_ m: Manifest, expected: ArchConfig) throws {
        guard let q = expected.qwen4 else {
            throw ModelError.indexCorrupt(detail: "qwen4 baseline without qwen4 config")
        }
        guard let ple = m.ple else {
            throw ModelError.indexCorrupt(detail: "manifest.ple is required for qwen4")
        }
        guard ple.file == "ple.bin", let entry = m.files[ple.file] else {
            throw ModelError.missingFile(name: "ple.bin")
        }
        guard entry.size == ple.size else {
            throw ModelError.indexCorrupt(
                detail: "manifest.ple.size \(ple.size) != files[ple.bin].size \(entry.size)")
        }
        guard ple.layer == q.pleLayer, ple.tables.count == q.ngramTableCount else {
            throw ModelError.indexCorrupt(
                detail: "manifest.ple: \(ple.tables.count) tables on layer \(ple.layer); "
                    + "expected \(q.ngramTableCount) on layer \(q.pleLayer)")
        }
        var regions: [(UInt64, UInt64)] = []
        for (k, t) in ple.tables.enumerated() {
            let name = "manifest.ple.tables[\(k)]"
            guard t.table == k, t.rows == q.ngramTableSizes[k], t.columns == q.ngramTableDim,
                  t.bits == 4, t.groupSize == Quantization.groupSize,
                  t.columns % t.groupSize == 0 else {
                throw ModelError.indexCorrupt(detail: "\(name) does not match the qwen4 config")
            }
            let rows = UInt64(t.rows)
            guard t.weightsSize == rows * t.weightsRowBytes,
                  t.scalesSize == rows * t.scalesRowBytes,
                  t.biasesSize == rows * t.scalesRowBytes else {
                throw ModelError.indexCorrupt(detail: "\(name) region sizes do not match its rows")
            }
            for (offset, size) in [(t.weightsOffset, t.weightsSize),
                                   (t.scalesOffset, t.scalesSize),
                                   (t.biasesOffset, t.biasesSize)] {
                guard offset <= ple.size, size <= ple.size - offset else {
                    throw ModelError.indexCorrupt(detail: "\(name) region exceeds ple.bin")
                }
                regions.append((offset, size))
            }
        }
        regions.sort { $0.0 < $1.0 }
        for (a, b) in zip(regions, regions.dropFirst()) where a.0 + a.1 > b.0 {
            throw ModelError.indexCorrupt(detail: "manifest.ple regions overlap")
        }
    }

    /// A manifest matching one of the shipped production baselines must carry
    /// quantization metadata; toy/synthetic manifests may omit it.
    private static func isProductionArch(_ expected: ArchConfig) -> Bool {
        for baseline in ArchConfig.knownArchitectures.values {
            if expected.numLayers == baseline.numLayers,
               expected.hiddenSize == baseline.hiddenSize {
                return true
            }
        }
        return false
    }

    private static func validateQuant(_ quant: ManifestQuant, family: ModelFamily) throws {
        if family == .inkling2 {
            try validateInklingQuant(quant)
            return
        }
        if family == .qwen4 {
            try validateQwen4Quant(quant)
            return
        }
        let slots: [(String, ManifestQuantSlot, Set<Int>)] = [
            ("embedding", quant.embedding, [4]),
            ("attention", quant.attention, [4]),
            ("router", quant.router, [8]),
            ("sharedExpert", quant.sharedExpert, [4, 8]),
            ("routedExpert", quant.routedExpert, [4]),
        ]
        for (name, slot, allowedBits) in slots {
            guard allowedBits.contains(slot.weightBits),
                  slot.scheme.lowercased() == "affine",
                  slot.scaleType.lowercased() == "bf16",
                  slot.biasType.lowercased() == "bf16",
                  slot.groupSize == Quantization.groupSize else {
                throw ModelError.indexCorrupt(detail: "unsupported quantization for \(name)")
            }
        }
    }

    /// Qwen4: affine 4-bit everywhere except the BF16 router.
    private static func validateQwen4Quant(_ quant: ManifestQuant) throws {
        for (name, slot) in [("embedding", quant.embedding), ("attention", quant.attention),
                             ("sharedExpert", quant.sharedExpert),
                             ("routedExpert", quant.routedExpert)] {
            guard slot.weightBits == 4,
                  slot.scheme.lowercased() == "affine",
                  slot.scaleType.lowercased() == "bf16",
                  slot.biasType.lowercased() == "bf16",
                  slot.groupSize == Quantization.groupSize else {
                throw ModelError.indexCorrupt(detail: "unsupported quantization for \(name)")
            }
        }
        guard quant.router.scheme == "none", quant.router.weightBits == 16 else {
            throw ModelError.indexCorrupt(detail: "unsupported quantization for router")
        }
    }

    /// Inkling 2: affine 4-bit embedding/attention, FP32 router, no shared
    /// expert, and routed experts whose per-layer format is in layout.json.
    private static func validateInklingQuant(_ quant: ManifestQuant) throws {
        func affine4(_ name: String, _ slot: ManifestQuantSlot) throws {
            guard slot.weightBits == 4,
                  slot.scheme.lowercased() == "affine",
                  slot.scaleType.lowercased() == "bf16",
                  slot.biasType.lowercased() == "bf16",
                  slot.groupSize == Quantization.groupSize else {
                throw ModelError.indexCorrupt(detail: "unsupported quantization for \(name)")
            }
        }
        try affine4("embedding", quant.embedding)
        try affine4("attention", quant.attention)
        guard quant.router.scheme == "none", quant.router.weightBits == 32 else {
            throw ModelError.indexCorrupt(detail: "unsupported quantization for router")
        }
        guard quant.sharedExpert.scheme == "none" else {
            throw ModelError.indexCorrupt(detail: "unsupported quantization for sharedExpert")
        }
        guard quant.routedExpert.scheme == "per-layer" else {
            throw ModelError.indexCorrupt(detail: "unsupported quantization for routedExpert")
        }
    }

    private static func validateArch(_ a: ManifestArch,
                                     expected e: ArchConfig) throws {
        func check<T: Equatable & CustomStringConvertible>(
            _ field: String, _ actual: T, _ expected: T) throws {
            if actual != expected {
                throw ModelError.archMismatch(field: field,
                                              expected: "\(expected)",
                                              actual: "\(actual)")
            }
        }
        try check("hiddenSize",          a.hiddenSize,          e.hiddenSize)
        try check("ffnIntermediate",     a.ffnIntermediate,     e.intermediateSize)
        try check("moeIntermediateSize", a.moeIntermediateSize, e.moeIntermediateSize)
        try check("numHeads",            a.numHeads,            e.numHeads)
        try check("numKVHeads",          a.numKVHeads,          e.numKVHeads)
        try check("numFullKVHeads",      a.numFullKVHeads,      e.numFullKVHeads)
        try check("headDim",             a.headDim,             e.headDim)
        try check("fullHeadDim",         a.fullHeadDim,         e.fullHeadDim)
        try check("vocabSize",           a.vocabSize,           e.vocabSize)
        try check("slidingWindow",       a.slidingWindow,       e.slidingWindow)
        try check("finalLogitSoftcap",   a.finalLogitSoftcap,   e.finalLogitSoftcap)
        try check("ropeTheta",           a.ropeTheta,           e.ropeTheta)
        try check("fullRopeTheta",       a.fullRopeTheta,       e.fullRopeTheta)
        try check("partialRotaryFactor", a.partialRotaryFactor, e.partialRotaryFactor)
        try check("numLayers",           a.numLayers,           e.numLayers)
        try check("numExperts",          a.numExperts,          e.numExperts)
        try check("topKExperts",         a.topKExperts,         e.topKExperts)
        try check("tieWordEmbeddings",   a.tieWordEmbeddings,   e.tieWordEmbeddings)
        try check("attentionKEqV",       a.attentionKEqV,       e.attentionKEqV)
        try check("hiddenActivation",    a.hiddenActivation,    e.hiddenActivation)
        let actualMask = a.fullAttentionLayerMask.map { UInt8($0) }
        try check("fullAttentionLayerMask",
                  actualMask.description,
                  e.fullAttentionLayerMask.description)

        // Family extensions: absent fields mean the Gemma defaults.
        let gemmaDefaults = ArchConfig.gemma4_26B_A4B
        try check("family",
                  a.family ?? ModelFamily.gemma4.rawValue,
                  e.family.rawValue)
        try check("attnOutputGate",
                  a.attnOutputGate ?? gemmaDefaults.attnOutputGate,
                  e.attnOutputGate)
        try check("attentionScale",
                  a.attentionScale ?? gemmaDefaults.attentionScale,
                  e.attentionScale)
        try check("embeddingScaledBySqrtHidden",
                  a.embeddingScaledBySqrtHidden ?? gemmaDefaults.embeddingScaledBySqrtHidden,
                  e.embeddingScaledBySqrtHidden)
        try check("routerScaled",
                  a.routerScaled ?? gemmaDefaults.routerScaled,
                  e.routerScaled)
        try check("ffnSandwichNorms",
                  a.ffnSandwichNorms ?? gemmaDefaults.ffnSandwichNorms,
                  e.ffnSandwichNorms)
        try check("sharedExpertGated",
                  a.sharedExpertGated ?? gemmaDefaults.sharedExpertGated,
                  e.sharedExpertGated)
        try check("ropeNeoxSubdim",
                  a.ropeNeoxSubdim ?? gemmaDefaults.ropeNeoxSubdim,
                  e.ropeNeoxSubdim)
        try check("linearNumKHeads",
                  a.linearNumKHeads ?? 0, e.linearAttention.numKHeads)
        try check("linearNumVHeads",
                  a.linearNumVHeads ?? 0, e.linearAttention.numVHeads)
        try check("linearKeyHeadDim",
                  a.linearKeyHeadDim ?? 0, e.linearAttention.keyHeadDim)
        try check("linearValueHeadDim",
                  a.linearValueHeadDim ?? 0, e.linearAttention.valueHeadDim)
        try check("linearConvKernelSize",
                  a.linearConvKernelSize ?? 0, e.linearAttention.convKernelSize)
        if a.inkling != e.inkling {
            throw ModelError.archMismatch(field: "inkling",
                                          expected: e.inkling?.description ?? "absent",
                                          actual: a.inkling?.description ?? "absent")
        }
        if a.qwen4 != e.qwen4 {
            throw ModelError.archMismatch(field: "qwen4",
                                          expected: e.qwen4?.description ?? "absent",
                                          actual: a.qwen4?.description ?? "absent")
        }
    }

    /// Decode just enough of `manifest.json` to identify the model family,
    /// without arch validation. Used by `Model.load` auto-detection.
    public static func peekFamily(directoryURL: URL,
                                  maxBytes: UInt64 = defaultMaxBytes) throws -> ModelFamily {
        let directory = try GTurboModelDirectory(rootURL: directoryURL)
        let data: Data
        do {
            data = try directory.readMetadata("manifest.json", maxBytes: maxBytes)
        } catch ModelError.missingFile {
            throw ModelError.partialInstall(path: directoryURL.path)
        }
        let manifest: GTurboManifestV1
        do {
            manifest = try GTurboManifestCodec.decodeUnchecked(data)
        } catch {
            throw ModelError.indexCorrupt(detail: "manifest.json: \(error)")
        }
        guard let raw = manifest.arch.family else { return .gemma4 }
        guard let family = ModelFamily(rawValue: raw) else {
            throw ModelError.indexCorrupt(detail: "unknown arch.family \"\(raw)\"")
        }
        return family
    }
}

private extension ManifestFileEntry {
    init(wire: GTurboManifestFileV1) {
        self.init(size: wire.size, sha256: wire.sha256)
    }
}

private extension ManifestArch {
    init(wire: GTurboManifestArchV1) throws {
        self.init(hiddenSize: wire.hiddenSize,
                  ffnIntermediate: wire.ffnIntermediate,
                  moeIntermediateSize: wire.moeIntermediateSize,
                  numHeads: wire.numHeads,
                  numKVHeads: wire.numKVHeads,
                  numFullKVHeads: wire.numFullKVHeads,
                  headDim: wire.headDim,
                  fullHeadDim: wire.fullHeadDim,
                  vocabSize: wire.vocabSize,
                  slidingWindow: wire.slidingWindow,
                  finalLogitSoftcap: wire.finalLogitSoftcap,
                  ropeTheta: wire.ropeTheta,
                  fullRopeTheta: wire.fullRopeTheta,
                  partialRotaryFactor: wire.partialRotaryFactor,
                  numLayers: wire.numLayers,
                  numExperts: wire.numExperts,
                  topKExperts: wire.topKExperts,
                  tieWordEmbeddings: wire.tieWordEmbeddings,
                  attentionKEqV: wire.attentionKEqV,
                  hiddenActivation: wire.hiddenActivation,
                  fullAttentionLayerMask: wire.fullAttentionLayerMask,
                  family: wire.family,
                  attnOutputGate: wire.attnOutputGate,
                  attentionScale: wire.attentionScale,
                  embeddingScaledBySqrtHidden: wire.embeddingScaledBySqrtHidden,
                  routerScaled: wire.routerScaled,
                  ffnSandwichNorms: wire.ffnSandwichNorms,
                  sharedExpertGated: wire.sharedExpertGated,
                  ropeNeoxSubdim: wire.ropeNeoxSubdim,
                  linearNumKHeads: wire.linearNumKHeads,
                  linearNumVHeads: wire.linearNumVHeads,
                  linearKeyHeadDim: wire.linearKeyHeadDim,
                  linearValueHeadDim: wire.linearValueHeadDim,
                  linearConvKernelSize: wire.linearConvKernelSize,
                  inkling: try wire.inkling?.decoded(as: InklingConfig.self),
                  qwen4: try wire.qwen4?.decoded(as: Qwen4Config.self))
    }
}

private extension ManifestQuantSlot {
    init(wire: GTurboManifestQuantSlotV1) {
        self.init(weightBits: wire.weightBits, scheme: wire.scheme,
                  scaleType: wire.scaleType, biasType: wire.biasType,
                  groupSize: wire.groupSize)
    }
}

private extension ManifestQuant {
    init(wire: GTurboManifestQuantV1) {
        self.init(embedding: ManifestQuantSlot(wire: wire.embedding),
                  attention: ManifestQuantSlot(wire: wire.attention),
                  router: ManifestQuantSlot(wire: wire.router),
                  sharedExpert: ManifestQuantSlot(wire: wire.sharedExpert),
                  routedExpert: ManifestQuantSlot(wire: wire.routedExpert))
    }
}

private extension ManifestPLE {
    init(wire: GTurboPLEV1) {
        self.init(file: wire.file, layer: wire.layer, size: wire.size,
                  tables: wire.tables.map {
                      ManifestPLETable(
                          table: $0.table, rows: $0.rows, columns: $0.columns,
                          bits: $0.bits, groupSize: $0.groupSize,
                          weightsOffset: $0.weightsOffset, weightsSize: $0.weightsSize,
                          scalesOffset: $0.scalesOffset, scalesSize: $0.scalesSize,
                          biasesOffset: $0.biasesOffset, biasesSize: $0.biasesSize)
                  })
    }
}

private extension Manifest {
    init(wire: GTurboManifestV1) throws {
        self.init(magic: wire.magic,
                  versionMajor: wire.versionMajor,
                  versionMinor: wire.versionMinor,
                  flags: wire.flags,
                  modelID: wire.modelID,
                  sourceSnapshotHash: wire.sourceSnapshotHash,
                  arch: try ManifestArch(wire: wire.arch),
                  quant: wire.quant.map(ManifestQuant.init(wire:)),
                  files: wire.files.mapValues(ManifestFileEntry.init(wire:)),
                  expertsPerLayer: wire.expertsPerLayer,
                  numLayers: wire.numLayers,
                  expertStride: wire.expertStride,
                  ple: wire.ple.map(ManifestPLE.init(wire:)))
    }
}
