import Foundation
import Metal

/// Shape of the Qwen vision tower (`vision_config` of the checkpoint).
public struct QwenVisionConfig: Sendable, Equatable {
    public var hiddenSize: Int
    public var numLayers: Int
    public var numHeads: Int
    public var patchSize: Int
    public var temporalPatchSize: Int
    public var mergeSize: Int
    /// Side of the square position table (`num_position_embeddings` = side²).
    public var positionGridSize: Int
    public var intermediateSize: Int
    public var outHiddenSize: Int
    public var channels: Int
    public var layerNormEpsilon: Float
    public var ropeTheta: Float
    /// Most image tokens one image may produce (the processor's
    /// 1,048,576-pixel cap gives 1,024).
    public var maxTokens: Int
    /// Element order of `patch_embed.proj.weight` below its output row.
    public var patchWeightOrder: PatchWeightOrder

    /// Both orders have the same size, so only this tells them apart.
    public enum PatchWeightOrder: Sendable, Equatable {
        /// (T, y, x, C): the MLX Conv3d of Qwen 3.6.
        case channelsLast
        /// (C, T, y, x): the flattened PyTorch Conv3d of Qwen4, stored as a
        /// linear layer over 1,536 values.
        case channelsFirst
    }

    public init(hiddenSize: Int, numLayers: Int, numHeads: Int, patchSize: Int,
                temporalPatchSize: Int = 2, mergeSize: Int, positionGridSize: Int,
                intermediateSize: Int, outHiddenSize: Int, channels: Int = 3,
                layerNormEpsilon: Float = 1e-6, ropeTheta: Float = 10_000,
                maxTokens: Int = 1_024, patchWeightOrder: PatchWeightOrder = .channelsLast) {
        self.hiddenSize = hiddenSize
        self.numLayers = numLayers
        self.numHeads = numHeads
        self.patchSize = patchSize
        self.temporalPatchSize = temporalPatchSize
        self.mergeSize = mergeSize
        self.positionGridSize = positionGridSize
        self.intermediateSize = intermediateSize
        self.outHiddenSize = outHiddenSize
        self.channels = channels
        self.layerNormEpsilon = layerNormEpsilon
        self.ropeTheta = ropeTheta
        self.maxTokens = maxTokens
        self.patchWeightOrder = patchWeightOrder
    }

    /// Qwen 3.6 35B-A3B (`mlx-community/Qwen3.6-35B-A3B-4bit`).
    public static let qwen36 = QwenVisionConfig(
        hiddenSize: 1_152, numLayers: 27, numHeads: 16, patchSize: 16, mergeSize: 2,
        positionGridSize: 48, intermediateSize: 4_304, outHiddenSize: 2_048)

    /// Qwen4 35B-A3B (`mlx-community/Qwen4-35B-A3B-4bit`): the same tower with
    /// its patch embedding stored in the other order.
    public static let qwen4: QwenVisionConfig = {
        var config = qwen36
        config.patchWeightOrder = .channelsFirst
        return config
    }()

    /// Values per patch in the folded patch embedding: py, px, channel.
    public var patchDimension: Int { patchSize * patchSize * channels }
    /// Pixels per image token along each side.
    public var blockSize: Int { patchSize * mergeSize }
    /// Width of a merged token before the merger's first layer.
    public var mergedWidth: Int { mergeSize * mergeSize * hiddenSize }

    /// Every size positive, the constants finite and positive, and every
    /// buffer of an image of `maxTokens` tokens addressable by the kernels'
    /// 32-bit indices, so no later product can overflow.
    func validate() throws {
        func fail(_ detail: String) -> QwenVisionError { .unsupportedConfig(detail) }
        let limit = Int(UInt32.max)
        let sizes = [hiddenSize, numLayers, numHeads, patchSize, temporalPatchSize, mergeSize,
                     positionGridSize, intermediateSize, outHiddenSize, channels, maxTokens]
        guard sizes.allSatisfy({ $0 > 0 && $0 <= limit }) else {
            throw fail("sizes must be positive")
        }
        guard layerNormEpsilon.isFinite, layerNormEpsilon > 0,
              ropeTheta.isFinite, ropeTheta > 1 else {
            throw fail("LayerNorm ε must be finite and positive, RoPE θ finite and above 1")
        }
        func product(_ factors: [Int]) -> Int? {
            var result = 1
            for f in factors {
                let (next, overflow) = result.multipliedReportingOverflow(by: f)
                guard !overflow else { return nil }
                result = next
            }
            return result
        }
        guard product([numHeads, QwenVisionKernels.headDimension]) == hiddenSize else {
            throw fail("head dimension must be 72")
        }
        guard let merge2 = product([mergeSize, mergeSize]),
              let merged = product([merge2, hiddenSize]),
              let rows = product([maxTokens, merge2]),
              let side2 = product([positionGridSize, positionGridSize]),
              let pixels = product([rows, patchSize, patchSize, channels]),
              let folded = product([hiddenSize, temporalPatchSize, patchSize, patchSize, channels]),
              let qkv = product([3, hiddenSize, max(rows, hiddenSize)]),
              let wide = product([rows, max(intermediateSize, merged)]),
              let mlpWeights = product([intermediateSize, hiddenSize]),
              let table = product([side2, hiddenSize]),
              let merger = product([merged, max(merged, outHiddenSize)]),
              let bytes = product([max(pixels, qkv, wide, merger), 4]),
              [pixels, folded, qkv, wide, mlpWeights, table, merger].allSatisfy({ $0 <= limit }),
              bytes > 0 else {
            throw fail("an image of \(maxTokens) tokens exceeds the kernels' index range")
        }
    }
}

public enum QwenVisionError: Error, Equatable, CustomStringConvertible {
    case unsupportedConfig(String)
    case invalidImage(String)
    case missingTensor(String)
    case wrongTensorSize(String, expected: Int, actual: Int)
    case invalidTensorRange(String)
    case foreignFoldedWeight
    case commandFailed(String)

    public var description: String {
        switch self {
        case .unsupportedConfig(let detail): "Unsupported Qwen vision config: \(detail)"
        case .invalidImage(let detail): "Invalid image for the Qwen vision tower: \(detail)"
        case .missingTensor(let name): "Qwen vision tensor missing: \(name)"
        case .wrongTensorSize(let name, let expected, let actual):
            "Qwen vision tensor \(name) has \(actual) bytes, expected \(expected)"
        case .invalidTensorRange(let name): "Qwen vision tensor \(name) lies outside its buffer"
        case .foreignFoldedWeight:
            "The folded patch weight belongs to other weights or another tower shape"
        case .commandFailed(let detail): "Qwen vision tower failed: \(detail)"
        }
    }
}

/// BF16 tensors by their name below `vision_tower.`, e.g. `blocks.3.attn.qkv.weight`.
public protocol QwenVisionWeights: AnyObject {
    /// How `patch_embed.proj.weight` is stored; its size does not tell.
    var patchWeightOrder: QwenVisionConfig.PatchWeightOrder { get }
    /// The buffer holding the tensor, its offset and its size in bytes.
    func tensor(_ name: String) throws -> (buffer: MTLBuffer, offset: Int, bytes: Int)
}

/// The patch embedding's weight with its temporal slices added in float32,
/// laid out (hidden, py·px·channel). Bound to the weights and the tower
/// shape it was made from; the encoder refuses it for any other.
public final class QwenFoldedPatchWeight: @unchecked Sendable {
    public let buffer: MTLBuffer
    let config: QwenVisionConfig
    /// Weak, so a pack can keep its folded weight. An address would not do:
    /// other weights may get the one of weights already released.
    private(set) weak var source: (any QwenVisionWeights)?

    init(buffer: MTLBuffer, config: QwenVisionConfig, source: any QwenVisionWeights) {
        self.buffer = buffer
        self.config = config
        self.source = source
    }

    /// Bytes held.
    public var bytes: Int { buffer.length }
}

public struct QwenVisionOutput: @unchecked Sendable {
    /// float32 (tokenCount, outHiddenSize), one row per 2×2 block in raster order.
    public let buffer: MTLBuffer
    public let tokenCount: Int
    public let hiddenSize: Int
    /// GPU time summed over the encode's command buffers: one for the
    /// embedding, one per block and one for the merger, each waited for
    /// before the next is encoded.
    public let gpuNanoseconds: UInt64
}

/// Where each patch of the sequence comes from and how it is positioned. The
/// sequence lists the patches of each 2×2 window together, windows in raster
/// order (Qwen's window order); the merger then takes four consecutive rows.
struct QwenPatchLayout: Equatable {
    /// Grid (row, column) each sequence row reads its pixels from.
    var gather: [UInt32]
    /// Four position-table rows per patch and their weights.
    var tapIndex: [UInt32]
    var tapWeight: [Float]
    /// (row, column) each patch's rotary embedding turns with.
    var rotary: [Float]

    /// The layout of a `gridHeight` × `gridWidth` patch grid: window order,
    /// the position table resampled bilinearly with aligned corners as
    /// Transformers 5.24.1 computes it (`_interpolation_axis_taps_weights`
    /// and the outer product of `get_vision_interpolation_indices_and_weights`,
    /// float32), rotary positions from zero.
    static func window(gridHeight: Int, gridWidth: Int, merge: Int, side: Int) -> QwenPatchLayout {
        var layout = QwenPatchLayout(gather: [], tapIndex: [], tapWeight: [], rotary: [])
        let rows = Self.axisTaps(count: gridHeight, side: side)
        let cols = Self.axisTaps(count: gridWidth, side: side)
        for blockRow in 0..<(gridHeight / merge) {
            for blockCol in 0..<(gridWidth / merge) {
                for innerRow in 0..<merge {
                    for innerCol in 0..<merge {
                        let r = blockRow * merge + innerRow, c = blockCol * merge + innerCol
                        layout.gather += [UInt32(r), UInt32(c)]
                        layout.rotary += [Float(r), Float(c)]
                        // Outer product, row taps outermost.
                        for (rowTap, rowWeight) in rows[r] {
                            for (colTap, colWeight) in cols[c] {
                                layout.tapIndex.append(UInt32(rowTap * side + colTap))
                                layout.tapWeight.append(rowWeight * colWeight)
                            }
                        }
                    }
                }
            }
        }
        return layout
    }

    /// The two taps and weights of each grid index along one axis, in float32:
    /// src = index · (side − 1) / max(count − 1, 1), taps ⌊src⌋ and ⌊src⌋ + 1
    /// clamped to the table, weights max(1 − |src − ⌊src⌋ − k|, 0).
    static func axisTaps(count: Int, side: Int) -> [[(Int, Float)]] {
        let span = Float(side - 1), steps = Float(max(count - 1, 1))
        return (0..<count).map { i in
            let src = Float(i) * span / steps
            let floor = src.rounded(.down)
            return (0..<2).map { k in
                let tap = min(max(Int(floor) + k, 0), side - 1)
                return (tap, max(1 - abs(src - floor - Float(k)), 0))
            }
        }
    }
}

/// Test-only changes to the encode, to show that the goldens catch them.
struct QwenEncoderTestHooks {
    /// Replaces the window layout.
    var layout: QwenPatchLayout?
    /// Reorders the patches of each window after the merger's LayerNorm:
    /// slot `i` of a window takes the row at `mergerWindowOrder[i]`.
    var mergerWindowOrder: [Int]?
}

/// The Qwen 3.6 vision tower on the GPU: patch embedding from float32 pixels
/// and folded float32 weights, the interpolated position table, 27 pre-norm
/// blocks with 2-D rotary attention, and the 2×2 merger. The residual stream
/// stays float32; every other linear layer takes BF16 inputs, as the weights
/// are. Scratch scales with the patch count; the score matrix is never stored.
public final class QwenVisionEncoder {
    public let config: QwenVisionConfig
    private let context: MetalContext
    let kernels: QwenVisionKernels

    public init(context: MetalContext, config: QwenVisionConfig = .qwen36) throws {
        try config.validate()
        self.config = config
        self.context = context
        self.kernels = try QwenVisionKernels(context: context)
    }

    /// Image tokens for an image of `height` × `width` pixels.
    public func tokenCount(height: Int, width: Int) -> Int {
        (height / config.blockSize) * (width / config.blockSize)
    }

    /// Adds the temporal slices of `patch_embed.proj.weight` in float32 and
    /// lays them out for the patch embedding (3.4 MiB for the real tower).
    public func foldPatchWeight(weights: QwenVisionWeights) throws -> QwenFoldedPatchWeight {
        let c = config
        guard weights.patchWeightOrder == c.patchWeightOrder else {
            throw QwenVisionError.unsupportedConfig(
                "the patch embedding is stored in another order than this encoder reads")
        }
        let weight = try Self.tensor(weights, "patch_embed.proj.weight",
                                     count: c.hiddenSize * c.temporalPatchSize * c.patchDimension)
        let folded = try buffer(c.hiddenSize * c.patchDimension * 4)
        try run { cb in
            try kernels.encodeFoldPatchWeight(cb, weight: weight, folded: folded,
                                              outputs: c.hiddenSize, frames: c.temporalPatchSize,
                                              patchDim: c.patchDimension,
                                              channelsFirst: c.patchWeightOrder == .channelsFirst
                                                  ? c.channels : nil)
        }
        return QwenFoldedPatchWeight(buffer: folded, config: c, source: weights)
    }

    /// Encodes one normalised image: float32 (C, H, W), H and W multiples of
    /// `blockSize`, at most `maxTokens` tokens. `folded` must come from
    /// `foldPatchWeight` with the same `weights`. `observe` (tests) receives
    /// the float32 states named as in the phase 0 goldens: `patch_embed`,
    /// `position`, `block_<i>`, `merger`. `checkCancellation` runs before
    /// each command buffer (patch embedding, every block, the merger) and
    /// once more before the result is returned.
    public func encode(pixels: MTLBuffer, height: Int, width: Int,
                       weights: QwenVisionWeights, folded: QwenFoldedPatchWeight,
                       observe: ((String, [Float]) -> Void)? = nil,
                       checkCancellation: () throws -> Void = {}) throws -> QwenVisionOutput {
        try encode(pixels: pixels, height: height, width: width, weights: weights,
                   folded: folded, hooks: QwenEncoderTestHooks(),
                   observe: observe, checkCancellation: checkCancellation)
    }

    func encode(pixels: MTLBuffer, height: Int, width: Int,
                weights: QwenVisionWeights, folded: QwenFoldedPatchWeight,
                hooks: QwenEncoderTestHooks,
                observe: ((String, [Float]) -> Void)? = nil,
                checkCancellation: () throws -> Void = {}) throws -> QwenVisionOutput {
        let c = config
        guard height > 0, width > 0,
              height % c.blockSize == 0, width % c.blockSize == 0 else {
            throw QwenVisionError.invalidImage(
                "\(width)×\(height) is not a positive multiple of \(c.blockSize)")
        }
        let (tokens, overflow) = (height / c.blockSize).multipliedReportingOverflow(
            by: width / c.blockSize)
        guard !overflow, tokens <= c.maxTokens else {
            throw QwenVisionError.invalidImage(
                "\(width)×\(height) gives more than \(c.maxTokens) image tokens")
        }
        // Bounded by maxTokens, which `validate` checked: no product below overflows.
        let gridH = height / c.patchSize, gridW = width / c.patchSize
        let rows = gridH * gridW
        let D = c.hiddenSize, I = c.intermediateSize
        let side = c.positionGridSize
        guard pixels.length >= c.channels * height * width * 4 else {
            throw QwenVisionError.invalidImage("pixel buffer too small")
        }
        guard folded.config == c, folded.source === weights,
              folded.buffer.length == D * c.patchDimension * 4 else {
            throw QwenVisionError.foreignFoldedWeight
        }
        let layout = hooks.layout ?? QwenPatchLayout.window(
            gridHeight: gridH, gridWidth: gridW, merge: c.mergeSize, side: side)
        guard layout.gather.count == 2 * rows, layout.rotary.count == 2 * rows,
              layout.tapIndex.count == 4 * rows, layout.tapWeight.count == 4 * rows,
              layout.tapIndex.allSatisfy({ Int($0) < side * side }),
              layout.tapWeight.allSatisfy({ $0.isFinite }),
              layout.rotary.allSatisfy({ $0.isFinite }),
              stride(from: 0, to: layout.gather.count, by: 2).allSatisfy({
                  Int(layout.gather[$0]) < gridH && Int(layout.gather[$0 + 1]) < gridW
              }) else {
            throw QwenVisionError.invalidImage("patch layout does not fit the grid")
        }
        let merge2 = c.mergeSize * c.mergeSize
        if let order = hooks.mergerWindowOrder, order.sorted() != Array(0..<merge2) {
            throw QwenVisionError.invalidImage("merger window order is no permutation")
        }

        func tensor(_ name: String, _ count: Int) throws -> (MTLBuffer, Int) {
            try Self.tensor(weights, name, count: count)
        }

        let gather = try array(layout.gather)
        let tapIndex = try array(layout.tapIndex)
        let tapWeight = try array(layout.tapWeight)
        let rotary = try array(layout.rotary)
        let hidden = try buffer(rows * D * 4)
        let normed = try linearInput(rows * D)
        let qkv = try buffer(rows * 3 * D * 4)
        let q = try buffer(rows * D * 4), k = try buffer(rows * D * 4), v = try buffer(rows * D * 4)
        let branch = try buffer(rows * D * 4)
        let wide = max(I, c.mergedWidth)
        let mlp = try buffer(rows * wide * 4)
        let mlpBF16 = try linearInput(rows * wide)
        let output = try buffer(tokens * c.outHiddenSize * 4)

        var gpuNanoseconds: UInt64 = 0
        func stage(_ name: String?, _ body: (MTLCommandBuffer) throws -> Void,
                   state: (MTLBuffer, Int)? = nil) throws {
            try checkCancellation()
            gpuNanoseconds += try run(body)
            if let observe, let name, let state {
                let p = state.0.contents().bindMemory(to: Float.self, capacity: state.1)
                observe(name, Array(UnsafeBufferPointer(start: p, count: state.1)))
            }
        }

        let kn = kernels
        let embed: (MTLCommandBuffer) throws -> Void = { cb in
            try kn.encodePatchEmbed(
                cb, pixels: pixels, gather: gather, folded: folded.buffer,
                bias: try tensor("patch_embed.proj.bias", D), hidden: hidden,
                m: rows, d: D, height: height, width: width, patch: c.patchSize,
                channels: c.channels)
        }
        let position: (MTLCommandBuffer) throws -> Void = { cb in
            try kn.encodeAddPosition(
                cb, hidden: hidden, table: try tensor("pos_embed.weight", side * side * D),
                tapIndex: tapIndex, tapWeight: tapWeight, m: rows, d: D)
        }
        if observe != nil {
            try stage("patch_embed", embed, state: (hidden, rows * D))
            try stage("position", position, state: (hidden, rows * D))
        } else {
            try stage(nil) { cb in try embed(cb); try position(cb) }
        }

        for layer in 0..<c.numLayers {
            let p = "blocks.\(layer)."
            try stage("block_\(layer)", { cb in
                try kn.encodeLayerNorm(cb, input: hidden,
                                       weight: try tensor(p + "norm1.weight", D),
                                       bias: try tensor(p + "norm1.bias", D),
                                       output: normed, rows: rows, width: D,
                                       eps: c.layerNormEpsilon)
                try kn.encodeLinear(cb, input: normed,
                                    weight: try tensor(p + "attn.qkv.weight", 3 * D * D),
                                    output: qkv, m: rows, n: 3 * D, k: D)
                try kn.encodeQKVRoPE(cb, qkv: qkv, bias: try tensor(p + "attn.qkv.bias", 3 * D),
                                     position: rotary, q: q, k: k, v: v,
                                     m: rows, heads: c.numHeads, theta: c.ropeTheta)
                try kn.encodeAttention(cb, q: q, k: k, v: v, output: normed,
                                       rows: rows, heads: c.numHeads)
                try kn.encodeLinear(cb, input: normed,
                                    weight: try tensor(p + "attn.proj.weight", D * D),
                                    output: branch, m: rows, n: D, k: D)
                try kn.encodeBiasResidual(cb, hidden: hidden, branch: branch,
                                          bias: try tensor(p + "attn.proj.bias", D),
                                          rows: rows, width: D)
                try kn.encodeLayerNorm(cb, input: hidden,
                                       weight: try tensor(p + "norm2.weight", D),
                                       bias: try tensor(p + "norm2.bias", D),
                                       output: normed, rows: rows, width: D,
                                       eps: c.layerNormEpsilon)
                try kn.encodeLinear(cb, input: normed,
                                    weight: try tensor(p + "mlp.linear_fc1.weight", I * D),
                                    output: mlp, m: rows, n: I, k: D)
                try kn.encodeBiasGELUTanh(cb, input: mlp,
                                          bias: try tensor(p + "mlp.linear_fc1.bias", I),
                                          output: mlpBF16, rows: rows, width: I)
                try kn.encodeLinear(cb, input: mlpBF16,
                                    weight: try tensor(p + "mlp.linear_fc2.weight", D * I),
                                    output: branch, m: rows, n: D, k: I)
                try kn.encodeBiasResidual(cb, hidden: hidden, branch: branch,
                                          bias: try tensor(p + "mlp.linear_fc2.bias", D),
                                          rows: rows, width: D)
            }, state: (hidden, rows * D))
        }

        // Merger: LayerNorm per patch; the four patches of a window are
        // consecutive rows, so the BF16 rows already are (tokens, 4·D).
        let W = c.mergedWidth, O = c.outHiddenSize
        let mergerNorm: (MTLCommandBuffer) throws -> Void = { cb in
            try kn.encodeLayerNorm(cb, input: hidden,
                                   weight: try tensor("merger.norm.weight", D),
                                   bias: try tensor("merger.norm.bias", D),
                                   output: normed, rows: rows, width: D, eps: c.layerNormEpsilon)
        }
        let mergerRest: (MTLCommandBuffer) throws -> Void = { cb in
            try kn.encodeLinear(cb, input: normed,
                                weight: try tensor("merger.linear_fc1.weight", W * W),
                                output: mlp, m: tokens, n: W, k: W)
            try kn.encodeBiasGELUErf(cb, input: mlp, bias: try tensor("merger.linear_fc1.bias", W),
                                     output: mlpBF16, rows: tokens, width: W)
            try kn.encodeLinear(cb, input: mlpBF16,
                                weight: try tensor("merger.linear_fc2.weight", O * W),
                                output: output, m: tokens, n: O, k: W)
            try kn.encodeAddBias(cb, values: output, bias: try tensor("merger.linear_fc2.bias", O),
                                 rows: tokens, width: O)
        }
        if let order = hooks.mergerWindowOrder {
            try stage(nil, mergerNorm)
            let p = normed.contents().bindMemory(to: UInt16.self, capacity: rows * D)
            for window in 0..<tokens {
                let base = window * merge2 * D
                let original = Array(UnsafeBufferPointer(start: p + base, count: merge2 * D))
                for (slot, from) in order.enumerated() {
                    for e in 0..<D { p[base + slot * D + e] = original[from * D + e] }
                }
            }
            try stage("merger", mergerRest, state: (output, tokens * O))
        } else {
            try stage("merger", { cb in try mergerNorm(cb); try mergerRest(cb) },
                      state: (output, tokens * O))
        }

        try checkCancellation()
        return QwenVisionOutput(buffer: output, tokenCount: tokens, hiddenSize: O,
                                gpuNanoseconds: gpuNanoseconds)
    }

    /// A BF16 tensor of exactly `count` values that lies inside its buffer.
    static func tensor(_ weights: QwenVisionWeights, _ name: String,
                       count: Int) throws -> (MTLBuffer, Int) {
        let t = try weights.tensor(name)
        guard t.bytes == count * 2 else {
            throw QwenVisionError.wrongTensorSize(name, expected: count * 2, actual: t.bytes)
        }
        guard t.offset >= 0, t.offset % 2 == 0, t.offset <= t.buffer.length,
              t.bytes <= t.buffer.length - t.offset else {
            throw QwenVisionError.invalidTensorRange(name)
        }
        return (t.buffer, t.offset)
    }

    @discardableResult
    private func run(_ body: (MTLCommandBuffer) throws -> Void) throws -> UInt64 {
        guard let cb = context.queue.makeCommandBuffer() else {
            throw QwenVisionError.commandFailed("no command buffer")
        }
        try body(cb)
        cb.commit()
        cb.waitUntilCompleted()
        if let detail = metalCommandBufferFailureDetail(label: cb.label, status: cb.status,
                                                        error: cb.error) {
            throw QwenVisionError.commandFailed(detail)
        }
        return UInt64(max(0, cb.gpuEndTime - cb.gpuStartTime) * 1_000_000_000)
    }

    private func buffer(_ bytes: Int) throws -> MTLBuffer {
        guard let b = context.device.makeBuffer(length: max(bytes, 16),
                                                options: .storageModeShared) else {
            throw QwenVisionError.commandFailed("could not allocate \(bytes) bytes")
        }
        return b
    }

    /// A BF16 input of the linear layer with one zeroed K tile past its end
    /// (see `QwenVisionKernels.encodeLinear`): where K is no multiple of 64
    /// (fc2: K = 4,304), the last row's tail read stays inside this buffer.
    private func linearInput(_ elements: Int) throws -> MTLBuffer {
        let b = try buffer((elements + QwenVisionKernels.linearTileK) * 2)
        memset(b.contents(), 0, b.length)
        return b
    }

    private func array<T>(_ values: [T]) throws -> MTLBuffer {
        guard !values.isEmpty else { return try buffer(16) }
        return try values.withUnsafeBytes { raw in
            guard let base = raw.baseAddress,
                  let b = context.device.makeBuffer(bytes: base, length: raw.count,
                                                    options: .storageModeShared) else {
                throw QwenVisionError.commandFailed("could not allocate \(raw.count) bytes")
            }
            return b
        }
    }
}
