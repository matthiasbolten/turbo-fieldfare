import Foundation

/// One physical tensor in a safetensors shard. Coordinates are absolute file
/// offsets so the writer can map and copy a single tensor without re-parsing
/// the shard header.
struct SourceTensor: Sendable, Hashable {
    enum Dtype: UInt8, Sendable, Hashable {
        case u32  = 0
        case bf16 = 1
        case fp16 = 2
        case fp32 = 3
        /// Raw bytes: FP8 (E4M3 / E8M0) block scales of NVFP4 / MXFP8 experts.
        case u8   = 4

        var elementBytes: Int {
            switch self { case .u32: 4; case .bf16: 2; case .fp16: 2; case .fp32: 4; case .u8: 1 }
        }

        /// Safetensors / layout.json spelling.
        var safetensorsName: String {
            switch self {
            case .u32: "U32"; case .bf16: "BF16"; case .fp16: "F16"; case .fp32: "F32"; case .u8: "U8"
            }
        }
    }

    let name: String
    let shardPath: String
    let dtype: Dtype
    let shape: [UInt64]
    let absoluteOffset: UInt64
    let sizeBytes: UInt64
}

/// Bit-width override resolved from `config.json -> quantization`.
struct QuantSpec: Sendable, Hashable {
    let bits: Int
}
