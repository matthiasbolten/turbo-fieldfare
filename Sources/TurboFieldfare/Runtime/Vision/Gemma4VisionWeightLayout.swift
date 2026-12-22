import TurboFieldfareFormat

/// The tensors the Gemma 4 image tower reads, with the shape and storage its
/// kernels are dispatched for. The kernels take a buffer and an offset, so a
/// tensor of another size would not fail there: it would read its neighbour.
/// Inkling checks each tensor's size as it encodes, and the Qwen 3.6 pack is
/// pinned as a whole.
enum Gemma4VisionWeightLayout {
    struct Tensor: Equatable {
        let name: String
        let shape: [UInt64]
        var dtype = GTurboVisionDTypeV1.bf16
    }

    static func tensors(_ config: VisionConfig = VisionConfig()) -> [Tensor] {
        let hidden = UInt64(config.hiddenSize), inner = UInt64(config.intermediateSize)
        let head = UInt64(config.headDimension), text = UInt64(config.textHiddenSize)
        // INT4 in groups of 64: eight weights to a `u32`, one scale and bias
        // to a group.
        let packed = hidden / 8, groups = hidden / 64
        var all = [
            Tensor(name: "vision_tower.patch_embedder.input_proj.weight",
                   shape: [hidden, UInt64(config.patchDimension)]),
            Tensor(name: "vision_tower.patch_embedder.position_embedding_table",
                   shape: [2, UInt64(config.positionEmbeddingSize), hidden]),
            Tensor(name: "vision_tower.std_bias", shape: [hidden]),
            Tensor(name: "vision_tower.std_scale", shape: [hidden]),
            Tensor(name: "embed_vision.embedding_projection.weight",
                   shape: [text, packed], dtype: .u32),
            Tensor(name: "embed_vision.embedding_projection.scales", shape: [text, groups]),
            Tensor(name: "embed_vision.embedding_projection.biases", shape: [text, groups]),
        ]
        for layer in 0..<config.numLayers {
            let prefix = "vision_tower.encoder.layers.\(layer)."
            for norm in ["input_layernorm", "post_attention_layernorm",
                         "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
                all.append(Tensor(name: prefix + norm + ".weight", shape: [hidden]))
            }
            for projection in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                all.append(Tensor(name: prefix + "self_attn.\(projection).linear.weight",
                                  shape: [hidden, hidden]))
            }
            for norm in ["q_norm", "k_norm"] {
                all.append(Tensor(name: prefix + "self_attn.\(norm).weight", shape: [head]))
            }
            all.append(Tensor(name: prefix + "mlp.gate_proj.linear.weight", shape: [inner, hidden]))
            all.append(Tensor(name: prefix + "mlp.up_proj.linear.weight", shape: [inner, hidden]))
            all.append(Tensor(name: prefix + "mlp.down_proj.linear.weight", shape: [hidden, inner]))
        }
        return all
    }

    /// Throws unless `regions` are exactly these tensors, in any order. Reads
    /// the manifest alone. The manifest check has already tied every size to
    /// its shape and every `u32` to the one supported quantization.
    static func check(_ regions: [GTurboVisionTensorRegionV1],
                      config: VisionConfig = VisionConfig()) throws {
        let byName = Dictionary(regions.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
        let expected = tensors(config)
        for tensor in expected {
            guard let region = byName[tensor.name] else {
                throw VisionPackError.invalidMetadata("tensor \(tensor.name) is missing")
            }
            guard region.shape == tensor.shape, region.dtype == tensor.dtype else {
                throw VisionPackError.invalidMetadata(
                    "tensor \(tensor.name) is \(region.dtype) \(region.shape), "
                        + "expected \(tensor.dtype) \(tensor.shape)")
            }
        }
        guard regions.count == expected.count else {
            throw VisionPackError.invalidMetadata(
                "\(regions.count) tensors, expected \(expected.count)")
        }
    }
}
