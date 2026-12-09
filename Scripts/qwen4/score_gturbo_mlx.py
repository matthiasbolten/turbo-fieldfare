"""Teacher-forced logits of mlx-lm's qwen4_exp on an installed Qwen4 .gturbo.

    python -I score_gturbo_mlx.py <mlx-lm-src> <qwen4.gturbo> <ids.json> <out.npy>
        [fp32|bf16] [chunk] [selections.json]

Reads the weights from the installation (same bytes as the MLX pack, so no
second download) and looks the n-gram rows up in ple.bin instead of loading
the 11.5 GB of tables. Needs about 20 GB of free memory; never run it next to
another model process. `fp32` (default) runs the activations in FP32, `bf16`
as mlx-lm ships them. Writes FP16 logits [T, vocab] for
Scripts/quality/compare_logits.py; with `selections.json` it also writes the
positions the QSA indexer keeps for the last row of each chunk, per layer, for
compare_selection.py.

This checks the forward pass, not the installer: both sides read the same
repacked bytes.
"""
import json
import struct
import sys
import time
from pathlib import Path

src, root, ids_path, out_path = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
fp32 = (sys.argv[5] if len(sys.argv) > 5 else "fp32") == "fp32"
chunk = int(sys.argv[6]) if len(sys.argv) > 6 else 128
selections_path = sys.argv[7] if len(sys.argv) > 7 else None
sys.path.insert(0, src)

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402

from mlx_lm.models.qwen4_exp import Model, ModelArgs  # noqa: E402

U32, BF16 = 0, 1
ids = json.loads(Path(ids_path).read_text())
manifest = json.loads((root / "manifest.json").read_text())
config = json.loads((root / "tokenizer/config.json").read_text())
quant = config["quantization"]


def real(raw, shape):
    """BF16 bytes as an MLX array, widened to FP32 in FP32 mode."""
    a = mx.array(np.frombuffer(raw, dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
    return a.astype(mx.float32) if fp32 else a


def packed(raw, shape):
    return mx.array(np.frombuffer(raw, dtype=np.uint32).reshape(shape))


class Table(nn.Module):
    """One n-gram table, dequantized row by row from ple.bin."""

    def __init__(self, data, t):
        super().__init__()
        n, c, g = t["rows"], t["columns"], t["groupSize"]
        self._args = dict(group_size=g, bits=t["bits"])

        def region(name, dtype, cols):
            return np.ndarray((n, cols), dtype=dtype, buffer=data, offset=t[name + "Offset"])

        self._w = region("weights", np.uint32, c * t["bits"] // 32)
        self._s = region("scales", np.uint16, c // g)
        self._b = region("biases", np.uint16, c // g)

    def __call__(self, rows):
        r = np.array(rows)
        s, b = real(self._s[r].tobytes(), r.shape + self._s.shape[1:]), real(
            self._b[r].tobytes(), r.shape + self._b.shape[1:])
        return mx.dequantize(mx.array(self._w[r]), s, b, **self._args)


t0 = time.time()
weights = {}
blob = np.memmap(root / "model_weights.bin", dtype=np.uint8, mode="r")
for i in range(struct.unpack_from("<Q", blob, 16)[0]):
    name_at, name_len, dtype, _, off, size, *rest = struct.unpack_from("<IHBBQQ4IQQQQ", blob, 24 + 72 * i)
    shape = tuple(d for d in rest[:4] if d)
    s_off, s_size, b_off, b_size = rest[4:]
    name = bytes(blob[name_at:name_at + name_len]).decode()
    if dtype == U32:
        base = name[: -len(".weight")]
        groups = (shape[0], shape[1] // quant["group_size"])
        weights[name] = packed(blob[off:off + size], (shape[0], shape[1] * quant["bits"] // 32))
        weights[base + ".scales"] = real(blob[s_off:s_off + s_size], groups)
        weights[base + ".biases"] = real(blob[b_off:b_off + b_size], groups)
    elif dtype == BF16:
        weights[name] = real(blob[off:off + size], shape)
    else:
        sys.exit(f"{name}: unexpected dtype {dtype}")

layout = json.loads((root / "packed_experts/layout.json").read_text())
for layer in layout["layers"]:
    data = np.memmap(root / "packed_experts" / Path(layer["file"]).name, dtype=np.uint8, mode="r")
    experts = sorted(layer["experts"], key=lambda e: e["expert"])
    for part in ("gate", "up", "down"):
        base = f"language_model.model.layers.{layer['layer']}.mlp.switch_mlp.{part}_proj"
        for suffix, key in (("weight", part), ("scales", part + "_scales"), ("biases", part + "_biases")):
            t = experts[0]["tensors"][key]
            stack = np.stack([data[e["offset"] + e["tensors"][key]["offset"]:][:t["size"]] for e in experts])
            rows, cols = t["shape"]
            if suffix == "weight":
                a = packed(stack, (len(experts), rows, cols * quant["bits"] // 32))
            else:
                a = real(stack, (len(experts), rows, cols))
            mx.eval(a)
            weights[f"{base}.{suffix}"] = a

model = Model(ModelArgs.from_dict(config))
ple = manifest["ple"]
embedding = model.layers[ple["layer"]].ple.ple_embedding
sizes = [t["rows"] for t in ple["tables"]]
if sizes != embedding.head_vocab_sizes:
    sys.exit("n-gram table sizes do not match the config")
tables = np.memmap(root / ple["file"], dtype=np.uint8, mode="r")
embedding.ngram_embedding = [Table(tables, t) for t in ple["tables"]]
weights = model.sanitize(weights)
nn.quantize(model, group_size=quant["group_size"], bits=quant["bits"],
            class_predicate=lambda p, m: hasattr(m, "to_quantized") and f"{p}.scales" in weights)
model.load_weights(list(weights.items()), strict=True)
del weights
mx.eval(model.parameters())
print(f"loaded in {time.time() - t0:.1f}s, {mx.get_active_memory() / 1e9:.1f} GB active", flush=True)

selected = {}
if selections_path:
    from mlx_lm.models.qwen4_exp.layers import QSAIndexer
    layer_of = {id(l.self_attn.indexer): i for i, l in enumerate(model.layers)
                if l.layer_type == "full_attention"}
    original = QSAIndexer.__call__

    def recording(self, x, cache=None):
        mask = original(self, x, cache)
        if mask is not None:
            last = np.flatnonzero(np.array(mask[0, 0, -1]))
            selected.setdefault(str(mask.shape[-1] - 1), {})[str(layer_of[id(self)])] = last.tolist()
        return mask

    QSAIndexer.__call__ = recording

cache = model.make_cache()
out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16,
                                shape=(len(ids), config["text_config"]["vocab_size"]))
t0 = time.time()
for start in range(0, len(ids), chunk):
    logits = model(mx.array([ids[start:start + chunk]]), cache=cache)[0].astype(mx.float16)
    out[start:start + logits.shape[0]] = np.array(logits)
out.flush()
if selections_path:
    Path(selections_path).write_text(json.dumps(selected))
print(f"tokens={len(ids)} chunk={chunk} {'fp32' if fp32 else 'bf16'} {time.time() - t0:.1f}s, "
      f"peak {mx.get_peak_memory() / 1e9:.1f} GB")
