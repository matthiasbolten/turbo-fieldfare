"""Checks the Swift CPU reference of the Qwen4 runner test against mlx-lm's
qwen4_exp on the same toy snapshot (4-bit affine, MLX pack naming).

    QWEN4_TOY_DUMP=scratch/qwen4-runner-toy Scripts/test.sh --filter Qwen4RunnerTests
    scratch/mlx-lm-venv/bin/python -I Scripts/qwen4/compare_toy_mlx.py \
        scratch/mlx-lm-src scratch/qwen4-runner-toy/<seed or "indexer">
"""

import json
import sys
from pathlib import Path

src, snapshot = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, src)

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402

from mlx_lm.models.qwen4_exp import Model, ModelArgs  # noqa: E402

config = json.loads((snapshot / "config.json").read_text())
model = Model(ModelArgs.from_dict(config))
weights = mx.load(str(snapshot / "model-00001-of-00001.safetensors"))
weights = model.sanitize(weights)
# FP32 activations: the reference measures semantics, not rounding.
weights = {k: v if v.dtype == mx.uint32 else v.astype(mx.float32) for k, v in weights.items()}
q = config["quantization"]
nn.quantize(model, group_size=q["group_size"], bits=q["bits"],
            class_predicate=lambda p, m: hasattr(m, "to_quantized") and f"{p}.scales" in weights)
model.load_weights(list(weights.items()), strict=True)

ref = json.loads((snapshot / "cpu_reference.json").read_text())
cache = model.make_cache()
worst = 0.0
for pos, (tok, want) in enumerate(zip(ref["tokens"], ref["logits"])):
    got = np.array(model(mx.array([[tok]]), cache=cache)[0, -1].astype(mx.float32))
    want = np.array(want, dtype=np.float32)
    ratio = float(np.abs(got - want).max() / np.abs(want).max())
    worst = max(worst, ratio)
    print(f"pos {pos}: max|mlx - cpu| / scale {ratio:.2e}, argmax {got.argmax()} vs {want.argmax()}")
print(f"worst {worst:.2e}")
sys.exit(0 if worst < 2e-2 else 1)
