"""Teacher-forced mlx-lm logits for a fixed token sequence.

Usage: python -I mlx_score.py <model_dir> <ids.json> <out.npy> [chunk] [float32]
Writes the logits [T, vocab] after each token (as returned by the model):
float32 with FP32 activations, otherwise float16, which holds every BF16
logit exactly (the run checks that none exceeds the FP16 range).
"""
import json, sys, time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

model_dir, ids_path, out_path = sys.argv[1:4]
chunk = int(sys.argv[4]) if len(sys.argv) > 4 else 256
ids = json.load(open(ids_path))
model, _ = load(model_dir)
fp32 = len(sys.argv) > 5 and sys.argv[5] == "float32"
if fp32:
    # Float parameters (norms, scales, biases) and so the activations in FP32;
    # the packed 4-bit weights stay as they are.
    model.set_dtype(mx.float32)
cache = make_prompt_cache(model)
out = None
t0 = time.time()
for start in range(0, len(ids), chunk):
    x = mx.array(ids[start:start + chunk])[None]
    logits = model(x, cache=cache)[0].astype(mx.float32)
    mx.eval(logits)
    arr = np.array(logits)
    if not fp32:
        assert np.abs(arr).max() < 65504, "logit outside the FP16 range"
    if out is None:
        out = np.lib.format.open_memmap(out_path, mode="w+",
                                        dtype=np.float32 if fp32 else np.float16,
                                        shape=(len(ids), arr.shape[-1]))
    out[start:start + arr.shape[0]] = arr
out.flush()
print(f"tokens={len(ids)} vocab={out.shape[1]} chunk={chunk} {time.time() - t0:.1f}s")
