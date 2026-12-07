"""Teacher-forced mlx-lm logits for a fixed token sequence.

Usage: python -I mlx_score.py <model_dir> <ids.json> <out.npy> [chunk] [float32]
Writes float32 logits [T, vocab] after each token, as the model returns them
(Inkling 2 returns softcapped FP32 logits even with BF16 activations).
`float32` also runs the activations in FP32.
"""
import json, sys, time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

model_dir, ids_path, out_path = sys.argv[1:4]
chunk = int(sys.argv[4]) if len(sys.argv) > 4 else 256
ids = json.load(open(ids_path))
if not ids or chunk < 1:
    sys.exit("need at least one id and a positive chunk size")
model, _ = load(model_dir)
if len(sys.argv) > 5 and sys.argv[5] == "float32":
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
    if out is None:
        out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32,
                                        shape=(len(ids), arr.shape[-1]))
    out[start:start + arr.shape[0]] = arr
out.flush()
print(f"tokens={len(ids)} vocab={out.shape[1]} chunk={chunk} {time.time() - t0:.1f}s")
