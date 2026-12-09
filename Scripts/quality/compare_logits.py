"""KL(reference || other), top-1 and top-5 agreement under teacher forcing.

Usage: python -I compare_logits.py <reference.npy> <other> <ids.json> <prompt_len> [softcap] [width]

`reference.npy` comes from mlx_score.py. `other` is either another
mlx_score.py output (.npy) or the raw FP16 logits of
`TurboFieldfareCLI --score-tokens ids.json --logits-out other`, to which the
final logit softcap (default 30, 0 for none) is applied here. `width` is the runner's
row width in FP16 values (default 201024, the padded Inkling 2 vocabulary);
the file must hold exactly one such row per id.
"""
import json, sys
import numpy as np

mlx_path, tff_path, ids_path, prompt_len = sys.argv[1:5]
softcap = float(sys.argv[5]) if len(sys.argv) > 5 else 30.0
width = int(sys.argv[6]) if len(sys.argv) > 6 else 201024
prompt_len = int(prompt_len)
ids = json.load(open(ids_path))
ref = np.load(mlx_path, mmap_mode="r")
T, V = ref.shape
if len(ids) != T:
    sys.exit(f"{len(ids)} ids but {T} reference rows")
if not 1 <= prompt_len <= T:
    sys.exit(f"prompt_len {prompt_len} outside 1...{T}")
other_is_npy = tff_path.endswith(".npy")
if other_is_npy:
    tff = np.load(tff_path, mmap_mode="r")
    if tff.shape[0] != T or tff.shape[1] < V:
        sys.exit(f"other has shape {tff.shape}, reference {ref.shape}")
else:
    raw = np.memmap(tff_path, dtype=np.float16, mode="r")
    if raw.size != T * width or width < V:
        sys.exit(f"{tff_path} holds {raw.size} values, expected {T} rows of {width} (>= {V})")
    tff = raw.reshape(T, width)

def logsoftmax(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))

kl, top1, top5, nll_ref, nll_tff, maxabs = [], [], [], [], [], []
for t in range(T):
    r = np.asarray(ref[t], dtype=np.float64)
    g = np.asarray(tff[t, :V], dtype=np.float64)
    if not other_is_npy and softcap > 0:
        g = np.tanh(g / softcap) * softcap
    lr, lg = logsoftmax(r), logsoftmax(g)
    p = np.exp(lr)
    kl.append(float((p * (lr - lg)).sum()))
    top1.append(int(r.argmax() == g.argmax()))
    a5, b5 = set(np.argsort(-r)[:5]), set(np.argsort(-g)[:5])
    top5.append(len(a5 & b5) / 5)
    maxabs.append(float(np.abs(lr - lg)[np.argsort(-r)[:20]].max()))
    if t + 1 < T:
        nxt = ids[t + 1]
        nll_ref.append(-lr[nxt]); nll_tff.append(-lg[nxt])

kl, top1, top5, maxabs = map(np.array, (kl, top1, top5, maxabs))
def summary(name, sl):
    k = kl[sl]
    if k.size == 0:
        print(f"{name:>12}: n=0")
        return
    print(f"{name:>12}: n={k.size} KL mean={k.mean():.5f} median={np.median(k):.5f} "
          f"p99={np.quantile(k, .99):.4f} max={k.max():.4f} | top1={top1[sl].mean()*100:.2f}% "
          f"top5 overlap={top5[sl].mean()*100:.2f}% | max|dlogp| top20 median={np.median(maxabs[sl]):.4f}")
summary("all", slice(0, T))
summary("prompt", slice(0, prompt_len - 1))
summary("generated", slice(prompt_len - 1, T - 1))
edges = sorted({0, T - 1, *(e for e in (128, 256, 512, 1024, 2048, 4096) if e < T - 1)})
for lo, hi in zip(edges, edges[1:]):
    summary(f"pos {lo}-{hi}", slice(lo, hi))
gen = slice(prompt_len - 1, T - 1)
if nll_ref[prompt_len - 1:]:
    print(f"generated tokens: mean NLL mlx={np.mean(nll_ref[prompt_len-1:]):.4f} "
          f"tff={np.mean(nll_tff[prompt_len-1:]):.4f}")
worst = np.argsort(-kl)[:8]
print("worst positions (pos, KL, top1 equal):", [(int(t), round(float(kl[t]), 4), int(top1[t])) for t in worst])
mism = [int(t) for t in range(prompt_len - 1, T - 1) if not top1[t]]
print(f"top-1 mismatches in generated part: {len(mism)} at {mism[:20]}")
