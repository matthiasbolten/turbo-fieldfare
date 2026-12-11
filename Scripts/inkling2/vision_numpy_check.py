"""Recomputes toy-golden.json in plain NumPy (float64) from the tower as the
vision plan describes it, without mlx-lm, to check both the golden and the
description that the Swift encoder follows.

Usage: python -I vision_numpy_check.py <toy-golden.json>
"""
import base64
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vision_hash import hashed_tensor  # noqa: E402


def f32(b64, shape):
    return np.frombuffer(base64.b64decode(b64), dtype="<f4").reshape(shape).astype(np.float64)


def layer_norm(x, w, b, eps):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def gelu(x):
    return 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def block_order(grid_h, grid_w, m):
    """Patch i of the block-ordered sequence → its (row, col) in the patch grid."""
    out = []
    for br in range(grid_h // m):
        for bc in range(grid_w // m):
            for r in range(m):
                for c in range(m):
                    out.append((br * m + r, bc * m + c))
    return out


def bilinear(index, size, side):
    """Half-pixel centres, taps clamped at the edge."""
    src = (index + 0.5) * side / size - 0.5
    lo = math.floor(src)
    taps = [(min(max(lo + k, 0), side - 1), max(1 - abs(src - (lo + k)), 0)) for k in (0, 1)]
    return taps


def rope(x, row, col, theta):
    """x: (N, heads, d). First half of d: column, second half: row; adjacent pairs."""
    n, _, d = x.shape
    half = d // 2
    inv = 1.0 / theta ** (np.arange(0, half, 2) / half)
    angles = np.concatenate([col[:, None] * inv, row[:, None] * inv], axis=1)  # (N, d/2)
    cos, sin = np.cos(angles)[:, None, :], np.sin(angles)[:, None, :]
    even, odd = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = even * cos - odd * sin
    out[..., 1::2] = odd * cos + even * sin
    return out


def run(golden, case, W):
    a = golden["vision_args"]
    D, heads, p, m, side = (a["hidden_size"], a["num_attention_heads"], a["native_patch_size"],
                            a["adapter_merge_size"], a["posemb_grid_size"])
    eps, theta, hd = a["layer_norm_eps"], a["rope_theta"], a["hidden_size"] // a["num_attention_heads"]
    rows, cols = case["blocks"]
    gh, gw = rows * m, cols * m
    H, Wd = gh * p, gw * p
    pixels = f32(case["pixel_values_chw"], (3, H, Wd))
    order = block_order(gh, gw, m)
    # Patches: p x p x 3 in row, column, channel order.
    patches = np.stack([pixels[:, r * p:(r + 1) * p, c * p:(c + 1) * p].transpose(1, 2, 0).reshape(-1)
                        for r, c in order])
    out = {"patches": patches}
    x = patches @ W["embeddings.patch_embedding.weight"].T
    pos = W["embeddings.position_embedding.weight"]
    for i, (r, c) in enumerate(order):
        for tr, wr in bilinear(r, gh, side):
            for tc, wc in bilinear(c, gw, side):
                x[i] += wr * wc * pos[tr * side + tc]
    cls = W["embeddings.class_embedding"] + W["embeddings.cls_position_embedding"]
    x = np.concatenate([cls[None], x])
    out["embeddings"] = x
    x = layer_norm(x, W["pre_layernorm.weight"], W["pre_layernorm.bias"], eps)
    out["pre_layernorm"] = x
    prow = np.array([0] + [r + 1 for r, _ in order], dtype=np.float64)
    pcol = np.array([0] + [c + 1 for _, c in order], dtype=np.float64)
    n = x.shape[0]
    for li in range(a["num_hidden_layers"]):
        L = lambda k: W[f"layers.{li}.{k}"]
        h = layer_norm(x, L("layernorm_before.weight"), L("layernorm_before.bias"), eps)
        q = (h @ L("self_attn.q_proj.weight").T + L("self_attn.q_proj.bias")).reshape(n, heads, hd)
        k = (h @ L("self_attn.k_proj.weight").T + L("self_attn.k_proj.bias")).reshape(n, heads, hd)
        v = (h @ L("self_attn.v_proj.weight").T + L("self_attn.v_proj.bias")).reshape(n, heads, hd)
        q, k = rope(q, prow, pcol, theta), rope(k, prow, pcol, theta)
        s = np.einsum("qhd,khd->hqk", q, k) / math.sqrt(hd)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = np.einsum("hqk,khd->qhd", s, v).reshape(n, D)
        o = o @ L("self_attn.out_proj.weight").T + L("self_attn.out_proj.bias")
        x = x + L("lambda_1") * o
        h = layer_norm(x, L("layernorm_after.weight"), L("layernorm_after.bias"), eps)
        h = gelu(h @ L("mlp.fc1.weight").T + L("mlp.fc1.bias")) @ L("mlp.fc2.weight").T + L("mlp.fc2.bias")
        x = x + L("lambda_2") * h
        out[f"layer_{li}"] = x
    merged = x[1:].reshape(rows * cols, m * m * D)
    out["merger"] = gelu(merged @ W["merger.linear_1.weight"].T) @ W["merger.linear_2.weight"].T
    return out


def main(path):
    golden = json.load(open(path))
    W = {}
    for name, t in golden["tensors"].items():
        data = hashed_tensor(name, int(np.prod(t["shape"])), t["offset"], t["scale"])
        assert float(data.astype(np.float64).sum()) == t["sum"], name
        W[name] = data.reshape(t["shape"]).astype(np.float64)
    worst = 0.0
    for case in golden["cases"]:
        mine = run(golden, case, W)
        checks = {"patches": f32(case["patches"], mine["patches"].shape)}
        checks.update({k: f32(v["data"], v["shape"]) for k, v in case["states"].items()})
        for k, ref in checks.items():
            if mine[k].shape != ref.shape:
                raise SystemExit(f"FAIL: {case['name']} {k} shape {mine[k].shape} != {ref.shape}")
            if not (np.isfinite(mine[k]).all() and np.isfinite(ref).all()):
                raise SystemExit(f"FAIL: {case['name']} {k} has values that are not finite")
            err = np.abs(mine[k] - ref).max() / max(np.abs(ref).max(), 1e-12)
            worst = max(worst, err)
            print(f"{case['name']:12} {k:14} max rel {err:.2e}")
    if not worst <= 1e-5:
        raise SystemExit(f"FAIL: worst relative error {worst:.2e}")
    print(f"OK: NumPy float64 matches the float32 golden within {worst:.2e}")


if __name__ == "__main__":
    main(sys.argv[1])
    assert "mlx" not in sys.modules, "the check must run without MLX"
