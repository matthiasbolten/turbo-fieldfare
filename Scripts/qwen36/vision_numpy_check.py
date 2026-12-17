"""Recomputes the Qwen 3.6 goldens in float64 with NumPy only, from the
description in docs/QWEN36_VISION_PLAN.md (2.2 to 2.4), without PyTorch.

  python -I Scripts/qwen36/vision_numpy_check.py <fixture_dir> [--mutate]

Independent of PyTorch and Transformers; it shares only the hash function
(vision_hash.py) and reads the fixtures' pixels, configuration and token ids.

- toy-golden.json: the patch tensor from the stored pixels, every state of
  the toy tower.
- preprocess-golden.json: pattern-1024x1024 (no resize) normalized and
  patchified from its formula, against the stored SHA-256.
- prompts-golden.json: the required cases (PROMPT_CASES, CONTINUATION_CASES,
  fixed here, not read from the fixture); 3D positions, delta and image spans
  from the token ids and grids for every case, its swift-jinja rendering and
  every continuation; the split of each continuation at <|im_end|>; the
  interleaved MRoPE rotations with the required heads and rows.

The deviation printed per state is max|test - ref| / max|ref| ("scaled max
deviation"); the check fails above 1e-5, on non-finite values or on a
missing case. With --mutate it also runs deliberately wrong variants of the
toy tower against the Phase 2 limits stored in toy-golden.json and fails
unless exactly the expected ones are detected.
"""
import base64
import hashlib
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vision_hash import hashed_tensor, round_to_bf16  # noqa: E402

LIMIT = 1e-5
IMAGE_PAD, VISION_START, VISION_END, IM_END = 248056, 248053, 248054, 248046
VISION_PAD, VIDEO_PAD = 248055, 248057
ANSWER_IDS = [32, 2438, 9057, 13]          # "A red square." in the pinned tokenizer
# The coverage this check requires, independent of the fixtures: case name
# -> (merged grids, has tools, MRoPE rows: None for none, "all" or
# "edges" for rows around image edges and chunk boundaries).
PROMPT_CASES = {
    "no-image": ([], False, None),
    "image-then-text": ([(2, 3)], False, None),
    "text-then-image": ([(3, 1)], False, None),
    "two-images": ([(2, 3), (2, 2)], False, "all"),
    "follow-up-second-image": ([(2, 3), (2, 2)], False, "all"),
    "follow-up-text-only": ([(2, 3)], False, None),
    "image-with-tools": ([(2, 3)], True, None),
    "two-images-with-tools": ([(2, 3), (2, 2)], True, None),
    "tool-call-and-result": ([(2, 3)], True, None),
    "same-count-different-grid": ([(16, 64), (32, 32)], False, "edges"),
}
# name -> (grids, MRoPE rows, KV tokens, the prompt case that is the full
# re-render, first token where that re-render leaves the KV).
CONTINUATION_CASES = {
    "continuation-text": ([(2, 3)], None, 28, "follow-up-text-only", 20),
    "continuation-image": ([(2, 3), (2, 2)], "all", 28, "follow-up-second-image", 20),
}
MROPE_HEADS = {"mrope_real": (256, 64, [11, 11, 10]), "mrope_toy": (32, 8, [2, 1, 1])}
CHUNKS = (256, 512)
# Mutations the Phase 2 toy limits must catch, and those they cannot (a
# common RoPE origin shift is invisible; epsilon and the GELU variant are
# below the BF16 noise and need kernel tests).
DETECTED = ["raster_order", "half_pixel", "swap_axes", "adjacent_pairs", "bf16_pixels",
            "bf16_fold", "merge_window_swap", "neighbour_row_copy", "neighbour_row_swap"]
INVISIBLE = ["start_one", "eps", "erf_in_blocks"]


def f32(b64: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(b64), dtype="<f4").astype(np.float64)


def layer_norm(x, w, b, eps=1e-6):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def gelu_erf(x):
    return 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def axis_taps(i, n, side, align_corners=True):
    src = i * (side - 1) / max(n - 1, 1) if align_corners else (i + 0.5) * side / n - 0.5
    f = math.floor(src)
    return [(min(max(f + k, 0), side - 1), max(1 - abs(src - f - k), 0.0)) for k in (0, 1)]


def toy_weights(golden):
    w = {}
    for name, spec in golden["tensors"].items():
        count = int(np.prod(spec["shape_mlx"]))
        data = hashed_tensor(name, count, spec["offset"], spec["scale"]).astype(np.float64)
        assert abs(data.sum() - spec["sum"]) <= 1e-9 * max(1, abs(spec["sum"])), name
        w[name] = data.reshape(spec["shape_mlx"])
    return w


def window_order(gh, gw, m):
    """(row, col) of each patch in 2x2-window order."""
    return [(br * m + ir, bc * m + ic) for br in range(gh // m) for bc in range(gw // m)
            for ir in range(m) for ic in range(m)]


def patch_rows(pix, rows_cols, p, t=2):
    """Patch vectors (C, T, py, px) with the frame duplicated."""
    out = []
    for r, c in rows_cols:
        blk = pix[:, r * p:(r + 1) * p, c * p:(c + 1) * p]
        out.append(np.repeat(blk[:, None], t, axis=1).reshape(-1))
    return np.stack(out)


def tower(golden, w, mutate=None):
    cfg = golden["vision_config"]
    p, m, D, heads = cfg["patch_size"], cfg["spatial_merge_size"], cfg["hidden_size"], cfg["num_heads"]
    hd = D // heads
    side = int(round(math.sqrt(cfg["num_position_embeddings"])))
    theta = cfg["rope_parameters"]["rope_theta"]
    outs = {k: [] for k in ["patch_embed", "position"] + [f"block_{i}" for i in range(cfg["depth"])] + ["merger"]}
    for img in golden["images"]:
        _, gh, gw = img["grid_thw"]
        pix = f32(img["pixel_values_chw"]).reshape(3, gh * p, gw * p)
        if mutate == "bf16_pixels":
            pix = round_to_bf16(pix.astype(np.float32)).astype(np.float64)
        order = window_order(gh, gw, m)
        rows = [r for r, _ in order]
        cols = [c for _, c in order]
        patches = [pix[:, r * p:(r + 1) * p, c * p:(c + 1) * p] for r, c in order]   # C, py, px
        if mutate == "raster_order":
            perm = sorted(range(len(rows)), key=lambda k: (rows[k], cols[k]))
            patches = [patches[k] for k in perm]
        P = np.stack(patches)                                   # n, C, py, px
        W = w["patch_embed.proj.weight"]                       # O, T, py, px, C
        folded = W.sum(1)                                      # still image: both frames equal
        if mutate == "bf16_fold":
            folded = round_to_bf16(folded.astype(np.float32)).astype(np.float64)
        x = np.einsum("nchw,ohwc->no", P, folded) + w["patch_embed.proj.bias"]
        outs["patch_embed"].append(x)
        pos_tab = w["pos_embed.weight"].reshape(side, side, D)
        pe = np.zeros_like(x)
        for k, (r, c) in enumerate(order):
            ac = mutate != "half_pixel"
            for (tr, wr) in axis_taps(r, gh, side, ac):
                for (tc, wc) in axis_taps(c, gw, side, ac):
                    pe[k] += wr * wc * pos_tab[tr, tc]
        x = x + pe
        outs["position"].append(x)
        inv = theta ** (-np.arange(0, hd // 2, 2) / (hd // 2))     # 18 for hd 72
        r_, c_ = np.array(rows, float), np.array(cols, float)
        if mutate == "swap_axes":
            r_, c_ = c_, r_
        if mutate == "start_one":
            r_, c_ = r_ + 1, c_ + 1
        ang = np.concatenate([r_[:, None] * inv, c_[:, None] * inv], 1)   # n, 36: 18 row, 18 col
        cos2, sin2 = np.cos(ang)[:, None], np.sin(ang)[:, None]           # one value per pair
        cos, sin = np.concatenate([cos2, cos2], -1), np.concatenate([sin2, sin2], -1)   # n, 1, 72

        def rope(v):
            if mutate == "adjacent_pairs":
                # Same 36 frequencies per pair, only the pairing changes.
                a, b = v[..., 0::2], v[..., 1::2]
                out = np.empty_like(v)
                out[..., 0::2] = a * cos2 - b * sin2
                out[..., 1::2] = b * cos2 + a * sin2
                return out
            half = v.shape[-1] // 2
            rot = np.concatenate([-v[..., half:], v[..., :half]], -1)
            return v * cos + rot * sin

        for i in range(cfg["depth"]):
            pre = f"blocks.{i}."
            eps = 1e-5 if mutate == "eps" else 1e-6
            h = layer_norm(x, w[pre + "norm1.weight"], w[pre + "norm1.bias"], eps)
            qkv = h @ w[pre + "attn.qkv.weight"].T + w[pre + "attn.qkv.bias"]
            q, k, v = qkv.reshape(len(x), 3, heads, hd).transpose(1, 2, 0, 3)  # 3 x heads, n, hd
            q = rope(q.transpose(1, 0, 2)).transpose(1, 0, 2)
            k = rope(k.transpose(1, 0, 2)).transpose(1, 0, 2)
            s = q @ k.transpose(0, 2, 1) / math.sqrt(hd)
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            a = (s @ v).transpose(1, 0, 2).reshape(len(x), D)
            x = x + a @ w[pre + "attn.proj.weight"].T + w[pre + "attn.proj.bias"]
            h = layer_norm(x, w[pre + "norm2.weight"], w[pre + "norm2.bias"], eps)
            act = gelu_erf if mutate == "erf_in_blocks" else gelu_tanh
            h = act(h @ w[pre + "mlp.linear_fc1.weight"].T + w[pre + "mlp.linear_fc1.bias"])
            x = x + h @ w[pre + "mlp.linear_fc2.weight"].T + w[pre + "mlp.linear_fc2.bias"]
            outs[f"block_{i}"].append(x)
        h = layer_norm(x, w["merger.norm.weight"], w["merger.norm.bias"])
        if mutate == "merge_window_swap":
            h = h.reshape(-1, m * m, D)[:, [0, 2, 1, 3]].reshape(-1, D)
        h = h.reshape(-1, D * m * m)
        h = gelu_erf(h @ w["merger.linear_fc1.weight"].T + w["merger.linear_fc1.bias"])
        y = h @ w["merger.linear_fc2.weight"].T + w["merger.linear_fc2.bias"]
        if mutate == "neighbour_row_copy":
            y[1] = y[0]
        if mutate == "neighbour_row_swap":
            y[[0, 1]] = y[[1, 0]]
        outs["merger"].append(y)
    return {k: np.concatenate(v) for k, v in outs.items()}


def scaled_max(a, b):
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise SystemExit("non-finite values")
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def metrics(test, ref):
    d = test - ref
    cos = (test * ref).sum(1) / (np.linalg.norm(test, axis=1) * np.linalg.norm(ref, axis=1))
    return {"rel_rms": float(np.sqrt((d ** 2).mean() / (ref ** 2).mean())),
            "min_row_cosine": float(cos.min()),
            "max_row_rel": float((np.linalg.norm(d, axis=1) / np.linalg.norm(ref, axis=1)).max())}


def violates(m, lim):
    return (m["rel_rms"] > lim["rel_rms"] or m["min_row_cosine"] < lim["min_row_cosine"]
            or m["max_row_rel"] > lim["max_row_rel"])


def positions(ids, grids):
    """3D positions from token ids and merged grids, as plan 2.4 describes."""
    t, h, w = [], [], []
    cur, i, g = 0, 0, 0
    while i < len(ids):
        if ids[i] == IMAGE_PAD:
            R, C = grids[g]
            g += 1
            for j in range(R * C):
                assert ids[i + j] == IMAGE_PAD
                t.append(cur)
                h.append(cur + j // C)
                w.append(cur + j % C)
            i += R * C
            cur += max(R, C)
        else:
            t.append(cur)
            h.append(cur)
            w.append(cur)
            cur += 1
            i += 1
    assert g == len(grids)
    return [t, h, w], cur - len(ids)


def edge_rows(spans, n):
    """Rows around every image start and end and every chunk boundary."""
    rows = {0, n - 1}
    for s, e in spans:
        rows |= {s - 1, s, s + 1, e - 1, e, e + 1}
    for c in CHUNKS:
        for b in range(c, n, c):
            rows |= {b - 1, b}
    return sorted(r for r in rows if 0 <= r < n)


def image_spans(ids, grids):
    """[start, end) of each image: every <|vision_start|> opens exactly one
    run of image pads of its grid's size, closed by <|vision_end|>; any other
    reserved vision token is an error."""
    spans, i, g = [], 0, 0
    while i < len(ids):
        t = ids[i]
        if t == VISION_START:
            if g >= len(grids):
                raise SystemExit("more images than grids")
            R, C = grids[g]
            s, e = i + 1, i + 1 + R * C
            if e >= len(ids) or ids[s:e] != [IMAGE_PAD] * (R * C) or ids[e] != VISION_END:
                raise SystemExit("image without its pads or end marker")
            spans.append([s, e])
            g += 1
            i = e + 1
        elif t in (IMAGE_PAD, VISION_END, VISION_PAD, VIDEO_PAD):
            raise SystemExit("vision token outside an image")
        else:
            i += 1
    if g != len(grids):
        raise SystemExit("fewer images than grids")
    return spans


def mrope_check(spec, pos):
    hd, rd = spec["head_dim"], spec["rotary_dim"]
    t, h, w = (np.array(x, float) for x in pos)
    n = len(t)
    seed = spec["q"].split("'")[1]
    q = hashed_tensor(seed, n * hd, 0.0, 1.0).astype(np.float64).reshape(n, hd)
    pairs = rd // 2
    inv = spec["rope_theta"] ** (-np.arange(0, rd, 2) / rd)
    sec = spec["mrope_section"]
    # Interleaved: pair i takes H when i % 3 == 1 (i < 3*sec[1]), W when i % 3 == 2 (i < 3*sec[2]), else T.
    p = np.empty((n, pairs))
    for i in range(pairs):
        if i % 3 == 1 and i < 3 * sec[1]:
            p[:, i] = h
        elif i % 3 == 2 and i < 3 * sec[2]:
            p[:, i] = w
        else:
            p[:, i] = t
    ang = p * inv
    cos = np.concatenate([np.cos(ang)] * 2, 1)
    sin = np.concatenate([np.sin(ang)] * 2, 1)
    qr = q[:, :rd]
    rot = np.concatenate([-qr[:, pairs:], qr[:, :pairs]], 1)
    out = np.concatenate([qr * cos + rot * sin, q[:, rd:]], 1)
    rows = spec.get("rows", list(range(n)))
    return scaled_max(out[rows], f32(spec["q_rotated"]).reshape(len(rows), hd))


def check_toy(fixture_dir, mutate_all):
    golden = json.load(open(f"{fixture_dir}/toy-golden.json"))
    w = toy_weights(golden)
    cfg = golden["vision_config"]
    p, m = cfg["patch_size"], cfg["spatial_merge_size"]
    patches = []
    for img in golden["images"]:
        _, gh, gw = img["grid_thw"]
        pix = f32(img["pixel_values_chw"]).reshape(3, gh * p, gw * p)
        patches.append(patch_rows(pix, window_order(gh, gw, m), p))
    pd = golden["patches_data"]
    if not np.array_equal(np.concatenate(patches), f32(pd["data"]).reshape(pd["shape"])):
        raise SystemExit("toy patches differ from window order (C, T, py, px)")
    print("toy patches: equal")
    states = tower(golden, w)
    worst = 0.0
    for k, v in states.items():
        g = f32(golden["states"][k]["data"]).reshape(golden["states"][k]["shape"])
        r = scaled_max(v, g)
        worst = max(worst, r)
        print(f"toy {k}: scaled max deviation {r:.3g}")
    if not mutate_all:
        return worst
    limits = golden["phase2_limits"]
    ref = {k: f32(golden["states"][k]["data"]).reshape(golden["states"][k]["shape"]) for k in limits}
    detected = []
    for mut in DETECTED + INVISIBLE:
        st = tower(golden, w, mut)
        found = []
        for k, lim in limits.items():
            mm = metrics(st[k], ref[k])
            if violates(mm, lim):
                found.append(f"{k} rms {mm['rel_rms']:.3g} cos {mm['min_row_cosine']:.6f} "
                             f"row {mm['max_row_rel']:.3g}")
        print(f"mutation {mut}: " + ("; ".join(found) if found else "within the Phase 2 limits"))
        if found:
            detected.append(mut)
    if sorted(detected) != sorted(DETECTED):
        raise SystemExit(f"detected {detected}, expected {DETECTED}")
    return worst


def check_preprocess(fixture_dir):
    golden = json.load(open(f"{fixture_dir}/preprocess-golden.json"))
    case = next(c for c in golden["cases"] if c["name"] == "pattern-1024x1024")
    y, x, c = np.meshgrid(np.arange(1024), np.arange(1024), np.arange(3), indexing="ij")
    u8 = ((7 * x + 13 * y + 101 * c) % 256).astype(np.uint8)
    norm = (u8.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)
    pv = patch_rows(norm.transpose(2, 0, 1), window_order(64, 64, 2), 16).astype("<f4")
    if hashlib.sha256(pv.tobytes()).hexdigest() != case["pixel_values_sha256"]:
        raise SystemExit("pattern-1024x1024: normalization or patch order differs")
    print("preprocess pattern-1024x1024: pixel_values equal")


def check_continuation(case, full, kv_tokens, first_difference):
    """The KV holds the first turn up to the answer, without the sampled
    <|im_end|>; the continuation starts with it and is the tail of the full
    re-render (the prompt case `full`), token for token."""
    name, ids, kv = case["name"], case["token_ids"], case["kv_tokens"]
    rerender = case["rerender_token_ids"]
    if kv != kv_tokens or case["answer_token_ids"] != ANSWER_IDS \
            or ids[kv - len(ANSWER_IDS):kv] != ANSWER_IDS or ids[kv] != IM_END:
        raise SystemExit(f"{name}: KV and continuation are not split after the answer")
    if rerender != full["token_ids"] or rerender[-(len(ids) - kv):] != ids[kv:]:
        raise SystemExit(f"{name}: the continuation is not the tail of {full['name']}")
    marker = case["answer"] + "<|im_end|>"
    if case["rerender"].count(marker) != 1 \
            or case["continuation_text"] != "<|im_end|>" + case["rerender"].split(marker, 1)[1]:
        raise SystemExit(f"{name}: continuation_text is not the end of the re-render")
    diff = next(i for i, (a, b) in enumerate(zip(ids, rerender)) if a != b)
    if diff != first_difference or case["rerender_first_difference"] != diff:
        raise SystemExit(f"{name}: the re-render leaves the KV at {diff}")


def check_prompts(fixture_dir):
    golden = json.load(open(f"{fixture_dir}/prompts-golden.json"))
    cases = {c["name"]: c for c in golden["cases"]}
    conts = {c["name"]: c for c in golden["continuation_cases"]}
    if sorted(cases) != sorted(PROMPT_CASES) or sorted(conts) != sorted(CONTINUATION_CASES) \
            or len(cases) != len(golden["cases"]) or len(conts) != len(golden["continuation_cases"]):
        raise SystemExit(f"cases {sorted(cases)} {sorted(conts)} differ from the required ones")
    required = {n: (g, tools, rows) for n, (g, tools, rows) in PROMPT_CASES.items()}
    required.update({n: (v[0], False, v[1]) for n, v in CONTINUATION_CASES.items()})
    worst, seqs, rotations = 0.0, 0, 0
    for name, (grids, tools, rows) in required.items():
        case = cases.get(name) or conts[name]
        if [tuple(g) for g in case["image_grids_merged"]] != grids:
            raise SystemExit(f"{name}: grids differ from the required ones")
        sequences = [(name, case)]
        if tools:
            if "swift_jinja_tojson" not in case or json.loads(case["tools_json"]) in (None, []):
                raise SystemExit(f"{name}: tools or the swift-jinja rendering missing")
            sequences.append((name + " swift-jinja", case["swift_jinja_tojson"]))
        for label, seq in sequences:
            spans = image_spans(seq["token_ids"], grids)       # markers first, then positions
            pos, delta = positions(seq["token_ids"], grids)
            if pos != seq["positions_thw"] or delta != seq["delta"] or spans != seq["image_spans"]:
                raise SystemExit(f"{label}: positions, delta or image spans differ")
            seqs += 1
        if name in conts:
            _, _, kv_tokens, full, first_difference = CONTINUATION_CASES[name]
            check_continuation(case, cases[full], kv_tokens, first_difference)
        for key, (hd, rd, sec) in MROPE_HEADS.items():
            if rows is None:
                if key in case:
                    raise SystemExit(f"{name}: unexpected {key}")
                continue
            spec = case.get(key)
            if spec is None or (spec["head_dim"], spec["rotary_dim"], spec["mrope_section"]) != (hd, rd, sec):
                raise SystemExit(f"{name}: {key} missing or for another head")
            n = len(case["token_ids"])
            want = list(range(n)) if rows == "all" else edge_rows(case["image_spans"], n)
            if spec.get("rows", list(range(n))) != want:
                raise SystemExit(f"{name}: {key} rows differ from the required ones")
            r = mrope_check(spec, case["positions_thw"])
            worst = max(worst, r)
            rotations += 1
            print(f"mrope {name} {key}: {len(want)} rows, scaled max deviation {r:.3g}")
    print(f"prompts: {len(required)} required cases present; positions, delta and spans equal in "
          f"{seqs} sequences; {rotations} MRoPE rotations; continuations split at <|im_end|>")
    return worst


def main(fixture_dir: str, mutate_all: bool) -> None:
    worst = max(check_toy(fixture_dir, False), check_prompts(fixture_dir))
    check_preprocess(fixture_dir)
    if worst > LIMIT:
        raise SystemExit(f"largest deviation {worst:.3g} > {LIMIT}")
    print(f"ok, largest deviation {worst:.3g}")
    if mutate_all:
        check_toy(fixture_dir, True)
        print(f"ok, detected exactly {DETECTED}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--mutate"]
    if len(args) != 1:
        raise SystemExit(__doc__)
    main(args[0], "--mutate" in sys.argv)
