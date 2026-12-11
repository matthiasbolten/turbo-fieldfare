"""Reference values for the Inkling 2 Mini image path, from mlx-lm PR #2086
(commit e2b5bbd, mlx_lm/models/inkling2/{vision,processor}.py).

Usage (run with -I from the repository root):

  python -I vision_reference.py toy <out_dir>
      A small tower with hashed weights (vision_hash.hashed_tensor) on two
      non-square grids. Writes toy-golden.json: the input pixels and the
      hidden states after the embedding, `pre_layernorm`, every layer and the
      merger, computed in float32. Small enough to track.

  python -I vision_reference.py alpha-images <out_dir>
      Two 24x16 images for Pillow's alpha conversion: alpha-16bit-24x16.png
      (16-bit RGBA, fractional alpha) and alpha-associated-24x16.tiff (8-bit
      RGB with premultiplied alpha). Written byte for byte, without Pillow.

  python -I vision_reference.py preprocess <images...> <out_dir>
      The processor's padding, normalisation and alpha compositing for image
      files. Writes preprocess-golden.json with the token count, the composited
      RGB bytes as SHA-256 and the float32 pixel tensor as SHA-256.

  python -I vision_reference.py prompts <model_dir> <out_dir>
      Conversations with 0, 1 and 2 images, rendered by the pinned
      chat_template.jinja, expanded by the processor and tokenized.
      Writes prompts-golden.json.

  python -I vision_reference.py tower <model_dir> <image> <out_dir>
      The real tower on three crops of <image>, once as loaded (BF16) and once
      with float32 weights. Writes tower-<crop>.safetensors with the states
      after layer 0, 11, 22 and the merger, and tower-report.json with the
      distance between the two. Stays under scratch/.
"""
import base64
import hashlib
import json
import math
import os
import struct
import sys
import zlib

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from mlx_lm.layers.common import splice
from mlx_lm.models.inkling2.config import VisionArgs
from mlx_lm.models.inkling2.processor import IMAGE_TOKEN, Processor
from mlx_lm.models.inkling2.vision import VisionModel, _grid_positions

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vision_hash import hashed_tensor  # noqa: E402

REFERENCE = "mlx-lm e2b5bbd (PR #2086), mlx " + mx.__version__
IMAGE_TOKEN_ID = 200054


# ---------------------------------------------------------------- helpers ---

def b64_f32(a) -> str:
    """Little-endian float32 bytes, base64."""
    return base64.b64encode(np.asarray(a, dtype="<f4").tobytes()).decode()


def sha_f32(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f4").tobytes()).hexdigest()


def as_np(a: mx.array) -> np.ndarray:
    return np.array(a.astype(mx.float32))


def trace(model: VisionModel, pixel_values: mx.array) -> dict[str, mx.array]:
    """VisionModel.__call__, step by step. `check_trace` proves it equal."""
    args = model.args
    _, H, W = pixel_values.shape
    p, m = args.native_patch_size, args.adapter_merge_size
    rows, cols = H // (p * m), W // (p * m)
    patches = pixel_values.transpose(1, 2, 0).reshape(rows, m, p, cols, m, p, -1)
    patches = patches.transpose(0, 3, 1, 4, 2, 5, 6).reshape(-1, p * p * pixel_values.shape[0])
    dtype = model.embeddings.patch_embedding.weight.dtype
    out = {"patches": patches}
    h = model.embeddings(patches.astype(dtype), rows * m, cols * m)
    out["embeddings"] = h
    h = model.pre_layernorm(h)
    out["pre_layernorm"] = h
    row, col = _grid_positions(rows * m, cols * m, m)
    zero = mx.zeros((1,), dtype=row.dtype)
    cos, sin = model.rotary_emb(mx.concatenate([zero, row + 1]), mx.concatenate([zero, col + 1]))
    for i, layer in enumerate(model.layers):
        h = layer(h, cos, sin)
        out[f"layer_{i}"] = h
    out["merger"] = model.merger(h[1:].reshape(rows * cols, -1))
    return out


def check_trace(model: VisionModel, pixel_values: mx.array, traced: dict) -> None:
    direct = model(pixel_values)
    if not mx.array_equal(direct, traced["merger"]).item():
        raise SystemExit("trace() no longer matches VisionModel.__call__")


# -------------------------------------------------------------------- toy ---

TOY_ARGS = dict(hidden_size=128, num_hidden_layers=2, num_attention_heads=2,
                native_patch_size=4, adapter_merge_size=2, posemb_grid_size=5,
                projection_hidden_dim=96, mlp_ratio=2.0, layer_norm_eps=1e-5,
                rope_theta=10000.0)
TOY_TEXT_HIDDEN = 48
# Merge blocks (rows, cols): wider than tall, then taller than wide. The
# position grid (5) is larger than one patch grid side and smaller than the
# other, so the interpolation both stretches and shrinks.
TOY_CASES = [(2, 3), (3, 1)]

# (offset, scale) per tensor kind; values are offset + scale * u, u in [-1, 1).
TOY_KINDS = [
    (".lambda_", (1.0, 0.5)),
    ("layernorm", None),          # weight and bias, see below
    (".bias", (0.0, 0.0625)),
    ("embedding", (0.0, 0.5)),    # patch, position, class, cls position
    ("", (0.0, 0.125)),           # every other weight
]


def toy_kind(name: str) -> tuple[float, float]:
    if "layernorm" in name:
        return (1.0, 0.25) if name.endswith(".weight") else (0.0, 0.125)
    for key, params in TOY_KINDS:
        if key in name and params is not None:
            return params
    raise AssertionError(name)


def toy_model() -> tuple[VisionModel, dict]:
    args = VisionArgs(**TOY_ARGS)
    model = VisionModel(args, TOY_TEXT_HIDDEN)
    weights, sums = [], {}
    for name, value in tree_flatten(model.parameters()):
        offset, scale = toy_kind(name)
        data = hashed_tensor(name, value.size, offset, scale).reshape(value.shape)
        weights.append((name, mx.array(data)))
        sums[name] = {"shape": list(value.shape), "offset": offset, "scale": scale,
                      "sum": float(data.astype(np.float64).sum())}
    model.update(tree_unflatten(weights))
    mx.eval(model.parameters())
    return model, sums


def toy(out: str) -> None:
    model, sums = toy_model()
    args = model.args
    block = args.native_patch_size * args.adapter_merge_size
    cases = []
    for rows, cols in TOY_CASES:
        name = f"pixels_{rows}x{cols}"
        H, W = rows * block, cols * block
        pixels = hashed_tensor(name, 3 * H * W, 0.0, 1.0).reshape(3, H, W)
        pv = mx.array(pixels)
        t = trace(model, pv)
        check_trace(model, pv, t)
        states = {k: v for k, v in t.items() if k != "patches"}
        cases.append({
            "name": name,
            "blocks": [rows, cols],
            "pixel_values_chw": b64_f32(pixels),
            "patches": b64_f32(as_np(t["patches"])),
            "states": {k: {"shape": list(v.shape), "data": b64_f32(as_np(v))}
                       for k, v in states.items()},
        })
    golden = {
        "reference": REFERENCE,
        "vision_args": TOY_ARGS,
        "text_hidden_size": TOY_TEXT_HIDDEN,
        "weights": "hashed_tensor(name, count, offset, scale); per-tensor sums for checking",
        "tensors": sums,
        "pixels": "hashed_tensor(case name, 3*H*W, 0, 1) as (3, H, W)",
        "encoding": "base64 little-endian float32, row-major",
        "cases": cases,
    }
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/toy-golden.json", "w") as f:
        json.dump(golden, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"toy: {len(sums)} tensors, cases {[c['name'] for c in cases]}")


# ----------------------------------------------------------- alpha-images ---

def alpha_images(out: str) -> None:
    w, h = 24, 16
    y, x = np.mgrid[:h, :w]
    # 16-bit RGBA PNG. Fractional alpha everywhere, a transparent and an
    # opaque column, and (65535, 32768, 12345, 642) top left.
    r = (x * 2851 + y * 977 + 65535 * (x == 0)) % 65536
    g = (x * 1543 + y * 4099 + 32768) % 65536
    b = (x * 12345 + y * 257) % 65536
    a = ((x * 31 + y * 7) * 911 + 642) % 65536
    a[:, -1], a[:, -2] = 65535, 0
    r[0, 0], g[0, 0], b[0, 0], a[0, 0] = 65535, 32768, 12345, 642
    pixels = np.stack([r, g, b, a], -1).astype(">u2")
    raw = b"".join(b"\x00" + pixels[i].tobytes() for i in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))

    # Uncompressed little-endian TIFF, ExtraSamples = 1 (associated alpha):
    # colour <= alpha, (200, 26, 9, 52) top left.
    a8 = ((x * 11 + y * 5) * 3 + 2) % 256
    a8[:, -1], a8[:, -2] = 255, 0

    def premultiplied(seed: int) -> np.ndarray:
        return (((x * seed + y * 13) % 256) * a8) // 255

    stored = np.stack([premultiplied(7), premultiplied(29), premultiplied(53), a8],
                      -1).astype(np.uint8)
    stored[0, 0] = (200, 26, 9, 52)
    data = stored.tobytes()
    # (tag, type, value); type 3 is SHORT, 4 is LONG.
    tags = [(256, 3, w), (257, 3, h), (258, 3, None), (259, 3, 1), (262, 3, 2),
            (273, 4, None), (277, 3, 4), (278, 3, h), (279, 4, len(data)),
            (284, 3, 1), (338, 3, 1)]
    bits_at = 8 + 2 + 12 * len(tags) + 4
    data_at = bits_at + 8
    ifd = struct.pack("<H", len(tags))
    for tag, kind, value in tags:
        if tag == 258:
            ifd += struct.pack("<HHII", tag, kind, 4, bits_at)
        elif tag == 273:
            ifd += struct.pack("<HHII", tag, kind, 1, data_at)
        elif kind == 3:
            ifd += struct.pack("<HHIHH", tag, kind, 1, value, 0)
        else:
            ifd += struct.pack("<HHII", tag, kind, 1, value)
    ifd += struct.pack("<I", 0)
    tiff = b"II*\x00" + struct.pack("<I", 8) + ifd + struct.pack("<4H", 8, 8, 8, 8) + data

    os.makedirs(out, exist_ok=True)
    for name, content in [("alpha-16bit-24x16.png", png), ("alpha-associated-24x16.tiff", tiff)]:
        with open(f"{out}/{name}", "wb") as f:
            f.write(content)
    print("alpha-images: alpha-16bit-24x16.png alpha-associated-24x16.tiff")


# ------------------------------------------------------------- preprocess ---

def preprocess(paths: list[str], out: str) -> None:
    processor = Processor()
    cases = []
    for path in paths:
        from PIL import Image
        with Image.open(path) as image:
            mode, size = image.mode, image.size
            transparent = bool(image.has_transparency_data)
        rgb = processor.load_image(path)
        pixels, tokens = processor.preprocess_image(rgb)
        pixels = np.array(pixels)
        h, w = rgb.shape[:2]
        block = processor.block_size
        case = {
            "file": os.path.basename(path),
            "file_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
            "mode": mode, "width": size[0], "height": size[1],
            "composited_on_checkerboard": transparent,
            "rgb_sha256": hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest(),
            "tokens": tokens,
            "padded_chw": list(pixels.shape),
            "pixels_sha256": sha_f32(pixels),
            # Spot values: top-left, last real pixel, first padded pixel.
            "spots": {
                "0,0": pixels[:, 0, 0].tolist(),
                f"{h - 1},{w - 1}": pixels[:, h - 1, w - 1].tolist(),
                "padding": pixels[:, -1, -1].tolist(),
            },
        }
        if pixels.size <= 3 * 120 * 120:
            case["pixel_values_chw"] = b64_f32(pixels)
        cases.append(case)
        assert tokens == math.ceil(h / block) * math.ceil(w / block)
    golden = {
        "reference": REFERENCE,
        "block_size": processor.block_size,
        "mean": list(processor.image_mean), "std": list(processor.image_std),
        "padding_value_0_255": -1.0,
        "formula": "(x * float32(1/255) - 0.5) / 0.5 in float32, padding x = -1",
        "checkerboard": "8-pixel tiles, 204 where (x//8 + y//8) is even, else 153; "
                        "(rgb*a + bg*(255-a) + 127) // 255",
        "cases": cases,
    }
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/preprocess-golden.json", "w") as f:
        json.dump(golden, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"preprocess: {[(c['file'], c['tokens']) for c in cases]}")


# ---------------------------------------------------------------- prompts ---

def text(t):
    return {"type": "text", "text": t}


IMAGE = {"type": "image"}

# (name, messages, image sizes in pixels as (height, width))
PROMPT_CASES = [
    ("no-image", [{"role": "user", "content": "Describe a fieldfare."}], []),
    ("one-image", [{"role": "user", "content": [text("What is in this picture?"), IMAGE]}],
     [(80, 120)]),
    ("image-first", [{"role": "user", "content": [IMAGE, text("And this one?")]}],
     [(41, 41)]),
    ("two-images", [{"role": "user", "content": [
        text("Compare"), IMAGE, text("with"), IMAGE, text("in one sentence.")]}],
     [(40, 80), (120, 40)]),
    ("follow-up", [
        {"role": "user", "content": [IMAGE, text("What colour is the bird?")]},
        {"role": "assistant", "content": "Brown and grey."},
        {"role": "user", "content": [text("And now this one:"), IMAGE]}],
     [(40, 40), (80, 40)]),
    # An empty text part beside a tool call keeps its section; an empty
    # string does not.
    ("tool-history", [
        {"role": "user", "content": [IMAGE, text("Which bird is this? Look it up.")]},
        {"role": "assistant", "content": [text("")], "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "lookup", "arguments": {"species": "fieldfare"}}}]},
        {"role": "tool", "tool_call_id": "call_1", "name": "lookup",
         "content": "Turdus pilaris, a thrush."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_2", "type": "function",
             "function": {"name": "lookup", "arguments": {"species": "redwing"}}}]},
        {"role": "tool", "tool_call_id": "call_2", "name": "lookup", "content": "Turdus iliacus."},
        {"role": "user", "content": "Which one is it?"}],
     [(40, 40)]),
]


def prompts(model_dir: str, out: str) -> None:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    assert tokenizer.convert_tokens_to_ids(IMAGE_TOKEN) == IMAGE_TOKEN_ID
    processor = Processor()
    cases = []
    for name, messages, sizes in PROMPT_CASES:
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = [np.zeros((h, w, 3), np.uint8) for h, w in sizes]
        expanded, _ = processor(rendered, images=images)
        ids = tokenizer.encode(expanded, add_special_tokens=False)
        counts = [processor.preprocess_image(i)[1] for i in images]
        assert ids.count(IMAGE_TOKEN_ID) == sum(counts)
        cases.append({
            "name": name, "messages": messages,
            "image_sizes_hw": [list(s) for s in sizes],
            "image_tokens": counts,
            "rendered": rendered, "expanded": expanded, "input_ids": ids,
            "image_positions": [i for i, t in enumerate(ids) if t == IMAGE_TOKEN_ID],
        })
    golden = {
        "reference": REFERENCE + ", transformers chat template of the pinned pack",
        "add_generation_prompt": True,
        "add_special_tokens": False,
        "image_token": IMAGE_TOKEN, "image_token_id": IMAGE_TOKEN_ID,
        "note": "splice() casts the image rows to the dtype of the text embeddings "
                "after embed_norm (BF16 in mlx-lm) before replacing them.",
        "cases": cases,
    }
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/prompts-golden.json", "w") as f:
        json.dump(golden, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"prompts: {[(c['name'], len(c['input_ids'])) for c in cases]}")


def check_splice() -> None:
    """splice() puts the rows in order at the image tokens, after rounding."""
    emb = mx.zeros((1, 5, 4), dtype=mx.bfloat16)
    ids = mx.array([[1, IMAGE_TOKEN_ID, 2, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID]])
    rows = mx.array([[1.0, 2, 3, 4], [1 + 2 ** -9, 0, 0, 0], [7, 8, 9, 10]])
    got = np.array(splice(emb, ids, rows=rows, token_id=IMAGE_TOKEN_ID).astype(mx.float32))
    assert got[0, 1, 0] == 1.0 and got[0, 4, 3] == 10.0 and got[0, 0].sum() == 0
    assert got[0, 3, 0] == 1.0   # 1 + 2^-9 rounded to BF16


# ------------------------------------------------------------------ tower ---

TOWER_CROPS = [  # (name, top, left, height, width)
    ("square-200", 300, 540, 200, 200),           # 5x5 = 25 tokens, no padding
    ("landscape-330x170", 100, 100, 170, 330),    # 9x5 = 45 tokens, padded
    ("photo-640x480", 160, 320, 480, 640),        # 16x12 = 192 tokens
]
TOWER_STATES = ["layer_0", "layer_11", "layer_22", "merger"]


def load_tower(model_dir: str) -> VisionModel:
    config = json.load(open(f"{model_dir}/config.json"))
    args = VisionArgs.from_dict(config["vision_config"])
    model = VisionModel(args, config["vision_config"]["text_hidden_size"])
    index = json.load(open(f"{model_dir}/model.safetensors.index.json"))["weight_map"]
    prefix = "model.vision_tower."
    shards = sorted({v for k, v in index.items() if k.startswith(prefix)})
    weights = {}
    for shard in shards:
        for k, v in mx.load(f"{model_dir}/{shard}").items():
            if k.startswith(prefix):
                weights[k[len(prefix):]] = v
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    assert all(v.dtype == mx.bfloat16 for _, v in tree_flatten(model.parameters()))
    return model


def distance(test: np.ndarray, ref: np.ndarray) -> dict:
    d = test.astype(np.float64) - ref.astype(np.float64)
    ref64 = ref.astype(np.float64)
    a, b = test.reshape(test.shape[0], -1).astype(np.float64), ref.reshape(ref.shape[0], -1).astype(np.float64)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    # Per token: |test - ref| / |ref|. Catches one bad row that the global
    # RMS dilutes and that the cosine misses when only its length is wrong.
    row_rel = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
    return {"rel_rms": float(np.sqrt((d ** 2).mean() / (ref64 ** 2).mean())),
            "max_abs": float(np.abs(d).max()), "ref_max_abs": float(np.abs(ref64).max()),
            "min_row_cosine": float(cos.min()),
            "max_row_rel": float(row_rel.max()), "max_row_rel_index": int(row_rel.argmax())}


def tower(model_dir: str, image_path: str, out: str) -> None:
    from PIL import Image
    processor = Processor()
    model = load_tower(model_dir)
    fp32 = load_tower(model_dir)
    fp32.update(tree_unflatten([(k, v.astype(mx.float32)) for k, v in tree_flatten(fp32.parameters())]))
    mx.eval(fp32.parameters())
    full = processor.load_image(image_path)
    os.makedirs(out, exist_ok=True)
    report = {"reference": REFERENCE, "image": os.path.basename(image_path),
              "image_sha256": hashlib.sha256(open(image_path, "rb").read()).hexdigest(),
              "crops": []}
    for name, top, left, h, w in TOWER_CROPS:
        rgb = np.ascontiguousarray(full[top:top + h, left:left + w])
        assert rgb.shape == (h, w, 3)
        Image.fromarray(rgb).save(f"{out}/tower-{name}.png")
        pv, tokens = processor.preprocess_image(rgb)
        bf16 = trace(model, pv)
        check_trace(model, pv, bf16)
        ref = trace(fp32, pv)
        check_trace(fp32, pv, ref)
        tensors = {"pixel_values": pv}
        for key in TOWER_STATES:
            tensors[f"bf16.{key}"] = bf16[key].astype(mx.float32)
            tensors[f"fp32.{key}"] = ref[key]
        mx.save_safetensors(f"{out}/tower-{name}.safetensors", tensors)
        report["crops"].append({
            "name": name, "box_top_left_hw": [top, left, h, w], "tokens": tokens,
            "pixels_sha256": sha_f32(np.array(pv)),
            "bf16_vs_fp32": {k: distance(as_np(bf16[k]), as_np(ref[k])) for k in TOWER_STATES},
        })
        merger = report["crops"][-1]["bf16_vs_fp32"]["merger"]
        print(f"tower {name}: {tokens} tokens, merger rel_rms {merger['rel_rms']:.4g}, "
              f"min cosine {merger['min_row_cosine']:.6f}, max row rel {merger['max_row_rel']:.4g}")
    with open(f"{out}/tower-report.json", "w") as f:
        json.dump(report, f, indent=1)
        f.write("\n")


# ------------------------------------------------------------------- main ---

if __name__ == "__main__":
    command, rest = sys.argv[1], sys.argv[2:]
    check_splice()
    if command == "toy":
        toy(*rest)
    elif command == "alpha-images":
        alpha_images(*rest)
    elif command == "preprocess":
        preprocess(rest[:-1], rest[-1])
    elif command == "prompts":
        prompts(*rest)
    elif command == "tower":
        tower(*rest)
    else:
        raise SystemExit(__doc__)
