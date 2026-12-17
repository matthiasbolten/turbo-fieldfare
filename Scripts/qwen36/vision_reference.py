"""Reference values for the Qwen 3.6 image path, from HF Transformers 5.24.1
(models/qwen3_5_moe, models/qwen2_vl) on PyTorch, CPU, float32.

Usage (from the repository root, with the reference environment
scratch/qwen36-ref-venv and python -I):

  python -I Scripts/qwen36/vision_reference.py toy <out_dir>
      A small tower with hashed weights (vision_hash.hashed_tensor) on two
      non-square images in one call. Writes toy-golden.json: input pixels
      (normalized bytes, not BF16-exact), patches and the states after the
      patch embedding, the position embedding, every block and the merger;
      the distance of the planned Metal arithmetic and the Phase 2 limits
      derived from it. Weights are hashed in the MLX checkpoint layout
      (patch embedding (O, T, H, W, C)).

  python -I Scripts/qwen36/vision_reference.py preprocess <images...> <out_dir>
      Qwen2VLImageProcessor (torchvision backend) with the pinned settings and
      a 1,048,576-pixel cap, on local image files (EXIF applied, mode kept, so
      the processor composites transparency onto white) and on synthetic
      patterns that exercise smart_resize. Writes preprocess-golden.json.

  python -I Scripts/qwen36/vision_reference.py prompts <tokenizer_dir> <out_dir>
      Conversations with 0, 1 and 2 images, with and without tools, full
      re-renders and continuations of the cached KV, rendered by the pinned
      chat_template.jinja with thinking off, expanded and tokenized; the 3D
      positions and the delta from get_rope_index; interleaved MRoPE applied
      to hashed queries for the real and the toy text dimensions. Writes
      prompts-golden.json and checks that the stored messages and tools
      render the same tokens again.

  python -I Scripts/qwen36/vision_reference.py tower <src_dir> <image> <out_dir>
      The real tower (the vision_tower.* tensors of the pinned checkpoint,
      fetched by fetch_tower.py) on three crops of <image>, in four variants:
      float32, BF16 as PyTorch runs it, and the planned Metal arithmetic
      (BF16 inputs to every linear layer, float32 pixels into a folded patch
      embedding) with the folded weights kept in float32 or rounded to BF16.
      Checks the source record before it allocates a model. Writes
      tower-<crop>.safetensors and tower-report.json. Stays under scratch/.
      Run with no other model process.

toy, preprocess and prompts write the same bytes on a second run in the same
environment; across platforms or library versions PyTorch's CPU results may
differ in the last bits.
"""
import base64
import hashlib
import json
import os
import struct
import sys
import types

import numpy as np
import torch

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

import transformers  # noqa: E402
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (  # noqa: E402
    Qwen2VLImageProcessor, smart_resize)
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as qm  # noqa: E402
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (  # noqa: E402
    Qwen3_5MoeTextConfig, Qwen3_5MoeVisionConfig)
from transformers.vision_utils import (  # noqa: E402
    get_vision_attention_seqlens, get_vision_interpolation_indices_and_weights,
    get_vision_position_ids)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vision_hash import hashed_tensor  # noqa: E402

REFERENCE = f"transformers {transformers.__version__}, torch {torch.__version__}, CPU float32"
IMAGE_PAD, VISION_START, VISION_END, IM_END = 248056, 248053, 248054, 248046
MAX_PIXELS = 1_048_576
MIN_PIXELS = 65_536
REPO = "mlx-community/Qwen3.6-35B-A3B-4bit"
REVISION = "38740b847e4cb78f352aba30aa41c76e08e6eb46"
TOWER_TENSORS = 333
# Pinned independently of the generated source.json: SHA-256 of the tower
# tensor bytes in file order, and of the JSON map name -> SHA-256 of that
# tensor's bytes (sorted keys, compact), which binds every name to its data.
TOWER_DATA_SHA256 = "21dc9c0796ac7add66b60383db34ba9b105c1fa9b5c3b1af0ee742471bf9fe8b"
TOWER_MANIFEST_SHA256 = "89cabe06415f88c7a0ce7d674aa6b31f6e67b8876deb32f883b953c6c499bc66"
# The vision_config values the Metal encoder is built for.
EXPECTED_VISION = {"depth": 27, "hidden_size": 1152, "num_heads": 16, "intermediate_size": 4304,
                   "patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2,
                   "in_channels": 3, "out_hidden_size": 2048, "num_position_embeddings": 2304,
                   "hidden_act": "gelu_pytorch_tanh", "deepstack_visual_indexes": [],
                   "initializer_range": 0.02, "model_type": "qwen3_5_moe"}


# ---------------------------------------------------------------- helpers ---

def b64_f32(a) -> str:
    """Little-endian float32 bytes, base64."""
    return base64.b64encode(np.asarray(a, dtype="<f4").tobytes()).decode()


def sha_f32(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f4").tobytes()).hexdigest()


def sha_u8(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).hexdigest()


def sha_file(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def as_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(torch.float32).cpu().numpy()


def dump(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")


def ordered_json(obj) -> str:
    """JSON text that keeps member order; the template's tojson depends on it."""
    return json.dumps(obj, ensure_ascii=False)


def swift_jinja_tojson(value) -> str:
    """tojson as swift-jinja writes it: Foundation's JSONEncoder with sorted
    keys and compact separators, which escapes "/" as "\\/" and leaves
    DEL (U+007F) as is, then every UTF-16 code unit above 127 as \\uxxxx
    (lowercase hex, surrogate pairs for non-BMP characters)."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    # "/" only occurs as a literal character in JSON text, never as part of
    # an escape, so every one of them can be escaped.
    text = text.replace("/", "\\/")
    out = []
    for ch in text:
        if ord(ch) <= 127:
            out.append(ch)
        else:
            units = ch.encode("utf-16-be")
            out.extend(f"\\u{int.from_bytes(units[i:i + 2], 'big'):04x}" for i in range(0, len(units), 2))
    return "".join(out)


def normalize(u8: np.ndarray) -> np.ndarray:
    """What torchvision computes: rescale and normalize fused into one
    float32 operation, (x - 127.5) / 127.5."""
    return (u8.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)


def vision_model(config: Qwen3_5MoeVisionConfig) -> qm.Qwen3_5MoeVisionModel:
    config._attn_implementation = "eager"
    model = qm.Qwen3_5MoeVisionModel(config).eval()
    return model


def trace(model, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> dict:
    """Qwen3_5MoeVisionModel.forward, step by step. `check_trace` compares
    every state with the model's own forward."""
    cfg = model.config
    m = cfg.spatial_merge_size
    idx, w = get_vision_interpolation_indices_and_weights(
        grid_thw, num_grid_per_side=model.num_grid_per_side, mode="bilinear",
        align_corners=True, spatial_merge_size=m)
    pos_ids = get_vision_position_ids(grid_thw, m)
    cu, max_len = get_vision_attention_seqlens(grid_thw, cfg)
    out = {}
    h = model.patch_embed(pixel_values)
    out["patch_embed"] = h
    pos = (model.pos_embed(idx) * w[:, :, None]).sum(1)
    h = h + pos.to(h.dtype)
    out["position"] = h
    emb = model.rotary_pos_emb(h, pos_ids)
    for i, blk in enumerate(model.blocks):
        h = blk(h, cu_seqlens=cu, max_seqlen=max_len, position_embeddings=emb)
        out[f"block_{i}"] = h
    out["merger"] = model.merger(h)
    return out


def check_trace(model, pixel_values, grid_thw, traced) -> None:
    """Runs the model's forward with hooks and requires every state of
    `traced` to be bitwise equal to the one the forward produced."""
    seen = {}

    def keep(key):
        return lambda _m, _a, out: seen.__setitem__(key, out)

    def block_input(_m, args, kwargs):
        seen["position"] = args[0] if args else kwargs["hidden_states"]

    hooks = [model.patch_embed.register_forward_hook(keep("patch_embed")),
             model.blocks[0].register_forward_pre_hook(block_input, with_kwargs=True),
             model.merger.register_forward_hook(keep("merger"))]
    hooks += [blk.register_forward_hook(keep(f"block_{i}")) for i, blk in enumerate(model.blocks)]
    try:
        with torch.no_grad():
            direct = model(hidden_states=pixel_values, grid_thw=grid_thw).pooler_output
    finally:
        for h in hooks:
            h.remove()
    if not torch.equal(direct, traced["merger"]):
        raise SystemExit("trace() no longer matches Qwen3_5MoeVisionModel.forward")
    for key, value in traced.items():
        if key not in seen or not torch.equal(seen[key], value):
            raise SystemExit(f"trace() state {key} differs from the forward pass")


def processor(max_pixels: int = MAX_PIXELS) -> Qwen2VLImageProcessor:
    return Qwen2VLImageProcessor(
        size={"shortest_edge": MIN_PIXELS, "longest_edge": max_pixels},
        patch_size=16, temporal_patch_size=2, merge_size=2,
        image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])


def patchify(chw: np.ndarray, p: int = 16, m: int = 2, t: int = 2) -> np.ndarray:
    """(C, H, W) to patches (n, C*T*p*p) in 2x2-window order, frame duplicated."""
    c, hh, ww = chw.shape
    gh, gw = hh // p, ww // p
    x = chw.reshape(c, gh // m, m, p, gw // m, m, p)     # C, bh, mh, py, bw, mw, px
    x = x.transpose(1, 4, 2, 5, 0, 3, 6)                   # bh, bw, mh, mw, C, py, px
    x = np.repeat(x[:, :, :, :, :, None], t, axis=5)       # ..., C, T, py, px
    return x.reshape(gh * gw, c * t * p * p)


def unpatchify(pv: np.ndarray, gh: int, gw: int, p: int = 16, m: int = 2, t: int = 2) -> np.ndarray:
    """Patches (gh*gw, C*T*p*p) in 2x2-window order back to a (C, H, W) image
    (first temporal slice); asserts both slices are equal."""
    x = pv.reshape(gh // m, gw // m, m, m, 3, t, p, p)
    assert np.array_equal(x[:, :, :, :, :, 0], x[:, :, :, :, :, 1])
    x = x[:, :, :, :, :, 0]                     # bh, bw, mh, mw, C, py, px
    x = x.transpose(4, 0, 2, 5, 1, 3, 6)          # C, bh, mh, py, bw, mw, px
    return x.reshape(3, gh * p, gw * p)


def open_local(path: str):
    """A local file only (no URL or base64), EXIF orientation applied, mode
    kept: the processor's convert_to_rgb then composites alpha onto white.
    (transformers.image_utils.load_image would call convert("RGB") first and
    drop the alpha channel.)"""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im.load()
        mode, orientation = im.mode, int(im.getexif().get(0x0112, 1))
        img = ImageOps.exif_transpose(im)
    return img, mode, orientation


def distance(test: np.ndarray, ref: np.ndarray) -> dict:
    d = test.astype(np.float64) - ref.astype(np.float64)
    ref64 = ref.astype(np.float64)
    a, b = test.reshape(test.shape[0], -1).astype(np.float64), ref.reshape(ref.shape[0], -1).astype(np.float64)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    row_rel = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
    return {"rel_rms": float(np.sqrt((d ** 2).mean() / (ref64 ** 2).mean())),
            "max_abs": float(np.abs(d).max()), "ref_max_abs": float(np.abs(ref64).max()),
            "min_row_cosine": float(cos.min()),
            "max_row_rel": float(row_rel.max()), "max_row_rel_index": int(row_rel.argmax())}


def metal_arithmetic(model, fold: str) -> None:
    """The planned Metal arithmetic on a float32 model with BF16-exact
    weights: BF16-rounded inputs to every linear layer; the patch embedding
    as one matrix product of the float32 pixels of one frame with the two
    temporal weight slices added in float32 (`fold` "fp32") or added and then
    rounded to BF16 ("bf16"); float32 accumulation, residual, norms, softmax
    and activations."""
    def round_input(_module, args):
        return (args[0].to(torch.bfloat16).to(torch.float32),) + tuple(args[1:])
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(round_input)
    pe = model.patch_embed
    folded = pe.proj.weight.detach().to(torch.float32).sum(2)          # O, C, py, px
    if fold == "bf16":
        folded = folded.to(torch.bfloat16).to(torch.float32)
    elif fold != "fp32":
        raise ValueError(fold)
    folded = folded.reshape(folded.shape[0], -1)                        # O, C*py*px
    bias = pe.proj.bias.detach().to(torch.float32)

    def forward(hidden_states):
        x = hidden_states.to(torch.float32).view(-1, pe.in_channels, pe.temporal_patch_size,
                                                 pe.patch_size, pe.patch_size)
        if not torch.equal(x[:, :, 0], x[:, :, 1]):
            raise SystemExit("folding needs equal temporal frames")
        return x[:, :, 0].reshape(x.shape[0], -1) @ folded.T + bias
    pe.forward = forward


# -------------------------------------------------------------------- toy ---

TOY_VISION = dict(depth=2, hidden_size=144, num_heads=2, intermediate_size=96,
                  patch_size=4, temporal_patch_size=2, spatial_merge_size=2,
                  in_channels=3, out_hidden_size=48, num_position_embeddings=25,
                  hidden_act="gelu_pytorch_tanh",
                  rope_parameters={"rope_theta": 10000.0, "rope_type": "axial"})
# Merge blocks (rows, cols); the 5x5 position grid is larger than one patch
# grid side and smaller than the other.
TOY_CASES = [(2, 3), (3, 1)]
TOY_LIMIT_STATES = ["patch_embed", "merger"]


def toy_kind(name: str) -> tuple[float, float]:
    if "norm" in name:
        return (1.0, 0.25) if name.endswith(".weight") else (0.0, 0.125)
    if name.endswith(".bias"):
        return (0.0, 0.0625)
    if "embed" in name:
        return (0.0, 0.5)
    return (0.0, 0.125)


def mlx_shape(name: str, shape: torch.Size) -> list[int]:
    """The shape the MLX checkpoint stores: conv weights channels-last."""
    if name == "patch_embed.proj.weight":
        o, c, t, h, w = shape
        return [o, t, h, w, c]
    return list(shape)


def from_mlx(name: str, data: np.ndarray) -> np.ndarray:
    if name == "patch_embed.proj.weight":
        return data.transpose(0, 4, 1, 2, 3)
    return data


def toy_model():
    model = vision_model(Qwen3_5MoeVisionConfig(**TOY_VISION))
    sums = {}
    state = {}
    for name, value in model.state_dict().items():
        offset, scale = toy_kind(name)
        shape = mlx_shape(name, value.shape)
        data = hashed_tensor(name, value.numel(), offset, scale).reshape(shape)
        state[name] = torch.from_numpy(np.ascontiguousarray(from_mlx(name, data)))
        sums[name] = {"shape_mlx": shape, "offset": offset, "scale": scale,
                      "sum": float(data.astype(np.float64).sum())}
    model.load_state_dict(state, strict=True)
    return model, sums


def toy_bytes(name: str, count: int) -> np.ndarray:
    """Bytes from hashed values in [-1, 1]: min(255, max(0, floor((v + 1) * 128)));
    BF16 rounding can return exactly 1.0."""
    v = hashed_tensor(name, count, 0.0, 1.0).astype(np.float64)
    return np.clip(np.floor((v + 1.0) * 128.0), 0, 255).astype(np.uint8)


def toy_limits(metal: dict) -> dict:
    """Phase 2 limits for the toy tower against the float32 states: twice
    the planned Metal arithmetic's distance (cosine: twice its deficit). At
    the patch embedding, which is float32 apart from the summation order,
    at least 1e-5 relative (cosine deficit 1e-9)."""
    out = {}
    for key, d in metal.items():
        floor = 1e-5 if key == "patch_embed" else 0.0
        out[key] = {"rel_rms": max(2 * d["rel_rms"], floor),
                    "min_row_cosine": min(1 - 2 * (1 - d["min_row_cosine"]), 1 - floor * 1e-4),
                    "max_row_rel": max(2 * d["max_row_rel"], floor)}
    return out


def toy(out: str) -> None:
    model, sums = toy_model()
    cfg = model.config
    p, m = cfg.patch_size, cfg.spatial_merge_size
    proc = Qwen2VLImageProcessor(patch_size=p, temporal_patch_size=2, merge_size=m)
    pixels, patches, grids = [], [], []
    for rows, cols in TOY_CASES:
        name = f"pixels_{rows}x{cols}"
        H, W = rows * m * p, cols * m * p
        img = normalize(toy_bytes(name, 3 * H * W).reshape(3, H, W))
        flat, gh, gw = proc.patchify(torch.from_numpy(img)[None], p, m, 2)
        assert np.array_equal(as_np(flat[0]), patchify(img, p, m)), name
        pixels.append((name, img))
        patches.append(flat[0])
        grids.append([1, gh, gw])
    pv = torch.cat(patches)
    # The pixels must not survive BF16, or a kernel that rounds them passes.
    bf16_exact = (pv.to(torch.bfloat16).to(torch.float32) == pv).float().mean().item()
    assert bf16_exact < 0.1, bf16_exact
    grid = torch.tensor(grids)
    with torch.no_grad():
        t = trace(model, pv, grid)
    check_trace(model, pv, grid, t)
    metal, _ = toy_model()
    metal_arithmetic(metal, "fp32")
    with torch.no_grad():
        tm = trace(metal, pv, grid)
    check_trace(metal, pv, grid, tm)
    metal_d = {k: distance(as_np(tm[k]), as_np(t[k])) for k in TOY_LIMIT_STATES}
    golden = {
        "reference": REFERENCE,
        "vision_config": TOY_VISION,
        "weights": "hashed_tensor(name, count, offset, scale) in the MLX layout "
                   "(patch_embed.proj.weight as (O, T, H, W, C)); per-tensor sums for checking",
        "tensors": sums,
        "pixels": "bytes min(255, max(0, floor((hashed_tensor(case name, 3*H*W, 0, 1) + 1) * 128))) "
                  "as (3, H, W) (the hash can return exactly 1.0), "
                  "normalized in float32 as (x - 127.5) / 127.5; "
                  f"{bf16_exact:.4f} of them are BF16-exact",
        "patches": "Qwen2VLImageProcessor.patchify: 2x2-window order, each patch (C, T, py, px) "
                   "with the frame duplicated",
        "batch": "both images in one call, attention per image (cu_seqlens)",
        "encoding": "base64 little-endian float32, row-major",
        "images": [{"name": n, "blocks": list(rc), "grid_thw": g,
                    "pixel_values_chw": b64_f32(img)}
                   for (n, img), rc, g in zip(pixels, TOY_CASES, grids)],
        "patches_data": {"shape": list(pv.shape), "data": b64_f32(as_np(pv))},
        "states": {k: {"shape": list(v.shape), "data": b64_f32(as_np(v))} for k, v in t.items()},
        "metal_arithmetic": "BF16 inputs to every linear layer, float32 pixels, temporal weight "
                            "slices added in float32, float32 elsewhere (metal_arithmetic)",
        "metal_vs_fp32": metal_d,
        "phase2_limits": toy_limits(metal_d),
    }
    os.makedirs(out, exist_ok=True)
    dump(f"{out}/toy-golden.json", golden)
    print(f"toy: {len(sums)} tensors, merger {tuple(t['merger'].shape)}, pixels BF16-exact "
          f"{bf16_exact:.4f}")
    for k, d in metal_d.items():
        print(f"toy metal {k}: rel_rms {d['rel_rms']:.3g}, min cosine {d['min_row_cosine']:.8f}, "
              f"max row rel {d['max_row_rel']:.3g}")


# ------------------------------------------------------------- preprocess ---

def pattern(h: int, w: int) -> np.ndarray:
    """A synthetic RGB image: byte = (7*x + 13*y + 101*c) mod 256."""
    y, x, c = np.meshgrid(np.arange(h), np.arange(w), np.arange(3), indexing="ij")
    return ((7 * x + 13 * y + 101 * c) % 256).astype(np.uint8)


def original_area_branch(h: int, w: int, factor: int = 32) -> tuple[int, int]:
    """smart_resize with the branch chosen from the original area, a
    plausible port error; differs from smart_resize only near the limits."""
    import math
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if h * w > MAX_PIXELS:
        beta = math.sqrt((h * w) / MAX_PIXELS)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif h * w < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb


# (name, height, width, what it exercises, rejected, original-area branch differs)
SYNTHETIC = [
    ("pattern-80x1200", 80, 1200, "half step: 80/32 = 2.5 rounds to even (64)", False, False),
    ("pattern-1200x80", 1200, 80, "the same, portrait", False, False),
    ("pattern-40x8000", 40, 8000, "aspect ratio exactly 200; result 32x8000 has ratio 250", False, False),
    ("pattern-39x8000", 39, 8000, "aspect ratio above 200: rejected", True, False),
    ("pattern-100x100", 100, 100, "below the minimum: scaled up with ceil", False, False),
    ("pattern-255x257", 255, 257, "original area below the minimum, rounded 256x256 at it: "
     "unchanged (the original-area branch gives 256x288)", False, True),
    ("pattern-1000x1500", 1000, 1500, "above the cap: scaled down with floor", False, False),
    ("pattern-1023x1026", 1023, 1026, "original area above the cap, rounded 1024x1024 at it: "
     "unchanged (the original-area branch gives 992x1024)", False, True),
    ("pattern-1024x1024", 1024, 1024, "exactly at the cap: unchanged, so pixel_values are the "
     "pattern normalized and patchified", False, False),
]


SAMPLES = 64


def rgb_samples(hwc: np.ndarray) -> np.ndarray:
    """A 64x64 grid of the resized bytes, all three channels: row
    (2i + 1) * H // 128, column (2j + 1) * W // 128."""
    h, w, _ = hwc.shape
    rows = [(2 * i + 1) * h // (2 * SAMPLES) for i in range(SAMPLES)]
    cols = [(2 * j + 1) * w // (2 * SAMPLES) for j in range(SAMPLES)]
    return hwc[np.ix_(rows, cols)]


def run_processor(name: str, image, source: dict, rejected: bool = False) -> dict:
    proc = processor()
    try:
        out = proc(images=[image], return_tensors="pt")
    except ValueError as e:
        if not rejected:
            raise
        return {**source, "name": name, "error": str(e)}
    if rejected:
        raise SystemExit(f"{name}: expected a rejection")
    pv = out["pixel_values"].numpy()
    t, gh, gw = out["image_grid_thw"][0].tolist()
    chw = unpatchify(pv, gh, gw)
    u8 = np.rint((chw * 0.5 + 0.5) * 255.0)
    assert np.all(np.abs(u8 - (chw * 0.5 + 0.5) * 255.0) < 1e-3), name
    u8 = u8.astype(np.uint8)
    # pixel_values are exactly the fused normalization of the resized bytes,
    # patchified: everything after the resize is bit-exact.
    assert np.array_equal(patchify(normalize(u8)), pv), name
    hwc = u8.transpose(1, 2, 0)
    return {**source, "name": name,
            "resized_hw": [gh * 16, gw * 16], "grid_thw": [t, gh, gw],
            "image_tokens": gh * gw // 4,
            "resized_rgb_sha256": sha_u8(hwc),
            "resized_rgb_samples": base64.b64encode(rgb_samples(hwc).tobytes()).decode(),
            "pixel_values_sha256": sha_f32(pv),
            "patch_means": b64_f32(pv.astype(np.float64).mean(1)),
            "pixel_values_head": [float(v) for v in pv.reshape(-1)[:8]],
            "pixel_values_tail": [float(v) for v in pv.reshape(-1)[-8:]]}


def preprocess(paths: list[str], out: str) -> None:
    cases = []
    for path in paths:
        img, mode, orientation = open_local(path)
        source = {"file": os.path.basename(path), "file_sha256": sha_file(path),
                  "decoded_mode": mode, "exif_orientation": orientation,
                  "decoded_wh": list(img.size)}
        cases.append(run_processor(os.path.basename(path), img, source))
    for name, h, w, what, rejected, branch_differs in SYNTHETIC:
        arr = pattern(h, w)
        source = {"synthetic": "byte = (7*x + 13*y + 101*c) mod 256, (H, W, 3) uint8",
                  "decoded_wh": [w, h], "what": what, "rgb_sha256": sha_u8(arr)}
        case = run_processor(name, arr, source, rejected)
        if not rejected:
            expected = list(smart_resize(h, w, 32, MIN_PIXELS, MAX_PIXELS))
            assert case["resized_hw"] == expected, name
            assert (list(original_area_branch(h, w)) != expected) == branch_differs, name
        cases.append(case)
    by_name = {c["name"]: c for c in cases}
    if "natural-alpha.png" in by_name and "natural-square.png" in by_name:
        assert (by_name["natural-alpha.png"]["pixel_values_sha256"]
                != by_name["natural-square.png"]["pixel_values_sha256"]), "alpha was dropped"
    byte = np.arange(256, dtype=np.uint8)
    literal = (byte.astype(np.float32) / np.float32(255) - np.float32(0.5)) / np.float32(0.5)
    golden = {
        "reference": REFERENCE,
        "processor": "Qwen2VLImageProcessor (torchvision backend), patch 16, temporal 2, "
                     f"merge 2, mean/std 0.5, shortest_edge {MIN_PIXELS}, longest_edge {MAX_PIXELS}",
        "decode": "Pillow, EXIF orientation applied, mode kept; the processor's convert_to_rgb "
                  "composites alpha onto white; no ICC conversion",
        "resize": "torchvision bicubic with antialias on uint8 (decoder- and "
                  "implementation-dependent: compare with a tolerance)",
        "normalize": "float32 (x - 127.5) / 127.5 on the resized bytes (torchvision fuses rescale "
                     "and normalize); (x/255 - 0.5)/0.5 in float32 differs for "
                     f"{int((normalize(byte) != literal).sum())} of 256 bytes. pixel_values equal "
                     "this normalization of the resized bytes, patchified, bit for bit",
        "resized_rgb": "the resized uint8 image recovered from pixel_values, (H, W, 3)",
        "pixel_values": "(tokens*4, 1536) float32 in 2x2-window order, patch (C, T, py, px)",
        "patch_means": "float64 mean of each patch row of pixel_values, as float32 (for locating "
                       "a difference)",
        "resized_rgb_samples": "base64 uint8 (64, 64, 3): the resized bytes at row "
                               "(2i + 1) * H // 128 and column (2j + 1) * W // 128, for comparing "
                               "with a tolerance",
        "cases": cases,
    }
    os.makedirs(out, exist_ok=True)
    dump(f"{out}/preprocess-golden.json", golden)
    for c in cases:
        print(f"preprocess {c['name']}: " + (c["error"] if "error" in c else
              f"{c['decoded_wh']} -> {c['resized_hw']}, {c['image_tokens']} tokens"))


# ---------------------------------------------------------------- prompts ---

# Merged grids (rows, cols) used for the image placeholders. Deltas
# max(H, W) - H*W: 2x3 -> -3, 2x2 -> -2, 16x64 -> -960, 32x32 -> -992,
# 3x1 -> 0. 16x64 and 32x32 have the same token count (1,024).
PROMPT_GRIDS = [(2, 3), (2, 2), (16, 64), (32, 32), (3, 1)]
WEATHER_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city, wind in km/h.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}
ANSWER = "A red square."
# Chunk sizes whose boundaries get rotated-query rows in long cases.
CHUNKS = (256, 512)


def prompt_cases():
    img = {"type": "image"}
    text = lambda t: {"type": "text", "text": t}  # noqa: E731
    first = {"role": "user", "content": [img, text("What is this?")]}
    answer = {"role": "assistant", "content": ANSWER}
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]}
    # (name, messages, tools, image grid indices)
    return [
        ("no-image", [{"role": "user", "content": "Describe a sunset."}], None, []),
        ("image-then-text", [{"role": "user", "content": [img, text("What is in this picture?")]}],
         None, [0]),
        ("text-then-image", [{"role": "user", "content": [text("Look at this:"), img]}], None, [4]),
        ("two-images", [{"role": "user", "content": [text("Compare"), img, text("with"), img,
                                                       text("please.")]}], None, [0, 1]),
        ("follow-up-second-image", [first, answer,
                                    {"role": "user", "content": [text("And this one?"), img]}],
         None, [0, 1]),
        ("follow-up-text-only", [first, answer, {"role": "user", "content": "Why?"}], None, [0]),
        ("image-with-tools", [{"role": "user", "content": [img, text("Weather where this was taken?")]}],
         [WEATHER_TOOL], [0]),
        ("two-images-with-tools", [{"role": "user", "content": [img, text("or"), img,
                                                                 text("which city is warmer?")]}],
         [WEATHER_TOOL], [0, 1]),
        ("tool-call-and-result", [{"role": "user", "content": [img, text("Weather there?")]}, call,
                                  {"role": "tool", "content": "Sunny, 21 C"}], [WEATHER_TOOL], [0]),
        ("same-count-different-grid", [{"role": "user", "content": [img, text("and"), img,
                                                                     text("differ how?")]}],
         None, [2, 3]),
    ]


def continuation_cases():
    """(name, first-turn messages, follow-up user message, grid indices of
    the first turn, grid indices of the follow-up, the prompt case that is
    the full re-render)."""
    img = {"type": "image"}
    text = lambda t: {"type": "text", "text": t}  # noqa: E731
    first = [{"role": "user", "content": [img, text("What is this?")]}]
    return [
        ("continuation-text", first, {"role": "user", "content": "Why?"}, [0], [],
         "follow-up-text-only"),
        ("continuation-image", first, {"role": "user", "content": [text("And this one?"), img]},
         [0], [1], "follow-up-second-image"),
    ]


def rope_index(config, ids: list[int], grids: list[tuple[int, int]]):
    """get_rope_index of Qwen3_5MoeModel for one sequence of image placeholders."""
    fake = types.SimpleNamespace(config=config)
    fake.get_vision_position_ids = types.MethodType(qm.Qwen3_5MoeModel.get_vision_position_ids, fake)
    input_ids = torch.tensor([ids])
    mm = (input_ids == IMAGE_PAD).int()
    grid_thw = torch.tensor([[1, r * 2, c * 2] for r, c in grids]) if grids else None
    pos, delta = qm.Qwen3_5MoeModel.get_rope_index(fake, input_ids, mm, image_grid_thw=grid_thw)
    return pos[:, 0].tolist(), int(delta[0, 0])


def mrope_rows(spans: list[list[int]], n: int) -> list[int]:
    """Rows around every image start and end and every chunk boundary."""
    rows = {0, n - 1}
    for s, e in spans:
        rows |= {s - 1, s, s + 1, e - 1, e, e + 1}
    for c in CHUNKS:
        for b in range(c, n, c):
            rows |= {b - 1, b}
    return sorted(r for r in rows if 0 <= r < n)


def mrope(text_config, positions: list[list[int]], seed: str, rows=None) -> dict:
    rot = qm.Qwen3_5MoeTextRotaryEmbedding(text_config)
    head = text_config.head_dim
    n = len(positions[0])
    q = torch.from_numpy(hashed_tensor(seed, n * head, 0.0, 1.0).reshape(1, 1, n, head))
    pid = torch.tensor(positions)[:, None, :]
    cos, sin = rot(q, pid)
    q_rot, _ = qm.apply_rotary_pos_emb(q, q, cos, sin)
    q_rot = as_np(q_rot[0, 0])
    out = {"head_dim": head, "rotary_dim": int(cos.shape[-1]),
           "mrope_section": text_config.rope_parameters["mrope_section"],
           "rope_theta": text_config.rope_parameters["rope_theta"],
           "q": f"hashed_tensor('{seed}', tokens*head_dim, 0, 1) as (tokens, head_dim)"}
    if rows is not None:
        out["rows"] = rows
        q_rot = q_rot[rows]
    out["q_rotated"] = b64_f32(q_rot)
    return out


class Prompts:
    def __init__(self, tokenizer_dir: str):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
        self.vision_cfg = types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=2))
        self.real = Qwen3_5MoeTextConfig(head_dim=256, rope_parameters={
            "rope_type": "default", "rope_theta": 10_000_000, "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10], "mrope_interleaved": True})
        self.toy = Qwen3_5MoeTextConfig(head_dim=32, rope_parameters={
            "rope_type": "default", "rope_theta": 10_000_000, "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1], "mrope_interleaved": True})

    def render(self, messages, tools, generation=True) -> str:
        return self.tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                            add_generation_prompt=generation,
                                            enable_thinking=False)

    def render_swift_jinja(self, messages, tools) -> str:
        """The rendering with tojson as swift-jinja writes it, which the
        Qwen 3.6 tool path uses today. Simulated by patching the json module
        of Transformers' chat templating; number formatting (1.0 against 1)
        is not simulated, and the cases use no numbers."""
        import transformers.utils.chat_template_utils as ctu
        real_json = ctu.json
        fake = types.ModuleType("json")
        fake.__dict__.update(real_json.__dict__)
        fake.dumps = lambda x, **_: swift_jinja_tojson(x)
        ctu.json = fake
        try:
            return self.render(messages, tools)
        finally:
            ctu.json = real_json

    def ids(self, text: str, grids) -> list[int]:
        """Expands each <|image_pad|> to its grid's token count, tokenizes."""
        expanded, rest = "", text
        for r, c in grids:
            head, rest = rest.split("<|image_pad|>", 1)
            expanded += head + "<|image_pad|>" * (r * c)
        assert "<|image_pad|>" not in rest
        ids = self.tok(expanded + rest, add_special_tokens=False)["input_ids"]
        assert ids.count(IMAGE_PAD) == sum(r * c for r, c in grids)
        return ids

    @staticmethod
    def spans(ids: list[int]) -> list[list[int]]:
        out, i = [], 0
        while i < len(ids):
            if ids[i] == IMAGE_PAD:
                j = i
                while j < len(ids) and ids[j] == IMAGE_PAD:
                    j += 1
                assert i > 0 and ids[i - 1] == VISION_START and j < len(ids) and ids[j] == VISION_END
                out.append([i, j])
                i = j
            else:
                i += 1
        return out

    def sequence(self, ids, grids) -> dict:
        positions, delta = rope_index(self.vision_cfg, ids, grids)
        return {"token_ids": ids, "image_spans": self.spans(ids),
                "positions_thw": positions, "delta": delta}

    def continuation(self, first, follow, g1, g2) -> dict:
        """The KV the runtime keeps after the first turn, followed by the
        continuation of a follow-up.

        The KV holds the generation prompt as it was prefilled and the
        generated answer, each tokenized on its own. The sampled <|im_end|>
        stops generation before it is fed back, so it is not in the KV; the
        continuation starts with it (GFTokenizer.encodeTextContinuation:
        [endOfTurnID] + ...), then the rest of the full re-render."""
        gen = self.render(first, None)
        answer_ids = self.ids(ANSWER, [])
        kv = self.ids(gen, g1) + answer_ids
        rerender = self.render(first + [{"role": "assistant", "content": ANSWER}, follow], None)
        marker = ANSWER + "<|im_end|>"
        assert rerender.count(marker) == 1
        suffix = rerender.split(marker, 1)[1]
        continuation = [IM_END] + self.ids(suffix, g2)
        seq = self.sequence(kv + continuation, g1 + g2)
        # The positions of the KV part do not depend on what follows.
        alone, _ = rope_index(self.vision_cfg, kv, g1)
        assert [a[:len(kv)] for a in seq["positions_thw"]] == alone
        rerender_ids = self.ids(rerender, g1 + g2)
        # The continuation is the tail of the full re-render, token for token.
        assert rerender_ids[-len(continuation):] == continuation
        first_diff = next(i for i, (a, b) in enumerate(zip(kv, rerender_ids)) if a != b)
        return {"first_messages_json": ordered_json(first), "answer": ANSWER,
                "answer_token_ids": answer_ids, "follow_up_json": ordered_json(follow),
                "image_grids_merged": [list(g) for g in g1 + g2],
                "generation_prompt": gen, "continuation_text": "<|im_end|>" + suffix,
                "kv_tokens": len(kv), **seq,
                "rerender": rerender, "rerender_token_ids": rerender_ids,
                "rerender_first_difference": first_diff}

    def with_mrope(self, case: dict, seed: str, rows=None) -> None:
        case["mrope_real"] = mrope(self.real, case["positions_thw"], f"q_{seed}_real", rows)
        case["mrope_toy"] = mrope(self.toy, case["positions_thw"], f"q_{seed}_toy", rows)


def prompts(tokenizer_dir: str, out: str) -> None:
    pr = Prompts(tokenizer_dir)
    cases, mrope_cases = [], []
    for name, messages, tools, image_order in prompt_cases():
        rendered = pr.render(messages, tools)
        grids = [PROMPT_GRIDS[i] for i in image_order]
        case = {"name": name, "messages_json": ordered_json(messages),
                "tools_json": ordered_json(tools), "rendered": rendered,
                "image_grids_merged": [list(g) for g in grids],
                **pr.sequence(pr.ids(rendered, grids), grids)}
        if tools:
            swift = pr.render_swift_jinja(messages, tools)
            case["swift_jinja_tojson"] = {"rendered": swift, **pr.sequence(pr.ids(swift, grids), grids)}
        if name in ("two-images", "follow-up-second-image"):
            pr.with_mrope(case, name)
            mrope_cases.append(name)
        if name == "same-count-different-grid":
            pr.with_mrope(case, name, mrope_rows(case["image_spans"], len(case["token_ids"])))
            mrope_cases.append(name)
        cases.append(case)
    continuations = []
    by_name = {c["name"]: c for c in cases}
    for name, first, follow, first_order, follow_order, full_case in continuation_cases():
        g1 = [PROMPT_GRIDS[i] for i in first_order]
        g2 = [PROMPT_GRIDS[i] for i in follow_order]
        case = {"name": name, "rerender_case": full_case, **pr.continuation(first, follow, g1, g2)}
        # The full re-render is the ordinary follow-up case.
        assert case["rerender_token_ids"] == by_name[full_case]["token_ids"], name
        if g2:
            pr.with_mrope(case, name)
            mrope_cases.append(name)
        continuations.append(case)
    turn = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is this?"}]}]
    gen = pr.render(turn, None)
    hist = pr.render(turn + [{"role": "assistant", "content": ANSWER},
                             {"role": "user", "content": "Why?"}], None)
    golden = {
        "reference": REFERENCE,
        "template": "chat_template.jinja of the installed tokenizer, enable_thinking=False",
        "template_sha256": sha_file(f"{tokenizer_dir}/chat_template.jinja"),
        "tokenizer_sha256": sha_file(f"{tokenizer_dir}/tokenizer.json"),
        "image_token_ids": {"vision_start": VISION_START, "image_pad": IMAGE_PAD,
                            "vision_end": VISION_END, "im_end": IM_END},
        "messages": "messages_json and tools_json are JSON text in the order the template "
                    "saw; tojson in the template keeps member order, so parse them with "
                    "order kept",
        "swift_jinja_tojson": "for cases with tools, the rendering with tojson as swift-jinja "
                              "writes it (sorted keys, compact, non-ASCII escaped, / as \\/); "
                              "simulated in Python, not run in Swift; numbers not covered",
        "positions": "get_rope_index of Qwen3_5MoeModel: (3, tokens) as [t, h, w]; "
                     "delta = max position + 1 - tokens",
        "mrope": "rows, if present, lists the rows of q_rotated (image starts and ends and "
                 f"chunk boundaries for chunks of {list(CHUNKS)}); otherwise every row",
        "mrope_cases": mrope_cases,
        "continuations": "token_ids[:kv_tokens] is the KV the runtime keeps after the first "
                         "turn (generation prompt and answer, each tokenized on its own; the "
                         "sampled <|im_end|> is not fed back); token_ids[kv_tokens:] is the "
                         "continuation: <|im_end|>, then the rest of the full re-render after "
                         "the answer. Positions over the whole sequence",
        "cases": cases,
        "continuation_cases": continuations,
        "history_check": {"generation_prompt": gen, "next_prompt": hist,
                          "next_is_text_prefix_extension": hist.startswith(gen)},
    }
    os.makedirs(out, exist_ok=True)
    path = f"{out}/prompts-golden.json"
    dump(path, golden)
    # The stored messages and tools must render the same tokens again.
    stored = json.load(open(path))
    for c in stored["cases"]:
        again = pr.render(json.loads(c["messages_json"]), json.loads(c["tools_json"]))
        grids = [tuple(g) for g in c["image_grids_merged"]]
        if again != c["rendered"] or pr.ids(again, grids) != c["token_ids"]:
            raise SystemExit(f"{c['name']}: stored messages do not render the same tokens")
    for c in stored["continuation_cases"]:
        grids = [tuple(g) for g in c["image_grids_merged"]]
        n1 = sum(1 for m in json.loads(c["first_messages_json"]) for p in
                 (m["content"] if isinstance(m["content"], list) else []) if p["type"] == "image")
        again = pr.continuation(json.loads(c["first_messages_json"]), json.loads(c["follow_up_json"]),
                                grids[:n1], grids[n1:])
        if any(again[k] != c[k] for k in again):
            raise SystemExit(f"{c['name']}: stored messages do not rebuild the continuation")
    for c in cases:
        extra = (f", swift-jinja {len(c['swift_jinja_tojson']['token_ids'])} tokens"
                 if "swift_jinja_tojson" in c else "")
        print(f"prompts {c['name']}: {len(c['token_ids'])} tokens, spans {c['image_spans']}, "
              f"delta {c['delta']}{extra}")
    for c in continuations:
        print(f"prompts {c['name']}: KV {c['kv_tokens']} + continuation "
              f"{len(c['token_ids']) - c['kv_tokens']} tokens, spans {c['image_spans']}, "
              f"delta {c['delta']}, re-render differs from token {c['rerender_first_difference']}")
    print(f"history keeps the generation prompt as a prefix: {hist.startswith(gen)}")


# ------------------------------------------------------------------ tower ---

# (name, top, left, height, width) in the 1280x800 image.
TOWER_CROPS = [("224x224", 288, 528, 224, 224),
               ("640x480", 160, 320, 480, 640),
               ("1280x800", 0, 0, 800, 1280)]
TOWER_STATES = ["patch_embed", "position", "block_0", "block_13", "block_26", "merger"]
TOWER_VARIANTS = ["bf16", "metal", "metal_fold_bf16"]


def tensor_manifest(digests: dict) -> str:
    return hashlib.sha256(json.dumps(digests, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_effective(model) -> None:
    """The parameters Transformers derives from the config, as the Metal
    encoder assumes them: axial RoPE theta 10,000 over 18 frequencies,
    attention scale 1/sqrt(72), LayerNorm eps 1e-6, bilinear interpolation
    with align_corners."""
    hd = model.config.hidden_size // model.config.num_heads
    inv = 10000.0 ** (-torch.arange(0, hd // 2, 2, dtype=torch.float64) / (hd // 2))
    rot = model.rotary_pos_emb
    if not torch.allclose(rot.inv_freq.double(), inv, rtol=1e-6, atol=0) \
            or getattr(rot, "attention_scaling", 1.0) != 1.0:
        raise SystemExit("vision RoPE differs from theta 10000")
    if any(abs(b.attn.scaling - hd ** -0.5) > 1e-12 for b in model.blocks):
        raise SystemExit("attention scale differs from 1/sqrt(head_dim)")
    if any(m.eps != 1e-6 for m in model.modules() if isinstance(m, torch.nn.LayerNorm)):
        raise SystemExit("LayerNorm eps differs from 1e-6")
    if model.interpolation_mode != "bilinear" or model.interpolation_align_corners is not True:
        raise SystemExit("position interpolation differs from bilinear, align_corners")


def verify_source(src_dir: str) -> dict:
    """Checks the fetched tensors before any model is allocated: revision,
    tensor names, dtypes and shapes against source.json; the data digest and
    the per-tensor manifest computed from the file against the pinned
    values; the vision_config key by key."""
    rec = json.load(open(f"{src_dir}/source.json"))
    if rec["repo"] != REPO or rec["revision"] != REVISION:
        raise SystemExit(f"source is {rec['repo']}@{rec['revision']}, expected {REPO}@{REVISION}")
    path = f"{src_dir}/vision_tower.safetensors"
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        digest, size = hashlib.sha256(), 0
        while chunk := f.read(1 << 24):
            digest.update(chunk)
            size += len(chunk)
        per_tensor = {}
        for k, v in header.items():
            if k != "__metadata__":
                a, b = v["data_offsets"]
                f.seek(base + a)
                per_tensor[k] = hashlib.sha256(f.read(b - a)).hexdigest()
    names = sorted(k for k in header if k != "__metadata__")
    if len(names) != TOWER_TENSORS or any(not k.startswith("vision_tower.") for k in names):
        raise SystemExit("unexpected tensor names")
    for k in names:
        if {"dtype": header[k]["dtype"], "shape": header[k]["shape"]} != rec["tensors"][k] \
                or header[k]["dtype"] != "BF16":
            raise SystemExit(f"{k}: dtype or shape differs from source.json")
    if size != rec["tensor_bytes"] or digest.hexdigest() != rec["data_sha256"] \
            or digest.hexdigest() != TOWER_DATA_SHA256:
        raise SystemExit("tensor data differs from source.json or the pinned digest")
    if tensor_manifest(per_tensor) != TOWER_MANIFEST_SHA256:
        raise SystemExit("tensor names and data do not pair as pinned")
    if "tensor_sha256" in rec and rec["tensor_sha256"] != per_tensor:
        raise SystemExit("per-tensor digests differ from source.json")
    cfg = json.load(open(f"{src_dir}/config.json"))["vision_config"]
    if cfg != EXPECTED_VISION:
        raise SystemExit(f"vision_config differs: {cfg}")
    return {"repo": REPO, "revision": REVISION, "data_sha256": digest.hexdigest(),
            "tensor_manifest_sha256": TOWER_MANIFEST_SHA256,
            "shard_header_sha256": rec["shard_header_sha256"],
            "config_sha256": sha_file(f"{src_dir}/config.json")}


def load_tower(src_dir: str, dtype: torch.dtype):
    from safetensors.torch import load_file
    cfg = json.load(open(f"{src_dir}/config.json"))["vision_config"]
    model = vision_model(Qwen3_5MoeVisionConfig(**cfg))
    check_effective(model)
    raw = load_file(f"{src_dir}/vision_tower.safetensors")
    state = {}
    for k, v in raw.items():
        assert v.dtype == torch.bfloat16 and k.startswith("vision_tower."), k
        name = k[len("vision_tower."):]
        t = v.to(torch.float32)
        if name == "patch_embed.proj.weight":
            t = t.permute(0, 4, 1, 2, 3).contiguous()
        state[name] = t
    model.load_state_dict(state, strict=True)
    return model.to(dtype)


def tower(src_dir: str, image_path: str, out: str) -> None:
    from PIL import Image
    from safetensors.numpy import save_file
    source = verify_source(src_dir)
    # The real tower is too large for one thread; its states stay under
    # scratch/ and only feed the tolerance report.
    torch.set_num_threads(os.cpu_count() or 1)
    models = {"fp32": load_tower(src_dir, torch.float32),
              "bf16": load_tower(src_dir, torch.bfloat16)}
    for name, fold in (("metal", "fp32"), ("metal_fold_bf16", "bf16")):
        models[name] = load_tower(src_dir, torch.float32)
        metal_arithmetic(models[name], fold)
    folded = models["fp32"].patch_embed.proj.weight.detach().sum(2)
    fold_changed = float((folded.to(torch.bfloat16).to(torch.float32) != folded).float().mean())
    img, _, _ = open_local(image_path)
    full = np.array(img.convert("RGB"))
    proc = processor()
    os.makedirs(out, exist_ok=True)
    report = {"reference": REFERENCE, "image": os.path.basename(image_path),
              "image_sha256": sha_file(image_path), "source": source,
              "folded_weights_changed_by_bf16": fold_changed,
              "variants": {
                  "bf16": "PyTorch with the model in BF16 (pixels rounded to BF16)",
                  "metal": "BF16 inputs to every linear layer, float32 pixels, temporal weight "
                           "slices added in float32, float32 elsewhere",
                  "metal_fold_bf16": "as metal, the added weight slices rounded to BF16"},
              "crops": []}
    for name, top, left, h, w in TOWER_CROPS:
        rgb = np.ascontiguousarray(full[top:top + h, left:left + w])
        assert rgb.shape == (h, w, 3)
        Image.fromarray(rgb).save(f"{out}/tower-{name}.png")
        o = proc(images=[rgb], return_tensors="pt")
        pv, grid = o["pixel_values"], o["image_grid_thw"]
        traces = {}
        for variant, model in models.items():
            x = pv.to(torch.bfloat16) if variant == "bf16" else pv
            with torch.no_grad():
                traces[variant] = trace(model, x, grid)
            check_trace(model, x, grid, traces[variant])
        tensors = {"pixel_values": as_np(pv), "grid_thw": grid.numpy().astype(np.int32)}
        for variant, t in traces.items():
            for key in TOWER_STATES:
                tensors[f"{variant}.{key}"] = as_np(t[key])
        save_file(tensors, f"{out}/tower-{name}.safetensors")
        tokens = int(grid[0, 1] * grid[0, 2] // 4)
        crop = {"name": name, "box_top_left_hw": [top, left, h, w], "grid_thw": grid[0].tolist(),
                "tokens": tokens, "pixels_sha256": sha_f32(as_np(pv))}
        for variant in TOWER_VARIANTS:
            crop[f"{variant}_vs_fp32"] = {k: distance(as_np(traces[variant][k]), as_np(traces["fp32"][k]))
                                          for k in TOWER_STATES}
            mg = crop[f"{variant}_vs_fp32"]["merger"]
            print(f"tower {name} {variant}: {tokens} tokens, merger rel_rms {mg['rel_rms']:.4g}, "
                  f"min cosine {mg['min_row_cosine']:.6f}, max row rel {mg['max_row_rel']:.4g}",
                  flush=True)
        report["crops"].append(crop)
        del traces
    dump(f"{out}/tower-report.json", report)
    print(f"folded weights changed by BF16 rounding: {fold_changed:.4f}")


# ------------------------------------------------------------------- main ---

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    command, rest = sys.argv[1], sys.argv[2:]
    if command == "toy":
        toy(*rest)
    elif command == "preprocess":
        preprocess(rest[:-1], rest[-1])
    elif command == "prompts":
        prompts(*rest)
    elif command == "tower":
        tower(*rest)
    else:
        raise SystemExit(__doc__)
