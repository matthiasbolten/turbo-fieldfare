"""Reference states of the real Qwen4 vision tower, from the tower of HF
Transformers 5.24.1 (models/qwen4_exp) on PyTorch, CPU, float32.

Usage (from the repository root, with scratch/qwen36-ref-venv and python -I):

  python -I Scripts/qwen4/vision_reference.py <src_dir> <image> <out_dir>

`src_dir` is the output of Scripts/qwen4/fetch_tower.py. Two crops of the
image run in float32 and in the planned Metal arithmetic (see
Scripts/qwen36/vision_reference.py, whose helpers this uses). Writes
tower-<crop>.safetensors and tower-report.json for QwenVisionRealTowerTests;
stays under scratch/. Run with no other model process.

The checkpoint stores patch_embed.proj.weight as a linear layer (O, 1536).
`patch_order` reads its element order from the weight itself: filters are
smooth in y and x and nearly equal in both frames, so the right order of the
four axes stands out. It must be the PyTorch Conv3d's (C, T, y, x).
"""
import hashlib
import importlib.util
import itertools
import json
import os
import sys

import numpy as np
import torch

spec = importlib.util.spec_from_file_location(
    "qwen36_vision_reference",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qwen36", "vision_reference.py"))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig  # noqa: E402
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel  # noqa: E402

REPO = "mlx-community/Qwen4-35B-A3B-4bit"
REVISION = "8f55c0174eea7d6ee46ccaefdc1b59b219800209"
# SHA-256 of the tensor data in file order, as fetch_tower.py pins it.
DATA_SHA256 = "47f867f2a556848a53dac895e3cb0ca065992c02367a0f52393f63b064d652de"
PREFIX = "model.vision_tower."
CROPS = base.TOWER_CROPS[:2]


def patch_order(weight: torch.Tensor) -> str:
    size = {"C": 3, "T": 2, "y": 16, "x": 16}

    def corr(a, b):
        return float((a * b).sum() / (a.norm() * b.norm()))

    def score(order):
        w = weight.reshape(-1, *[size[a] for a in order])
        w = w.permute(0, *[1 + order.index(a) for a in "CTyx"])
        return (corr(w[:, :, 0], w[:, :, 1]) + corr(w[..., 1:, :], w[..., :-1, :])
                + corr(w[..., 1:], w[..., :-1])) / 3
    # y and x cannot be told apart by smoothness; the merger comparison with
    # an upright photo and the Qwen 3.6 weight (cosine 0.98) settle that.
    scores = {"".join(o): score("".join(o)) for o in itertools.permutations("CTyx")
              if o.index("y") < o.index("x")}
    best, second = sorted(scores, key=scores.get, reverse=True)[:2]
    print(f"patch weight order {best}: {scores[best]:.3f}, next {second}: {scores[second]:.3f}")
    if scores[best] - scores[second] < 0.05:
        raise SystemExit("the patch weight's element order is not clear")
    return best


def load(src: str):
    from safetensors.torch import load_file
    record = json.load(open(f"{src}/source.json"))
    if (record["repo"], record["revision"], record["data_sha256"]) != (REPO, REVISION, DATA_SHA256):
        raise SystemExit("source.json does not name the pinned tower")
    path = f"{src}/vision_tower.safetensors"
    with open(path, "rb") as f:
        f.seek(8 + int.from_bytes(f.read(8), "little"))
        digest = hashlib.sha256()
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    if digest.hexdigest() != DATA_SHA256:
        raise SystemExit("tensor data differs from the pinned digest")
    config = json.load(open(f"{src}/config.json"))["vision_config"]
    if config != {**base.EXPECTED_VISION, "model_type": "qwen4_moe_vision"}:
        raise SystemExit(f"vision_config differs: {config}")
    del config["model_type"]
    state = {}
    for name, value in load_file(path).items():
        assert value.dtype == torch.bfloat16 and name.startswith(PREFIX), name
        state[name[len(PREFIX):]] = value.to(torch.float32)
    patch = state["patch_embed.proj.weight"]
    if patch.shape != (1152, 1536) or patch_order(patch) != "CTyx":
        raise SystemExit("the patch embedding is not a flattened (C, T, y, x) convolution")
    state["patch_embed.proj.weight"] = patch.reshape(1152, 3, 2, 16, 16)

    def model():
        cfg = Qwen4ExpVisionConfig(**config)
        cfg._attn_implementation = "eager"
        m = Qwen4ExpVisionModel(cfg).eval()
        base.check_effective(m)
        m.load_state_dict(state, strict=True)
        return m.to(torch.float32)
    return model


def main(src: str, image: str, out: str) -> None:
    from safetensors.numpy import save_file
    torch.set_num_threads(os.cpu_count() or 1)
    make = load(src)
    models = {"fp32": make(), "metal": make()}
    base.metal_arithmetic(models["metal"], "fp32")
    full = np.array(base.open_local(image)[0].convert("RGB"))
    processor = base.processor()
    os.makedirs(out, exist_ok=True)
    report = {"reference": base.REFERENCE, "image_sha256": base.sha_file(image),
              "repo": REPO, "revision": REVISION, "data_sha256": DATA_SHA256, "crops": []}
    for name, top, left, h, w in CROPS:
        rgb = np.ascontiguousarray(full[top:top + h, left:left + w])
        o = processor(images=[rgb], return_tensors="pt")
        pixels, grid = o["pixel_values"], o["image_grid_thw"]
        tensors = {"pixel_values": base.as_np(pixels), "grid_thw": grid.numpy().astype(np.int32)}
        traces = {}
        for variant, model in models.items():
            with torch.no_grad():
                traces[variant] = base.trace(model, pixels, grid)
            base.check_trace(model, pixels, grid, traces[variant])
            for key in base.TOWER_STATES:
                tensors[f"{variant}.{key}"] = base.as_np(traces[variant][key])
        save_file(tensors, f"{out}/tower-{name}.safetensors")
        d = {k: base.distance(tensors[f"metal.{k}"], tensors[f"fp32.{k}"]) for k in base.TOWER_STATES}
        report["crops"].append({"name": name, "grid_thw": grid[0].tolist(), "metal_vs_fp32": d})
        print(name, {k: round(v, 5) for k, v in d["merger"].items()}, flush=True)
    base.dump(f"{out}/tower-report.json", report)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
