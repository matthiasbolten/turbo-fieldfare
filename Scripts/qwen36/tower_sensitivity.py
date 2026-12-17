"""Which BF16 inputs make the Qwen 3.6 tower's merger deviate most?

  python -I Scripts/qwen36/tower_sensitivity.py [crop ...]

Run after vision_reference.py tower. For each crop (default: all three),
rounds the inputs of the patch embedding and of all linear layers to BF16
except one group, which keeps float32 inputs, and compares the merger with
the float32 reference. This measures how much each single exemption helps
while the rest stays rounded, not an additive share of the error. Writes
sensitivity.json beside the tower results.
"""
import json
import os
import sys

import numpy as np
import torch
from safetensors.numpy import load_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vision_reference as vr  # noqa: E402

torch.set_num_threads(os.cpu_count() or 1)
SRC = "scratch/qwen36-vision-src"
REF = "scratch/qwen36-vision-ref"
GROUPS = {
    "none_fp32": lambda n: False,
    "patch_embed": lambda n: n.startswith("patch_embed"),
    "qkv": lambda n: n.endswith("attn.qkv"),
    "attn_proj": lambda n: n.endswith("attn.proj"),
    "fc1": lambda n: n.endswith("mlp.linear_fc1"),
    "fc2": lambda n: n.endswith("mlp.linear_fc2"),
    "merger": lambda n: n.startswith("merger."),
}


def model_with(keep):
    m = vr.load_tower(SRC, torch.float32)

    def round_input(_module, args):
        return (args[0].to(torch.bfloat16).to(torch.float32),) + tuple(args[1:])
    for name, module in m.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv3d)) and not keep(name):
            module.register_forward_pre_hook(round_input)
    return m


def main():
    # The same source as the float32 reference, checked before any model.
    source = vr.verify_source(SRC)
    tower_report = json.load(open(f"{REF}/tower-report.json"))
    recorded = tower_report["source"]
    # Reports from before the manifest pin carry no manifest hash; their
    # data hash still binds them to the same bytes.
    keys = ["repo", "revision", "data_sha256", "config_sha256", "shard_header_sha256"]
    if "tensor_manifest_sha256" in recorded:
        keys.append("tensor_manifest_sha256")
    for k in keys:
        if recorded.get(k) != source.get(k):
            raise SystemExit(f"the tower reference was computed from another source ({k})")
    recorded_crops = {c["name"]: c for c in tower_report["crops"]}
    crops = sys.argv[1:] or [c[0] for c in vr.TOWER_CROPS]
    report = {"reference": vr.REFERENCE, "source": source,
              "source_checked_against_tower_report": keys, "metric": "merger against fp32.merger",
              "crops": {}}
    for crop in crops:
        report["crops"][crop] = {}
        ref = load_file(f"{REF}/tower-{crop}.safetensors")
        pv = torch.from_numpy(ref["pixel_values"])
        grid = torch.from_numpy(ref["grid_thw"].astype(np.int64))
        # The crop file must be the one the report describes.
        if vr.sha_f32(ref["pixel_values"]) != recorded_crops[crop]["pixels_sha256"] \
                or grid[0].tolist() != recorded_crops[crop]["grid_thw"]:
            raise SystemExit(f"{crop}: the saved crop differs from tower-report.json")
        for group, keep in GROUPS.items():
            m = model_with(keep)
            with torch.no_grad():
                t = vr.trace(m, pv, grid)
            d = vr.distance(vr.as_np(t["merger"]), ref["fp32.merger"])
            report["crops"][crop][group] = d
            print(f"{crop} keep {group:12s}: rms {d['rel_rms']:.4f} cos {d['min_row_cosine']:.5f} "
                  f"row {d['max_row_rel']:.4f}", flush=True)
    vr.dump(f"{REF}/sensitivity.json", report)


if __name__ == "__main__":
    main()
