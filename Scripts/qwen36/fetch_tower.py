"""Fetch only the vision tower tensors of the pinned Qwen 3.6 checkpoint.

Reads the safetensors header of shard 1 by range request, downloads the byte
range that holds every `vision_tower.*` tensor, and writes them as one
standalone safetensors file plus a JSON record of the source. Standard
library only. The tower tensors sit between text tensors in the shard, so
only runs of adjacent tower tensors are fetched, never foreign bytes.

  python3 -I Scripts/qwen36/fetch_tower.py scratch/qwen36-vision-src
  cp scratch/qwen36.gturbo/tokenizer/config.json scratch/qwen36-vision-src/

Writes vision_tower.safetensors (the tensors in file order, so the data
section hashes to `data_sha256`) and source.json (repository, revision,
shard header hash, source ranges, per-tensor dtype and shape). The
config.json of the installed text model is the pinned revision's;
vision_reference.py tower checks all three before it allocates a model.
"""
import hashlib
import json
import math
import os
import re
import struct
import sys
import urllib.request

REPO = "mlx-community/Qwen3.6-35B-A3B-4bit"
REV = "38740b847e4cb78f352aba30aa41c76e08e6eb46"
SHARD = "model-00001-of-00004.safetensors"
URL = f"https://huggingface.co/{REPO}/resolve/{REV}/{SHARD}"
UA = {"User-Agent": "turbofieldfare-reference/0.1"}
# The values the Phase 0 fetch produced (docs/QWEN36_VISION_PLAN.md).
SHARD_HEADER_SHA256 = "c77fc19d9726541f2a3db9248e7b2d2f16ec22051d061799f973a1aacffb085c"
DATA_SHA256 = "21dc9c0796ac7add66b60383db34ba9b105c1fa9b5c3b1af0ee742471bf9fe8b"
TOWER_TENSORS = 333


TOTAL = []                                     # the file size, once a response has named it


def get_range(start: int, end_inclusive: int) -> bytes:
    req = urllib.request.Request(URL, headers={**UA, "Range": f"bytes={start}-{end_inclusive}"})
    want = end_inclusive - start + 1
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206:
            raise SystemExit(f"expected 206, got {r.status}")
        m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", r.headers.get("Content-Range", ""))
        if not m or int(m[1]) != start or int(m[2]) != end_inclusive:
            raise SystemExit(f"Content-Range {r.headers.get('Content-Range')!r} for {start}-{end_inclusive}")
        if m[3] != "*":
            # The file must hold the range and keep its size across requests.
            if int(m[3]) <= end_inclusive or TOTAL and int(m[3]) != TOTAL[0]:
                raise SystemExit(f"Content-Range {r.headers.get('Content-Range')!r}: wrong file size")
            TOTAL[:] = [int(m[3])]
        data = r.read(want + 1)
    if len(data) != want:
        raise SystemExit(f"read {len(data)} bytes, expected {want}")
    return data


def main(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    n = struct.unpack("<Q", get_range(0, 7))[0]
    if n > 64 << 20:
        raise SystemExit(f"header too large: {n}")
    raw = get_range(8, 8 + n - 1)
    if hashlib.sha256(raw).hexdigest() != SHARD_HEADER_SHA256:
        raise SystemExit("shard header differs from the pinned one")
    header = json.loads(raw)
    base = 8 + n
    tower = {k: v for k, v in header.items() if k.startswith("vision_tower.")}
    # Check the plan before any payload request: count, dtype, sizes, no
    # overlap with each other.
    if len(tower) != TOWER_TENSORS:
        raise SystemExit(f"{len(tower)} tower tensors, expected {TOWER_TENSORS}")
    end = -1
    for name in sorted(tower, key=lambda k: tower[k]["data_offsets"][0]):
        a, b = tower[name]["data_offsets"]
        if tower[name]["dtype"] != "BF16" or b - a != 2 * math.prod(tower[name]["shape"]) or a < end:
            raise SystemExit(f"{name}: unexpected dtype, size or overlap")
        end = b
    lo = min(v["data_offsets"][0] for v in tower.values())
    hi = max(v["data_offsets"][1] for v in tower.values())
    span = sum(v["data_offsets"][1] - v["data_offsets"][0] for v in tower.values())
    others = [k for k, v in header.items() if k != "__metadata__" and k not in tower
              and v["data_offsets"][0] < hi and v["data_offsets"][1] > lo]
    print(f"{len(tower)} tensors, range {lo}..{hi} ({(hi - lo) / 2**20:.1f} MiB), "
          f"tensor bytes {span}, interleaved others {len(others)}")
    # Runs of tower tensors that are adjacent in the file, so no foreign
    # bytes are downloaded.
    ordered = sorted(tower, key=lambda k: tower[k]["data_offsets"][0])
    runs = []
    for name in ordered:
        a, b = tower[name]["data_offsets"]
        if runs and runs[-1][1] == a:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    print(f"{len(runs)} runs")
    data = {}
    digest = hashlib.sha256()
    tensor_sha = {}
    for i, (a, b) in enumerate(runs):
        chunk = get_range(base + a, base + b - 1)
        digest.update(chunk)
        data[a] = chunk
        if i % 20 == 0:
            print(f"run {i + 1}/{len(runs)}", flush=True)
    if digest.hexdigest() != DATA_SHA256:
        raise SystemExit("tower data differs from the pinned digest")
    new_header = {}
    parts = []
    cursor = 0
    run_starts = sorted(data)
    for name in ordered:
        a, b = tower[name]["data_offsets"]
        start = max(s for s in run_starts if s <= a)
        chunk = data[start][a - start:b - start]
        assert len(chunk) == b - a
        tensor_sha[name] = hashlib.sha256(chunk).hexdigest()
        new_header[name] = {"dtype": tower[name]["dtype"], "shape": tower[name]["shape"],
                            "data_offsets": [cursor, cursor + len(chunk)]}
        parts.append(chunk)
        cursor += len(chunk)
    hb = json.dumps(new_header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(f"{out_dir}/vision_tower.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for p in parts:
            f.write(p)
    record = {
        "repo": REPO, "revision": REV, "shard": SHARD,
        "shard_header_sha256": hashlib.sha256(raw).hexdigest(),
        "shard_header_bytes": n,
        "source_runs": [[base + a, base + b] for a, b in runs],
        "tensor_count": len(tower),
        "tensor_bytes": span,
        "data_sha256": digest.hexdigest(),
        "dtypes": sorted({v["dtype"] for v in tower.values()}),
        "tensors": {k: {"dtype": v["dtype"], "shape": v["shape"]}
                    for k, v in sorted(tower.items())},
        "tensor_sha256": dict(sorted(tensor_sha.items())),
    }
    with open(f"{out_dir}/source.json", "w") as f:
        json.dump(record, f, indent=1, sort_keys=True)
        f.write("\n")
    print("dtypes", record["dtypes"], "data sha256", record["data_sha256"][:16])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
