"""Fetch only the vision tower tensors of the pinned Qwen4 checkpoint.

Reads the safetensors header of every shard by range request, downloads the
byte runs that hold the `model.vision_tower.*` tensors (never foreign bytes,
six requests at a time) and writes them as one standalone safetensors file
plus a JSON record of the source. Standard library only.

  python3 -I Scripts/qwen4/fetch_tower.py scratch/qwen4-vision-src

Writes config.json and preprocessor_config.json of the revision,
vision_tower.safetensors (tensors sorted by name, so the data section hashes
to `data_sha256`) and source.json. Everything is checked against the pinned
hashes below before the tower file is written.
"""
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = "mlx-community/Qwen4-35B-A3B-4bit"
REV = "8f55c0174eea7d6ee46ccaefdc1b59b219800209"
INDEX_SHA256 = "4bad7e8963ea62c61c6ac3d0d09c8368fbdb61a73e12d995fb76a29ae6b5712d"
SIDECARS = {
    "config.json": "437067504388d4462cf21df0ca2f9efea7109512146956791e0e3feeab4f50db",
    "preprocessor_config.json": "d97bcdfe0b0a01e46f7c4e6d550d4595983fac843aefbcab943c6aab927a590c",
}
PREFIX = "model.vision_tower."
TOWER_TENSORS = 333
TOWER_BYTES = 893_142_496
# SHA-256 of the tensor bytes in name order.
DATA_SHA256 = "47f867f2a556848a53dac895e3cb0ca065992c02367a0f52393f63b064d652de"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"
UA = {"User-Agent": "turbofieldfare-reference/0.1", "Accept-Encoding": "identity"}
PIECE = 32 << 20


def get(name: str, start=None, end_inclusive=None) -> bytes:
    ranged = start is not None
    headers = {**UA, "Range": f"bytes={start}-{end_inclusive}"} if ranged else UA
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE + name, headers=headers), timeout=60) as r:
                if not ranged:
                    return r.read(64 << 20)
                found = r.headers.get("Content-Range", "")
                if r.status != 206 or not re.fullmatch(rf"bytes {start}-{end_inclusive}/\d+", found):
                    raise SystemExit(f"{name}: status {r.status}, Content-Range {found!r}")
                data = r.read(end_inclusive - start + 2)
            if len(data) == end_inclusive - start + 1:
                return data
        except OSError:
            if attempt == 3:
                raise
        time.sleep(1 + attempt)
    raise SystemExit(f"{name}: short read at {start}")


def pinned(name: str, sha: str) -> bytes:
    data = get(name)
    if hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit(f"{name} differs from the pinned one")
    return data


def main(out: str) -> None:
    os.makedirs(out, exist_ok=True)
    index = json.loads(pinned("model.safetensors.index.json", INDEX_SHA256))
    sidecars = {name: pinned(name, sha) for name, sha in SIDECARS.items()}
    names = sorted(k for k in index["weight_map"] if k.startswith(PREFIX))
    shards = sorted({index["weight_map"][k] for k in names})
    tower = {}
    for shard in shards:
        n = struct.unpack("<Q", get(shard, 0, 7))[0]
        if n > 64 << 20:
            raise SystemExit(f"{shard}: header too large")
        for name, v in json.loads(get(shard, 8, 7 + n)).items():
            if name.startswith(PREFIX):
                a, b = v["data_offsets"]
                if v["dtype"] != "BF16" or b - a != 2 * math.prod(v["shape"]):
                    raise SystemExit(f"{name}: unexpected dtype or size")
                tower[name] = (shard, 8 + n + a, 8 + n + b, v["shape"])
    if sorted(tower) != names or len(names) != TOWER_TENSORS \
            or sum(b - a for _, a, b, _ in tower.values()) != TOWER_BYTES:
        raise SystemExit("the tower is not the pinned 333 tensors")
    # Runs of tower tensors adjacent in their shard, at most PIECE long
    # (or one tensor).
    runs = []
    for name in sorted(tower, key=lambda k: tower[k][:2]):
        shard, a, b, _ = tower[name]
        if runs and runs[-1][0] == shard and runs[-1][2] == a and b - runs[-1][1] <= PIECE:
            runs[-1][2] = b
            runs[-1][3].append(name)
        else:
            runs.append([shard, a, b, [name]])
    print(f"{len(names)} tensors in {len(shards)} shards, {len(runs)} requests", flush=True)
    data = {}

    def fetch(run):
        shard, a, b, held = run
        chunk = get(shard, a, b - 1)
        for name in held:
            data[name] = chunk[tower[name][1] - a:tower[name][2] - a]

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, runs))
    digest = hashlib.sha256()
    header, cursor = {}, 0
    for name in names:
        digest.update(data[name])
        header[name] = {"dtype": "BF16", "shape": tower[name][3], "data_offsets": [cursor, cursor + len(data[name])]}
        cursor += len(data[name])
    print("data sha256", digest.hexdigest())
    if digest.hexdigest() != DATA_SHA256:
        raise SystemExit("tower data differs from the pinned digest")
    for name, raw in sidecars.items():
        with open(f"{out}/{name}", "wb") as f:
            f.write(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    with open(f"{out}/vision_tower.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb)
        for name in names:
            f.write(data[name])
    with open(f"{out}/source.json", "w") as f:
        json.dump({"repo": REPO, "revision": REV, "index_sha256": INDEX_SHA256, "tensor_count": len(names),
                   "tensor_bytes": cursor, "data_sha256": digest.hexdigest(),
                   "tensors": {k: {"dtype": "BF16", "shape": tower[k][3], "shard": tower[k][0],
                                   "sha256": hashlib.sha256(data[k]).hexdigest()} for k in names}},
                  f, indent=1, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
