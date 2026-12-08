"""Read single tensors from Hugging Face safetensors shards with HTTP range
requests, without downloading the shards. Standard library only.

Headers are cached in the directory given by QWEN4_HEADER_CACHE (default:
./header-cache) so repeated runs only fetch tensor bytes.
"""
import json
import os
import struct
import subprocess

CACHE = os.environ.get("QWEN4_HEADER_CACHE", "header-cache")


def _curl(url, start, end):
    r = subprocess.run(["curl", "-sfL", "-r", f"{start}-{end}", url], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"curl exit {r.returncode} for {url}")
    return r.stdout


class Repo:
    """A pinned Hugging Face repo plus its `model.safetensors.index.json`."""

    def __init__(self, repo, revision, index_path):
        self.repo, self.revision = repo, revision
        self.weight_map = json.load(open(index_path))["weight_map"]

    def url(self, shard):
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{shard}"

    def header(self, shard):
        os.makedirs(CACHE, exist_ok=True)
        path = os.path.join(CACHE, f"{self.repo}@{self.revision}_{shard}.json".replace("/", "_"))
        if os.path.exists(path):
            return json.load(open(path))
        n = struct.unpack("<Q", _curl(self.url(shard), 0, 7))[0]
        h = json.loads(_curl(self.url(shard), 8, 7 + n))
        h["__data_start__"] = 8 + n
        json.dump(h, open(path, "w"))
        return h

    def info(self, name):
        shard = self.weight_map[name]
        h = self.header(shard)
        return shard, h[name], h["__data_start__"]

    def rows(self, name, row_start=0, count=None):
        """Raw bytes of `count` rows (first dimension) of tensor `name`."""
        shard, t, base = self.info(name)
        a, b = t["data_offsets"]
        shape = t["shape"]
        row_bytes = (b - a) // shape[0]
        if count is None:
            count = shape[0] - row_start
        start = base + a + row_start * row_bytes
        return t["dtype"], shape, _curl(self.url(shard), start, start + count * row_bytes - 1)


def bf16(buf):
    n = len(buf) // 2
    return [struct.unpack("<f", struct.pack("<I", v << 16))[0] for v in struct.unpack(f"<{n}H", buf)]


def i64(buf):
    return list(struct.unpack(f"<{len(buf) // 8}q", buf))


def dequant_affine4(repo, prefix, row_start, count, group_size=64):
    """MLX affine 4-bit rows: value = scale * q + bias, low nibble first."""
    _, wshape, wb = repo.rows(prefix + ".weight", row_start, count)
    _, _, sb = repo.rows(prefix + ".scales", row_start, count)
    _, _, bb = repo.rows(prefix + ".biases", row_start, count)
    words_per_row = wshape[1]
    cols = words_per_row * 8
    words = struct.unpack(f"<{len(wb) // 4}I", wb)
    scales, biases = bf16(sb), bf16(bb)
    groups_per_row = cols // group_size
    out = []
    for r in range(count):
        row = []
        for c in range(cols):
            q = (words[r * words_per_row + c // 8] >> (4 * (c % 8))) & 0xF
            g = r * groups_per_row + c // group_size
            row.append(scales[g] * q + biases[g])
        out.append(row)
    return out
