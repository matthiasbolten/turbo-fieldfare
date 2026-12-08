"""Phase 0: check the conventions of the pinned MLX 4-bit pack against the
BF16 original by range-reading single tensors (no full download).

Usage: python -I check_pack_conventions.py <pack_index.json> <original_index.json>
  pack:     mlx-community/Qwen4-35B-A3B-4bit-text @ a273992c21ffb7ce7fdfd67c360a6497d5bb364f
  original: Qwen/Qwen4-35B-A3B @ c93e56b88723044caa5fb44d752795e41f7a0cc8
Checks: norms stored as 1 + w, HC inject rows 256..259 in input_mix_weight_down,
hash multipliers, and the split of the n-gram table into per-head tables.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ngram_hash import head_sizes, multipliers  # noqa: E402
from safetensors_range import Repo, bf16, dequant_affine4, i64  # noqa: E402

pack_index, orig_index = sys.argv[1:3]
pack = Repo("mlx-community/Qwen4-35B-A3B-4bit-text", "a273992c21ffb7ce7fdfd67c360a6497d5bb364f", pack_index)
orig = Repo("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8", orig_index)
O = "model.language_model."


def cmp(a, b):
    d = max(abs(x - y) for x, y in zip(a, b))
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return d, dot / (na * nb + 1e-30)


print("== norms: pack vs original + 1")
for name, folded in [("layers.0.attn_hyper_connection.hc_norm.weight", True),
                     ("hyper_connection_mixer.hc_norm.weight", True),
                     ("layers.3.self_attn.q_norm.weight", True),
                     ("layers.3.self_attn.k_norm.weight", True),
                     ("layers.3.self_attn.indexer.q_layernorm.weight", True),
                     ("layers.3.self_attn.indexer.k_layernorm.weight", True),
                     ("layers.1.ple.norm_key.weight", True),
                     ("layers.1.ple.norm_query.weight", True),
                     ("layers.1.ple.norm_conv.weight", True),
                     ("layers.0.linear_attn.norm.weight", False)]:
    a = bf16(orig.rows(O + name)[2])
    b = bf16(pack.rows("model." + name)[2])
    ref = [x + 1 for x in a] if folded else a
    d, c = cmp(b, ref)
    print(f"{'ok ' if c > 0.9999 else 'BAD'} {name:50s} expect {'1+w' if folded else 'w  '} maxabs={d:.3g} cos={c:.6f}")

print("== HC down/inject rows (layer 0 attn)")
p = "model.layers.0.attn_hyper_connection.input_mix_weight_down"
for prow, oname, orow in [(0, "input_mix_weight_down", 0), (255, "input_mix_weight_down", 255),
                          (256, "block_inject_weight", 0), (259, "block_inject_weight", 3)]:
    got = dequant_affine4(pack, p, prow, 1)[0]
    ref = bf16(orig.rows(O + f"layers.0.attn_hyper_connection.{oname}.weight", orow, 1)[2])
    d, c = cmp(got, ref)
    print(f"{'ok ' if c > 0.98 else 'BAD'} pack row {prow} = orig {oname}[{orow}] maxabs={d:.3g} cos={c:.4f}")

print("== hash multipliers")
stored = i64(orig.rows(O + "layers.1.ple.ple_embedding.layer_multipliers")[2])
mine = multipliers(248320, 3)
print("ok " if stored == mine else "BAD", stored, mine)

print("== n-gram table split")
sizes = head_sizes(10_000_000, 16)
shard0 = O + "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
rows_per_shard = orig.info(shard0)[1]["shape"][0]
for table, row in [(0, 0), (0, 12345), (1, 0), (15, sizes[15] - 1)]:
    g = sum(sizes[:table]) + row
    got = dequant_affine4(pack, f"model.layers.1.ple.ple_embedding.ngram_embedding.{table}", row, 1)[0]
    ref = bf16(orig.rows(O + f"layers.1.ple.ple_embedding.ngram_embedding.shard_{g // rows_per_shard}.weight",
                         g % rows_per_shard, 1)[2])
    d, c = cmp(got, ref)
    print(f"{'ok ' if c > 0.99 else 'BAD'} table {table} row {row} = original row {g} maxabs={d:.3g} cos={c:.4f}")
