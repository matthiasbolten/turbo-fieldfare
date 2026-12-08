"""Toy Qwen4-MoE text model with every new mechanism, and its reference
outputs from Transformers (merge commit e5f7ee3 of PR #51678).

Usage: python -I toy_reference.py <out_dir>
Writes config.json, model.safetensors (float32, seed 0) and golden.json, then
checks that (a) prefill + cached decode equals the full forward, (b) the
indexer changes logits exactly once more than budget + compress_ratio - 1
tokens are visible, and (c) ngram_hash.py reproduces the reference row ids.
"""
import json
import os
import sys

import torch
from safetensors.torch import save_file
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ngram_hash import table_rows  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)

CONFIG = dict(
    vocab_size=300, hidden_size=64, num_hidden_layers=4,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
    hc_count=4, hc_lowrank=16,
    ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=101, make_ngram_vocab_size_divisible_by=8,
    ple_embed_dim=32, ple_layer_ids=[2], ple_conv_kernel_size=4,
    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=4,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                     "mrope_section": [2, 1, 1], "mrope_interleaved": True},
    output_gate_type="sigmoid", eos_token_id=1, bos_token_id=1, pad_token_id=None,
    max_position_embeddings=4096, tie_word_embeddings=False, mtp_num_hidden_layers=0,
)
# 30 tokens, so the budget of 8 is exceeded; EOS (1) once alone and once twice in a row.
IDS = [5, 17, 42, 42, 9, 250, 3, 1, 77, 18, 18, 18, 64, 2, 199, 31, 8, 120, 45, 6,
       290, 11, 1, 1, 57, 73, 140, 26, 90, 12]
PREFILL = 13
NORM_SUFFIXES = ("norm.weight", "layernorm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight")


def build(budget):
    cfg = Qwen4MoeTextConfig(**dict(CONFIG, indexer_budget=budget))
    cfg._attn_implementation = "eager"
    return cfg, Qwen4MoeForCausalLM(cfg).float().eval()


torch.manual_seed(0)
cfg, model = build(CONFIG["indexer_budget"])
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith(NORM_SUFFIXES):
            p.normal_(0.0, 0.1)          # around 0, so the 1 + w scale matters
        elif name.endswith("A_log"):
            p.uniform_(-1.0, 0.5)
        elif name.endswith("dt_bias"):
            p.normal_(0.0, 0.5)
        else:
            p.normal_(0.0, 0.08)

ids = torch.tensor([IDS])
with torch.no_grad():
    full = model(input_ids=ids, use_cache=False).logits[0]
    o = model(input_ids=ids[:, :PREFILL], use_cache=True)
    cache, steps = o.past_key_values, [o.logits[0]]
    for t in range(PREFILL, len(IDS)):
        o = model(input_ids=ids[:, t:t + 1], past_key_values=cache, use_cache=True)
        cache = o.past_key_values
        steps.append(o.logits[0])
    cached = torch.cat(steps, 0)

    _, dense = build(10_000)
    dense.load_state_dict(model.state_dict())
    dense_logits = dense(input_ids=ids, use_cache=False).logits[0]

    emb = model.model.layers[1].ple.ple_embedding
    captured = {}
    inner = emb.ngram_embedding.forward
    emb.ngram_embedding.forward = lambda x: (captured.setdefault("ids", x.clone()), inner(x))[1]
    emb(ids, None)
    emb.ngram_embedding.forward = inner

cache_err = (full - cached).abs().max().item()
per_pos = (full - dense_logits).abs().max(-1).values.tolist()
exact_until = cfg.indexer_budget + cfg.indexer_compress_ratio - 1   # visible tokens
global_rows = captured["ids"][0].tolist()
local = [[g - emb.head_offsets[h] for h, g in enumerate(r)] for r in global_rows]
mine = table_rows(IDS, emb.layer_multipliers.tolist(), emb.head_vocab_sizes, cfg.heads_per_ngram, cfg.eos_token_id)

ok_cache = cache_err < 1e-5
ok_index = all(v < 1e-5 for v in per_pos[:exact_until]) and all(v > 1e-3 for v in per_pos[exact_until:])
ok_hash = mine == local
print(f"{'ok ' if ok_cache else 'BAD'} prefill {PREFILL} + cached decode vs full forward: maxabs {cache_err:.2e}")
print(f"{'ok ' if ok_index else 'BAD'} indexer: dense for positions < {exact_until}, sparse after "
      f"(maxabs per position: {', '.join(f'{v:.1e}' for v in per_pos)})")
print(f"{'ok ' if ok_hash else 'BAD'} ngram_hash.py reproduces the reference row ids")

save_file({k: v.contiguous() for k, v in model.state_dict().items()}, f"{out}/model.safetensors")
cfg.save_pretrained(out)
json.dump({"reference": "transformers e5f7ee364564d7ab48ae13507bbbb7bd4326fbda, torch " + torch.__version__,
           "input_ids": IDS, "prefill_len": PREFILL,
           "layer_multipliers": emb.layer_multipliers.tolist(),
           "head_vocab_sizes": emb.head_vocab_sizes, "head_offsets": emb.head_offsets,
           "ngram_table_rows": local,
           "logits": [[round(v, 7) for v in row] for row in full.tolist()],
           "logits_dense_attention": [[round(v, 7) for v in row] for row in dense_logits.tolist()]},
          open(f"{out}/golden.json", "w"))
sys.exit(0 if ok_cache and ok_index and ok_hash else 1)
