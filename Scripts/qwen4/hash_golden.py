"""N-gram hash goldens for the real Qwen4-35B-A3B config.

Usage: python -I hash_golden.py <config.json> <tokenizer_dir> <out.json>
config.json is the official Qwen/Qwen4-35B-A3B config; tokenizer_dir holds
tokenizer.json, tokenizer_config.json and chat_template.jinja of the pinned
pack. The reference n-gram module from Transformers is built with its
embedding replaced by a stub that records the row ids (the real table has
160 million rows). ngram_hash.py must reproduce them.
"""
import json
import os
import sys

import torch
import transformers.models.qwen4_moe.modeling_qwen4_moe as mq
from transformers import AutoTokenizer, Qwen4MoeConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ngram_hash import head_sizes, multipliers, table_rows  # noqa: E402

cfg_path, tok_dir, out = sys.argv[1:4]
tcfg = Qwen4MoeConfig.from_dict(json.load(open(cfg_path))).text_config
captured = {}


class RecordingEmbedding(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.weight = torch.empty(0)

    def forward(self, x):
        captured["ids"] = x.clone()
        return torch.zeros(*x.shape, 1)


real_embedding = mq.nn.Embedding
mq.nn.Embedding = RecordingEmbedding
emb = mq.Qwen4MoeTextNGramEmbedding(tcfg, embedding_dim=tcfg.ple_embed_dim, layer_idx=1, ple_layer_index=0)
mq.nn.Embedding = real_embedding

tok = AutoTokenizer.from_pretrained(tok_dir)
chat = [{"role": "system", "content": "Du bist ein hilfreicher Assistent."},
        {"role": "user", "content": "Was ist die Hauptstadt von Frankreich?"},
        {"role": "assistant", "content": "Paris.", "reasoning_content": "Einfache Frage."},
        {"role": "user", "content": "Und von Italien? Antworte kurz."}]
chat_text = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
cases = {"chat": chat_text,
         "plain": "The capital of France is",
         "with_endoftext": "Hello world<|endoftext|>Next document starts here"}

mults, sizes = multipliers(tcfg.vocab_size, tcfg.ngram_size), head_sizes(tcfg.ngram_vocab_size_base, 16)
ok = mults == emb.layer_multipliers.tolist() and sizes == emb.head_vocab_sizes
result = {"reference": "transformers e5f7ee364564d7ab48ae13507bbbb7bd4326fbda",
          "eos_token_id": emb.eos_token_id, "layer_multipliers": mults,
          "head_vocab_sizes": sizes, "head_offsets": emb.head_offsets, "cases": {}}
for name, text in cases.items():
    ids = tok(text, add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        emb(torch.tensor([ids]), None)
    rows = [[g - emb.head_offsets[h] for h, g in enumerate(r)] for r in captured["ids"][0].tolist()]
    same = rows == table_rows(ids, mults, sizes, tcfg.heads_per_ngram, emb.eos_token_id)
    ok = ok and same
    print(f"{'ok ' if same else 'BAD'} {name}: {len(ids)} tokens")
    result["cases"][name] = {"text": text, "input_ids": ids, "table_rows": rows}
json.dump(result, open(out, "w"), indent=1)
print("eos", emb.eos_token_id, "multipliers", mults)
sys.exit(0 if ok else 1)
