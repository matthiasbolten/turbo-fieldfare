"""Greedy mlx-lm reference for one Inkling 2 chat case.

Usage: python -I mlx_reference.py <model_dir> <messages.json> <effort> <max_new> <out.json>
Writes the rendered prompt, its ids, the greedy ids with top-5 per step for
the first steps, and the decoded text with special tokens kept.
"""
import json
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step

model_dir, messages_path, effort, max_new, out_path = sys.argv[1:6]
max_new = int(max_new)

model, tokenizer = load(model_dir)
messages = json.load(open(messages_path))
kwargs = {} if effort == "default" else {"reasoning_effort": effort}
prompt_text = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=False, **kwargs)
prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

eos = set(tokenizer.eos_token_ids) if hasattr(tokenizer, "eos_token_ids") else set()
ids, top = [], []
t0 = time.time()
for step, (token, logprobs) in enumerate(
        generate_step(mx.array(prompt_ids), model, max_tokens=max_new)):
    token = int(token)
    ids.append(token)
    if step < 1024:
        order = mx.argsort(-logprobs)[:5].tolist()
        top.append([[int(i), round(float(logprobs[i]), 4)] for i in order])
    if token in eos:
        break
elapsed = time.time() - t0

result = {
    "model_dir": model_dir,
    "effort": effort,
    "prompt_text": prompt_text,
    "prompt_ids": prompt_ids,
    "prompt_token_count": len(prompt_ids),
    "generated_ids": ids,
    "generated_count": len(ids),
    "stopped_on_eos": bool(ids) and ids[-1] in eos,
    "eos_ids": sorted(eos),
    "top5_first_steps": top,
    "text_with_specials": tokenizer._tokenizer.decode(ids, skip_special_tokens=False)
    if hasattr(tokenizer, "_tokenizer") else tokenizer.decode(ids),
    "seconds": round(elapsed, 2),
}
json.dump(result, open(out_path, "w"), indent=1, ensure_ascii=False)
print(f"prompt={len(prompt_ids)} new={len(ids)} eos={result['stopped_on_eos']} {elapsed:.1f}s")
