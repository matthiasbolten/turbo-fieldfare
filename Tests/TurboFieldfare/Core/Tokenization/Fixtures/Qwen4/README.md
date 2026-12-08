# Qwen4 golden data

Generated in Phase 0 of the [Qwen4 plan](../../../../../../docs/QWEN4_PLAN.md)
with the scripts in [`Scripts/qwen4`](../../../../../../Scripts/qwen4/README.md),
from Transformers at merge commit `e5f7ee3` (PR #51678).

- `ngram-hash-golden.json`: n-gram hash for the real Qwen4-35B-A3B config.
  EOS 248044, the three multipliers, the 16 table sizes and offsets, and for
  three token streams (a rendered chat, a plain prompt, a text with
  `<|endoftext|>` inside) the row in each of the 16 tables per position.
  Tables 0–7 hash 2-grams, tables 8–15 3-grams.
- `chat-template-golden.json` (phase 2): eight conversations with their
  inputs and the prompt Transformers renders from the pinned pack's
  `chat_template.jinja` (`chat_template_golden.py`): all four effort levels,
  developer role, kept reasoning, tool declarations, tool calls and sorted or
  unsorted tool results.
- `Toy/config.json`, `Toy/golden.json`: a 4-layer toy model with hyper-connections,
  PLE, an indexer with budget 8 and the sigmoid GDN gate. The golden holds
  the 30 input ids, the hash rows, the reference logits and the logits with
  dense attention (the indexer changes logits from position 11 on). The
  float32 weights are not tracked; `toy_reference.py` regenerates them
  from seed 0.
