# Qwen4 reference scripts

Phase 0 and later tools for [Qwen4 support](../../docs/QWEN4_PLAN.md). They produce the
golden data in
[`Tests/TurboFieldfare/Core/Tokenization/Fixtures/Qwen4`](../../Tests/TurboFieldfare/Core/Tokenization/Fixtures/Qwen4/README.md)
and record how the pinned checkpoint is laid out. Only `score_gturbo_mlx.py`
loads the real model; run it with no other model process.

| Script | Needs | Purpose |
| --- | --- | --- |
| `safetensors_range.py` | stdlib, `curl` | Reads single tensors from Hugging Face shards with range requests |
| `ngram_hash.py` | stdlib | Independent n-gram hash (plan §2.3), the template for the Swift port |
| `check_pack_conventions.py` | stdlib, network | Pack vs. BF16 original: `1 + w` norms, inject rows, multipliers, table split |
| `toy_reference.py` | reference env | Toy model with every mechanism, its logits and checks |
| `hash_golden.py` | reference env | Hash goldens for the real config |
| `tokenizer_compare.py` | reference env | Effect of `ignore_merges` and the missing NFC normalizer |
| `chat_template_golden.py` | reference env | Prompts rendered from the pack's `chat_template.jinja` for the Swift renderer (phase 2) |
| `compare_toy_mlx.py` | mlx-lm with `qwen4_exp` | CPU reference of `Qwen4RunnerTests` vs. mlx-lm on the test's toy snapshot (phase 4) |
| `score_gturbo_mlx.py` | mlx-lm with `qwen4_exp`, installed model, ~20 GB free memory | Teacher-forced mlx-lm logits on the real weights, read from the `.gturbo` (phase 6) |
| `fetch_tower.py` | stdlib, network | Fetches only the 333 vision tower tensors of the pinned multimodal conversion (893 MB) |
| `vision_reference.py` | `scratch/qwen36-ref-venv`, the tower | States of the real tower in Transformers' `qwen4_exp`, for `QwenVisionRealTowerTests` |
| `compare_selection.py` | stdlib | Blocks the indexer selects on the real model: runtime (opt-in test `Qwen4RealModelSelection`) vs. mlx-lm (phase 6) |

Each Phase 0 script prints one `ok` or `BAD` line per check; the reference-env scripts
exit non-zero when a check fails.

## Reference environment

Python 3.12 with PyTorch and Transformers at the merge commit of
[PR #51678](https://github.com/huggingface/transformers/pull/51678), outside
the repository (about 0.8 GB):

```bash
uv venv --python 3.12 /tmp/qwen4-ref
```

```bash
VIRTUAL_ENV=/tmp/qwen4-ref uv pip install torch numpy safetensors "transformers @ https://github.com/huggingface/transformers/archive/e5f7ee364564d7ab48ae13507bbbb7bd4326fbda.tar.gz"
```

Phase 0 used torch 2.15.0 and Transformers 5.26.0.dev0. Run the scripts with
`-I`.

## Inputs

Metadata only, each under 15 MB:

- Pack (`mlx-community/Qwen4-35B-A3B-4bit-text` at
  `a273992c21ffb7ce7fdfd67c360a6497d5bb364f`): `model.safetensors.index.json`,
  `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`.
- Original (`Qwen/Qwen4-35B-A3B` at
  `c93e56b88723044caa5fb44d752795e41f7a0cc8`): `config.json`,
  `model.safetensors.index.json`.
- Qwen 3.6 (`mlx-community/Qwen3.6-35B-A3B-4bit` at
  `38740b847e4cb78f352aba30aa41c76e08e6eb46`): `tokenizer.json`, only for the
  comparison.

Fetch them from `https://huggingface.co/<repo>/resolve/<revision>/<file>`.

## Vision tower

The [image input plan](../../docs/QWEN4_VISION_PLAN.md) uses the environment of
[Scripts/qwen36](../qwen36/README.md):

```bash
python3 -I Scripts/qwen4/fetch_tower.py scratch/qwen4-vision-src
```

```bash
scratch/qwen36-ref-venv/bin/python -I Scripts/qwen4/vision_reference.py scratch/qwen4-vision-src Tests/TurboFieldfare/Core/Runtime/Vision/Fixtures/images/nasa-pia21216.jpg scratch/qwen4-vision-ref
```

## Commands

```bash
python3 -I Scripts/qwen4/check_pack_conventions.py <pack-index.json> <original-index.json>
```

```bash
/tmp/qwen4-ref/bin/python -I Scripts/qwen4/toy_reference.py scratch/qwen4-toy
```

```bash
/tmp/qwen4-ref/bin/python -I Scripts/qwen4/hash_golden.py <original-config.json> <pack-tokenizer-dir> Tests/TurboFieldfare/Core/Tokenization/Fixtures/Qwen4/ngram-hash-golden.json
```

```bash
/tmp/qwen4-ref/bin/python -I Scripts/qwen4/tokenizer_compare.py <qwen4-tokenizer.json> <qwen36-tokenizer.json> .
```

```bash
/tmp/qwen4-ref/bin/python -I Scripts/qwen4/chat_template_golden.py <pack-chat_template.jinja> Tests/TurboFieldfare/Core/Tokenization/Fixtures/Qwen4/chat-template-golden.json
```

`toy_reference.py` writes the weights as `model.safetensors`, which the
repository does not track (`*.safetensors` is ignored); copy only
`config.json` and `golden.json` into the fixture directory. With the same
torch version the weights are reproducible from seed 0; Phase 0 reproduced
the logits to 5·10⁻⁸.
