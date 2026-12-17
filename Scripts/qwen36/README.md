# Qwen 3.6 vision reference scripts

Phase 0 tools for [image input on Qwen 3.6](../../docs/QWEN36_VISION_PLAN.md).
They produce the golden data in
[`Tests/TurboFieldfare/Core/Runtime/Vision/Fixtures/Qwen36`](../../Tests/TurboFieldfare/Core/Runtime/Vision/Fixtures/Qwen36/README.md).

| Script | Needs | Purpose |
| --- | --- | --- |
| `vision_reference.py` | the reference environment | Toy tower, preprocessing, prompts and positions, and the real tower in four precisions |
| `vision_hash.py` | NumPy | `hashed_tensor`, the toy weights and pixels (same as `Scripts/inkling2`) |
| `vision_numpy_check.py` | NumPy | Recomputes the toy tower, the pattern normalization, positions and MRoPE in float64 without PyTorch |
| `fetch_tower.py` | Python standard library, network | Fetches only the 333 `vision_tower.*` tensors of the pinned checkpoint by range request |
| `tower_sensitivity.py` | the reference environment, after `tower` | Keeps one group of BF16 inputs in float32 at a time and compares the merger with float32 |

The reference environment is separate from `scratch/mlx-lm-venv`:

```bash
uv venv --python 3.12 scratch/qwen36-ref-venv
uv pip install --python scratch/qwen36-ref-venv/bin/python "transformers==5.24.1" "torch==2.15.0" "torchvision==0.29.2" "numpy==2.5.5" "pillow==13.0.0" "safetensors==0.8.0" "tokenizers==0.23.3" "jinja2==3.1.6"
```

`tower` reads three files in its source directory, which the first two
commands below create: `vision_tower.safetensors` with the 333 tower tensors
of `mlx-community/Qwen3.6-35B-A3B-4bit` at `38740b84…` (shard 1, about
852 MiB, fetched as runs of adjacent tower tensors, never foreign bytes),
`source.json` with the revision, the source ranges, each tensor's dtype and
shape and the SHA-256 of the tensor data, and the model's `config.json`
(the installed text model has the pinned one). `fetch_tower.py` checks each
response's `Content-Range` (range and file size) and length; it checks the
pinned shard-header hash and the tensor list before it requests any tensor
data, and the pinned data hash after. Before it allocates
a model, `tower` (and `tower_sensitivity.py`) checks the revision, the
tensor names, dtypes and shapes, the data hash and a hash over the map from
tensor name to tensor hash computed from the file (both pinned in the
script), the `vision_config` key by key, and on the built model the RoPE
frequencies, attention scale, LayerNorm eps and interpolation. Run it with
no other model process.

Run the scripts with `python -I` from the repository root:

```bash
P=scratch/qwen36-ref-venv/bin/python
F=Tests/TurboFieldfare/Core/Runtime/Vision/Fixtures/Qwen36
I=Tests/TurboFieldfare/Core/Runtime/Vision/Fixtures/images
python3 -I Scripts/qwen36/fetch_tower.py scratch/qwen36-vision-src
cp scratch/qwen36.gturbo/tokenizer/config.json scratch/qwen36-vision-src/
$P -I Scripts/qwen36/vision_reference.py toy $F
$P -I Scripts/qwen36/vision_reference.py preprocess $I/natural-alpha.png $I/natural-square.png $I/natural-grayscale.png $I/natural-exif-6.jpg $I/natural-portrait.jpg $I/natural-display-p3.jpg Tests/TurboFieldfare/Core/Runtime/Vision/Fixtures/Inkling2/alpha-gradient-45x30.png $F
HF_HUB_OFFLINE=1 $P -I Scripts/qwen36/vision_reference.py prompts scratch/qwen36.gturbo/tokenizer $F
$P -I Scripts/qwen36/vision_numpy_check.py $F --mutate
$P -I Scripts/qwen36/vision_reference.py tower scratch/qwen36-vision-src $I/nasa-pia21216.jpg scratch/qwen36-vision-ref
$P -I Scripts/qwen36/tower_sensitivity.py
```

`toy`, `preprocess` and `prompts` write the same bytes on a second run in
the same environment. PyTorch on another platform or in another version may
differ in the last bits. `prompts` also checks that the stored messages and
tools render the same tokens again.

`tower` runs each crop in four variants: float32; BF16 as PyTorch runs it;
the planned Metal arithmetic (BF16 inputs to every linear layer, float32
pixels into a patch embedding whose two temporal weight slices are added in
float32, everything else float32); and the same with the added weights
rounded to BF16. On the CPU it takes about 11 minutes; maximum resident set
11.9 GB, peak footprint 12.5 GB.
`tower-report.json` gives, per crop, state and variant, the relative RMS
error, the largest absolute error, the smallest row cosine and the largest
relative row error `|test - fp32| / |fp32|` against float32, plus the source
record it checked. The plan derives the Phase 2 limits from the merger rows
of the Metal variant. `tower_sensitivity.py` checks that the source, and the
pixel hash and grid of each saved crop, are the ones in `tower-report.json`
(the manifest hash only if the report has one), and writes
`sensitivity.json` beside it.
