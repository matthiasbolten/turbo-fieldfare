# Inkling 2 vision reference scripts

Phase 1 tools for [image input on Inkling 2 Mini](../../docs/INKLING2_VISION_PLAN.md).
They produce the golden data in
[`Tests/TurboFieldfare/Core/Runtime/Vision/Fixtures/Inkling2`](../../Tests/TurboFieldfare/Core/Runtime/Vision/Fixtures/Inkling2/README.md).

| Script | Needs | Purpose |
| --- | --- | --- |
| `vision_reference.py` | mlx-lm `e2b5bbd` (PR #2086) | Toy tower, preprocessing, prompts and the real tower in BF16 and FP32 |
| `vision_hash.py` | NumPy | `hashed_tensor`, the toy weights and pixels; imported by both scripts |
| `vision_numpy_check.py` | NumPy | Recomputes the toy golden in float64 without MLX or a GPU |

Run them with `python -I` from the repository root. Only `tower` reads real
weights: the 422 vision tensors of the installed mlx checkpoint, about 0.6 GB.
Run it with no other model process.

```bash
P=scratch/mlx-lm-venv/bin/python
F=Tests/TurboFieldfare/Core/Runtime/Vision/Fixtures/Inkling2
I=Tests/TurboFieldfare/Core/Runtime/Vision/Fixtures/images
$P -I Scripts/inkling2/vision_reference.py toy $F
$P -I Scripts/inkling2/vision_reference.py alpha-images $F
$P -I Scripts/inkling2/vision_reference.py preprocess $F/alpha-gradient-45x30.png $I/natural-alpha.png $I/natural-square.png $I/natural-grayscale.png $F/alpha-16bit-24x16.png $F/alpha-associated-24x16.tiff $F
$P -I Scripts/inkling2/vision_reference.py prompts scratch/inkling2-mlx $F
$P -I Scripts/inkling2/vision_reference.py tower scratch/inkling2-mlx $I/nasa-pia21216.jpg scratch/inkling2-vision-ref
$P -I Scripts/inkling2/vision_numpy_check.py $F/toy-golden.json
```

Every command writes the same bytes on a second run.

`tower-report.json` gives, per crop and state, the relative RMS error, the
largest absolute error, the smallest row cosine and the largest relative row
error `|bf16 - fp32| / |fp32|` of BF16 against FP32. The plan derives the
Phase 2 limits from the merger rows.
