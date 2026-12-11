# Inkling 2 vision golden data

Generated in Phase 1 of the [Inkling 2 vision plan](../../../../../../../docs/INKLING2_VISION_PLAN.md)
with [`Scripts/inkling2/vision_reference.py`](../../../../../../../Scripts/inkling2/README.md)
from mlx-lm `e2b5bbd` (PR #2086). Floats are base64 little-endian float32,
row-major.

- `toy-golden.json`: a 2-layer tower (width 128, patch 4, position grid 5,
  merger to 48) on 2×3 and 3×1 merge blocks. Holds the pixels, the patches and
  the states after the embedding, `pre_layernorm`, each layer and the merger.
  The weights are not stored: `hashed_tensor(name, count, offset, scale)` in
  `Scripts/inkling2/vision_hash.py` rebuilds them exactly, and `tensors`
  gives each one's shape, parameters and sum.
- `preprocess-golden.json`: token count, padded shape, SHA-256 of the
  composited RGB bytes and of the float32 pixels, and spot values for
  `alpha-gradient-45x30.png` (with all its pixels) and three images of the
  Gemma corpus in `../images`.
- `alpha-gradient-45x30.png`: RGBA with a horizontal alpha ramp, fully
  transparent and fully opaque edge columns.
- `prompts-golden.json`: five conversations with 0, 1 or 2 images, rendered
  by the pinned `chat_template.jinja`, expanded to one `<|unused_200054|>` per
  image token and tokenized, with the positions of the image tokens.

The real tower's states are too large to track; the script writes them under
`scratch/inkling2-vision-ref/`.
