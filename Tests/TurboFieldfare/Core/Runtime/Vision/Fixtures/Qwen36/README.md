# Qwen 3.6 vision golden data

Generated in Phase 0 of the [Qwen 3.6 vision plan](../../../../../../../docs/QWEN36_VISION_PLAN.md)
with [`Scripts/qwen36/vision_reference.py`](../../../../../../../Scripts/qwen36/README.md)
from HF Transformers 5.24.1 on PyTorch 2.15.0 (CPU, float32). Floats are
base64 little-endian float32, row-major.

- `toy-golden.json`: a 2-block tower (width 144, 2 heads of 72, patch 4,
  position grid 5×5, merger to 48) on two images with 2×3 and 3×1 merge
  blocks, run in one call with attention per image. Holds the pixels, the
  patches and the states after the patch embedding, the position embedding,
  each block and the merger. The pixels are normalized bytes
  (`min(255, max(0, floor((v + 1) * 128)))` of hashed values, as the golden
  states), so almost none are BF16-exact and a kernel that rounds them to BF16 fails at the patch
  embedding. The weights are not stored:
  `hashed_tensor(name, count, offset, scale)` in `Scripts/qwen36/vision_hash.py`
  rebuilds them in the MLX checkpoint layout (patch embedding as
  (O, T, H, W, C)), and `tensors` gives each one's shape, parameters and sum.
  `metal_vs_fp32` is the distance of the planned Metal arithmetic (BF16
  inputs to every linear layer, float32 pixels and folded weights) and
  `phase2_limits` the limits Phase 2 tests the toy tower with: twice that
  distance at the merger, at least 1e-5 relative at the patch embedding.
  Evaluate them in Double: the patch-embedding cosine limit is closer to 1
  than float32 resolves.
- `preprocess-golden.json`: the processor with the pinned settings and a
  1,048,576-pixel cap on six images of the corpus in `../images`
  (transparency, grayscale, EXIF orientation 6, portrait, Display P3),
  `../Inkling2/alpha-gradient-45x30.png`, and nine synthetic patterns for
  `smart_resize` (half-step rounding in both orientations, aspect ratio 200
  and above, below the minimum, above and at the cap, and two sizes where
  choosing the branch from the original instead of the rounded area gives a
  different size). Files are decoded with Pillow, EXIF applied and the mode
  kept, so transparency is composited onto white. Per case the decoded mode
  and size, the resized size, grid and token count, SHA-256 of the resized
  RGB bytes and of the float32 pixel values, a 64×64 grid of resized RGB
  samples (row `(2i + 1) * H // 128`, column `(2j + 1) * W // 128`, all three
  channels), the mean of every patch row and spot values; the rejected case
  keeps its error.
  - Exact: after the resize, `pixel_values` are the float32
    `(x - 127.5) / 127.5` of the resized bytes in window order, bit for bit
    (the literal `(x/255 - 0.5)/0.5` differs in 128 of 256 bytes).
    `pattern-1024x1024` needs no resize, so its hash checks normalization
    and patch order on their own.
  - Not exact: JPEG decoding, transparency compositing, color handling and
    the bicubic resize depend on the implementation; compare the RGB
    samples and patch means with a tolerance. Sizes, grids and token counts
    are exact.
- `prompts-golden.json`: conversations rendered by the pinned
  `chat_template.jinja` with thinking off, expanded and tokenized: no image,
  one image before and after text, two images, full re-renders of follow-ups
  with and without a second image, one and two images with a tool, a tool
  call with its result, and two images of 1,024 tokens each but different
  grids (16×64 and 32×32). The second short image grid is 2×2, so deltas
  add up across images. Per case the messages and tools as ordered JSON
  text (the template's `tojson` keeps member order), the token ids, the
  image spans, the 3D positions and the delta from `get_rope_index`; for
  cases with tools also the rendering with swift-jinja's `tojson` (sorted
  keys, compact, every UTF-16 unit above 127 as `\uxxxx`, `/` as `\/`, DEL
  as is; the tool description says "km/h" to exercise that), simulated in
  Python; numbers are not covered.
  The token ids come from the installed Qwen tokenizer (`tokenizer_sha256`);
  the synthetic ChatML test tokenizers cannot produce them.
  - `continuation_cases`: `token_ids[:kv_tokens]` is the KV the runtime
    keeps after a first turn (generation prompt and answer, each tokenized on
    its own; the sampled `<|im_end|>` is not fed back), and
    `token_ids[kv_tokens:]` the continuation: `<|im_end|>`, then the rest of
    the full re-render, once with a text follow-up and once with a new
    image. `rerender_case` names the prompt case that is the full re-render;
    the continuation is its tail, token for token. Positions over the whole
    sequence, and where the full re-render leaves the KV (token 20, the
    empty think block).
  - Interleaved MRoPE applied to hashed queries with the real
    (256, [11, 11, 10]) and a toy (32, [2, 1, 1]) head for the cases in
    `mrope_cases`; for the 2,069-token case only rows around the image
    edges and at the absolute token indices that are multiples of 256 or
    512 (possible chunk boundaries; the runner itself chunks at most 256).
- `pack-manifest.json`: the `manifest.json` of a Qwen 3.6 image pack as the
  phase 1 installer wrote it from the pinned revision (333 regions, the
  pinned weights and processor entries, bound to the installed text model).
  The runtime's pin check (`GTurboQwenVisionPinsV1`) accepts exactly this
  metadata; the tests change one field at a time and expect the matching
  refusal.

`Scripts/qwen36/vision_numpy_check.py` recomputes the toy patches and tower,
the normalization of `pattern-1024x1024`, all positions, deltas and image
spans (reading the markers in order), the continuation split and the MRoPE
rotations in float64 without PyTorch. Which cases, heads and rows must be
present, and each continuation's KV size, answer and first difference, are
fixed in the script, not read from the fixtures. With `--mutate` it checks which deliberate
errors the toy limits catch.

The real tower's states are too large to track; the script writes them under
`scratch/qwen36-vision-ref/`.
