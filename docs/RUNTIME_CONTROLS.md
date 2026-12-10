# Runtime controls

The Mac app exposes generation and runtime controls in its fixed right
settings pane. FP16 is the fixed KV format. Generation settings apply to the
next request; load-time settings require a reload.

## Generation controls

The Mac app and CLI expose these generation controls:

| Control | Mac values | CLI flag | Default | Effect |
| --- | --- | --- | --- | --- |
| Maximum response | Automatic | `--max-new` | App: remaining context; CLI: 1,024 tokens | The app can use the context space left after formatting the prompt. The CLI uses its explicit or default `--max-new` limit. |
| Maximum context | 4K, 8K, 16K, 32K, 64K | `--max-context` | 4K | Sets prompt plus response capacity. The app shows the FP16 KV-memory delta. |
| Temperature | 0...2 in 0.05 steps | `--temperature` | 0.2 | `0` is greedy; positive values sample. |
| Top-K | Off or 1...256 | `--top-k` | 64 | Keeps at most K candidates. CLI `0` turns it off. |
| Top-P | Off or 0.01...1 | `--top-p` | 0.95 | Applies nucleus truncation before Top-K and is effective only while Top-K is enabled. |
| Thinking effort | The loaded model's levels. Inkling: `none` ... `max`; Qwen4: `off`, `low`, `high`, `xhigh` | `--reasoning-effort` | `high` | How long Inkling 2 Mini or Qwen4 thinks before answering, as in its chat template. The CLI takes only the model's own levels, for Inkling also 0...0.99. The thinking appears in a collapsible section above the answer (CLI: on stderr). |

With positive temperature, a CLI Top-P below `1` requires Top-K between `1`
and `256`. To disable both truncation controls, pass `--top-k 0 --top-p 1`.
Generation controls apply to the next request and do not require a model
reload. They are interactive product settings, not the fixed community
benchmark protocol.

## Runtime settings

| Control | Values | CLI flag | Production default | Effect |
| --- | --- | --- | --- | --- |
| Expert-cache slots | 8, 16, 24, 32 | `--expert-cache-slots` | 16 | More slots can retain more routed experts and reduce later reads, but values above 16 use more RAM. |
| Prompt prefill | On, off | — | On | On processes known prompt tokens through the chunked prefill path. Off disables that path. |
| RDADVISE | Off, Default, Bounded, Adaptive | `--rdadvise` | Off | Applies experimental read advice. Its effect depends on the workload; it may help a short decode and slow a long one. |

The CLI applies these settings when it loads the model, so each run uses the
values passed on its command line. Setting `TURBO_FIELDFARE_PHASES=1` makes the
CLI print the decode phase split (`cb1`, expert I/O await, `cb2`, and GPU
waits) after the timing footer; it is a diagnostic and does not change
behavior.

Changing context length, expert-cache slots, or RDADVISE requires a reload.
Some sampling changes also require a reload because greedy and sampled
generation use different output-head paths. Prompt-prefill settings apply to
each request and do not require a reload.

## Run an experiment

1. Start from 4K context, 16 expert-cache slots, prefill on, and RDADVISE off.
2. Keep the prompt and generation controls fixed.
3. Record a baseline after a warmup.
4. Change one runtime control and reload the model.
5. Compare prompt prefill, request TTFT, decode rate, peak memory, and I/O per
   token over repeated runs.
6. Restore the production defaults when the experiment ends.

Use the [community benchmark protocol](COMMUNITY_BENCHMARKS.md) for a standard
production result. A run with changed runtime controls is experimental and must
name the changed setting.

### Inkling 2 Mini measurement

An Inkling 2 expert is 4.5 MB in layers 0–19 (NVFP4) and 8.2 MB in layers
20–23 (MXFP8), and a token makes 384 expert lookups (48 layer visits, 8 experts
each). Each slot step of 8 over the 24 layers therefore costs about 1 GB of
buffers (16 slots: 2.0 GB, 32 slots: 3.9 GB). One measurement on an M3 Max with 48 GB
(the whole model in the page cache, a seeded 1,135-token answer, two rounds):

| Slots | Decode rate | Peak memory |
| ---: | ---: | ---: |
| 8 | 10.5 tok/s | 1.9 GB |
| 16 | 11.3 tok/s | 2.9 GB |
| 24 | 12.2 tok/s | 3.9 GB |
| 32 | 12.9 tok/s | 4.9 GB |

These rates predate the faster attention-side decode (commit `0a5fa0b`), the
split expert-miss reads (commit `2720d83`) and the concurrent attention-side
dispatches (commit `87cdbd2`). After all three, three interleaved runs on the
same Mac averaged 20.0 tok/s at 16 slots and 24.9 tok/s at 32 slots, with
unchanged peak memory. That seeded answer has 1,206 tokens.

More slots shortened only the expert I/O wait. The Inkling and Qwen4 runners
do not apply RDADVISE, so `--rdadvise` has no effect for Inkling 2 Mini or
Qwen4. A Mac that cannot cache the model may behave differently. The default
stays at 16 slots.

## Read the results

- **Decode rate** measures generated tokens per second after prompt prefill.
- **Request TTFT** includes prompt prefill and the wait for the first generated
  token.
- **Peak memory** in Last run is the highest decode-service memory observed
  during the request. The HUD shows the service's current memory instead of the
  much smaller foreground UI process.
- **I/O / token** reports routed-expert read time per generated token.
- **Advanced** shows decode duration and per-token cb1, cb2, and output-head
  time. When RDADVISE runs, it also shows time, calls, data, and skipped advice.

During chunked prefill, the phase label reports exact progress, for example
`Prefill (128/514)`. Errors and unsupported configurations appear only when
they occur. RDADVISE remains experimental and is off by default. A measured
result is a data point, not a performance ceiling.
