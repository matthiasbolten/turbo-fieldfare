<p align="center">
  <img src="docs/assets/turbofieldfare-logo-rounded.png" alt="TurboFieldfare logo: a fieldfare inside a segmented cache ring" width="280">
</p>

<h1 align="center">TurboFieldfare</h1>

<p align="center">
  <strong>Gemma 4 26B-A4B inference in about 2 GB of RAM</strong><br>
  A custom Swift + Metal runtime for any Apple Silicon Mac, even the 8 GB ones.
</p>

<p align="center">
  <img alt="Swift 6.2" src="https://img.shields.io/badge/Swift-6.2-F05138?logo=swift&logoColor=white">
  <img alt="Metal 4" src="https://img.shields.io/badge/Metal-4-5E5CE6">
  <img alt="macOS 26 or later" src="https://img.shields.io/badge/macOS-26%2B-000000?logo=apple&logoColor=white">
  <a href="LICENSE"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/License-Apache%202.0-2ea44f"></a>
</p>

<p align="center">
  <a href="#try-it">Quick start</a> ·
  <a href="docs/OPENAI_SERVER.md">Local server</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="docs/COMMUNITY_BENCHMARKS.md">Contribute results</a> ·
  <a href="docs/SYSTEM_DESIGN.md">How it works</a> ·
  <a href="docs/OPTIMIZATION_JOURNEY.md">Experiments</a> ·
  <a href="docs/IMPLEMENTATION_REFERENCES.md">References</a>
</p>

![TurboFieldfare Mac app with local chat history, LaTeX rendering, and run statistics](docs/assets/turbofieldfare-app.webp)

Memory got expensive. So I gave a 26-billion-parameter model a ~2 GB budget.

TurboFieldfare runs the instruction-tuned
**[Gemma 4 26B-A4B](https://ai.google.dev/gemma/docs/core/model_card_4)**
without loading the entire 14.3 GB model into memory. It keeps the shared
1.35 GB core and FP16 KV cache in memory, then streams only the experts needed
for each token from SSD. This is what lets the model run on Macs with 8 GB of
RAM.

The runtime, streaming installer, CLI, and native Mac app are written in Swift
and Metal. TurboFieldfare is model-specific rather than a wrapper around MLX or
llama.cpp. The curated [experiment record](docs/experiments/EXPERIMENT_INVENTORY.md)
summarizes 103 measured results across kernels, caching, I/O, prefill, and
decode.

## Try it

```bash
git clone https://github.com/drumih/turbo-fieldfare.git
cd turbo-fieldfare
swift build -c release
.build/release/TurboFieldfareMac
```

On the first run, Swift Package Manager downloads and builds the Swift packages
required by the tokenizer. The complete release build includes the foreground
Mac app and its sibling decode-service executable.

When the app opens, choose **Download Model** and let TurboFieldfare fetch and repack
the pinned model (about 15 GB). Once it is ready, choose **Load Model**, type
your prompt, and press **Generate**.

## At a glance

| Metric          | Value                                                                                                                    |
| --------------- | ------------------------------------------------------------------------------------------------------------------------ |
| Models          | Gemma 4 26B-A4B IT (26B total, ~3.88B active per token), Qwen 3.6 35B-A3B (35B total, ~3B active per token), Inkling 2 Mini, and Qwen4 35B-A3B; all four also read images |
| Weights         | MLX affine 4-bit, group 64; 8-bit router; 4-bit shared and routed experts                                                |
| Memory          | ~2 GB of weights and 4K KV cache for Gemma 4; ~1.45 GB for Qwen 3.6                                                      |
| Storage         | About 14.3 GB for Gemma 4, plus about 1.1 GB for its optional image pack; about 19.6 GB for Qwen 3.6, plus about 0.9 GB for its optional image pack; about 16.7 GB for Inkling 2 Mini, plus about 0.65 GB for its optional image pack; about 31.3 GB for Qwen4, plus about 0.9 GB for its optional image pack |
| Hardware        | Apple Silicon Mac; 8 GB of RAM                                                                                            |
| Platform        | macOS 26, Metal 4, Swift 6.2                                                                                             |
| M2 measured decode | [5.5–6.8 tok/s](docs/BENCHMARKS.md#full-generation-measurements) on an 8 GB M2 MacBook Air, expert prefetch on |
| M5 measured decode | [35.3–39.2 tok/s](docs/BENCHMARKS.md#full-generation-measurements) on a 24 GB M5 Pro, expert prefetch off |
| M5 measured decode, Qwen 3.6 | [18.8-23.1 tok/s](docs/BENCHMARKS.md#qwen-36-35b-a3b-measured-decode) at ~1.45 GB footprint |
| M1 measured decode, Qwen 3.6 | [4.0–4.9 tok/s](docs/BENCHMARKS.md#on-a-physical-8-gb-m1-macbook-air) on an 8 GB M1 MacBook Air at ~1.47 GB footprint, expert prefetch off |
| M3 Max measured decode, Inkling 2 Mini | [20.0 tok/s](docs/RUNTIME_CONTROLS.md#inkling-2-mini-measurement) at 2.9 GB peak memory (16 expert slots), one Mac, outside the community protocol |
| M3 Max measured decode, Qwen4 | [18.5-23.8 tok/s](#qwen4-35b-a3b) at ~1.5 GB peak footprint (thinking off), one 48 GB Mac |
| Community Reports | [Here](docs/COMMUNITY_BENCHMARKS.md#community-results) |

The measured result is a reference point, not a performance ceiling. Prompt
length, generated length, page-cache state, and hardware all affect throughput.
See [community benchmark results](docs/COMMUNITY_BENCHMARKS.md#community-results)
from other Macs, or follow the
[community benchmark guide](docs/COMMUNITY_BENCHMARKS.md) to add your own.

## Using TurboFieldfare

TurboFieldfare provides a native Mac app, a command-line interface, and an
experimental loopback OpenAI-compatible server. They use the same `.gturbo`
model directory, but only one model-owning product should run at a time.

The Swift package exposes six products:

| Product | Purpose |
| --- | --- |
| `TurboFieldfare` | Swift library containing the runtime and Metal kernels |
| `TurboFieldfareMac` | Native Mac app for installation and generation |
| `TurboFieldfareDecodeService` | One-shot local model and Metal owner used by the Mac app |
| `TurboFieldfareCLI` | Command-line instruction chat and raw completion |
| `TurboFieldfareServer` | Loopback OpenAI-compatible Chat Completions server |
| `TurboFieldfareRepack` | Streaming model installer and install verifier |

### Requirements

- An Apple Silicon Mac; the validated target is an 8 GB M2 MacBook Air
- macOS 26 with Metal 4
- Apple Command Line Tools or Xcode with Swift 6.2+ and the macOS 26 SDK or newer
- Enough free storage for the model installation: ~14.3 GB for Gemma 4,
  ~19.6 GB for Qwen 3.6, ~16.7 GB for Inkling 2 Mini, ~31.3 GB for Qwen4
- An internet connection for the first model install

The package is arm64-only. Older macOS and Metal versions are not supported.

### Prompting the model

The Mac app treats what you type as an instruction and handles Gemma's chat
formatting automatically. Just describe the task and include any context the
model needs.

Generation defaults to temperature `0.2`, Top-K `64`, and Top-P `0.95`. Set
temperature to `0` for deterministic greedy output. The model can still repeat
itself or give incorrect answers, so check important results.

The app and CLI support user and model messages plus optional system guidance;
they do not expose or execute tools. The loopback server accepts function-tool
declarations and returns model-produced tool calls for the client to authorize
and execute. Audio and video are not supported.

### Images

Images are supported for all four models through a vision tower, which installs
as a companion pack beside the text model. Each model has its own pack. Install it once and the app, CLI, and server all accept images.
Without it they tell you image support is unavailable, and the text runtime is
untouched. The image tower requires an M2 or newer Apple Silicon Mac;
text-only inference remains available on M1.

An image costs at most 280 tokens on Gemma 4 and at most 1,024 on Qwen 3.6,
Qwen4 and Inkling 2, plus a few marker tokens.

[System design](docs/SYSTEM_DESIGN.md#images) covers how the tower runs and
what it costs on an 8 GB machine.

### Mac app

Clone the repository, then run the app from its root:

```bash
swift build -c release
.build/release/TurboFieldfareMac
```

Build the complete package so the app and its sibling decode service are both
available. New installs from this checkout default to `scratch/gemma4.gturbo`;
the app remembers a location you choose.

#### Build a Mac app

From the repository root, run:

```bash
Scripts/build_app.sh
```

This creates `dist/TurboFieldfare.app`, which you can double-click or move to
Applications. Add `--install` to also copy it to `~/Applications`.
The bundle includes the decode service and resources; model weights stay in
their selected folder. The script uses ad-hoc signing, so no Apple developer
account is required.

#### Install the model

Choose **Download Model** to install, or **Change…** to pick a destination.
To reuse a model, choose **Use Existing Model…** and select its `.gturbo`
folder or parent folder. If several models are found, pick one.
Keep the optional image pack beside its text model: `gemma4.gturbo` and
`gemma4.vision.gturbo`, `qwen36.gturbo` and `qwen36.vision.gturbo`,
`inkling2.gturbo` and `inkling2.vision.gturbo`, or `qwen4.gturbo` and
`qwen4.vision.gturbo`.

The installer never materializes the full source checkpoint. It streams the
required byte ranges from the pinned Hugging Face revision and repacks them
directly into the `.gturbo` layout as they arrive. This avoids a second full
checkpoint on disk and keeps scratch memory bounded.

The first installation transfers about 15 GB through bounded Hugging Face
range requests. Network speed and Hugging Face response times vary, so it can
take a while. The completed `.gturbo` installation occupies about 14.3 GB and
is accepted only after its manifest and file hashes have been validated.
Installation does not load the model into memory.

#### Load and generate

After installation:

1. Choose **Load Model**.
2. Enter a prompt in the composer.
3. Choose **Generate**, or press <kbd>Command</kbd>+<kbd>Return</kbd>. Use **Settings > Send Message With** to choose Return or Command-Return.
4. Send another message to continue the conversation, or choose **New Chat** to start over.
5. Use the stop button or <kbd>Escape</kbd> to end generation early.

The status bar shows generation progress, decode speed, and memory use. Use the
right pane to configure sampling, context length, expert-cache slots, and
runtime options. See [Runtime controls](docs/RUNTIME_CONTROLS.md) for details
and defaults.

**Expert prefetch** is off by default. Enable it in Runtime, then reload the model.

Use **Settings → Text Size** to enlarge conversation and message-editor text
from 100% to 200%. Changes apply immediately and are remembered across launches.

#### Local server in the app

Turn on **Local Server** in the right pane to let other programs on this Mac
use the loaded model through the OpenAI-compatible API. Chat and server share
one model. On a Mac with 16 GB or more they can answer at the same time, each at
about half the speed; with less memory, a chat message waits for a request that
is already running. The server is off by default. See
[Run it inside the Mac app](docs/OPENAI_SERVER.md#run-it-inside-the-mac-app).

#### Conversation history

The app saves chats locally so you can browse and continue them from the
sidebar. Every launch opens an empty chat. Only one conversation's model context
(KV cache) stays in memory.
Browsing other chats keeps that cache intact; continuing another chat replaces
it. **New Chat** starts fresh.

Settings and chats live in `~/Library/Application Support/TurboFieldfare/`
(`mac-app-settings.json` and `conversations/`). A standalone app also uses
this folder for new model downloads by default. Moving the app does not move
these files or change a saved model location.

### Command-line interface

The CLI uses an existing `.gturbo` installation. For a model installed through
the Mac app, pass its location with `--model`. To install from the command line:

```bash
swift run -c release TurboFieldfareRepack \
  --output scratch/gemma4.gturbo \
  --overwrite
```

Continue a cancelled or interrupted download:

```bash
swift run -c release TurboFieldfareRepack \
  --output scratch/gemma4.gturbo \
  --overwrite \
  --resume
```

Remove saved download state:

```bash
swift run -c release TurboFieldfareRepack \
  --discard-partial \
  --output scratch/gemma4.gturbo
```

The runtime accepts only a completed `.gturbo` directory with a final
`manifest.json`.

Verify an existing installation without loading the model:

```bash
swift run -c release TurboFieldfareRepack \
  --verify-install \
  --input-gturbo scratch/gemma4.gturbo
```

#### Install image support

The companion pack installs beside the text model:

```bash
swift run -c release TurboFieldfareRepack \
  --vision-output scratch/gemma4.vision.gturbo \
  --text-model scratch/gemma4.gturbo
```

The installer reads the text model's manifest and installs the pack for that
model; for Qwen 3.6 pass `--text-model scratch/qwen36.gturbo` and
`--vision-output scratch/qwen36.vision.gturbo`, for Inkling 2 Mini
`--text-model scratch/inkling2.gturbo` and
`--vision-output scratch/inkling2.vision.gturbo`.

The Gemma pack adds about 1.1 GB, the Qwen pack about 0.9 GB, the Inkling pack
about 0.65 GB. Verify it with `--verify-vision-install`, remove an
installed one with `--remove-vision-install`, and drop a cancelled download with
`--discard-partial --vision-output <dir>`. A cancelled transfer can also be
continued with `--resume`. The Mac app installs the same pack from its
**Image Support** section.

#### Send an image

```bash
swift run -c release TurboFieldfareCLI \
  --model scratch/gemma4.gturbo \
  --chat-prompt "What is in this picture?" \
  --image photo.jpg
```

`--image` is repeatable and requires `--chat-prompt`; it cannot be combined
with `--prompt` or `--messages-file`. Without the companion pack the run stops
and says image support is unavailable.

A multi-turn conversation carries its images inside the messages file instead,
as `image_file` parts in any user message; `--image` covers the single-turn
case only. Either route needs at least 16 expert-cache slots, because an image
prompt always prefills chunked.

#### Instruction chat

Put chat messages in a JSON array and pass it with `--messages-file`:

```json
[
  {"role": "user", "content": "Explain why chunked prefill reduces time to first token while keeping memory bounded."}
]
```

```bash
swift run -c release TurboFieldfareCLI \
  --model scratch/gemma4.gturbo \
  --messages-file messages.json
```

This formats messages in the same way as the Mac app. The CLI response limit
is set with `--max-new`, which defaults to 1,024 tokens. The Mac app can
generate until the selected context window is full.

Common generation options include `--max-context`, `--temperature`, `--top-k`,
`--top-p`, `--repetition-penalty`, `--seed`, and repeatable `--stop` strings.
Runtime options include `--expert-cache-slots`, `--expert-cache-policy`,
`--prefill`, `--prefill-chunk-tokens`, and `--rdadvise`; omitted options use
the [production defaults](docs/RUNTIME_CONTROLS.md). Run the following command
for the complete option list:

```bash
swift run -c release TurboFieldfareCLI --help
```

Generated text goes to standard output. Timing statistics go to standard error;
add `--quiet` to suppress that footer in scripts.

### Local OpenAI-compatible server

The Mac app can serve the API itself (see
[Local server in the app](#local-server-in-the-app)). To run the server without
the app, build it and point it at an installed model:

```bash
swift build -c release --product TurboFieldfareServer
.build/release/TurboFieldfareServer \
  --model scratch/gemma4.gturbo
```

It listens on `http://127.0.0.1:8080/v1` and supports Chat Completions,
streaming, function tools, and single-prefix prompt reuse. The client must
authorize and run every tool call. Keep the server on loopback; it has no
remote authentication or TLS.

See [Local server](docs/OPENAI_SERVER.md) for a test request, Python and
OpenCode setup, prompt reuse, tool handling, and the supported API subset.

## Test and contribute

Run the public test suite serially:

```bash
Scripts/test.sh
```

Before starting a model run, close memory-heavy apps and check
`memory_pressure -Q`. If it reports little free memory, postpone the run. Run
only one TurboFieldfare app, decode service, CLI, server, test, or other
local-model process at a time.

To contribute a comparable performance result, follow the
[community benchmark guide](docs/COMMUNITY_BENCHMARKS.md).

## How the inference engine works

At each transformer layer, Metal computes attention and the router from
resident weights. The CPU uses the router's top-8 expert IDs to plan against
the layer's 16-slot LFU cache, then fills misses with bounded parallel `pread`
calls into Metal-visible buffers. Metal computes the resident shared-expert
branch while those reads run, then combines the shared and routed outputs.

Prompt prefill uses chunks of up to 128 tokens so one fetched expert can serve
multiple rows. Generation repeats the routed layer loop one token at a time.
The installer applies the same bounded-memory rule: it repacks remote ranges
directly into `.gturbo` without staging a full shard or tensor.

For a video overview of TurboFieldfare, see Better Stack's
[Local AI On Apple Silicon uses 7X Less RAM](https://youtu.be/vHhephsP6vU).

For a visual introduction to the model architecture, see Maarten Grootendorst's
[A Visual Guide to Gemma 4](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-gemma-4).

[System design](docs/SYSTEM_DESIGN.md) explains the `.gturbo` layout, memory
ownership, prefill, router handoff, `cb1`/`io`/`cb2` phases, Metal kernels, and
correctness invariants.

## Status and scope

TurboFieldfare currently includes:

- Remote streaming repack into the `.gturbo` model format
- Instruction-tuned Gemma 4 26B-A4B with verified chat formatting
- 4-bit MLX affine embedding, attention, shared-expert, and routed-expert
  weights, with an 8-bit router
- Custom Metal kernels for quantized GEMV, attention, MoE, normalization,
  RoPE, sampling, and production fusions
- SSD-backed routed-expert streaming with a bounded expert cache
- Chunked prefill for one-shot prompts and new conversational turns, followed
  by token-by-token generation
- FP16 KV storage with bounded circular storage for 25 sliding-window layers
  and linear storage for 5 full-attention layers
- Exact split-K/V decode attention with distinct normalized K and V paths
- A Swift library, streaming installer, command-line interface, loopback
  OpenAI-compatible server, and native SwiftUI/AppKit Mac app with a sibling
  local decode service
- Optional image input from a separately installed companion pack: the vision
  tower runs on bounded scratch, image rows attend in both directions inside
  the sliding-window layers, and routed experts are released while the tower
  runs

Current scope is text input from the pinned Gemma 4 26B-A4B instruction
checkpoint on Apple Silicon Macs with at least 8 GB of RAM, plus image input
on M2 or newer Macs. Audio and video are out of scope.

### Qwen 3.6 35B-A3B

TurboFieldfare also runs
[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) from the pinned
`mlx-community/Qwen3.6-35B-A3B-4bit` checkpoint: a 40-layer hybrid of 30
gated-DeltaNet linear-attention layers and 10 gated full-attention layers,
with 256 routed experts (top-8) plus a sigmoid-gated shared expert. Linear
layers keep a fixed ~2 MiB recurrent state per layer instead of per-token KV,
so only the 10 full-attention layers grow with context. The text install is
about 19.5 GB; the vision tower comes as an optional companion pack of about
0.9 GB (see [Install image support](#install-image-support)). With it, images
enter the prompt at their grid positions (interleaved MRoPE), so a text
follow-up continues on the cached KV without encoding the image again.

```bash
swift run -c release TurboFieldfareRepack \
  --model qwen36 \
  --output scratch/qwen36.gturbo \
  --overwrite
swift run -c release TurboFieldfareCLI \
  --model scratch/qwen36.gturbo \
  --messages-file messages.json
```

In the Mac app, pick the model from the model menu at the top left of the
window (also **Model > Select Model**). Each model keeps its own installation
(`scratch/gemma4.gturbo`, `scratch/qwen36.gturbo`); switching unloads the
current model and is unavailable while a generation, load, or download is
running. The choice is remembered across launches;
`TURBO_FIELDFARE_MODEL=qwen36` in the environment overrides it at launch. The
CLI and server take the model directory with `--model` and detect the model
from its manifest; the server serves Qwen as `qwen3.6-35b-a3b` with the ChatML
template and Qwen tool-call format.

Measured on an M5 following the
[community benchmark protocol](docs/COMMUNITY_BENCHMARKS.md) — the three frozen
prompts, fixed seeds, one warmup then one measured run per case in a fresh
process, every footer reporting `stop=endOfTurn`:

| Case | Prompt / generated | Decode | Peak footprint |
| --- | --- | ---: | ---: |
| short-explanation | 62 / 493 | 23.05 tok/s | 1,447 MiB |
| medium-review | 426 / 697 | 21.20 tok/s | 1,448 MiB |
| long-synthesis | 2,940 / 700 | 18.84 tok/s | 1,464 MiB |

Rerunning all three with 16 GB pinned elsewhere — leaving an ~8 GB working set
— gave 22.95, 21.35, and 18.62 tok/s at 1,388-1,464 MiB with byte-identical
output, so Qwen 3.6 holds the same bounded-memory contract as Gemma 4 while
using about 0.7 GB less. On a physical 8 GB M1 MacBook Air the same three cases
decoded at 4.94, 4.74, and 4.02 tok/s with a 1,465-1,467 MiB peak footprint
([details](docs/BENCHMARKS.md#on-a-physical-8-gb-m1-macbook-air)). Its install
needs about 19.6 GB of disk.

### Inkling 2 Mini

TurboFieldfare also runs
[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) from
the pinned `mlx-community/Inkling-2-Mini-4bit` checkpoint. It is a
24-layer looped transformer: layers 6-17 run three times (48 layer
applications per token), with 128 routed experts (top-8) per layer. The routed
experts keep the source's NVFP4 (layers 0-19) and MXFP8 (layers 20-23)
formats. The install downloads about 16.7 GB and needs about 16.7 GB of disk.
Image input comes from an optional companion pack of about 0.65 GB; see
[Install image support](#install-image-support). See the
[implementation plan](docs/INKLING2_PLAN.md).

```bash
swift run -c release TurboFieldfareRepack \
  --model inkling2 \
  --output scratch/inkling2.gturbo \
  --overwrite
swift run -c release TurboFieldfareCLI \
  --model scratch/inkling2.gturbo \
  --messages-file messages.json \
  --reasoning-effort low
```

Inkling thinks before it answers. The thinking effort follows the pinned chat
template: `none`, `minimal`, `low`, `medium`, `high` (the default), `xhigh`,
`max`, or a number from 0 to 0.99. The app offers it as **Thinking effort**
in the inspector and streams the thinking into a collapsible section above
the answer; the CLI writes it to stderr and keeps stdout for the answer; the
server takes `reasoning_effort` and returns the thinking as
`reasoning_content`. The server serves Inkling as `inkling-2-mini`.
As in the chat template, later turns see the earlier answers but not their
thinking. The app and the server save the model state at the end of each
prompt and return to it for the next turn, so only the previous answer and
the new message are processed again. The saved state takes about 4 MB; once a
turn writes past the sliding-window rows it still needs (a prompt near 1,000
tokens or a long answer), up to about 170 MiB more stays allocated until the
model is unloaded or a server request fails after generation starts. In the
app the context gauge counts the thinking while a turn runs and drops back to
prompt and answer once it ends.

The forward pass is validated against a CPU reference on a small synthetic
model. On the production checkpoint, teacher-forced logits on four prompts
(up to 4,050 tokens, thinking effort `none` and `high`) stay closer to mlx-lm
with FP32 activations than mlx-lm in BF16 does, through both the decode and
the chunked prefill path; the
[implementation plan](docs/INKLING2_PLAN.md) has the numbers and the scripts
in `Scripts/quality`.

On one M3 Max with 48 GB and the model in the page cache, a seeded
1,206-token answer decoded at 20.0 tok/s with 16 expert-cache slots (2.9 GB
peak memory) and 24.9 tok/s with 32 slots (4.9 GB). On a greedy
short-explanation answer, TurboFieldfare decoded at 21.2-21.6 tok/s (16 slots)
and 26.3-26.4 tok/s (32 slots), mlx-lm at 29.5-33.5 tok/s with about 17.5 GB
resident. These are single-Mac
measurements outside the [community benchmark protocol](docs/COMMUNITY_BENCHMARKS.md);
a Mac that cannot cache the model may behave differently. See
[Runtime controls](docs/RUNTIME_CONTROLS.md#inkling-2-mini-measurement).

### Qwen4 35B-A3B

TurboFieldfare also runs Qwen4-35B-A3B from the pinned
`mlx-community/Qwen4-35B-A3B-4bit-text` checkpoint; images need
the [companion pack](#images). Its layer
layout matches Qwen 3.6 (30 gated-DeltaNet and 10 gated full-attention
layers, 256 routed experts top-8 plus a shared expert). On top of that it has
four residual streams mixed by hyper-connections, hashed n-gram embeddings on
layer 1 (16 tables, 11.5 GB of the install), and a QSA indexer that limits
each attention row to 2,048 selected tokens once the context grows past
that. The install downloads about 31.3 GB and needs about 31.3 GB of disk.
See the [implementation plan](docs/QWEN4_PLAN.md).

```bash
swift run -c release TurboFieldfareRepack \
  --model qwen4 \
  --output scratch/qwen4.gturbo
swift run -c release TurboFieldfareCLI \
  --model scratch/qwen4.gturbo \
  --messages-file messages.json \
  --reasoning-effort low
```

Qwen4 thinks before it answers, at one of four levels from its chat template:
`off`, `low`, `high` (the default), `xhigh`. The app's **Thinking effort**
menu and the CLI offer exactly these. The server also accepts the shared
names and numbers that OpenAI clients send and maps them onto the four
levels (`none` is `off`, `medium` is `high`, `max` is `xhigh`). The server
serves Qwen4 as `qwen4-35b-a3b`. By default it saves the model state at the
end of each prompt. A follow-up that repeats that prompt but leaves out the
latest answer's `reasoning_content` then processes only that answer and the
new message again. The saved state takes about 62 MiB from the first request
on; `--prompt-cache-mode off` turns it off.

The forward pass, chunked prefill and indexer are validated against a CPU
reference and mlx-lm on a small synthetic model. On the production checkpoint,
teacher-forced logits on three texts (up to 3,600 tokens) stay closer on
average to mlx-lm with FP32 activations than mlx-lm in BF16 does, through both
the decode and the chunked prefill path. Past 2,048 tokens the indexer selects
99% of the same blocks as the FP32 reference.

Measured on one M3 Max with 48 GB using the
[community benchmark](docs/COMMUNITY_BENCHMARKS.md) cases, with
`--reasoning-effort off` as a deviation (with thinking, not every case finishes
within the protocol's 1,024 tokens):

| Case | Prompt / generated | Decode | Decode, 4-6 GiB available | Peak footprint |
| --- | --- | ---: | ---: | ---: |
| short-explanation | 74 / 582 | 23.84 tok/s | 13.91 tok/s | 1,535 MiB |
| medium-review | 438 / 624 | 23.45 tok/s | 12.68 tok/s | 1,535 MiB |
| long-synthesis | 2,951 / 533 | 18.46 tok/s | 11.12 tok/s | 1,541 MiB |

The fourth column pins memory in another process, leaving about 4-6 GiB for
the model and the page cache. A Mac with little memory or a slower SSD will be
slower than the third column. The implementation plan has the details.

### Future work

- Build iPhone and iPad apps, then measure inference speed and memory use on
  mobile hardware.
- Benchmark more Apple Silicon Macs, especially the base 16 GB M4 Mac mini and
  other 8 GB models.

## Experiments and technical documentation

The [experiments that shaped TurboFieldfare](docs/OPTIMIZATION_JOURNEY.md)
explain the largest wins, the plausible ideas that failed, and the early
results that reversed under stronger validation. The detailed
[experiment record](docs/experiments/EXPERIMENT_INVENTORY.md) keeps all 103
audited entries as optional evidence.

Useful entry points:

- [Local OpenAI-compatible server](docs/OPENAI_SERVER.md)
- [System design](docs/SYSTEM_DESIGN.md)
- [Benchmarks](docs/BENCHMARKS.md)
- [The experiments that shaped TurboFieldfare](docs/OPTIMIZATION_JOURNEY.md)
- [Experiment inventory and summaries](docs/experiments/EXPERIMENT_INVENTORY.md)
- [Implementation references](docs/IMPLEMENTATION_REFERENCES.md)

## License and model terms

TurboFieldfare's source and documentation are licensed under the
[Apache License 2.0](LICENSE).

Model weights are not included. The installer downloads them separately from
the pinned Hugging Face checkpoint, and the weights remain governed by their
source terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the model
and Swift package license review.

TurboFieldfare is an independent research project. It is not affiliated with,
sponsored by, or endorsed by Google.

## Afterword and the project name

Thanks for checking out this project!

My name is Andrey Mikhaylov. You can find me on
[LinkedIn](https://www.linkedin.com/in/andrey-mikhaylov-ios-dev/).
I am the author of TurboFieldfare and an iOS and Metal engineer. Most of my
work is with images, video, and on-device AI.

I dedicate this project to my wife, Sasha, the most supportive person I know.
She stands by me even through the hardest times. She loves wildlife, goes
birdwatching, and volunteers with our local birding community. Because of her,
I have also grown closer to birds and nature.

TurboFieldfare is named after the fieldfare, a member of the thrush family and
my favourite bird. It is not the most noticeable or brightly coloured bird, but
it definitely has a character and unique features of its own. I think the same
is true of this project: it may not be the most practical, but I built it with
my favourite tools, especially Metal, in my favourite field, on-device ML
inference. It definitely has its own character and unique features.

Next time you are outside, touch the grass and listen to the birds. Sometimes
it is the most beautiful thing you can do. And if you can, support your local
wildlife community. They do important work.

Thank you!
