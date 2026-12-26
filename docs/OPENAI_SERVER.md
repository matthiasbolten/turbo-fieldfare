# Local OpenAI-compatible server

`TurboFieldfareServer` exposes a local Chat Completions API for one Gemma
model. It binds to `127.0.0.1` without authentication or TLS. Do not expose it
through a proxy or tunnel.

## Start the server

First, install the model with the Mac app or `TurboFieldfareRepack`. Then check
that no other TurboFieldfare model process is running:

```bash
pgrep -fl 'TurboFieldfareServer|TurboFieldfareMac|TurboFieldfareDecodeService|TurboFieldfareCLI|TurboFieldfarePackageTests|swiftpm-testing-helper|mlx_lm|mlx-lm'
```

If the command prints a match, do not start the server.

```bash
swift build -c release --product TurboFieldfareServer
.build/release/TurboFieldfareServer \
  --model scratch/gemma4.gturbo \
  --port 8080 \
  --max-context 16384
```

The server loads the model before opening the port. Wait for
`TurboFieldfareServer ready`, then keep the process running while clients use
it.

With Gemma 4, the server refuses a `--max-context` that the Mac's memory
cannot back; see
[Context length and memory](RUNTIME_CONTROLS.md#context-length-and-memory).
Qwen 3.6, Inkling 2 Mini and Qwen4 are not checked, so choose their context to
fit the Mac.

Check the server from another terminal:

```bash
curl --silent --show-error http://127.0.0.1:8080/health
curl --silent --show-error http://127.0.0.1:8080/v1/models
curl --silent --show-error http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gemma-4-26b-a4b-it",
    "messages": [{"role": "user", "content": "Reply with exactly READY."}],
    "temperature": 0,
    "max_completion_tokens": 16
  }'
```

By default, the server runs one generation and admits up to four additional
requests for preparation or queueing. The limit is enforced before prompt
rendering and tokenization. Use `--queue-limit` to change it. Press Control-C
to stop the server.

## Run it inside the Mac app

The Mac app can serve the same API from the model it has loaded, so app and
server need one model process instead of two. In the right pane, open **Local
Server**, choose a port and a queue size, and turn on **Local server**. The
section then shows the URL and the model name clients must send. The server is
off by default; the choice is saved, and the server starts again after each
model load.

- **Chat and requests at the same time.** On a Mac with at least 16 GB, the
  server gets a KV cache of its own. One HTTP request and one chat turn can then
  run together. They take turns on the model every eight tokens, after every
  prefill chunk and after every image, so each runs at about half speed, and
  neither has to read its context again because of the other. A single image is
  not interrupted: the other side waits for that long. A streaming client gets
  heartbeats meanwhile. If the server is switched on while the chat keeps the
  model for more than 20 seconds, it starts without a cache of its own and takes
  turns, as described below; switching it off and on again changes that.
- **Memory.** The second KV cache is as large as the chat's: about 430 MB more
  for Gemma 4 with 8K context, 910 MB with 32K. It is there only while the
  server is on.
- **Queue.** Further HTTP requests wait for the one that runs. The queue
  size counts HTTP requests only. The next one gets status 429 and
  `queue_full`, as with the separate server.
- **Stop.** The stop button ends the chat turn, never an HTTP request. A client
  that disconnects ends only its own request.
- **Macs with less memory take turns.** Below 16 GB, or if two KV caches of the
  chosen context length do not fit, chat and server share one. Requests and chat
  turns then run one after another:
  - A chat message is always accepted and runs next, but it does not interrupt
    a request that is running; the status bar then shows **Waiting for server
    request**. The stop button takes a waiting message back, also one to a saved
    chat that still has to be read in again. Reopening a saved chat and the
    message sent to it count as one turn.
  - An HTTP request after a chat turn starts without a reusable prefix, and the
    next chat turn prefills the whole conversation again, images included.
    Switching often between a long chat and the API therefore costs time.
- **Reload.** Loading, reloading or unloading a model ends the server and its
  open requests. The server needs a model loaded with sampling available. If
  the model was loaded for temperature 0 before you turned the server on, the
  app asks for a reload.
- **Images** need at least 16 expert-cache slots on Gemma 4 and Qwen 3.6. With
  fewer, the server refuses them and still answers text requests.
- **Turning it off.** Chatting goes on without a reload. If the model process
  does not confirm that the server ended, the app closes that process, and the model has to be loaded again.
- **Port in use.** If another program holds the port, for example a separate
  `TurboFieldfareServer`, the section says so and offers **Try Again**.

Context length and runtime options are the ones the model was loaded with. Only
**Prefill** can be changed while the server runs: it applies to the next request,
which then reads its whole prompt again. The server ends
when the app quits. It binds to `127.0.0.1` only, like the separate server, and
has no password: every program on this Mac can use it while it is on.

## Runtime settings

The server accepts the same runtime flags as the CLI, with the same values and
defaults. See [Runtime controls](RUNTIME_CONTROLS.md) for what each one does.

```bash
.build/release/TurboFieldfareServer \
  --model scratch/gemma4.gturbo \
  --expert-cache-slots 32 \
  --expert-cache-policy lru \
  --prefill on \
  --prefill-chunk-tokens 64 \
  --rdadvise bounded
```

Without these flags the server runs the production defaults: 16 expert-cache
slots, LFU eviction, chunked prefill on with 128-token chunks, and prefetch and
read advice off. `--early-expert-read router` opts in at server startup; it is
not a Chat Completions request field.

`--prefill-chunk-tokens auto` runs at the cap,
256, on the server: a per-request size is the smallest allowed size covering the
span being prefilled, so the cap prefills every prompt in exactly those spans,
and it costs about 32.5 MB of prefill scratch against about 16.4 MB at the 128
default. Values are validated before the model loads, so an unsupported one
exits with the usage text rather than failing partway through startup. Chunked
prefill needs at least 16 expert-cache slots, so `--expert-cache-slots 8`
requires `--prefill off`.

The settings are fixed for the life of the process. Restart the server to
change them.

## Connect a client

The base URL is `http://127.0.0.1:8080/v1`. Some client libraries require an
API key, but the server ignores it.

Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
response = client.chat.completions.create(
    model="gemma-4-26b-a4b-it",
    messages=[{"role": "user", "content": "Say hello in one sentence."}],
)
print(response.choices[0].message.content)
```

OpenCode:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "turbofieldfare": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "TurboFieldfare",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "local"
      },
      "models": {
        "gemma-4-26b-a4b-it": {
          "name": "Gemma 4 26B-A4B IT",
          "attachment": true,
          "modalities": {
            "input": ["text", "image"],
            "output": ["text"]
          },
          "limit": {
            "context": 16384,
            "output": 4096
          }
        }
      }
    }
  }
}
```

Select `turbofieldfare/gemma-4-26b-a4b-it` in OpenCode.

`attachment` and `modalities` are what make images work. OpenCode decides whether
a model accepts images from this configuration, not from the `capabilities` field
`/v1/models` returns, so without them it refuses an image with "this model does
not support image input" before sending anything. Images then reach the server
through OpenCode's `read` tool, which returns image files as attachments; ask it
to read the file explicitly.

Pi uses its `openai-completions` adapter:

```json
{
  "providers": {
    "turbofieldfare": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "compat": {
        "supportsReasoningEffort": false,
        "supportsStrictMode": false,
        "supportsUsageInStreaming": true
      },
      "models": [{
        "id": "gemma-4-26b-a4b-it",
        "name": "Gemma 4 26B-A4B IT",
        "reasoning": false,
        "input": ["text", "image"],
        "contextWindow": 16384,
        "maxTokens": 4096
      }]
    }
  }
}
```

Keep the client context setting at or below the server's `--max-context`.

Pi's `input` field declares image support the same way OpenCode's `modalities`
does. With it, `pi -p @photo.png "What is in this image?"` sends the image as a
base64 data URL in an `image_url` part, which is the shape this server accepts;
its RPC interface takes an explicit `images` array and produces the same
request.

## Prompt reuse

Single-prefix KV reuse is on by default. Send the complete message history with
every request. When a request continues the retained conversation exactly, the
server reuses the verified KV prefix and reports the number of reused tokens in:

```text
usage.prompt_tokens_details.cached_tokens
```

The server retains one prefix. A different or incompatible history replaces
it. Use `--prompt-cache-mode off` to disable reuse.

Cache misses and rejected prefix publication include a reason code in the
server log, such as `history-diverged` or `stop-string-filtered`. These cache
diagnostics contain no prompt, response, tool payload or image content. Cache
diagnostics are silent when prompt reuse is disabled.

## Tool calls

The server can return OpenAI-style function calls, but it cannot authorize or
execute them. The client runs the tool loop:

1. Send function schemas in `tools`.
2. When `finish_reason` is `"tool_calls"`, inspect each function name and JSON
   argument object. Apply the client's normal permission checks before running
   the function.
3. Append the assistant message, including its unchanged `tool_calls`.
4. Append each result as a `role: "tool"` message. Its `tool_call_id` must
   match the call it resolves.
5. Send the complete history and tool schemas again.

The server accepts only function tools. Omit `tool_choice` or set it to `auto`
to allow calls. Set it to `none` to disable them. The server does not support
`required`, named tool selection, or `parallel_tool_calls: false`.

Tool schemas need a non-null object at the top level and explicit JSON Schema
types. Nested properties and items may use nullable forms with one concrete
type plus `null`, including equivalent two-branch `anyOf` and disjoint `oneOf`
forms. Unions of string constants are also supported. Overlapping `oneOf`,
mixed-type unions such as `string | object`, and `allOf` return HTTP 400 with
`invalid_tool_schema`; the server does not guess which branch the model should
use.

## Supported API

Endpoints:

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`

Chat Completions supports JSON and Server-Sent Events responses. Set
`"stream": true` for streaming. Set
`"stream_options": {"include_usage": true}` to receive a final usage chunk.

Requests may contain system, developer, user, assistant, and tool messages.
Multiple leading system messages retain their order. System and developer
guidance must precede the conversation; guidance inserted after a user,
assistant or tool message is rejected.
Supported options include `temperature`, `top_p`, `top_k`,
`repetition_penalty`, `seed`, `stop`, `max_tokens`,
`max_completion_tokens`, `reasoning_effort`, and function-tool fields.
Without `max_tokens` or `max_completion_tokens` an answer may use the rest of
the context; a larger limit is reduced to that.

## Reasoning (Inkling 2 Mini, Qwen4)

Inkling and Qwen4 think before they answer. `reasoning_effort` sets how long.
Inkling takes one of its template's levels (`none`, `minimal`, `low`,
`medium`, `high`, `xhigh`, `max`) or a number from 0 to 0.99. Qwen4 has four
levels, `off`, `low`, `high` and `xhigh`; it also accepts Inkling's names and
numbers, as OpenAI clients send them, and maps them by value (`none` is
`off`, `minimal` and `low` are `low`, `medium` and `high` are `high`, `xhigh`
and `max` are `xhigh`). The default is `high` for both. Gemma and Qwen 3.6
accept the field and ignore it.

The thinking is returned apart from the answer, as `reasoning_content` in the
assistant message and in streamed deltas; `content` holds only the answer.
Inkling clients send the history back without it, as with other reasoning
models. Qwen4 keeps the reasoning of earlier turns in its prompt: send each
assistant message back with its `reasoning_content` and the model sees its
earlier thinking. A client that leaves the reasoning out can still reuse the
cache through the saved state described below; the model then does not see
the earlier thinking. With `reasoning_effort` `off` the generation prompt
already closes an empty thinking section. Reasoning sent back for such a turn
that is not empty after trimming matches neither the KV nor the saved prompt,
so the server prefills the whole request.

For Inkling and Qwen4 the server first checks whether the new prompt extends
the whole reusable KV, token for token. Inkling's KV holds each turn's
thinking and the re-rendered history does not, so for Inkling this succeeds
only on a token-exact match. For Qwen4 the rendered history can differ from
the KV when the client leaves the reasoning out, shortens the answer, or sends
tool arguments back in another order than the model wrote them; a matched
stop string also rules out the KV. If the KV does not fit, the server can
return to the model state it saved at the end of the previous prompt, before
the first generated token. That requires the new request to repeat the
previous prompt exactly (same tools, reasoning level, messages and images) and to add the assistant answer and a new message; the server
then prefills only the new part. A saved prompt stays reusable however the
previous turn ended, including tool calls, length cutoffs and stop strings.
Otherwise the server prefills the whole request. The log reports
`prompt cache restore snapshot cached=N`. The model then sees the same context
as a fresh render; at temperature 0, requests restored from a saved state in
the test runs matched those of runs with the cache off.

Inkling's saved convolution state takes about 4 MB. Its sliding-window caches
(1,024-token window, 1,087 rows each) are also copied, about 170 MiB in total,
but only if the model writes past the rows the saved state still needs. For a
prompt of P tokens, that happens once the answer and the next prefill reach
the row at `max(0, P - 1,023) + 1,087`. That is 64 tokens past the prompt once
P is 1,023 or more, and row 1,087 for shorter prompts. Short conversations
never copy.

Qwen4's saved state is its gated-DeltaNet states with their convolution tails,
the per-layer-embedding convolution state and the n-gram hasher, about 62 MiB.
It is copied after every prompt, cache hits and misses included, and copied
back on a restore; the attention and indexer caches only grow and need no
copy. Its buffers are allocated on the first capture.

For both models the memory stays allocated for reuse in later turns and is
freed when a request fails or the client disconnects after generation starts;
a request that fails earlier, such as while encoding an image, keeps it. With
`--prompt-cache-mode off` the server saves no state.

Thinking tokens count toward `max_completion_tokens`, so allow room for them
at higher efforts.

Unknown top-level request fields return HTTP 400 with `code`
`unknown_parameter` and the field name in `param`, so a misspelled option is
refused rather than silently ignored. `response_format` is accepted only as
`{"type": "text"}`; `json_object` and `json_schema` return
`unsupported_value`, as do `logit_bias`, `top_logprobs`,
`verbosity`, `modalities`, `audio`, `prediction`, `web_search_options`, and
the legacy `functions` and `function_call`. `response_format` must be an object; any
other JSON value returns `invalid_value`. `user`, `store`, `metadata`,
`service_tier`, `prompt_cache_key`, and `safety_identifier` are accepted and
ignored. A top-level field set to `null` is treated as absent. Fields inside
`messages`, `tools`, and `stream_options` are not checked for extras. Inside
`stream_options` only `include_usage` is read, so a misspelled key there is
ignored rather than refused.

The server supports one model and one choice. It does not support the Responses
API, legacy Completions, embeddings, structured output,
batching, log probabilities, or remote model switching.

Context length can be 4K, 8K, 16K, 32K, 64K, 96K, 128K, 192K, or 256K.
The default is 16K. Before loading the model, the server checks whether the
selected context and expert cache fit its memory estimate for your Mac.
Larger contexts need more memory for the FP16 KV cache. See
[context length and memory](RUNTIME_CONTROLS.md#context-length-and-memory)
for the calculation and diagnostic override, and the
[long-context report](experiments/summaries/10-long-context.md) for measured
results and validation limits. On an 8 GB Mac, run one model process at a
time and watch memory pressure.

For long requests, stderr reports the request lifecycle as prepared, queued,
generating, completed, or failed. It includes token counts and timing, but not
prompt text, tool arguments, headers, or request bodies.

## Images

Every supported model accepts images when its companion pack is installed.
Without an open pack Qwen 3.6 and Qwen4 refuse them with `vision_unavailable`.

`messages[].content` accepts `image_url` parts in user messages. An
`image_url` on any other role returns HTTP 400. The URL must be a data URL,
and `detail` must be absent or set to `auto`.

Image bytes go to disk as the request body arrives, so a large upload does not
sit in memory. Before any pixel is decoded, the server works out how many
tokens the images will occupy and rejects the request if they do not fit the
context. An image costs at most 280 tokens on Gemma 4 and at most 1,024 on
Qwen 3.6, Qwen4 and Inkling 2, plus its marker tokens. Bodies and images over their limits return
HTTP 413.

The prompt cache keeps reusing the conversation's KV across image turns. It
compares every earlier image by the SHA-256 of its bytes and by the exact
bytes of its message's text before it, so a different picture with identical
text, the same pictures in another order, or an image moved within its message
starts a fresh prefill instead of resuming. On Qwen 3.6 a text follow-up
resumes on the KV without encoding any image again; a tool result after an
image turn prefills in full. On Inkling and Qwen4 only the images after the
reused prefix, the previous prompt, are encoded again.

A content part is either text or an image; one that carries both is refused
with HTTP 400. A data URL written as ordinary text, or inside a tool schema,
stays text and is never read as an image. On Qwen 3.6 a conversation with
images must not contain the model's own vision markers, such as
`<|image_pad|>`, as text; that is HTTP 400 as well, also for a streamed
request. Qwen4 keeps such text as ordinary text.

`GET /v1/models` reports `capabilities` as `["text", "image"]` when a valid
companion pack is loaded and `["text"]` otherwise. The server rechecks the
pack's files on every image request and on both endpoints: once a check finds
the pack deleted, truncated or replaced, image support is off (`missing` or
`invalid`, requests with images get `vision_unavailable`) until the server
restarts, including conversations whose images are already in the prompt
cache. Putting the pack back after that does not turn it on again. A pack that
cannot be opened or used while an image is encoded also gives
`vision_unavailable`, and the server log names the reason. Images are encoded
after a streamed response has started, so with `"stream": true` this error
arrives as an event under HTTP 200, followed by `[DONE]`; without streaming it
is HTTP 400. Files the OS leaves in the folder, such as `.DS_Store`, do not
count. `GET /health` reports the same state under `vision`, as `ready`,
`missing`, `invalid`, `unsupported`, or `too-few-cache-slots`. The last means
the model runs with fewer than the 16 expert-cache slots images need.
`unsupported` means the image tower cannot run on this Mac; it requires M2 or
newer. Text requests remain available.

Choose the pack and the residency policy with `--vision-pack <dir>` and
`--vision-residency on-demand|keep-ready`.
