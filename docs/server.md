# Server for coding tools and agents

*[Русская версия](ru/server.md) · [README](../README.md)*

`trit serve` is an OpenAI-compatible server with no external dependencies, also when the
model runs on a Raspberry Pi. It supports native function calling (`tools` /
`tool_calls`) and structured output (`response_format`), so agent clients work too:
opencode, the agent mode of Continue, Cline (native and XML tools), aider, the OpenAI
Agents SDK, LangChain, the `openai` SDKs for Python/JS and curl.

```bash
trit serve -m bonsai-8b.trit --host 0.0.0.0 --port 8080 --ctx 8192 --no-think
```

| Endpoint | What it does |
|---|---|
| `POST /v1/chat/completions` | chat: `messages` (`system`/`developer`/`user`/`assistant`/`tool`; a string or an array of `{type: "text", text}` and `{type: "image_url", image_url: {url: "data:image/…;base64,…"}}` parts — see [Images](vision.md#images-through-the-server); `assistant` messages may carry `tool_calls` and `reasoning_content`), `tools`, `tool_choice`, `parallel_tool_calls`, `response_format`, the legacy `functions`/`function_call`, `max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `repeat_penalty`/`repetition_penalty`, `presence_penalty`, `frequency_penalty`, `repeat_last_n`, `logit_bias`, `stop`, `stream`, `stream_options.include_usage`, `n`, `logprobs`/`top_logprobs` (see [Several choices](#several-choices-and-log-probabilities)) |
| `POST /v1/completions` | text continuation (`prompt` is a string or token ids), the same sampling parameters, `n`, `logprobs` (a count) |
| `POST /completion` | llama.cpp style (`prompt`, `n_predict`, `stream`; one choice) |
| `GET /v1/models`, `GET /v1/models/{id}` | the model id is the file name without its extension; the `model` field of requests may be anything |
| `GET /health` | liveness check (no key needed) |

The `/v1` prefix is optional. Unknown fields (`user`, `store`, …) are ignored,
but a known one of the wrong type or out of range is not; errors come in the OpenAI format
`{"error": {"message", "type"}}` (400, e.g., for a `tool_choice` naming an unknown function,
an invalid JSON schema, `n` outside 1–64, `top_logprobs` above 20, `echo: true` in a text
completion, a non-`assistant` message without `content`, a negative `temperature`, `top_p`
or `min_p` outside 0–1, a `repetition_penalty` that is not above 0, a
`presence_penalty` or `frequency_penalty` outside −2–2). Counts (`max_tokens`,
`top_k`, `seed`, …) are non-negative integers (`5.0` too); `-1` means the default for
`seed`, `top_k` and `repeat_last_n`. Generation requests are served one at a time (see
Network below) and end when their client leaves, see
[Disconnects and long prompts](#disconnects-and-long-prompts). A chat
request without `max_tokens` generates to the end of the reply (bounded by the context). The
sampling flags of `trit serve` (`--temp`, `--repeat-penalty`, …) are the defaults, which a
request can override field by field. The repetition penalty (applied once to each distinct
token among the last `repeat_last_n`, 64) defaults to 1.0 (off, as in llama.cpp): it spoils
indentation in code and lowers the share of accepted `--lookup`/`--draft` guesses (see
[Raspberry Pi](raspberry-pi.md)).

`presence_penalty` (subtracted once from the logit of every token that occurred) and
`frequency_penalty` (subtracted once per occurrence) count, as in llama.cpp, the same last
`repeat_last_n` tokens as the repetition penalty; **the window includes the prompt**, while
OpenAI counts the reply only. `logit_bias` maps token ids to numbers from −100 to 100 that
are added to their logits (`{"1234": 5}`, or llama.cpp's `[[1234, 5]]`, where `false` stands
for −100), at most 4096 of them: −100 bans a token, also under a tool-call or JSON constraint,
while 100 does not let a token past such a constraint; ids outside the vocabulary are ignored.
Near `max_tokens` a constrained reply is closed with other tokens of the same text; if every
one that could close it is banned, the reply is cut off unfinished, with `finish_reason`
`"length"`.

A constraint on the reply that the endpoint does not enforce is refused (400, naming the
fields) rather than ignored: `grammar`, `json_schema`, `guided_json`, `guided_regex`,
`guided_choice`, `guided_grammar` and `structured_outputs` everywhere, and a
`response_format` other than `text` on `/v1/completions` and `/completion`. `null` and an
empty string count as absent.

* **Chat template** — `--template auto|plain|chatml`: `auto` picks ChatML when the tokenizer
  has `<|im_start|>`/`<|im_end|>` (Qwen), else the `--user-prefix`/`--assistant-prefix`
  prefixes. With models whose tokenizer has a `<think>` token the reply starts with
  reasoning by default (`<think>\n` at the end of the prompt — the layout of Maple's
  template); the reasoning is returned separately in `message.reasoning_content` (as in
  DeepSeek/vLLM) and the answer in `content`. `--no-think` pre-fills an empty
  `<think>\n\n</think>\n\n` block — the layout of the Ternary-Bonsai template, which was
  trained without reasoning. The model's own Jinja template, which `trit convert` keeps in
  the `.trit` file (from GGUF or HuggingFace), is not run, but when it always pre-fills that
  empty block, as Bonsai's does, so does the server. `.trit` files converted by earlier
  versions keep no template: **run Bonsai ones with `--no-think`** (or convert them again);
  at startup the server prints a note when it guesses that replies start with reasoning.
* **Prompt cache** — coding assistants resend the whole conversation every turn, and the
  server computes only what it has not seen: the prefix comes from the current KV cache
  (`--ctx` tokens, by default the model's maximum but at most 8192), from other
  conversations kept in memory or from disk — see
  [Prompt caching](#prompt-caching-as-in-openai-and-anthropic). The number of cached tokens is
  reported in `usage.prompt_tokens_details.cached_tokens` and `timings.cache_n`; the result
  equals a computation from scratch.
* **Streaming** — `"stream": true` gives Server-Sent Events (`data: {chunk}` …
  `data: [DONE]`); text pieces never split UTF-8 characters and never contain stop strings
  or tool-call markup.
* **Key** — without `--api-key` any `Authorization: Bearer …` key (or none) is accepted; with
  `--api-key KEY` the server requires exactly that key (`Authorization: Bearer KEY` or
  `x-api-key: KEY`) on every route but `/health`.
* **Network** — by default the server listens on `127.0.0.1` only; `--host 0.0.0.0` exposes it
  on the local network. Every connection is read on its own thread (at most 64 at once;
  more get 503), which answers `/health`, `/v1/models`, CORS preflights and key and routing
  errors itself, so an idle or slow client delays nobody; generation requests are served
  one at a time by one generation thread (on the 4 cores of a Pi, decoding two in parallel
  would only slow both down). A request has 60 s to arrive in full (408). The key is checked
  right after the headers, before the body is read; a body may have 32 MiB (413), and the
  bodies held by all connections 64 MiB (503, retry later). Every response carries
  `Access-Control-Allow-Origin: *` unless `TRIT_CORS_ORIGIN` names an origin, so a web page
  in a local browser can call the server; see
  [Server exposure](operations.md#server-exposure).
* **Speculative decoding** — `--draft small.trit` or `--mtp`, and/or `--lookup` (see
  [Speculative decoding](speculative.md)): greedy answers are the same, including tool calls
  and JSON under constraints; acceptance is reported in `timings.draft_n` /
  `timings.draft_n_accepted`.
* **LoRA adapter** — `--adapter FILE` applies an adapter written by `trit finetune
  --adapter-out` (see [Adapter files](training.md#adapter-files)) to the model as it loads;
  a `--draft` model is loaded without it. The fingerprint that names the contexts saved with
  `--cache-dir` covers the adapter, so each adapter, and the model without one, keeps
  contexts of its own.
* `-n` sets the default reply length for `/v1/completions` and `/completion`; a chat request
  without `max_tokens` generates to the end of the turn (bounded by the context).

## Disconnects and long prompts

* **A client that disconnects ends its request**, streamed or not. The connection is checked
  before the request is started, every 256 prompt tokens at least, after every image and
  every 16 generated pieces. A request whose client left while it was queued is dropped
  without touching the prompt cache. When one is dropped while its prompt is processed, what
  was processed is reused if the same request is sent again (a client that timed out and
  retries goes on from there); otherwise it is forgotten, not saved in the place of other
  conversations. The log shows `cancelled` for such requests in place of a status. The prompt
  pass of an `--mtp` head is not interrupted; it is short.
* **A client that only shut down its sending side** (as `nc -N` does) still gets the whole
  reply. It looks like one that left until something is written to it, so its reply starts at
  once, with comments or white space before the content.
* **Streams stay alive**: when nothing was sent for 10 s, the server sends a comment that SSE
  clients skip, `: prefill 1280/3686` (tokens processed and to process, without the cached
  ones; a `--draft` model then counts its own) or `: generating`.
* **Replies that are not streamed** start 60 s after the client connected even if they are not
  ready, in chunked encoding (HTTP/1.0 clients, which do not know it, get the plain bytes up
  to the end of the connection) with status 200, followed by a space every 10 s: white space
  before the JSON body, which parsers skip. A failure after that can only be reported in the
  body, as `{"error": …}` with status 200. The same goes for clients that shut down their
  sending side.
* Nothing is sent while a request waits in the queue for its turn, nor during a single pass
  or image, so on a slow board set the client's timeout generously or to none.

**Error codes.** A prompt that does not fit the context gets 400 with the code
`context_length_exceeded`, the message `prompt is too long: N tokens, but this model's
maximum context length is M tokens…` (LangChain and agents that compact their history look
for these) and llama.cpp's `n_prompt_tokens` and `n_ctx`. A wrong key gets 401 with
`invalid_api_key`; other errors have `code: null`. A 503 comes with `Retry-After: 1`. A
request refused before it was read in full (401, 413, …) is answered at once, and the rest
of it is thrown away for up to 2 s, so that the client can read the answer.

## Prompt caching (as in OpenAI and Anthropic)

An agent's system prompt with its tool descriptions is 5–20 thousand tokens, sent with
every request. On a Pi 5 a 27B/9B model takes minutes for such a prompt, on a Pi 4 tens of
minutes, so the server reuses what it has computed, like OpenAI's automatic prefix caching
or Anthropic's cache breakpoints, but with nothing to configure on the client: opencode,
Cline, Aider, Continue and any OpenAI API client fit.

```bash
trit serve -m bonsai-25-27b.trit --no-think --cache-dir ~/.cache/trit --cache-warm agent.json
```

* **Several conversations in memory** — `--cache-slots N` (4 by default) and `--cache-ram`
  (e.g. `2G`; by default an eighth of the RAM). Agents interleave the main conversation with
  side requests: a chat title, a summary, sub-agents, a second chat. Each such request used
  to evict the cache of the main conversation, and the agent's next step recomputed
  everything. Now the context a request would discard is set aside in memory, and every
  request continues from the context (current, set aside or on disk) with which it shares
  the longest usable prefix. Only the occupied KV positions are set aside, in the cache
  type (f16) — not the whole `--ctx` — and the recurrent-state snapshots are shared between
  the current and the set-aside contexts. The surplus is evicted LRU; a context that alone
  does not fit `--cache-ram` is not set aside (and evicts nothing).
* **Checkpoints at message boundaries** — `--checkpoints N` (4 by default). The recurrent
  layers of hybrid models (Qwen3.5, Bonsai 2/2.5) cannot be rewound to an arbitrary
  position, only to a saved snapshot. Snapshots are taken before `<|im_start|>`: at the end
  of the system prompt (shared by all conversations with the same instructions and tools)
  and before the latest `N − 1` turns (the last one being the reply header). If an agent
  edited an early message or compacted its history, the server returns to the latest point
  before the divergence rather than to zero. A snapshot weighs ~157 MB for the 27B and
  ~19 MB for the 2B.
* **Disk** — `--cache-dir DIR`, `--cache-disk 8G`, `--cache-min-tokens 512`. After a request,
  a context of at least 512 tokens is written in the background to
  `DIR/<model fingerprint>-<cache type>/<token hash>.ctx` (a temporary file and a rename),
  unless the files already cover it to within 512 tokens: a conversation is saved again
  every 512 new tokens, and files the new one can restore entirely (it has a snapshot where
  they end) are deleted. A context larger than `--cache-disk` is not written (the log warns
  once). On a memory miss the server finds the longest matching prefix on disk and reads
  only what it needs: the KV of its positions and two snapshots (the end of the system
  prompt and the point to continue from). A file is valid only for the same model (a
  fingerprint of the config and weights) and the same KV cache type; the header and every
  block carry a CRC-32, and damaged or foreign files are deleted. Beyond `--cache-disk` the
  least recently used files are deleted.
* **Warm-up** — `--cache-warm agent.json`: the body of a `/v1/chat/completions` request (an
  agent's system prompt and `tools`) is processed at startup, so the agent's first request
  starts from the cache. With `--cache-dir`, warming up after a restart is reading a file.
* **Speculation** — with `--draft` the draft model's context is set aside and written to disk
  together with the model's. The cache of the `--mtp` head is not saved: after a context is
  restored from memory or disk the head has no pairs for the restored part (the model does
  not recompute it), and until the end of the conversation it guesses from new tokens only —
  which changes the share of accepted guesses, not the output.

For every request the server log shows how many tokens came from the cache and from where
(`Live` — the current context, `Memory`, `Disk`), how long the context took to restore and
how much the set-aside contexts take.

| Model | KV per token (f16) | recurrent-state snapshot | context file |
|---|---|---|---|
| Ternary-Bonsai-2-2B | 12 KiB | 19 MB | 62 MiB (3679 tokens, 1 snapshot) – 127 MiB (4280 tokens, 4 snapshots) |
| Ternary-Bonsai-2.5-27B | 64 KiB | 157 MB | 380 MiB (3679 tokens, 1 snapshot) – 864 MiB (4248 tokens, 4 snapshots) |

A context set aside in memory costs as much, but shares its snapshots with the current one.
Files are written in the background (0.1–2 s on x86 with the file in the page cache; longer
on a Pi's SD card, but the request does not wait).

Measured: an agent with a 3.7K-token system prompt and 10 tools (`prompt_tokens` 3.7–4.3K),
two conversations on one system prompt interleaved with a title request, then a server
restart with the same `--cache-dir`; x86, 4 threads, `--temp 0`, with other builds running
on the machine (load average 6–15, so the seconds are noisy, `cached_tokens` are not). The
"before" column is `--cache-slots 0 --checkpoints 1`: one context and one snapshot.

| Request (Bonsai-2-2B) | before: cached / new, prefill | now: cached / new, prefill |
|---|---|---|
| A1, the agent's first step | 0 / 3723, 100 s | 0 / 3723, 103 s (no warm-up) |
| chat title | 0 / 67 | 0 / 67 |
| A2, a `read_file` result | 0 / 4213, 97 s | 3716 / 497, 17 s (from memory) |
| B1, a second conversation | 0 / 3718, 66 s | 3679 / 39, 1.1 s (system prompt) |
| A3 | 0 / 4287, 86 s | 4206 / 81, 3.2 s (from memory) |
| B2 | 0 / 3779, 98 s | 3711 / 68, 2.1 s (from memory) |
| A4 after the restart | — | 4280 / 59, 1.1 s (127 MiB file read in 0.23 s) |
| B3 after the restart | — | 3679 / 590, 15 s (system prompt from A's file) |

The same scenario on Bonsai-2.5-27B (`max_tokens` 16; another 27B was running on the
machine, so the weights did not fit the page cache together with its weights and prefill
ran at ~2.5 tok/s instead of 5.5):

| Request (Bonsai-2.5-27B) | cached / new | prefill |
|---|---|---|
| `--cache-warm` warm-up (system prompt and 10 tools) | 0 / 3686 | 1497 s |
| A1 | 3679 / 44 | 52 s |
| chat title | 0 / 67 | 46 s |
| A2 | 3716 / 481 (from memory) | 102 s |
| B1 | 3679 / 39 | 7.5 s |
| A3 | 4190 / 65 (from memory) | 12 s |
| B2 | 3711 / 52 (from memory) | 13 s |
| warm-up after the restart | 3679 / 7 (from disk in 1.7 s) | 10.4 s in total |
| A4 after the restart | 4248 / 43 (864 MiB file read in 1.45 s) | 8.5 s |
| B3 after the restart | 3679 / 558 | 175 s |

In both measurements the restart came right after the files were written, and they were
in the page cache: 0.23 s and 1.45–1.7 s are the CRC check and the copy, not disk reads.
After a reboot the time is bound by the drive: from a Pi's SD card (40–90 MB/s) the 864 MiB
file of the 27B reads in ~10–20 s and the 380 MiB system prompt in 4–9 s, from an NVMe or
USB SSD on a Pi 5 in 2–3 s. That is still minutes saved against recomputation.

Without the cache (as before) each of the requests A2–B3 would recompute the whole
3.7–4.3K-token prompt: 25–28 minutes each at this speed, 11–13 minutes on an idle machine.

## Tool calling (function calling)

Tools reach the model the way it was trained: the prompt is byte-identical to the output of
the model's own Jinja template in `transformers` (Qwen3/Bonsai and Maple; checked by
`tests/chat_templates.rs`). Function descriptions go into the system prompt in the Hermes
format (`<tools>…</tools>`), and the model answers with blocks

```text
<tool_call>
{"name": "get_weather", "arguments": {"city": "Paris"}}
</tool_call>
```

which the server returns as OpenAI `message.tool_calls` (an `id` like `call_…`,
`type: "function"`, `function.arguments` as a JSON string) with
`finish_reason: "tool_calls"`; text outside the calls goes to `content` (`null` if there is
none). Tool results (`role: "tool"`) go back to the model as `<tool_response>` blocks,
consecutive ones in one turn. A `<tool_call>` that the model opens inside its reasoning
ends the reasoning and is returned as a call; a call cut off before its `arguments` object
starts is dropped rather than shown as text. The legacy `functions`/`function_call` fields
work too: the reply makes at most one call, returned as `message.function_call`
(`delta.function_call` when streaming) with `finish_reason: "function_call"`, and
`role: "function"` messages are taken as tool results.

**Constrained decoding.** Small models often get JSON wrong, so every sampled token is
checked by an automaton: once the model has opened `<tool_call>`, only an object `{"name":
<one of the functions>, "arguments": <an object matching its parameters schema>}` and the
closing tag are admitted. Supported: `type` (including arrays of types), `properties`,
`required`, `additionalProperties`, `items`, `enum`, `const`, `anyOf`/`oneOf` (both as "any
of these"), `allOf`, `nullable`, local `$ref`s (`#/$defs/…`), recursive ones included,
`minItems`/`maxItems`, `minLength`/`maxLength` (in characters) and, for integers,
`minimum`/`maximum` and their exclusive forms; other keywords are ignored. Keywords side by
side hold together, also next to `$ref` and `anyOf`: types and enums intersect, `properties`
and `required` add up, and `additionalProperties: false` anywhere forbids other keys (as
JSON Schema has it, it also forbids optional properties that only another part declares;
required ones are kept). A schema that cannot be followed answers 400: one no value of at
most 64 KiB satisfies (such as an object that requires itself, or a `$ref` or `allOf` that
leads back to itself; an optional part of this kind is just left out), more than 128
alternatives for one value, or parts used and combined in too many ways to compile (all
tools of a request together). Usually the model picks an admissible token anyway (on
Bonsai-1.7B decoding runs at the same ~14 tok/s with and without the constraint); if not,
the token is masked and sampled again, and then the most likely candidates are tried in
turn. The reply can end only once the JSON is complete; if few tokens remain before
`max_tokens` or the end of the context, the server appends the shortest valid completion
itself, so a call always parses. Such a reply is cut short all the same, and its
`finish_reason` is `"length"`, not `"tool_calls"` or `"stop"`: a string in it may end early
and the values after it are the shortest the schema allows, so do not act on it. (A reply
that the model ends itself with its last token is complete.) When the reply must be a call
(`tool_choice` `"required"` or a function) or JSON (`response_format`) and even the shortest
one cannot fit `max_tokens` or the context, the request fails at once with 400: `max_tokens
N is too small: the reply must be a tool call or JSON value of at least M tokens`, or, when
the context is the limit, the error of a prompt that is too long
(`context_length_exceeded`), whose message tells how much room is left and needed.

| `tool_choice` | Behaviour |
|---|---|
| `"auto"` (default) | the model decides: text and/or calls |
| `"none"` | the tools are visible to the model but `<tool_call>` is forbidden |
| `"required"` | the reply must start with a call (`<tool_call>` is pre-filled in the prompt, or forced after reasoning) |
| `{"type": "function", "function": {"name": "f"}}` | a call of exactly `f` (the name is pre-filled too) |

`parallel_tool_calls: false` allows at most one call per reply (by default any number,
separated by newlines as in the Qwen template). When streaming, a call arrives in
`delta.tool_calls`: first `{index, id, type, function: {name, arguments: ""}}` as soon as the
name is known, then pieces of `function.arguments` as they are generated. Without `tools` in
the request the reply text is not parsed.

**Structured output.** `response_format: {"type": "json_object"}` makes the whole reply a
JSON object, `{"type": "json_schema", "json_schema": {"schema": …}}` an object matching the
schema (after the reasoning, if it is on). A short instruction "Respond with a JSON object
only…" with the schema is added to the system prompt. The schema is shown with the key order
of the request, and objects with `additionalProperties: false` are also written in that
order (nested ones too): put a `reasoning` property before `answer` and the model reasons
first. Tool arguments may have their keys in any order.

Tested on Ternary-Bonsai-8B and 1.7B (`--no-think`) with the `openai` SDK, the OpenAI Agents
SDK and LangChain (`bind_tools`, streaming included): the model calls
`get_weather`/`read_file`, gets the result and answers in text; streamed calls and
`json_schema` work too. Limitations: models of other families (Llama 3, Mistral) with their
own call formats are not supported — only the Hermes/Qwen format is used; `pattern`,
`format`, `multipleOf`, `uniqueItems` and the bounds of numbers that are not integers are
not enforced.

## Several choices and log-probabilities

`n` (1–64; `null` means 1) asks chat and text completions for several choices. The prompt is
processed once, its KV cache is copied into one row per choice, and the rows are decoded
together, one forward pass feeding every unfinished choice its next token; a choice leaves
the batch as soon as it ends. Choice `i` is sampled with the seed `derive_seed(seed, i)`
(`seed` itself for choice 0, a SplitMix64 step from it for the others;
`trit::inference::derive_seed`) and is token for token what a single request with that seed
gets: `n: 1` changes nothing, without a seed (from the request or `trit serve --seed`) the
choices are drawn at random, and at temperature 0 they are all the same. Each choice follows
its own copy of the tool-call or `response_format` constraint and ends on its own; `usage`
counts the tokens of all choices. On Bonsai-1.7B with one thread, one chat request with
`n: 8` (`max_tokens` 200, temperature 0.7, 1250 tokens in all) took 42.0–42.7 s of server
CPU, eight single requests with the same seeds 80–81 s (load average 5–8);
`trit bench --samples K` measures the decoding speed of `K` samples together, and with
`--sampled` it draws their tokens as `trit improve` samples replies, timing the sampler as
well.

Log-probabilities: chat completions take `"logprobs": true` and `top_logprobs` (0–20
alternatives per token; a nonzero `top_logprobs` needs `logprobs`), text completions
`"logprobs": k` (0–20). They are natural logarithms of the model's own distribution at each
position, the softmax of the raw logits before temperature, penalties, filters and
constraints, as in the OpenAI API; a chat token's alternatives come most likely first. A
choice lists the tokens that spell the text it shows: the `content` of a chat message (not
its reasoning or tool calls), the `text` of a completion. A token cut by a stop string is
listed whole; the stop token that ends a reply (end of turn or of text) is not listed.
Without these fields nothing is computed and `logprobs` is `null`. A tiny model
(`trit train --preset tiny`, 150 steps, so the text is noise) answered this request as
follows (`id`, `created` and `timings` left out):

```bash
curl -s http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is trit?"}],
  "n": 2, "seed": 7, "max_tokens": 2, "logprobs": true, "top_logprobs": 1
}'
```

```json
{"object": "chat.completion", "model": "model", "choices": [
  {"index": 0, "message": {"role": "assistant", "content": " R"}, "finish_reason": "length",
   "logprobs": {"content": [
     {"token": " ", "logprob": -2.6895089149475098, "bytes": [32],
      "top_logprobs": [{"token": ":", "logprob": -2.374300956726074, "bytes": [58]}]},
     {"token": "R", "logprob": -3.3453259468078613, "bytes": [82],
      "top_logprobs": [{"token": "R", "logprob": -3.3453259468078613, "bytes": [82]}]}]}},
  {"index": 1, "message": {"role": "assistant", "content": " `f"}, "finish_reason": "length",
   "logprobs": {"content": [
     {"token": " `", "logprob": -2.8529019355773926, "bytes": [32, 96],
      "top_logprobs": [{"token": ":", "logprob": -2.374300956726074, "bytes": [58]}]},
     {"token": "f", "logprob": -3.4632186889648438, "bytes": [102],
      "top_logprobs": [{"token": "to", "logprob": -3.3271589279174805, "bytes": [116, 111]}]}]}}],
 "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24,
           "prompt_tokens_details": {"cached_tokens": 0}}}
```

Choice 1 of a text completion (`"prompt": "The server"`, `"n": 2`, `"seed": 3`,
`"max_tokens": 2`, `"logprobs": 1`) carries the legacy shape: the alternatives are an object
keyed by their text, in no order (of alternatives spelled alike, such as the byte pieces of
one character, the most likely is kept), and `text_offset` counts characters from the start
of the choice's text:

```json
{"index": 1, "text": "pep", "finish_reason": "length",
 "logprobs": {"tokens": ["pe", "p"], "token_logprobs": [-4.482978343963623, -3.9225070476531982],
              "top_logprobs": [{" `": -3.043001174926758}, {"c": -1.6649246215820312}],
              "text_offset": [0, 2]}}
```

**Streaming.** Each choice first gets its own role chunk (an empty one in text
completions); then the chunks of all choices interleave, each naming its choice in
`choices[0].index`. A chunk with content carries the log-probabilities of the tokens it is
the first to show, so the tokens, log-probabilities and alternatives of a choice's chunks
add up to those of its whole `logprobs`; role, reasoning, tool-call and finish chunks carry
`null`. In text completions `text_offset` goes on counting across chunks and adds up as
well while the generated bytes decode as valid UTF-8; after an invalid sequence (shown as
U+FFFD) a token's streamed offset can differ from the one in the whole response. Every
choice ends with its own finish chunk (with its `timings`: the prompt's processing counts
in choice 0's), then one usage chunk for the whole request (`stream_options.include_usage`)
and `data: [DONE]`.

**Limits.**

* Choices sampled together each get a KV cache with room for the prompt and `max_tokens`
  (the rest of the context for a chat request without `max_tokens`). When the memory
  available once the prompt was resumed from the prompt cache cannot hold them, the request
  gets 400 before any response starts, streamed or not. For example, a chat request
  without `max_tokens` for 64 choices on a server with a 262144-token context at 1 KiB per
  token needs 16 GiB; on a machine with 15.12 GiB available it gets `not enough memory for
  KV cache of the samples: need 16.00 GiB, available 15.12 GiB; ask for fewer choices ('n')
  or a lower 'max_tokens'`. In the library, `ServerConfig::choices_ram` sets that bound.
* Speculative servers (`--draft`, `--mtp`, `--lookup`) and models with recurrent layers
  (Qwen3.5, Bonsai 2/2.5, Kimi Linear) sample the choices one after another, each resuming
  from the prompt, with no cache of their own.
* After a request with several choices the live context ends at the prompt: the next turn
  of the conversation reuses the prompt and recomputes the reply it continues.
* `/v1/completions` refuses `echo: true`, since the prompt's log-probabilities are not
  reported; llama.cpp's `/completion` answers one choice, refuses `n` above 1 and ignores
  `logprobs`.

## Clients

Any OpenAI-compatible client is pointed at the base URL `http://<pi>:8080/v1` with any key:

```bash
curl -s http://raspberrypi.local:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Weather in Paris?"}],
  "tools": [{"type": "function", "function": {"name": "get_weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://raspberrypi.local:8080/v1", api_key="anything")
reply = client.chat.completions.create(model="bonsai", messages=[{"role": "user", "content": "Hi"}])
print(reply.choices[0].message.content)
```

**opencode** (`opencode.json`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "trit": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "trit",
      "options": { "baseURL": "http://raspberrypi.local:8080/v1", "apiKey": "anything" },
      "models": { "bonsai-8b": { "name": "Bonsai 8B (trit)", "limit": { "context": 8192, "output": 2048 } } }
    }
  }
}
```

**Continue** (agent mode, `config.yaml`):

```yaml
models:
  - name: Bonsai 8B (trit)
    provider: openai
    model: bonsai-8b
    apiBase: http://raspberrypi.local:8080/v1
    apiKey: anything
    roles: [chat, edit, apply]
    capabilities: [tool_use]
```

**Cline** — the "OpenAI Compatible" provider, the same base URL, any key and model name;
both native tool calls and Cline's XML tools (which travel as plain text) work.

**aider** (edits travel as text, no function calling needed):

```bash
OPENAI_API_BASE=http://raspberrypi.local:8080/v1 OPENAI_API_KEY=anything aider --model openai/bonsai
```

**OpenAI Agents SDK**:

```python
from agents import Agent, OpenAIChatCompletionsModel, Runner, function_tool, set_tracing_disabled
from openai import AsyncOpenAI

set_tracing_disabled(True)
client = AsyncOpenAI(base_url="http://raspberrypi.local:8080/v1", api_key="anything")

@function_tool
def get_weather(city: str) -> str:
    return f"18°C and sunny in {city}"

agent = Agent(name="assistant", tools=[get_weather], model=OpenAIChatCompletionsModel(model="bonsai", openai_client=client))
print(Runner.run_sync(agent, "What's the weather in Paris?").final_output)
```

**LangChain**:

```python
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

@tool
def get_weather(city: str) -> str:
    """Get the current weather in a city."""
    return f"18°C in {city}"

llm = ChatOpenAI(base_url="http://raspberrypi.local:8080/v1", api_key="anything", model="bonsai")
print(llm.bind_tools([get_weather]).invoke("Weather in Paris?").tool_calls)
```
