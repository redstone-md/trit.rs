# Raspberry Pi: a local coding assistant

*[Русская версия](ru/raspberry-pi.md) · [README](../README.md)*

Ternary inference is bound by memory bandwidth, which makes small ARM boards unusually
effective per watt. This page covers what to run on a Pi as the backend of opencode /
Continue / aider (`trit serve`). All three models below are ternary Bonsai 2 models with
the hybrid attention of Qwen3.5 (3 Gated DeltaNet layers per full-attention layer) and a
shared 248320-token vocabulary, so the 2B can serve as the draft model of the 9B.

| Model | `.trit` (no vision tower) | Memory: weights + cache at 8K / 16K / 32K | Code (see below) | x86, 4 threads (measured) |
|---|---|---|---|---|
| Ternary-Bonsai-2-2B | 487 MiB | 0.63 / 0.73 / 0.91 GiB | function correct; rename broken | 20–21 tok/s, prompt 72–77 tok/s |
| Ternary-Bonsai-2-4B | 1.06 GiB | 1.46 / 1.71 / 2.21 GiB | function correct (one doctest wrong); rename without errors | 10.2–10.5 tok/s, prompt 31–33 tok/s |
| Ternary-Bonsai-2-9B | 2.24 GiB | 2.64 / 2.89 / 3.39 GiB | as the 4B | 5.6–7.3 tok/s, prompt 17–21 tok/s |
| 9B + 2B draft | 2.72 GiB | 3.3 / 3.6 / 4.3 GiB | — | 7.1–8.8 tok/s on the function, 7.5–10.4 on the rename |

x86 measurements: `--temp 0`, `--repeat-penalty 1.0`, a host shared with other jobs (load
average 4–6). The cache is what `trit serve` prints at startup (an f16 KV cache of 8
full-attention layers, ~32 KiB per token for the 4B/9B and ~12 KiB for the 2B, plus the
DeltaNet state with its snapshot: 150 MiB for the 4B/9B, 58 MiB for the 2B); cache pages are
allocated as the context fills. Peak RSS on a 321-token prompt: 4B 1.28 GiB, 9B 2.49 GiB, 9B
with the 2B draft 3.06 GiB. The quality check is greedy, `--repeat-penalty 1.0`, an empty
`<think>` block: write `top_k_frequent` with type hints, a doctest and input checks, and
rename a variable in a 40-line function. The 4B and 9B write a correct function (both get
one doctest with tied frequencies wrong) and rename without errors; the 2B loses
`records = []` and breaks one line. **A repetition penalty breaks code**: at 1.1 (the
former default) the 4B breaks the indentation of the rename (tabs instead of spaces), the
2B and 9B start reasoning in comments, and the acceptance of the 2B draft's guesses drops
from 85–99% to 63–65%. That is why the penalty is now off by default (1.0); for prose it can
be turned on with `--repeat-penalty 1.1`. These 1.1 figures were measured before 0.3.0,
when a token that occurred k times in the window was penalised k times over; the penalty
now applies once per distinct token, as in llama.cpp, which is milder on frequent tokens;
the figures have not been measured again.

## Speed on a Pi (estimate)

Decoding is bound by memory: every token reads all ternary weights (the 9B without its
embedding table, which in the 2B/4B is also the head), the DeltaNet state (one read and one
write: 19 MiB for the 2B and 50 MiB for the 4B/9B per copy; the 64 KiB state of one head
stays in L2 between the passes of a step) and the KV cache. The attention kernel reads
every key and value row once for all query heads sharing a kv head, so the estimate reads
the cache once per kv head. This has not been measured on a Pi; on x86 the cache fits in L3
up to 32K positions and the difference is small, but at 128K (512 MiB of cache at the 4B's
geometry, more than L3) the attention of one token takes 80 ms instead of 157 ms when the
cache is read once per query head, as before that kernel. With that older reading the 16K
column would be ~1.0 tok/s for the 4B and ~0.8 for the 9B. The prompt is bound by compute:
the ternary kernel on a Cortex-A72 without `sdot` takes ~17.5 cycles per block of 128
weights and token (llvm-mca, tiles of 4 tokens, built for `cortex-a72`), on an A76 with
`sdot` ~14. Assumed: ~4 GB/s and 4 × 1.8 GHz for a Pi 4, 11.8 GB/s and 4 × 2.4 GHz for a
Pi 5, ~65% of the peak on prompts.

| Model | Pi 4: reply (start of context / 16K) | Pi 4: prompt | Pi 5: reply | Pi 5: prompt |
|---|---|---|---|---|
| Ternary-Bonsai-2-2B | ~6 / ~4.5 tok/s | ~25 tok/s | ~18 tok/s | ~40 tok/s |
| Ternary-Bonsai-2-4B | ~2.7 / ~1.9 tok/s | ~10 tok/s | ~8 tok/s | ~16 tok/s |
| Ternary-Bonsai-2-9B | ~1.5 / ~1.2 tok/s | ~5 tok/s | ~4.5 tok/s | ~8 tok/s |

A mixture of experts reads only its active experts per token: the ternary Maple-Preview
(20B parameters, ~1.5B active) is estimated at ~13–20 tok/s on a Pi 5 (~20 with
`--head-dtype q8`; ~7 GB in use, tight on an 8 GB Pi and comfortable on 16 GB) — a class of
model that does not fit a Pi in bf16. See [Ternary
models](models.md#mixture-of-experts-maple-preview-qwen3-moe).

`--lookup` speeds up code edits (the model rewrites parts of the prompt): on x86 the rename
runs 1.5–2 times faster with the 4B and 9B (85% of the guesses accepted, 3.4 tokens per
pass). On a Pi 4 a pass over 4–6 tokens is already bound by compute (~0.5–0.8 s for the 9B
against ~0.55 s of reading the weights), so the gain will be smaller — around 1.5–2× on
edits. The 2B draft gives the 9B 1.1–1.4× on x86 (85–99% of the guesses accepted), but on a
Pi 4 each of its tokens costs a quarter of a 9B token and a verification costs more than
one; expect 1.1–1.3×. For the 4B the 2B draft does not pay off (its token costs almost half
of a 4B token).

**The main limit is the prompt.** Agents send a long system prompt with their tool
descriptions (around 10K tokens for opencode): on a Pi 4 the first request takes ~15 minutes
with the 4B and ~30 with the 9B. After that the server takes the common prefix from its
cache and processes only new messages and tool results, so keep `trit serve` running and do
not change the set of tools between requests. Clients with a short prompt (aider, Continue
in chat mode) are noticeably more comfortable on a Pi 4.

While it processes a prompt, the server sends streaming clients a comment such as
`: prefill 1280/3686` every 10 s (or after every pass of 256 tokens, if one takes longer:
around 50 s for the 9B on a Pi 4), and starts other replies after a minute, so that clients
which give up on a silent connection (Node's `fetch` after 5 minutes) keep waiting. A client
with a limit on the whole request still needs a larger one; if it gives up and sends the
request again, the server goes on from the tokens it had processed. See
[Disconnects and long prompts](server.md#disconnects-and-long-prompts).

## Recommendation

* **Pi 4 (8 GB, ~5 GB free):** Ternary-Bonsai-2-4B with `--lookup` and a 16K context
  (1.7 GiB with the cache; 2.2 GiB at 32K). The 9B fits (2.9 GiB at 16K) and writes code as
  well in these checks, but is half as fast in replies (~1.5 tok/s) and prompts; the 9B with
  the 2B draft (3.6 GiB at 16K) only if 5 GB are really free. A heatsink with a fan is
  needed: under load on all 4 cores a Pi 4 without cooling throttles.
* **Pi 5 (16 GB):** Ternary-Bonsai-2-9B with `--lookup` (and the 2B as `--draft`) and a 32K
  context, or Bonsai-2.5-27B with the 2B draft (see [Speculative decoding](speculative.md))
  when quality matters more than speed. On an 8 GB Pi 5, the 9B with 16K.

Building on the Pi itself (`sdot` is picked at runtime on a Pi 5; on a Pi 4,
`target-cpu=native` — Cortex-A72 — shortens the prompt according to llvm-mca: tiles of 2–4
tokens take ~17.2–17.5 cycles per block against 22.5–27.4 for a generic AArch64 build, see
[The kernel on Cortex-A72](#the-kernel-on-cortex-a72)):

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

Cross-building for a Pi 4 on x86:

```bash
RUSTFLAGS="-C target-cpu=cortex-a72" CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc cargo build --release --target aarch64-unknown-linux-gnu
```

The model (on any machine; the MLX pack is 1.9 GB with the vision tower, which `--no-vision`
drops):

```bash
hf download prism-ml/Ternary-Bonsai-2-4B-mlx-2bit --local-dir bonsai2-4b-mlx
trit convert bonsai2-4b-mlx bonsai-2-4b.trit --no-vision
```

The server (`--cache-dir` keeps the agent's processed system prompt on disk: after a restart
it is read in seconds instead of 15 minutes, see
[Prompt caching](server.md#prompt-caching-as-in-openai-and-anthropic)):

```bash
trit serve -m bonsai-2-4b.trit --lookup --no-think --ctx 16384 --cache-dir ~/.cache/trit --host 0.0.0.0 --port 8080
```

The 9B with the 2B draft (`prism-ml/Ternary-Bonsai-2-9B-mlx-2bit`,
`prism-ml/Ternary-Bonsai-2-2B-mlx-2bit`):

```bash
trit serve -m bonsai-2-9b.trit --draft bonsai-2-2b.trit --lookup --no-think --ctx 16384 --cache-dir ~/.cache/trit --host 0.0.0.0 --port 8080
```

opencode (`opencode.json`; the context limit is the same as `--ctx`, `timeout: false` because
the first request with a long system prompt takes minutes):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "trit": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "trit",
      "options": { "baseURL": "http://raspberrypi.local:8080/v1", "apiKey": "anything", "timeout": false },
      "models": { "bonsai-2-4b": { "name": "Bonsai 2 4B (trit, Pi)", "limit": { "context": 16384, "output": 2048 } } }
    }
  },
  "model": "trit/bonsai-2-4b"
}
```

## The kernel on Cortex-A72

The A72 has no `sdot`, so the ternary kernel multiplies the `w + 1` codes by the int8
activations with `smlal` into `i16` (8 products per cycle, pipeline F0 only) and widens the
sums with `sadalp` once per block. llvm-mca 18 (`-mcpu=cortex-a72`; LLVM 18 models the A72
with the Cortex-A57 model, pipelines W/X = F0/F1) on the inner loop over a group of 4
blocks in rustc 1.97 (LLVM 22) assembly, cycles per block of 128 weights and token; stack
accesses per iteration in parentheses:

| Tokens per tile | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| `scaled`, built for `cortex-a72`, before | 20.8 | 18.3 (8) | 18.9 (27) | 21.4 (96) |
| `scaled`, built for `cortex-a72`, after | 20.8 | 17.3 (0) | 17.2 (6) | 17.5 (41) |
| `scaled`, generic AArch64, before | 21.3 | 19.8 (21) | 19.5 (47) | 21.5 (105) |
| `scaled`, generic AArch64, after | 21.3 | 27.4 (68) | 26.8 (115) | 22.5 (119) |
| `sums` (one scale per matrix), both builds | 19.1 | 16.0 | 16.0 | 16.0 |

Multi-token tiles now keep one `i16` accumulator per token (forwarding the accumulator
between `smlal`s issues them one per cycle), and in the `cortex-a72` build tiles of 2–3
tokens spill almost no accumulators to the stack. The generic AArch64 build schedules loads
differently and spills more, so a Pi 4 needs `target-cpu=native`. The Cortex-A57 model is
approximate and the same one LLVM schedules the `cortex-a72` build with; these numbers have
not been checked on hardware, but stack accesses are extra instructions under any model.
The lower bound for `smlal` is 16 cycles per block and token.

The alternatives tried are not faster. A ternary weight selects an activation, so the sum
can be gathered with masks (`cmtst`/`and`) and `sadalp` on pipeline F1, leaving F0 to
`smlal`, but codes 0..2 need two masks and two accumulations per vector, and `and` takes
cycles from both pipelines: with 1–3 vectors of a block of 8 through masks, 14.3–16.3 for
`sums` at 4 tokens, but 16.7–21 for `scaled`. Folding the scales in every block (as the
AVX2 kernel does) instead of pairwise sums of four blocks gives 16.9 at 3–4 tokens but is
worse at 1–2. Decoding one token on a Pi 4 is bound by memory anyway (~21 cycles per 32
bytes of weights — ~10 GB/s on 4 cores against ~4 GB/s of DRAM). The f16 paths (attention
over the KV cache, `half_dot`/`half_axpy`) are bound by memory too; for them, how often the
cache is read matters more — see above.
