# Speculative decoding

*[Русская версия](ru/speculative.md) · [README](../README.md)*

Decoding one token at a time is bound by memory: every token reads all the weights (6.7 GB
for Bonsai-2.5-27B, ~0.56 s on a Pi 5). A pass over several tokens reads the weights once,
so trit guesses the next few tokens cheaply and checks them with one pass of the large
model: every guessed position the model agrees with is a nearly free token. Sources of
guesses:

* `--lookup` — prompt lookup: the last n-gram of the context (from 8 tokens, or from
  `--lookup-ngram` if that is larger, down to `--lookup-ngram`; 2 by default) is searched
  for in the earlier text, and its continuation becomes the guess. No second model is
  needed; very effective for code edits, quotes and JSON, where the model rewrites parts
  of the prompt.
* `--draft small.trit` — a draft model with **the same tokenizer** (checked at load: the
  tokens the two vocabularies share must be spelled the same and the end-of-text token
  must have the same id, else the draft is refused; tokens appended to the end of one
  vocabulary, such as the audio tokens of Bonsai 2.5 that Bonsai 2 lacks, do not matter).
  It runs a few tokens ahead (greedily, or sampling when the model samples without
  constraints) and keeps its cache in step with the model. If its context is shorter, it
  guesses while the conversation fits and only lookup (or plain decoding) continues after
  that.
* `--mtp` — the model's own multi-token prediction (MTP) head instead of a draft model (not
  together with `--draft`; with `--lookup` it combines). The head is one Qwen3.5 decoder
  layer with full attention and its own KV cache: from the model's final hidden state at
  position `p` (after the last norm) and the embedding of token `p + 1` it predicts token
  `p + 2`; the embedding table and the output head are shared with the model. The model
  hands over its hidden states from its own passes (prompt and verification) without
  recomputation. For further guesses the head's output replaces the model's hidden state
  (as in mlx-vlm); the pairs of rejected guesses leave its cache, accepted ones stay, so
  every round the head recomputes one new pair with a real hidden state. The head's cache
  follows the model's context: its prefix is reused across server requests (up to the
  first different image, like the model's; when a hybrid model rolls back to a snapshot,
  the pairs after it are rebuilt from recomputed states), and if a prompt diverges from
  the previous one right after a position the model does not recompute, one pair at the
  boundary is lost (one attention key). It works with constraints, sampling and images.

  The official v2 draft head of Ternary-Bonsai-2.5-27B (`mtp-v2-head.safetensors`, 265 MB:
  GGUF tensor names `nextn.*`, `attn_*`, `ffn_*`; MLX affine 4-bit matrices, groups of 32)
  is added to a `.trit` file at conversion, also from an existing `.trit` (~30 s):

  ```bash
  trit convert bonsai-25-27b.trit bonsai-25-27b-mtp.trit --mtp mtp-v2-head.safetensors
  trit serve -m bonsai-25-27b-mtp.trit --mtp --no-think
  ```

  The 4-bit matrices are stored as q8 (half the traffic of f16 and an existing kernel; the
  requantisation error is a fraction of a percent of a block): +430 MiB to the file. Older
  files read as before, and older trit versions read the new file without noticing the head.

Together: a prompt-lookup guess when one is found, else the draft model (or the head).
With `--draft`, lookup matches only n-grams of 8 tokens by default: after a short match
("of the", brackets in code) the draft model guesses better (Bonsai-8B with a 1.7B draft,
160 tokens: `--lookup-ngram 2` took 2–20% more passes than the draft model alone), while a
long match — a span of the prompt being rewritten — guesses as well and for free. With
`--mtp` matches start at 2 tokens, as without a draft model: short matches help the head
(on the 27B, 2-grams are accepted more often than 8-grams, on both the edit and the
function below). `--draft-max N` sets how many tokens to guess per pass (5 by default, at
most 255); the length adapts to acceptance (+1 after a fully accepted pass, accepted + 1
after a rejection), and the head stops guessing once it is less than 70% sure that all its
guesses are right; `--draft-fixed` turns that off. The flags exist on `generate`, `chat`,
`serve` and `bench`.

**What changes in the output.** At every guessed position the token is chosen exactly as
without guesses (the same sampler, the repetition penalty over the history up to that
position, the function-calling / `response_format` constraints) and the guess is kept only
if it equals that token. Greedy decoding (`--temp 0`) is therefore identical to plain
decoding token for token, and so is sampling with prompt lookup alone (deterministic
guesses use the random stream as plain decoding does). For deterministic guesses this is
speculative sampling with a one-hot `q` (keep `x` with probability `p(x)`, else draw from
`p` without `x`); guesses that a draft model or the MTP head sampled from `q` are kept with
probability `min(1, p(x)/q(x))`, and on rejection the token is drawn from
`normalize(max(0, p − q))`. That keeps the model's output distribution, but the random
stream is used differently, so a seeded sampling run with `--draft` or `--mtp` can produce
different text than without them. Under a constraint (tool calls, JSON) the draft model and
lookup propose only tokens the constraint admits. EOS, stop tokens and stop strings,
`max_tokens`, the end of the context and a disconnected client cut the output inside an
accepted run exactly where they would without speculation. Statistics are printed by
`generate`/`chat`/`bench`
(`draft: 127 tokens, 78 accepted (61.4%); 50 passes for 128 tokens; guessing took 3906.7 ms`
— the last number is the time spent guessing inside decoding) and reported in the server's
`timings` (`draft_n`, `draft_n_accepted`).

**Rolling back a recurrent state.** Attention layers simply truncate their KV cache, but a
Gated DeltaNet state cannot be wound back. So every head has two state slots: the first
speculative pass writes its result into the spare slot instead of in place (the first
recurrence step reads the original slot and writes the decayed state into the spare one —
no separate copy), and the saved original state together with the recorded inputs of
every position (`q`, `k`, `v` after the convolution, the decay gates and `β`, the
convolution inputs) let a rejection return exactly: the recurrence of the accepted
positions alone is replayed from the original slot, without a single projection. The cost
for Bonsai-2.5-27B (48 layers × 48 heads × 128×128 f32 ≈ 150 MB of state): writing the
spare slot adds ~150 MB of traffic to the 6.7 GB of weights (~2%), a rejection replays and
reads and writes the state once more (~4.5%); the inputs of the positions take ~4 MB per
guessed token. The spare slots take memory only while speculation is on (+150 MB for the
27B). A hybrid draft model rolls back the same way; the prompt snapshot
(`<|im_start|>assistant`) keeps working.

Bonsai-2.5-27B with the Ternary-Bonsai-2-2B draft (the same 248320-token vocabulary) on a
Pi 5:

```bash
trit convert path/to/Ternary-Bonsai-2-2B-mlx-2bit bonsai-2-2b.trit
trit serve -m bonsai-25-27b.trit --draft bonsai-2-2b.trit --lookup --no-think --host 0.0.0.0 --ctx 8192
trit chat -m bonsai-25-27b.trit --draft bonsai-2-2b.trit --lookup --no-think
```

A 16 GB Pi has room for both models (6.7 + ~0.6 GiB of weights, caches of a few hundred MB).

## Measurements

x86, 4 AVX2 threads, `--temp 0`; in every case the output is byte-identical to plain
generation. The host was shared with other jobs, and repeated runs vary by ±20%:

| Model | Task | Without speculation | With speculation | Guesses accepted | Tokens per pass |
|---|---|---|---|---|---|
| Bonsai-8B + `--draft` Bonsai-1.7B | write a function, 128 tokens | 3.9–5.4 tok/s | 4.2–5.2 tok/s | 61–72% | 2.6 |
| Bonsai-8B, `--lookup` | rename a variable in a 40-line function | 5.0 tok/s | 8.4 tok/s | 78% | 3.1 |

Bonsai-2.5-27B with the 2B draft and the MTP head (`--mtp`, a file with the head from
`trit convert --mtp`), 96 tokens, ChatML with an empty `<think>` block; "function" — write a
Python `top_k_frequent` with a docstring and input checks (81 prompt tokens), "edit" —
rename a variable in a 23-line function (321 tokens). Two runs of each variant,
interleaved, each started at a load average below 3 (4–6 during the runs: the host was
shared with other jobs); the output always equals plain generation byte for byte, and the
number of passes and the acceptance are deterministic:

| Variant | Function | Accepted | Tokens per pass | Edit | Accepted | Tokens per pass |
|---|---|---|---|---|---|---|
| no speculation | 1.94–2.39 tok/s | — | 1 | 1.81 tok/s | — | 1 |
| `--mtp` | 3.65–3.68 tok/s | 72.5% | 3.2 | 3.20–3.86 tok/s | 77.2% | 3.8 |
| `--draft` Bonsai-2-2B | 3.33–3.61 tok/s | 71.3% | 3.3 | 3.88–4.08 tok/s | 94.0% | 5.3 |
| `--mtp --lookup` (n-grams from 2) | 3.75 tok/s | 72.8% | 3.3 | 5.33–5.37 tok/s | 90.6% | 5.1 |
| `--mtp --lookup --lookup-ngram 8` | 2.82 tok/s¹ | 69.8% | 3.3 | 4.61–4.93 tok/s | 87.2% | 4.6 |
| `--draft` 2B `--lookup` | 3.49 tok/s | 69.5% | 3.2 | 2.96 tok/s¹ | 91.8% | 5.3 |
| `--lookup` | 2.51 tok/s | 52.6% | 1.3 | 4.38–5.15 tok/s | 95.1% | 5.1 |

¹ A single run under load: the load average rose to 9.5 (`--draft` 2B `--lookup` on the
edit) and to 5.5 (`--mtp --lookup --lookup-ngram 8` on the function). The cause of the
slowdown is not established: the number of passes is the same as without `--lookup`, but in
the second case guessing also took longer (4.9 s for 96 guesses against 3.8 s for 91 with
`--mtp` alone; 3.0 s with 2-grams), and the measurement cannot separate the host's load from
the head's catching up on pairs after lookup rounds. These numbers cannot be compared with
the others.

The MTP head guesses the function as well as the 2B draft (the first guess of a round: 92%
with `--draft-max 1`), but the edit noticeably worse: copying long spans of the prompt is
something the 2B does better than one layer of a head; for edits with `--mtp`, add
`--lookup`. With `--draft-max 2` (two guesses, as `block_size` 3 in mlx-vlm) the head is
accepted 91% of the time with 35 passes on the function — 3.60 tok/s, the same as with five.
A head step on x86 takes ~42 ms per guess (the q8 layer, 451 MB, ~25 ms; the shared ternary
output head 248320 × 5120, 338 MB, ~21 ms), a 2B step 50–58 ms: the head reads more but has
one layer instead of 24. Every round the head recomputes one pair (its output for accepted
guesses stays in its cache, as in mlx-vlm); a variant that recomputed the pairs of all
accepted tokens from the model's real hidden states was accepted 3 points more often
(75.6%, 28 passes on the function), but recomputing up to 6 rows of the layer costs up to
85 ms against 25 for one. The head processes the prompt together with the model: one layer
row per token (~14 ms on x86 in a batch, ~8% added to the 27B's prefill). Restricting the
argmax of a guess to the first 32768 tokens of the vocabulary (which would make the head
7.6 times cheaper) did not change acceptance on these prompts, but nearly all Cyrillic in
the Qwen3.5 vocabulary lies beyond id 131072, so such a cut would hurt Russian text, and
trit does not make it.

Qwen4-35B-A3B (`UD-IQ4_XS`, 32 GB with its n-gram table) with the prediction head in its GGUF file, on a Ryzen 5 3600X
(6 threads, dual-channel DDR4-2666, 18 GB of memory for the process, other services running);
"text" is a Russian explanation of hash tables (38 prompt tokens, 150 generated), "edit" renames a
variable in a 20-line function (156 and 130). The last row is the median of three runs, with a
head that stops when unsure; the others are one run each from before it did and before the experts
were computed in larger pieces (no speculation has since reached 9.1 on the text). The 70% were chosen
on these two prompts, so other text may gain less. The output always equals plain generation byte
for byte:

| Variant | Text | Accepted | Edit | Accepted |
|---|---|---|---|---|
| no speculation | 8.8 tok/s | — | 9.0 tok/s | — |
| `--mtp --draft-max 1` | 10.8 tok/s | 71% | — | — |
| `--mtp --draft-max 2` | 10.5 tok/s | 60% | 13.8 tok/s | 98% |
| `--mtp --draft-max 3` | 10.3 tok/s | 55% | — | — |
| `--mtp --lookup --draft-max 2` | 10.9 tok/s | 59% | — | — |
| `--mtp --lookup --draft-max 3` | — | — | 14.9 tok/s | 85% |
| `--mtp`, stops when unsure | **12.3 tok/s** | 76% | **16.8 tok/s** | 95% |

**What to expect on a Pi.** A pass over `k + 1` tokens costs more than one: on x86 a
verification pass of the 27B (decoding time without guessing time, divided by the number of
passes) is ~1.8× a plain one at ~4 tokens and ~2.2–2.4× at ~6. On a Pi 5 a single token is
bound by reading the weights: a pass reads 6.86 GB (the whole file except the 338 MB
embedding table, of which only rows are read) in ~0.58 s at ~11.8 GB/s, ~1.7 tok/s; the gain
on a Pi has not been measured. An estimate from the bytes per pass (a model pass is 6.86 GB
at any token count, an MTP head step 0.79 GB, a 2B step 0.51 GB) gives a ceiling: function —
`--mtp` 4.1 tok/s, `--draft` 4.6; edit — `--mtp` 4.6, `--draft` 6.8, `--lookup` 8.7. If a
multi-token pass on a Cortex-A76 grows as it does on x86: function — `--mtp` ~2.6 tok/s,
`--draft` ~2.8; edit — `--mtp` ~2.8, `--draft` ~3.3, `--lookup` ~4.0. On x86 a head step and
a 2B step take similar time (42 and 50–58 ms), but on a Pi, where everything is bound by
memory reads, a head guess reads ~1.5 times more (0.79 GB against 0.51), so `--draft` is
faster at the same acceptance. Use the head if you do not want to keep a second model and
its cache (the head has one attention layer, ~4 KB per token in f16; the 2B has 6 attention
layers and a recurrent state). On an 8 GB Pi the 27B is tight already; the head (+430 MiB)
or the 2B (~0.5 GiB) are for a 16 GB Pi.
