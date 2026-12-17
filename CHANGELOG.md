# Changelog

All notable changes to this project are documented here; 0.2.0 and older are
in [docs/changelog-0.2.md](docs/changelog-0.2.md). The format follows
[Keep a Changelog](https://keepachangelog.com/).

## [0.3.0] — unreleased

### Added

- **GGUF import** (v2/v3, streamed row by row through `mmap`): llama, mistral,
  qwen2/qwen3, bitnet, glm4 and the MLA/MoE families deepseek2/deepseek32/glm4moe
  (fused expert tensors sliced per expert at row granularity, router and
  correction-bias tensors, shared experts, `attn_k_b`/`attn_v_b` stored split
  for llama.cpp's absorbed attention); `f32/f16/bf16`, `q4_0/1`, `q5_0/1`,
  `q8_0/1`, `q2_K`–`q6_K`, `iq4_nl` and `tq1_0/tq2_0`. Ternary tensors keep
  their exact block scales and token tables that are ternary in every
  128-group are packed to 2 bits. YaRN rope scaling is read from the
  metadata. A GGUF file also runs directly, converted at load.
- **GGUF tokenizer extraction**: the embedded `tokenizer.ggml.*` BPE is
  reassembled, with the pre-tokeniser of its family (Qwen2, Qwen3.5, Llama 3,
  GPT-2, DeepSeek), and written into the converted `.trit` — verified
  token-for-token identical to the reference `tokenizer.json`.
- **Gemma 4 support**: heterogeneous hybrid attention (sliding/full layers with
  per-layer head widths), K=V weight sharing on full layers, partial and
  proportional RoPE, trained per-layer `layer_scalar`, sandwich norms, GeGLU,
  embedding scaling, final logit softcap — parity-verified against a NumPy
  reference implementation including the cached decode path.
- **Gemma 4 E2B/E4B**: KV sharing — the last `num_kv_shared_layers` layers
  attend with their own queries over the keys and values of the last earlier
  layer of their type and allocate no cache of their own (the KV cache is 57%
  smaller for E2B and 43% for E4B); per-layer token embeddings with their
  gated per-layer projections; the double-wide MLP of the shared layers. The
  NumPy reference and a new tiny fixture are cross-checked against HF
  `transformers` 5.27 (logits within 1.2e-5), and parity tests cover the full
  forward, cached decode and a `.trit` export with a saved and restored cache.
  `--head-dtype q8` also quantises the per-layer embedding table. Gemma 4
  configs with a mixture-of-experts block (26B-A4B) or bidirectional attention
  are rejected with a clear error.
- **DeepSeek/GLM-style MoE**: sigmoid routing with selection-only correction
  bias (also implied by `topk_method = "noaux_tc"`), routed scaling factor,
  shared experts, dense-first layers, attention q/k/v biases, the
  `n_routed_experts` config name — parity-verified.
- **Multi-head latent attention (MLA)** for DeepSeek-V2/V3, GLM-4.7-Flash,
  GLM-5.x and Kimi K2/K3: a compressed latent KV cache stored once (576 values
  per token at GLM-5 geometry, also in prompt-cache files and the memory
  estimate), absorbed-form attention (mathematically exact), interleaved RoPE
  with DeepSeek's YaRN mscale, optional q-lora path — parity-verified against
  the expanded-form reference, plus an end-to-end smoke test converting and
  running the real DeepSeek-V2-Lite 15.7B checkpoint (4.77 GiB `.trit`,
  10.8 tok/s on a 6-core CPU).
- **Group-limited expert routing** (DeepSeek-V3/GLM-5 `n_group`/`topk_group`) —
  parity-verified.
- **DSA sparse-attention indexer** (GLM-5.x, DeepSeek-V3.2): lightning-indexer
  scoring, per-query top-k selection, indexed attention — parity-verified
  against the NumPy reference including cached decode. Shared-indexer threading
  of GLM-5.2/5.3: layers without indexer weights reuse the preceding full
  layer's selection, exactly matching the checkpoint layout.
- **Kimi Linear** (Kimi Delta Attention): KDA layers — the Gated DeltaNet
  delta rule with one decay rate per key channel, separate q/k/v projections
  and short convolutions, low-rank decay and output gates, a sigmoid-gated
  output norm — interleaved with MLA layers without positional encoding and a
  DeepSeek-style MoE. Both recurrences share one implementation, including
  the speculation trail and prompt-cache checkpoints. Imported from HF
  checkpoints and llama.cpp `kimi-linear` GGUF files — parity-verified against
  a NumPy port of `modeling_kimi.py` and the FLA KDA kernels (recurrent and
  chunked forms cross-checked), including cached decode, rewound speculation,
  a restored prompt cache and the GGUF import.
- **DeepSeek tokenizer chain** — byte-exact against the reference `tokenizers`
  library.
- **FP8 import**: `F8_E4M3` safetensors weights with blockwise inverse scales
  (the GLM-5.x-FP8 / GLM-5.3 layout) dequantise transparently at load —
  verified byte-for-byte against real checkpoint shards.
- **Optional GPU backend** (`--features gpu`): portable wgpu compute path for
  the W2A8 projections of one token or a batch — decode, prefill chunks,
  speculative verification, MoE expert batches. Packed weights (per-tensor or
  per-block scales) are uploaded once per matrix; a workgroup decodes each
  weight block once for a tile of 8 tokens (`dot4I8Packed`). Matrices of at
  least 2²² weights go to the GPU at every batch size (`TRIT_GPU_MIN_WEIGHTS`),
  projections sharing an input take one submission, software adapters are
  skipped unless `TRIT_GPU=any`, and the CPU kernels remain the fallback (no
  adapter, device limits, a pipeline the driver rejects, device errors).
  Verified against the CPU kernels on software Vulkan: identical outputs for
  per-tensor weights with per-token activations, within `1e-5` of the largest
  output with block scales, and batch outputs identical to single-token ones.
  No GPU speed figures yet.
- **`trit eval-tasks`**: accuracy on machine-checked task families. `arith`
  asks for the product of two integers at levels `2x1`, `2x2`, `3x2`, `3x3`,
  `4x3`, `4x4`, `5x4` and `5x5` (digits per factor); `--family` takes
  `arith`, one level (`arith:4x3`), a range (`arith:2x2-4x3`) or a union
  (`arith:2x2+4x3`), several separated by commas. Each task is answered
  greedily and with `--samples` seeded samples (default 4), sharing one
  prefill (defaults: `--n 100` tasks per level, `--temp 0.7`, `--top-k 0`,
  `--top-p 0.95`, `--min-p 0.05`, `--max-new 384`). The tasks and the
  samples' seeds derive from `--seed`, so the same command gives the same
  replies, verdicts and metrics; only the timings differ. A reply passes
  only when its last line is `Answer:` and the integer, plain or in correct
  groups of thousands with nothing after it, and the marker appears nowhere
  else; cut replies fail, and the last integer anywhere is only reported,
  as a lenient reading. A table per level gives greedy pass@1, the
  per-sample pass rate, the shares of well-formed, leniently right and cut
  replies, mean reply tokens, pass@k (the unbiased estimate) and maj@k (the
  share of tasks whose majority answer among the first k samples is
  right), for k ≥ 2; `--json` writes every reply with its token ids and
  verdict. With the ChatML layout, models whose tokenizer knows `<think>`
  answer after a pre-filled empty reasoning block; `--think` pre-fills an
  open one so they reason first (only the answer is checked), except for
  models whose own chat template always pre-fills an empty block
  (Ternary-Bonsai). The settings and the `--json` path are checked before
  the model loads. Library: `trit::improve`.
- **`trit finetune --sft`**: supervised fine-tuning on JSON Lines examples,
  learning only the completions (`--data` still learns every token; one of
  the two is required). A line is `{"messages": [..], "tools": [..]}` (an
  OpenAI chat laid out with the chat template, its last message the
  assistant reply to learn; images are refused; where the template
  pre-fills an open `<think>`, the reply must carry its reasoning
  (`reasoning_content`, `reasoning` or a `<think>` block), or `--no-think`
  must be given), `{"prompt": "..", "completion": ".."}` (text as it is,
  with no template or end-of-turn marker added; an empty prompt starts
  from end-of-text) or `{"prompt_ids": [..], "completion_ids": [..]}`
  (token ids as they are). Prompts and padding are left out of the loss,
  and the vocabulary head runs only from the first to the last learnt
  position.
  Examples longer than `--seq-len` + 1 tokens are skipped with a note, the
  last `--val-fraction` of them is held out, each is used once per epoch,
  and gradient accumulation weights micro-batches by their learnt targets
  (token windows train bit for bit as before). The chat template flags lay
  out `messages` records and conflict with `--data`; with the plain
  template a reply is learnt through the stop string that ends it (a
  newline and the trimmed user prefix). Errors name the file and the line.
  Library: `data::{Example, SftDataset, SftRecord, SftEncoder,
  IGNORE_TARGET}`, `ChatTemplate::split_reply`.
- **`trit finetune --lora-layers RANGE`** adapts only a range of decoder
  layers (`14..`, `..8`, `4..12`, or one layer `3`; the end is exclusive),
  and back-propagation stops below its first layer (see Performance). It is
  stored as `layers` in the LoRA config (left out when unset, so other
  files stay the same byte for byte) and shown in the model description
  (`... on all projections of layers 1..`); a range that selects no layer,
  or targets with no projection inside it, are refused.
- **`trit finetune --targets all`** adapts every projection (attention, MLP,
  an untied head), stored as the empty target list that earlier builds
  already read so.
- **`trit finetune --resume`**: a fine-tune of a packed base (`.trit`, GGUF
  or HuggingFace model) saves checkpoints of the LoRA adapters alone, with
  the optimizer state, step and data position (`saved checkpoint ... (step
  N, LoRA adapters only)`); before, its periodic saves were skipped without
  a word. `trit finetune -m <base> --resume <checkpoint>` (with `--data` or
  `--sft` again) continues with the checkpoint's rank, alpha, targets and
  layer range (`--rank`, `--alpha`, `--targets` and `--lora-layers` cannot
  be given with it), restores the optimizer and the data position, and
  refuses a base other than the one it was trained on
  (`model_fingerprint`). `trit info` marks such files `contents: LoRA
  adapters only`; checkpoints of other packed models are refused.
- **Several choices and log-probabilities in `trit serve`**: `n` (1 to 64)
  choices sampled together from one prefill, choice `i` being what a single
  request seeded with `derive_seed(seed, i)` gets, each following its own
  copy of a tool-call or JSON constraint; `logprobs: true` and
  `top_logprobs` (chat) or `logprobs: k` (text), at most 20 alternatives,
  in the OpenAI shapes for the text a choice shows, streamed with its
  chunks. Choices whose caches do not fit in memory get 400 before the
  response starts; speculative servers and recurrent models sample them one
  after another; `/completion` refuses `n` > 1 and ignores `logprobs`
  ([Server](docs/server.md#several-choices-and-log-probabilities)).
- `TRIT_CORS_ORIGIN` sets the server's `Access-Control-Allow-Origin` (default
  `*`, as before).
- Model descriptions (`trit info`, `run`, `serve`, `bench`, `train`) show the
  KV cache size per token and which layers share it.
- Every `--tokenizer` flag takes a tokenizer JSON or a model whose tokenizer
  to use (`.trit`, GGUF, checkpoint, HuggingFace directory).
- `trit bench --train` times, besides the usual benchmark, the input
  gradient through frozen ternary weights, as in LoRA fine-tuning, at 64,
  256 and 512 tokens; `--samples K` decodes K samples of the prompt
  together, as the server does for `n`, and reports their combined speed.
- Library: `inference::ChatSession` (the chat loop of `trit chat`),
  `Generator::rewind`, `Generator::sample_n`/`sample_n_text`/`check_samples`
  with `SamplingConfig::for_sample` and `derive_seed`, `TokenLogprob`,
  `GenerationConfig::is_stop`, `GenerationStats::total`,
  `KvCache::fork_rows`/`retain_rows`/`rows`, `SamplingConfig::validate`,
  `kernels::tiled::matmul_add` (`C += A·Bᵀ`), `data::DataPosition` with
  `DataLoader::position`/`seek`, `Checkpoint::save_training`,
  `io::load_tokenizer`, `io::TensorEntry`, `storage::check_writable`,
  `Shape::checked_numel`, `TokenDataset::check_vocab`.
- `scripts/bench/compare.sh` compares trit with llama.cpp on the same GGUF in
  interleaved runs (best and median tok/s, matched perplexity scoring), and
  `scripts/bench/fetch.sh` fetches the pinned model, text and llama.cpp; the
  methodology and results are in `BENCHMARKS.md`.
- MIT and Apache-2.0 license texts. CI on Linux, macOS (Apple silicon) and
  Windows: tests, fmt, clippy `-D warnings` with and without `--features gpu`,
  the GPU tests on software Vulkan, the AArch64 test suite under QEMU on CPUs
  with and without `sdot`, and the repository rules of `CONTRIBUTING.md`
  (file sizes, branch names, Conventional Commits).

### Performance

Provisional. The figures against llama.cpp (`d264076`, `llama-bench`) on
Bonsai-1.7B TQ2_0 were measured with earlier ad-hoc scripts on a shared
4-vCPU Xeon @ 2.30 GHz with AVX-VNNI, best of 5 interleaved runs, with
llama.cpp decoding from an empty context; perplexity matched llama.cpp's
(75.62 vs 75.60). `scripts/bench/compare.sh` replaces those scripts; on a
loaded 4-vCPU VM it reproduced the 1-thread decode ratio (1.63× best, 1.54×
median) and the perplexity (29.845 vs 29.865 on the first 10 WikiText-2
windows), while its 2- and 4-thread rows measured the oversubscription rather
than the kernels. Numbers to quote will come from a quiet machine
([BENCHMARKS.md](BENCHMARKS.md)).

- **Decode**: 1 thread 13.3 vs 8.2 tok/s, 2 threads 22.6 vs 15.6, 4 threads
  36.5 vs 28.8 — integer (AVX2/AVX-VNNI) q8 dot products on x86-64, ternary
  GGUF token tables packed as 2-bit weights (436 MiB of weights against
  llama.cpp's 590 MiB, so part of the gain is this format choice),
  work-sized parallel tasks, one kernel call per run of rows, and software
  prefetch of the weight stream.
- **Prefill** wins on 1 thread (32.6 vs 29.5 tok/s, 128 tokens) and is on par
  on 2 threads: tiles go through a task's rows while their activations stay
  in L1, matmul outputs are transposed inside each task, and element-wise
  work and activation quantisation run on the spinning pool instead of rayon.
  On 4 threads it was still ~10% behind.
- **Attention over an f16/bf16 KV cache** (x86-64 with AVX2, FMA and F16C)
  widens each key row once per pair of query heads and each value row once
  per group of up to four query heads, instead of once per query head, with
  bit-identical results: 2.3× in a 1-thread attention
  micro-benchmark (prefill of 256 tokens 17.2 → 7.4 ms, decode at 4096 keys
  4.26 → 1.83 ms) on a shared, loaded 4-vCPU Xeon.
- **Samples of one prompt decode as the rows of one batch** (`n` choices,
  `trit bench --samples`), each row leaving once its sample ends.
  Bonsai-1.7B, 2 threads, 64-token prompt, 32 tokens per sample, shared
  4-vCPU host, best of 3: 26.8 tok/s for 1 sample, 46.9 for 4, 51.4 for 8.
  A `trit serve -t 1` chat request with `n` 8 (1250 tokens) took 42.0–42.7 s
  of CPU, eight single requests with the same seeds 80–81 s (load 5–8).
- **Block-scaled ternary products of several 4-token tiles** (Bonsai-style)
  run the register-resident run kernel once per tile. `trit bench --dim`,
  2 threads, 32 tokens, shared 4-vCPU AVX-VNNI host, best of 3: 2048²
  1.108 → 0.952 ms, 4096² 3.677 → 2.985 ms (8 tokens: within noise);
  Bonsai-1.7B prefill of 192 tokens 68.7 → 73.0 tok/s (best of 4), 8
  samples together 22 → 51 tok/s. Int8 tile tasks then reuse per-thread
  scratch: in `trit bench --samples 8` the allocator fell from 5.9% to 0.4%
  of the `perf` samples and decoding went 50.95 → 51.99 tok/s (best of 4).
- **Streaming `.trit` export**: peak conversion memory no longer includes the
  whole output file — payloads encode and write one tensor at a time under an
  analytically-planned layout. Measured: a 15.7B-param MoE GGUF converts in
  25 seconds on a 6-core CPU.
- **LoRA input gradients through packed ternary weights** (`dy · W` through
  every frozen projection and the tied head, three quarters of a
  fine-tuning step by `perf`) run on the cache-blocked tiled GEMM, decoding
  16-column panels straight from the 2-bit codes (AVX2 + F16C on x86-64,
  portable code elsewhere or with `TRIT_ISA=scalar`), instead of
  dequantising the whole matrix per task and adding it row by row; only the
  order of the sums changes (within `1e-5` relative). Measured on a shared
  4-vCPU host, Bonsai-1.7B `trit finetune -t 2`, 64-token sequences, batch
  1, LoRA r=8 on q/k/v/o, best step of 3 runs: 4.60 → 12.18 tok/s (2.64×)
  at a load average of 6.5–9, 3.57 → 8.09 (2.26×) at 12–15. `trit bench
  --train --dim 2048 -t 2`: 64 tokens 30.6 → 5.9–7.6 ms, 256 tokens 102–134
  → 25–28 ms, 512 tokens 377–414 → 43–66 ms.
- **AVX-512 micro-kernel for tiled f32 products** (LoRA input gradients,
  vision encoders): an 8×32 tile in 16 zmm accumulators, picked when the CPU
  has `avx512f`, bit-identical to the AVX2 kernel. `trit bench --train --dim
  2048`, best of 5 interleaved runs, 256 tokens: 25.92 → 17.08 ms on 1
  thread (82.8 → 125.7 GFLOP/s), 14.14 → 10.36 ms on 2 (151.8 → 207.2).
  Bonsai-1.7B `trit finetune -t 2`, best step of 6 interleaved runs (load
  average 3–9): 7.79 s before the tiled GEMM, 3.18 s with AVX2 (2.45×),
  2.84 s with AVX-512 (2.74×, 22.5 tok/s).
- **`--lora-layers`** trains faster in less memory: with a frozen base, the
  layers below the first adapted one record no autograd graph. Bonsai-1.7B
  `trit finetune -t 2`, 64-token sequences, batch 1, LoRA r=8 on q/k/v/o,
  measured with the AVX2 tiled kernel before the AVX-512 one existed and at
  another load, so not comparable with the figures above; best step of 3
  runs (load average 6–7): every layer 13.48 tok/s, `--lora-layers 14..`
  19.18 tok/s (1.42×). The memory estimate at 64 tokens drops from 3.21 to
  2.98 GiB (activations 486 → 262 MiB, optimizer 24.5 → 12.3 MiB).
- A resumed run frees the optimizer state read from its checkpoint once the
  optimizer holds it, instead of keeping a second copy of the moments that
  the training memory check does not count.

### Fixed

- **Untrusted model files.** The `.trit`, safetensors and GGUF readers use
  checked arithmetic for offsets and sizes, so a hostile header whose values
  wrap `usize` is rejected instead of passing the bounds checks; this covers
  GGUF row byte sizes too. GGUF metadata arrays nest at most four levels (a
  crafted ~600 KB file overflowed the stack), and every GGUF tensor of any
  rank is checked for a block-aligned encoding, no empty dimension and data
  inside the file (3-D fused expert tensors were not). Safetensors
  `data_offsets` must be two integers and shapes lists of integers, and a
  tensor of a known dtype must span exactly its element count times its
  element size (`"data_offsets": []` and short FP8 scale grids panicked). An
  empty FP8 scale grid is reported, and `trit::io::gguf::dequantize_row`
  requires whole output blocks and a row of exactly their bytes.
- **Model configs with absurd sizes or missing MLA keys** are refused before
  anything is allocated: 1 ≤ `max_seq_len` ≤ 2²⁰ and 1 ≤ `num_layers` ≤ 2¹⁶
  (a 61 KB `.trit` claiming 2⁴⁰ positions, or `train --ctx 10000000000`,
  aborted on a multi-terabyte rotary table); MLA needs a positive
  `kv_lora_rank` and `v_head_dim`, a positive even `qk_rope_head_dim` and no
  rank or width above 65536; missing MLA or indexer widths are format errors
  naming the key.
- **trit's own BPE tokenizer files whose merges use unknown token ids** (a
  merge may join only the 256 bytes and the tokens of earlier merges) are a
  JSON error naming the merge and the id instead of a panic in every
  command that loads one; HuggingFace `tokenizer.json` files were already
  checked.
- **Diverged training stops.** Steps skipped for a non-finite gradient norm
  did not count, so once every batch was non-finite `Trainer::fit` looped
  forever. They now count toward `--steps`, and after 20 in a row the run
  fails with `training diverged: no finite gradient norm in 20 consecutive
  steps (up to step N); lower the learning rate`, without the final save.
  `--lr`, `--min-lr`, `--weight-decay` and `--grad-clip` must be finite and
  not negative.
- **`trit train --resume` continues at its step and data position.**
  Resumed runs restarted the shuffled data and retrained batches they had
  seen. Checkpoints now store the data position (metadata `data`) and the
  run continues with the next unseen batch, matching an uninterrupted run's
  losses step for step. A saved position fits data with the same number of
  samples per epoch and the same shuffle seed (other data of that size is
  not detected); otherwise a warning is printed and the data restarts from
  its beginning, and another `--batch-size` continues with a note. A
  checkpoint without optimizer state (e.g. from `convert`) continues from
  its step with fresh moments instead of restarting at step 1, a LoRA
  checkpoint of a latent base keeps the base frozen instead of silently
  training everything, and a malformed optimizer step counter is refused.
- **Failed checkpoint saves** are reported when they happen (`warning:
  saving at step N failed, training continues: ...`) instead of at the end
  of the run, or never when the run then diverged.
- **LoRA targets** that match no projection (a typo, `lm_head` on a tied
  model) were ignored, and backward panicked when none matched; now the
  error lists them and the model's projections. A model with LoRA adapters
  takes only the same rank, alpha, targets and layer range, instead of
  silently dropping its trained adapters.
- **Ternary-Bonsai answers outside the reasoning by default.** Its chat
  template starts every reply with an empty `<think>\n\n</think>` block, but
  `chat` and `serve` pre-filled an open `<think>\n` unless `--no-think` was
  given, so tool requests came back as `reasoning_content` without
  `tool_calls`. The HuggingFace tokenizer now keeps the model's chat
  template (GGUF `tokenizer.chat_template`, `chat_template.jinja` or
  `tokenizer_config.json`), converted `.trit` files embed it, and reasoning
  is skipped by default when it pre-fills an empty block unconditionally.
  `.trit` files converted earlier carry none: starting one with reasoning
  pre-filled prints a note to pass `--no-think` or to convert it again.
- **Tool calls written inside the reasoning**: with reasoning pre-filled, a
  `<tool_call>` opened before `</think>` was neither constrained nor parsed.
  Where calls are allowed it now ends the reasoning and is reported as a
  call; where they are not, it is refused there as in the answer.
- **Forced tool calls and JSON replies with a small `max_tokens`** (with
  `tool_choice` `required` or a function, or a JSON `response_format`)
  could end cut off, and the guide, counting bytes as tokens, forced the
  shortest completion far too early. The server now answers 400 when
  `max_tokens` (`max_tokens N is too small: the reply must be a tool call
  or JSON value of at least M tokens`) or the room left in the context
  cannot hold the shortest completion and the end-of-turn token; the guide
  counts tokens, and a call cut off before its name is complete is dropped.
  With 256 tokens or fewer left, a constraint whose completion was unknown
  masked every token, so the reply ended after 0 tokens: required keys with
  multi-byte characters or escapes are now completed, and a completion that
  is still unknown leaves the constraint's own masking in charge.
- **Streamed text after an invalid byte** keeps the characters that follow
  it (`[FF E2 82] + [AC]` gave three U+FFFD instead of U+FFFD and `€`).
- **Huge `-n` values** no longer wrap the context to a few tokens (an
  internal `context overflow` error in `generate`, 0 tokens decoded by
  `bench`), and with `-n 0` a prompt longer than the context is reported as
  such (`prompt of N tokens exceeds the context of M`) instead of hitting
  that error. Temperatures below `1e-6` sample greedily (`1e-38` overflowed
  the logits to NaN), in speculative drafting too.
- **`trit chat`** keeps running when a message cannot be sent (longer than
  the context: `message of N tokens does not fit the context of M tokens;
  not sent`, or not UTF-8) instead of ending with the conversation cleared;
  a context too small for one turn is refused at startup; images attached
  with `/image` stay attached until a message is sent. With the plain
  template the context holds exactly the rendered turns (the stop string
  `\nUser:` stayed in the KV cache, and replies cut by the length limit were
  glued to the next turn).
- **`trit perplexity`** refuses data it cannot score: out-of-vocabulary ids
  (a panic) and data shorter than one window of `--seq-len` + 1 tokens
  (`perplexity: NaN` with exit 0) are errors, e.g. `the data has N tokens,
  but scoring a window of S needs S+1; lower --seq-len to N-1 or less`.
- **Closed pipes** (`trit generate ... | head`) end every command but
  `serve` at once and silently on Unix instead of a "Broken pipe" panic.
- **`trit tokenizer`** no longer panics when its 100 000-byte bytes/token
  sample ends inside a multi-byte character.
- **`tokenize` and `tokenizer`** read every file named on the command line
  whatever its extension (`-i notes.log` tokenized nothing); in directories
  they read only `.txt`, `.md`, `.text`, `.csv`, `.json` and `.jsonl` files,
  skip hidden entries and count the skipped files on stderr.
- **`trit info --tensors`** lists the tensors of GGUF and safetensors files
  and HuggingFace directories as stored, and `info` shows every source's
  tokenizer or why it is unusable.
- **`trit convert`** refuses before the slow load what it cannot write: a
  wrong `--dense-dtype`, `--head-dtype`, `--vision-dtype` or
  `--ternary-dtype` (`q8` as a dense type panicked during export), an output
  other than `.trit` or `.safetensors` (`out.gguf` was written as
  safetensors), a missing output directory, and a checkpoint output from a
  `.trit` input or with `--mtp`.
- **`trit serve` startup** checks the address and reads `--cache-warm`
  before the model loads, names what failed, and binds the port and prints
  the URL only once startup has succeeded, so connections are refused
  during the load instead of left hanging. Like `chat`, it refuses a
  `--ctx` too small for an empty chat turn and one reply token, and both
  cap `--ctx` at the model's maximum context (it was used as given).
- **One idle client no longer stalls the server.** Connections were read one
  after another with a 60 s timeout, so an idle socket held every request,
  `/health` included. Each connection is now read on its own thread (at
  most 64; more get 503 `too many open connections; retry later`), which
  also answers `/health`, `/v1/models`, CORS preflights and authentication
  and routing errors; generations still run one at a time, and a request
  that does not arrive in time gets 408. The API key is checked right after
  the headers, and bodies (at most 32 MiB each, as before) are read in
  64 KiB blocks from a 64 MiB budget shared by all connections (503 when
  full). Chunked body framing no longer counts against the 64 KiB header
  limit (a body in 1-byte chunks was cut with 431).
- **Clients that half-close their socket** (`nc -N`, socat, some proxies)
  got a reply cut after 16 pieces: the FIN was taken for a disconnect. Now
  their response starts in chunked encoding as soon as the half-close is
  noticed (the peer is checked every 16 pieces, so a shorter reply is sent
  as usual), generation stops only once a write finds the socket closed,
  and errors after the response started close the connection.
- **Legacy `functions` requests** get `message.function_call`
  (`delta.function_call` when streaming) with `finish_reason`
  "function_call", at most one call, instead of `tool_calls`.
- **GPU products from several threads on one device** counted their mapping
  callbacks before another thread's poll had run them and failed with "an
  output buffer could not be mapped" (about half of the GPU test runs on
  lavapipe); every callback is now waited for.
- `Tokenizer::token_id` finds `<|endoftext|>` in trit's own BPE and
  character tokenizers (and `<unk>` in the character one).
- **Library bounds checks**: `kernels::tiled::gemm` (with a huge
  `lda`/`ldc`) and `kernels::planar2::scaled_tile` (with a wrapping
  `acc_stride`) wrote out of bounds in release builds, tiled products over
  an empty shared dimension left the output stale, `Tensor::try_from_vec`
  accepted a [2³², 2³²] shape for zero values, `HalfMatrix`, `Q8Matrix` and
  `PackedTernary` sized buffers with wrapping products, and `permute` took a
  repeated axis; all are fixed.
- Memory pre-flight checks see the real RAM on Windows (`GlobalMemoryStatusEx`)
  and macOS (`sysctl` and the Mach VM statistics) instead of assuming 8 GiB.
- `--allow-image-files` accepts Windows paths (`C:\img\a.png`,
  `file:///C:/img/a.png`).

### Changed

- The package is named `tritlm` (`trit` is taken on crates.io); the binary
  and the library are still called `trit`.
- Rust 1.91 or newer is required (`rust-version` is declared;
  `str::floor_char_boundary`).
- Every source file is at most 500 lines: large modules became directory
  modules with unchanged public paths.
- **CLI flags are checked before the model loads.** Zero for `--seq-len`,
  `--batch-size`, `--grad-accum`, `--eval-batches`, `train --ctx` and
  `perplexity --max-batches`, and `--ctx 0` for `generate`, `chat` and
  `serve`, are refused with the flag named (`invalid value '0' for
  '--seq-len <SEQ_LEN>': must be at least 1`); before, `--seq-len 0`
  divided by zero, `--batch-size 0` and `--grad-accum 0` failed
  assertions, and `--eval-batches 0` and `--max-batches 0` reported a NaN
  loss. `--val-fraction` must be in [0, 1); `--threads` is limited to 4
  per available core. `generate`, `chat` and `serve` require a
  finite temperature of at least 0 (0 is greedy), `--top-p` and `--min-p`
  within [0, 1] and a finite positive `--repeat-penalty` (`--temp nan` and
  `--repeat-penalty 0` produced garbage with exit 0). `generate` reads `-f`,
  and `generate`, `chat` and `serve` check the `--draft` and `--tokenizer`
  paths, before the load.
- **`generate`'s chat template flags** (`--template`, `--no-think`,
  `--user-prefix`, `--assistant-prefix`) need `--image`; without it they
  did nothing and are now a usage error. With a prompt that places its
  images itself (`<|vision_start|><|image_pad|><|vision_end|>`), which is
  used as written, they are refused. `chat` and `serve` take them as
  before, `finetune` with `--sft` only.
- **Server requests with wrongly typed or out-of-range fields get 400**
  instead of being dropped silently (`temperature` "0", `top_k` 2.5) or
  passed to the sampler: the temperature must be finite and at least 0,
  `top_p` and `min_p` within [0, 1], the repetition penalty positive. Every
  spelling sent is checked (`repeat_penalty`/`repetition_penalty`,
  `repeat_last_n`/`repetition_window`, the `max_tokens` aliases), and the
  message names the key and the value. Integral floats count as integers;
  -1 means unset only for `seed`, `top_k` and `repeat_last_n`. `max_tokens`
  and its aliases must be non-negative integers (-1 only for `n_predict`):
  `"5"` and `-5` counted as absent and ran the reply to the end of the
  context. `n` must be an integer from 1 to 64, `stream` and
  `stream_options.include_usage` booleans, and only an assistant message
  may come without content. `echo: true`, which `/v1/completions` ignored,
  is refused: the log-probabilities of the prompt are not reported.
- **The repetition penalty applies once per distinct token** of the last
  `repeat_last_n` tokens, as in llama.cpp and HF `transformers`; a token
  seen k times had its logit scaled by penalty^k, which punished spaces and
  newlines exponentially. Output with a penalty other than the default 1.0
  changes.
- **Errors name the file at fault** (I/O, JSON and format errors of model,
  tokenizer, config and prompt-cache files), and a file that is no model is
  refused as `<path>: not a model (expected a .trit, GGUF or safetensors
  file)` instead of failing as a checkpoint.
- **Library API**: `Trainer::fit` returns `Result<()>` and, like
  `Trainer::evaluate` and `train::evaluate`, takes any dataset whose items
  `Batch` collates; `TrainEvent::Save` carries the data position;
  `StepStats::tokens` counts the input positions processed and the logged loss
  is weighted by learnt targets; the `Optimizer` trait has a new required
  method, `set_steps`, which implementations outside the crate must add;
  struct literals of `TransformerConfig`, `LinearAttentionConfig`,
  `CacheShape`, `LoraConfig`, `GenerationConfig`, `Generation`, `ServerConfig`
  and `server::api`'s `Params`, `Finished` and `ChatRequest` must set their
  new public fields (`..TransformerConfig::DEFAULTS`, `..Default::default()`
  or `..ServerConfig::new(id, template)` fill them in); `Params::parse` takes
  the `Endpoint`, and `Dialect::delta` the choice's tokens so far, with
  `finish`, `choice` and `respond` required instead of `tail` and `body`;
  `Shape::numel` panics when the product of the nonzero sizes overflows
  `usize` (release builds wrapped); `Checkpoint::save` writes a LoRA fine-tune
  of a packed model as an adapter-only checkpoint instead of refusing it
  (other models with packed weights are still refused).
