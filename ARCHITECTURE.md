# trit — architecture

How the engine is put together, for contributors: the system as built, not a plan.
Русская версия: [ARCHITECTURE.ru.md](ARCHITECTURE.ru.md).

## Layout

```
src/
  tensor/     N-dimensional tensor, autograd tape, broadcasting
  nn/         modules (Linear/BitLinear/PackedBitLinear/Embedding/…), fused ops, LoRA
  optim/      AdamW, SGD, schedulers, gradient clipping
  quant/      absmean scaling, 2-bit packing, block-scaled grouped quantization, q8
  kernels/    SIMD GEMM: planar2 ternary tiles, f32 and cache-blocked tiled GEMM, the
              ternary backward, attention; runtime ISA dispatch
  models/     transformer inference: dense GQA, MoE, MLA, Gemma hybrid, Gated DeltaNet, KDA
  tokenizer/  byte-level BPE (trainable), HF tokenizer.json import incl. DeepSeek chains
  io/         .trit format (mmap, CRC-32), safetensors, checkpoints, streaming GGUF
  inference/  generation, sampling, speculative decoding (draft/MTP/lookup), constrained
              decoding, chat templates
    prompt_cache/  contexts kept in memory and on disk across requests and restarts
    server/        OpenAI-compatible HTTP server
  image/      PNG/JPEG decoding and the preprocessing of vision-language models
  data/       token datasets (mmap), supervised fine-tuning examples, loaders with a
              resumable position
  train/      training loop: accumulation, clipping, schedules, evaluation
  improve/    machine-checked task families, seeded rollouts, verifiers, pass@k/maj@k,
              self-improvement rounds (`trit improve`): task sets, gate, run directory
  memory/     RAM detection, pre-flight checks, training footprint (`trit plan`)
  gpu/        optional wgpu backend for ternary projections (decode and batches)
  cli/        the `trit` command
  storage.rs  owned or mmap byte storage, atomic writes, CRC-32
```

## Layers

```
 CLI: tokenizer · tokenize · train · finetune · convert · generate · chat · serve
      perplexity · eval-tasks · make-tasks · improve · plan · info · bench
   │
   ├── train::Trainer ── inference::Generator ── io (formats) ── tokenizer ── memory
   │                                              TensorSource → SourceBuilder
   ▼
 models::Transformer   one description of the architecture, assembled by a ParamBuilder
   ▼
 nn       Module, BitLinear, PackedBitLinear, LoRA, RMSNorm, …; nn::functional (fused ops)
   ▼
 tensor   Tensor, autograd tape, broadcasting                      optim: AdamW, SGD
   ▼
 kernels  GEMM, planar2/q8/ternary, attention, 16-bit kernels      quant: absmean, packing
```

Main types per module:

| Module | Contents |
|---|---|
| `tensor` | `Tensor` (Arc handle, contiguous row-major), the autograd engine, `no_grad`, broadcasting, `gradcheck` |
| `kernels` | `gemm` and the cache-blocked `tiled` f32 GEMM (`PanelSource` operands), `planar2`/`ternary`/`q8` integer kernels, the ternary backward `dx += dy · W`, `attention`, 16-bit (`half`) kernels, `low_rank` (the LoRA updates `y += scale · (x Aᵀ) Bᵀ` of inference, spread over the threads), the spin `pool`, `buffers` (activation buffers recycled across the layers of a forward pass), `softmax`/`vector`/`par` helpers |
| `quant` | absmean/absmax quantization (one implementation for training and inference), `PackedTernary`, `HalfMatrix`, `Q8Matrix` |
| `nn` | `Module` (parameters, buffers, children, `state_dict`, freezing, an adapter switch), `Projection`, layers, LoRA, RoPE, `ParamBuilder`, `functional` |
| `models` | `TransformerConfig` (presets nano…large), `Transformer` (with a `fingerprint()` for on-disk caches and a `base_fingerprint()` of the values the base under its LoRA adapters computes with, for adapter files; `with_adapters_off` runs the base model in place, bit for bit), attention variants, MoE, MLA, DeltaNet/KDA, vision towers, `KvCache` with checkpoints, `CacheState` snapshots and rows forked from one prompt (`fork_rows`, `retain_rows`) |
| `optim` | `Optimizer`, `GradientOptimizer<R: UpdateRule>` (shared bookkeeping), AdamW and SGD rules, `ParamGroup`, `LrScheduler`, `clip_grad_norm` |
| `data` | `Dataset`, `DataLoader` (shuffling, epochs, a `DataPosition` to resume from), `Batch`, `TokenDataset` (mmap), `SftRecord`/`SftEncoder`/`SftDataset` and `Example` (prompt targets are `IGNORE_TARGET`) |
| `tokenizer` | `AnyTokenizer`: `BpeTokenizer` (byte-level, trainable), `CharTokenizer`, `HfBpeTokenizer` (`tokenizer.json`); `StreamDecoder` |
| `io` | `TensorSource` implementations (`TritFile`, `HfModel`, `GgufModel`, `Checkpoint`, `Adapter`, safetensors), `SourceBuilder`, `export_trit`, `load_model`, `load_adapter`/`save_adapter` (LoRA adapters stored apart from their base) |
| `inference` | `Generator` (persistent KV cache, chunked prefill, several samples of one prompt decoded in lockstep: `sample_n`, `sample_n_text`, `sample_each_text` with a sampling per row; token log-probabilities: `TokenLogprob`), `Sampler` and `SamplingConfig`, speculative decoding, constrained decoding, tool calls as Hermes JSON or Qwen XML (`tools`), chat templates (`ChatTemplate`, `Thinking`, and `Layout`, the layout picked before the tokenizer is known), `PromptCache`, the server |
| `train` | `Trainer` over any samples a `Batch` collates (gradient accumulation, clipping, LR schedules, evaluation, save events; it fails after `MAX_NONFINITE_STEPS` non-finite steps in a row) |
| `improve` | `TaskFamily` (`families::Arith`, `families::Countdown`, `families::Extract`, `families::Manual`, `families::Python`, `families::Repeat`), `TaskSpec`, `RolloutSampler` (a greedy reply and `K` seeded samples from one prefill, decoded together as rows), the strict `Answer:` verifier, exact arithmetic expressions (`countdown`), JSON objects and tool calls checked field by field (`extract`), `Metrics` (pass@1, pass@k, maj@k), `Evaluation`; self-improvement: `SelfTrainer` (the rounds of a run: sample, select, train a fresh adapter, gate, confirm), `ImproveConfig`, `TaskSets` (disjoint task sets), `Policies` (the base model and its adapters), `BaseEval`, `Gate` (exact McNemar test and guards), `Anchors` (the base model's replies to anchor prompts: the KL and entropy guards, distillation), `ReplayBuffer`, `Curriculum`, `Ledger` and `RunDir` (the run directory, `RunLock`) |
| `memory` | `MemoryBudget` (RAM detection, pre-flight checks), `TrainingFootprint` (peak memory of a training step) |
| `storage` | `ByteStorage` (owned or mmap), `MappedFile`, `write_atomic`, `crc32`, `Fnv64` (stable file-name hash) |

## One source of truth

* Quantization (absmean, absmax int8) has one implementation, used by training (through the
  straight-through estimator) and by inference.
* Softmax and log-sum-exp, dot and axpy (generic over the weight type) and parallel map/sum
  live in `kernels::{softmax, vector, par}`; tensors, attention, the loss and the sampler
  share them.
* The architecture is described once and assembled through `ParamBuilder`; parameter names
  are constants in `nn::names` and `models::names`, shared by assembly, `children()` and the
  importers.
* Defaults live in `TransformerConfig::DEFAULTS`, `SamplingConfig::DEFAULT`,
  `AdamWConfig::DEFAULT`, `TrainerConfig::DEFAULT` and `PRESETS`; the CLI and serde read them
  from there. The allowed ranges of the float sampling settings (temperature, top-p, min-p,
  the penalties for repeated tokens) are one table, `FLOATS` in `inference::sampler`:
  `SamplingConfig::validate` checks the CLI flags of `generate`, `chat`, `serve` and
  `eval-tasks` (and the server's defaults at start), `with_overrides` the fields of a request,
  whose counts (`top_k`, `repeat_last_n`, `seed`) `json_count` checks; both check `logit_bias`.
* Optimizers differ only in their `UpdateRule`; text generation with stop strings is
  `Generator::generate_text` for the CLI and chat and `Generator::sample_n_text` for the
  server, both cutting the text with one `TextSink`; the per-token rules of decoding (token
  limit, end of context, guide or sampler, log-probability, stop token) are
  `Decoding::step`, shared by `generate` and the rows of lockstep sampling; the training
  memory estimate is `TrainingFootprint` for the pre-flight check and for `trit plan`.

## The two faces of a weight

Training needs continuous latent weights (micro-gradients must accumulate); inference
needs packed 2-bit weights. trit keeps both honest with one rule: **the latent weight is
quantized in the forward pass through the straight-through estimator** (absmean scaling —
BitNet b1.58), so what you train is what you serve. Export folds the quantization into
`PackedTernary` rows; import reconstructs modules that run the exact same math.

## Packed ternary layout (Planar2)

Weights pack as `code = w + 1 ∈ {0, 1, 2}`, 128 weights per 32-byte block, byte `j` of a
block holding weights `j, j+32, j+64, j+96` in bit pairs — the arrangement SIMD kernels
unpack with two shifts and no cross-lane work. The compute identity

```
Σ w·x = Σ (w+1)·x − Σ x
```

turns ternary multiplication into an integer dot of *codes* against int8 activations,
plus one subtracted row sum. Integer dots are what hardware gives for free:
`vpdpbusd` (AVX-VNNI, AVX-512 VNNI), `maddubs`+`madd` (AVX2), `sdot` (NEON). Scales apply per
128-column block (f16 in storage) in the epilogue — multiplication never appears in the
hot loop.

The CPU kernels tile up to 4 tokens so every unpacked weight block is reused against
four activation rows while it is hot in registers; larger batches chunk by L1-resident
activation footprints. Decode (one token) is purely memory-bound: the whole matrix is
streamed per token, which is why ternary inference scales with bandwidth rather than
FLOPs — and why the GPU backend exists.

## The tiled GEMM and the ternary backward

Token-at-a-time kernels stream every activation row past each weight row: right for
decoding, but a vision tower's thousand patches or a backward pass over a batch are then
bound by cache traffic. `kernels::tiled` computes `C = A · Bᵀ` as BLIS does: `B` is consumed
in panels of `NR` = 16 rows by `KC` = 256 columns, widened to f32 once into a 16 KiB
`k`-major buffer that stays in L1, and every `MR` = 6 rows of `A` are multiplied against it
in a register-blocked micro-kernel (6 × 16 accumulators). The kernel is written once in
portable Rust, compiled a second time with AVX2 + FMA on x86-64 and vectorised to NEON on
AArch64; CPUs with AVX-512F run a kernel twice as wide over two panels at once. Every kernel
with fused multiply-adds gives the same bits. A `PanelSource` packs the panels from f32
rows or columns, f16/bf16 or q8 matrices.

A LoRA step back-propagates through every frozen projection and the tied vocabulary head,
so `dx += dy · W` through ternary weights is most of a fine-tuning step.
`kernels::ternary::backward` runs it as a deep tiled product (`matmul_add` walks the depth
in its outer loop, so every panel of a task reuses one cached block of `dy`) with `Wᵀ` as
the right operand, decoding each panel straight from the 2-bit codes: a panel that starts
on a multiple of 16 covers consecutive codes of one bit pair of one byte run and one
128-column scale block, so each of its rows is a byte slice shifted, masked and scaled once.
The result differs from the row-by-row reference only in the order of the sums.
`TRIT_ISA=scalar` selects the portable micro-kernel and scalar panel decoding.

## GPU backend (`--features gpu`)

Same `Planar2` bytes, uploaded once per matrix. One WGSL shader (`src/gpu/w2a8.wgsl`) serves
every token count: a workgroup owns 8 rows and a tile of 8 tokens, each invocation loads one
32-byte block, decodes its codes into registers once and applies them to every token of the
tile with `dot4I8Packed` — the CPU tile kernels' weight reuse, with exact integer block
sums. Block-scaled outputs add the CPU's per-block terms `s_w · (s_x · Σ code·q − o)` in
another order (within `1e-5` of the largest output); with a per-tensor weight scale and
per-token activations the whole row sum stays integer and the output matches the CPU bit for
bit. Lanes of a row reduce in a fixed tree, so a token's result is independent of its batch.

`gpu::Dispatcher` decides per matrix (size threshold, never batch size) and caches device
copies keyed on the matrix allocation; `kernels::ternary::matmul_i8_routed` is the single
entry point of single, fused (q/k/v, gate/up) and MoE expert projections, sending the pairs
the dispatcher takes in one submission and the rest to the CPU kernels. Everything else —
and any machine without a hardware adapter — uses the CPU path. Verified against the CPU
kernels in `tests/gpu_matvec.rs` and `tests/gpu_dispatch.rs` on the software Vulkan adapter.

## Attention and the KV cache

The cache allocates **per-layer geometry** — Gemma 4's heterogeneous layers (sliding
256-wide vs full 512-wide) and MLA's compressed latents both fit the same machinery.
KV-shared layers (Gemma 4 E2B/E4B) allocate nothing: they read the cache of the last
earlier layer of their type, which saves the shared layers' keys and values.
Attention fuses online softmax; sliding windows use start-position arithmetic, not
masking.

**MLA** (DeepSeek/GLM-5/Kimi) caches the compressed latent `c_kv` plus the shared RoPE
key — 576 values/token at GLM-5 geometry instead of 16 384 expanded K/V. Attention runs
in *absorbed form*: queries are projected into latent space (`q·W_ukᵀ`) and scores
computed against latents directly — mathematically exact reassociation, verified against
an expanded-form reference in `tests/mla_parity.rs` including the cached decode path and
YaRN scaling.

**Rows.** Several samples of one prompt (`Generator::sample_n`, the server's `n`) share its
prefill: `KvCache::fork_rows` copies the processed prompt into one cache row per sample
(keys and values, or MLA's latents, and DSA indexer keys; KV-shared layers keep pointing at
their source), with room only for the tokens a row may still feed, and the rows decode as
one batch, one forward pass feeding each unfinished row its next token. The kernels split no
sum by batch, so every row draws exactly the tokens that decoding it alone with its seed
draws (`tests/parallel_sampling.rs`). A row leaves the batch as soon as its sample ends:
`retain_rows` moves the last rows into the places of ended ones, since decoding a batch is
bound by the arithmetic of the int8 kernels, not by streaming the weights, and a kept row
costs nearly a whole token. `Generator::sample_each_text` gives each row a sampling of its
own, so `trit improve` decodes a task's greedy reply and its seeded samples together, in
groups of at most 16 rows whose caches fit in half the memory available; rows without a
constraint draw their next tokens in parallel on the kernel threads, each with its own
sampler and random generator, then pass them on in row order. Recurrent layers, whose states
cannot be forked, and speculative decoding, whose guesses follow one sequence, decode the
samples one after another instead.

**MoE** routing supports softmax and the aux-loss-free sigmoid scheme (correction bias
affects selection only), routed scaling, shared experts, dense-first layers and
group-limited routing (`n_group`/`topk_group`). Selected experts compute in parallel
batched passes.

## The `.trit` file format

```
0x00  4   magic "TRIT"
0x04  4   version (u32 LE): 5 is written, 2 to 5 are read
0x08  8   header length N (u64 LE)
0x10  N   JSON header
...       zero padding to a 64-byte boundary
data      tensor payloads, each 64-byte aligned
```

The JSON header holds `config` (the whole architecture, LoRA included — rank, alpha,
targets and an optional `layers` range such as `"14.."` — so the file is self-contained),
`tokenizer` (compact form, tagged `char`, `bpe` or `hf`; an `hf` tokenizer may carry the
model's Jinja `chat_template`), `tensors` and `metadata` (string pairs such as the
conversion `source`). A tensor record from a converted
Bonsai model:

```json
"layers.0.mlp.gate_proj.weight": { "dtype": "ternary2", "shape": [6144, 2048],
  "offset": 86098112, "nbytes": 3145728, "scale": 1.0, "crc32": 1645812231 }
```

* `ternary2` — the compute layout of [Planar2](#packed-ternary-layout-planar2): rows padded
  to 128-weight blocks of 32 bytes, used straight from the mapping.
* `ternary3` — archival one-hot 3-bit codes, 2 weights per byte; every byte is checked by
  popcount at open and the tensor is repacked to `ternary2`.
* Ternary tensors carry an absmean `scale` (1.0 when the scales are per block).
* `<name>.block_scales` — an `f16` `[rows, ceil(cols / 128)]` companion of a tensor
  ternarized in 128-column groups (Bonsai): weight = code · `scale` · block scale. Packed
  embeddings and output heads use the same records.
* `q8` — signed 8-bit codes with an `f16` scale per 32 values in a `<name>.block_scales`
  companion (`--head-dtype q8`).
* `f32` / `f16` / `bf16` — dense tensors; frozen 16-bit matrices are never widened to f32.
* `crc32` — CRC-32 of the payload; a mismatch rejects the file.

Versions: v3 added `ternary2` and the checksums, v4 block scales, v5 attention layouts and
mixture-of-experts settings in the config, v6 the sub-norms of BitNet models; v2 files simply
lack these. Only models with sub-norms are written as v6, which older versions of trit refuse:
they would ignore the norms and compute another model. All others are written as v5.

**Training checkpoints** are safetensors files: latent f32 weights as `model.*`, optimizer
state as `optim.*`, and metadata `format = trit-checkpoint`, `config`, `step`, `tokenizer`
and `data` (the `DataPosition` of the training data: shuffle seed, samples per epoch, batch
size, epoch, cursor and the order of shuffled epochs). A LoRA fine-tune of a model with
packed weights keeps only its adapters (`contents = trainable`) and `model_fingerprint`,
which identifies the base model the run must continue on; any other model with packed
weights is refused (it is saved with `export_trit`).

**Adapter files** (`trit finetune --adapter-out`) are safetensors files of the `lora_a`
`[rank, in]` and `lora_b` `[out, rank]` tensors (f16) of every adapted projection, under the
model's parameter names, with metadata `format = trit-lora`, `version = 2`, `lora_config`
(rank, alpha, targets and an optional layer range, as JSON) and `base_fingerprint` (16 hex
digits). Only version 2 is read: files of development versions, which lack `version`, are
refused, and so is a base with another fingerprint.

## I/O and conversion economics

`.trit` is mmap-first: ternary tensors are used in place without copying, and the
per-tensor CRC-32 (IEEE 802.3, the zlib polynomial) is validated once at open. GGUF and
HuggingFace imports stream row-by-row — a 15.7B model converts without ever being wholly
resident in RAM. Expert tensors stored fused in GGUF slice at row granularity during
streaming. The format versions independently of the crate (writes v5, or v6 with sub-norms; reads v2–v6).

## Verification methodology

Every parity-tested architecture family is pinned by a *parity test*: an independent NumPy
reference implementation of the same math (written from the HuggingFace modeling source, not
from trit) produces fixtures — config, weights, inputs, expected logits — and the test
compares logits through dense loading, per layer and end-to-end, including cached decode
against uncached prefill. This method caught real bugs during development (routing-group
semantics, fixture naming) precisely because reference and implementation share no code.

## Threading

Inference, decode and prefill alike, runs its parallel loops on a custom spin thread pool
(`kernels::pool`; wake latency dominates the short loops of decoding): matmul tasks,
element-wise maps, norms, RoPE, activation quantisation and attention that keeps no
probabilities. Rayon covers conversion, training (the dense f32 `gemm`, backward passes,
attention that keeps its probabilities), optimizers and MLA's absorbed-query and
value-expansion loops; pool loops fall back to rayon while another thread holds the pool,
and inside a differently sized rayon `ThreadPool::install` they run on that pool. The
server reads every connection on its own thread (at most 64 at once) and generates on one
thread, one request at a time.

## Design trade-offs

* **2-bit compute layout plus CRC over 3-bit one-hot codes.** One-token decoding is bound by
  memory bandwidth, so computation uses `ternary2` and integrity comes from a per-tensor
  CRC-32 checked at open. The 3-bit layout detects any single bit flip by popcount, but
  it stores 2 weights per byte instead of 4, so it doubles the traffic and needs a decode
  step; it remains as an archival format.
* **mmap over pre-loading.** Weights are used in place: no load-time copy, the OS pages them,
  and a model can exceed free RAM at the cost of page faults.
* **f16 and bf16 both.** Widening bf16 is a 16-bit shift (`vpslld`), as cheap as F16C's
  `vcvtph2ps`, so frozen dense weights stay in whichever 16-bit format they arrived in.
  Training runs in f32.
* **A contiguous KV cache allocated up front** rather than a paged one: the whole context
  (at most the model's maximum) is allocated as zeroed memory when generation starts, after
  a pre-flight check that refuses a context whose cache does not fit in RAM; the OS commits
  the pages as the context fills.
* **Inference first.** Existing ternary checkpoints (BitNet b1.58, Bonsai) run without
  training anything; training reuses the same model graph.
* **Dense embeddings and head by default**, as in BitNet b1.58: every attention and MLP
  projection is ternary, the head type is set in the config (`lm_head`; `--head-dtype` at
  conversion), and tables that are already ternary in groups are packed.

## Dependencies

| Crate | Purpose |
|---|---|
| `memmap2` | memory-mapped `.trit`, GGUF, safetensors and token datasets |
| `rayon` | data parallelism (conversion, training, optimizers) |
| `rand` | initialization, sampling, shuffling |
| `serde`, `serde_json` | configs, format headers, tokenizers, the server's JSON |
| `clap` | the CLI |
| `png`, `zune-jpeg` | image decoding for vision-language models |
| `wgpu`, `pollster` | the optional GPU backend (`--features gpu`) |

The safetensors and GGUF readers, the tokenizers, the thread pool and the HTTP server are
implemented in the crate.
