# trit — architecture

How the engine is put together, for contributors. The original design spec (v4, in
Russian, partly historical) is preserved in [ARCHITECTURE.ru.md](ARCHITECTURE.ru.md);
this document describes the system as built.

## Layout

```
src/
  tensor/     N-dimensional tensor, autograd tape, broadcasting
  nn/         modules (Linear/BitLinear/PackedBitLinear/Embedding/…), fused ops, LoRA
  optim/      AdamW, SGD, schedulers, gradient clipping
  quant/      absmean scaling, 2-bit packing, block-scaled grouped quantization, q8
  kernels/    SIMD GEMM: planar2 ternary tiles, f32 GEMM, attention; runtime ISA dispatch
  models/     transformer inference: dense GQA, MoE, MLA, Gemma hybrid, Gated DeltaNet, KDA
  tokenizer/  byte-level BPE (trainable), HF tokenizer.json import incl. DeepSeek chains
  io/         .trit format (mmap, CRC-32), safetensors, checkpoints, streaming GGUF
  inference/  generation, sampling, speculative decoding (draft/MTP/lookup), constrained
              decoding, chat templates
    prompt_cache/  contexts kept in memory and on disk across requests and restarts
    server/        OpenAI-compatible HTTP server
  image/      PNG/JPEG decoding and the preprocessing of vision-language models
  data/       token datasets (mmap) and loaders
  train/      training loop: accumulation, clipping, schedules, evaluation
  memory/     RAM detection, pre-flight checks, training footprint (`trit plan`)
  gpu/        optional wgpu backend for ternary projections (decode and batches)
  cli/        the `trit` command
  storage.rs  owned or mmap byte storage, atomic writes, CRC-32
```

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
`vpdpbusd` (AVX-VNNI), `maddubs`+`madd` (AVX2), `sdot` (NEON). Scales apply per
128-column block (f16 in storage) in the epilogue — multiplication never appears in the
hot loop.

The CPU kernels tile up to 4 tokens so every unpacked weight block is reused against
four activation rows while it is hot in registers; larger batches chunk by L1-resident
activation footprints. Decode (one token) is purely memory-bound: the whole matrix is
streamed per token, which is why ternary inference scales with bandwidth rather than
FLOPs — and why the GPU backend exists.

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

**MoE** routing supports softmax and the aux-loss-free sigmoid scheme (correction bias
affects selection only), routed scaling, shared experts, dense-first layers and
group-limited routing (`n_group`/`topk_group`). Selected experts compute in parallel
batched passes.

## I/O and conversion economics

`.trit` is mmap-first: ternary tensors are used in place without copying, per-tensor
CRC-32 (IEEE 802.3, the zlib polynomial) is validated once at open. GGUF and HuggingFace imports stream row-by-row — a
15.7B model converts without ever being wholly resident in RAM. Expert tensors stored
fused in GGUF slice at row granularity during streaming.

The format versions independently of the crate (writes v5, reads v2–v5).

## Verification methodology

Every parity-tested architecture family is pinned by a *parity test*: an independent NumPy reference
implementation of the same math (written from the HuggingFace modeling source, not from
trit) produces fixtures — config, weights, inputs, expected logits — and the test
compares logits through dense loading, per layer and end-to-end, including cached decode
against uncached prefill. This method caught real bugs during development (routing-group
semantics, fixture naming) precisely because reference and implementation share no code.

## Threading

Short decode-loop projections run on a custom spin thread pool (wake latency dominates
at these sizes); data-parallel work like conversion and prefill batches uses rayon.
