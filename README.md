# trit

**trit** is a ternary PyTorch analogue and an llama.cpp-style LLM engine, written in Rust.
Models with `{-1, 0, +1}` weights (BitNet b1.58) can be trained from scratch, fine-tuned
with LoRA, converted from HuggingFace or GGUF, and run in the terminal, in chat, or through
an HTTP server — on an ordinary CPU, with no external BLAS and no GPU required.

*[Русская версия](README.ru.md)*

* **Tensor + autograd** — N-dimensional tensors with backpropagation, broadcasting,
  `matmul`, `softmax`, `permute`, `narrow`, `cat`, `+ - * /` operators, `no_grad`,
  `gradcheck`.
* **nn** — `Module`/`Forward`, `Linear`, `BitLinear` (STE weight quantization and int8
  activations), `PackedBitLinear`, `Embedding`, `RMSNorm`, `Dropout`, `Sequential`,
  `ModuleList`, `LoRA`, `RotaryEmbedding`; `state_dict` / `load_state_dict`, `train()` /
  `eval()`, freezing.
* **functional** — fused operations with custom backward: linear, attention (GQA, causal),
  RoPE, RMSNorm, embedding, cross-entropy, dropout, BCE/MSE.
* **optim** — AdamW (decoupled weight decay), SGD (momentum/Nesterov), parameter groups,
  cosine/linear warmup, `clip_grad_norm`, state serialization.
* **data / tokenizer** — mmap token datasets, `DataLoader` with shuffling and epochs,
  trainable byte-level BPE, character tokenizer and HuggingFace `tokenizer.json` support
  (byte-level BPE: GPT-2, Qwen2/Qwen3, Llama 3, DeepSeek) with ids matching the
  `tokenizers` library.
* **models** — transformer inference with ternary projections and KV cache; parameter
  names match HuggingFace checkpoints; vision tower of Qwen3.5 (Ternary-Bonsai 2/2.5)
  with M-RoPE for images in the prompt.
* **kernels** — f32 GEMM, fused 2-bit ternary kernels (AVX2 `maddubs` / AVX-VNNI `vpdpbusd`,
  NEON `sdot` against int8 activations and FMA against f32; tiles of up to 4 tokens share
  every unpacked weight block), f16/bf16 kernel (F16C), attention with f16/bf16/f32 KV
  cache; short decode loops run on a custom spin thread pool, the rest on rayon.
* **io** — safetensors, training checkpoints, packed `.trit` (mmap, zero-copy for `ternary2`
  tensors, CRC-32 integrity), streaming GGUF import, streaming HuggingFace conversion that
  never materializes the whole model in RAM.
* **inference** — greedy/sampling with temperature, top-k/top-p/min-p, repetition penalty,
  speculative decoding (draft model, MTP head, prompt lookup), prompt caching across
  server restarts.
* **gpu** (optional, `--features gpu`) — portable wgpu backend (Vulkan/Metal/DX12) for the
  W2A8 projections of one token or a batch (prefill, speculative verification, MoE experts):
  the same packed 2-bit weights, uploaded once, decoded in shader registers and reused across
  a tile of tokens. Transparent CPU fallback.

## Building

```bash
cargo build --release
```

Binary: `target/release/trit`. Tests: `cargo test`.

SIMD kernels are picked at runtime: AVX2+FMA(+F16C) on x86-64 (the ternary int8 kernel uses
AVX-VNNI `vpdpbusd` when available: Alder Lake, Sapphire Rapids, Zen 5), NEON on AArch64
(Raspberry Pi 4/5, Apple silicon, Graviton), using ARMv8.2 `sdot` where present.
`trit bench` prints the selected ISA; `TRIT_ISA` (`scalar`, `avx2`, `avxvnni`, `neon`,
`neondot`) forces a simpler available one for the integer kernels of ternary and q8
products — e.g. to compare them. The f16/bf16, f32 and attention kernels always follow
CPU detection.

Optional GPU support (Vulkan/Metal/DX12 through wgpu):

```bash
cargo build --release --features gpu
```

Cross-building for Raspberry Pi (64-bit OS) from an x86 machine:

```bash
rustup target add aarch64-unknown-linux-gnu
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc cargo build --release --target aarch64-unknown-linux-gnu
```

The NEON kernels can be tested on an x86 machine under QEMU user-mode emulation (`apt install
gcc-aarch64-linux-gnu qemu-user`), as CI does: `QEMU_CPU=max` has `sdot`, `QEMU_CPU=cortex-a72`
(Pi 4) only baseline NEON.

```bash
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -L /usr/aarch64-linux-gnu"
QEMU_CPU=max cargo test --target aarch64-unknown-linux-gnu --lib --tests
```

## Quick start (CLI)

Train a tokenizer and prepare data:

```bash
trit tokenizer -i corpus/ -o tok.json --vocab-size 4096
trit tokenize -i corpus/ -o data.bin --tokenizer tok.json
```

Train a ternary model from scratch:

```bash
trit train -d data.bin --tokenizer tok.json --preset tiny --seq-len 256 -b 16 --steps 2000 -o runs/tiny
```

Generate, chat, measure perplexity:

```bash
trit generate -m runs/tiny/model.trit -p "Once upon a time" -n 200 --temp 0.8
trit chat -m runs/tiny/model.trit
trit perplexity -m runs/tiny/model.trit -d data.bin
```

Serve over HTTP (OpenAI-compatible subset):

```bash
trit serve -m runs/tiny/model.trit --host 0.0.0.0 --port 8080
```

## Benchmarks

Speed against llama.cpp is measured with a script, not quoted:
[`scripts/bench/compare.sh`](scripts/bench/compare.sh) runs `trit bench` and
`llama-bench` alternately on the same GGUF at several thread counts and reports the best
and median prefill and decode tok/s of each engine, their ratio, the machine and the
versions; `--ppl` adds a perplexity check with matched scoring. Methodology, hardware
advice and current results: [BENCHMARKS.md](BENCHMARKS.md).

```bash
scripts/bench/fetch.sh --wikitext --llama ../llama.cpp --build
cargo build --release
scripts/bench/compare.sh --llama ../llama.cpp --model models/Ternary-Bonsai-1.7B-TQ2_0.gguf --ppl models/wiki.test.raw --ppl-chunks 20
```

## Supported architectures

Beyond Llama-like dense models, trit runs modern architectures directly from
HuggingFace checkpoints (safetensors) and GGUF. Families marked *parity-tested* are
verified by comparing logits against independent reference implementations
(`tests/*_parity.rs`); the *base support* families are covered by self-consistency tests
(packed against dense, cached against uncached decoding):

| Family | Key mechanics | Status |
|---|---|---|
| **Gemma 4** (E2B/E4B/31B) | heterogeneous hybrid attention (sliding + full layers with different head widths), K=V on full layers, partial/proportional RoPE, qk/v-norms, sandwich norms, trained `layer_scalar`, GeGLU, logit softcap; E2B/E4B: KV sharing (the last 20 of 35 / 18 of 42 layers attend over the keys and values of the last earlier layer of their type and cache nothing, so the KV cache is 57% / 43% smaller), per-layer token embeddings, double-wide MLP of the shared layers | parity-tested vs NumPy reference (cross-checked against HF `transformers` 5.27), incl. cached decode |
| **GLM-4.x / DeepSeek-style MoE** | sigmoid routing with selection-only correction bias, `routed_scaling_factor`, shared experts, dense-first layers, q/k/v biases | parity-tested vs NumPy reference |
| **MLA: GLM-4.7-Flash, GLM-5.x, DeepSeek-V2/V3, Kimi K2/K3** | multi-head latent attention: compressed latent KV cache (576 values/token at GLM-5 geometry vs 16384 expanded), absorbed-form attention (exact by associativity), interleaved RoPE, YaRN mscale, optional q-lora path, group-limited routing (DeepSeek-V3/GLM-5 `n_group`/`topk_group`) | parity-tested vs expanded-form reference; DeepSeek-V2-Lite 15.7B real-checkpoint smoke test (converts to 4.77 GiB `.trit`, generates at 10.8 tok/s on a 6-core CPU) |
| **DSA: GLM-5.x, DeepSeek-V3.2** | sparse attention indexer over MLA: lightning-indexer scoring (per-query causal ReLU dot products), per-query top-k selection, indexed attention; shared-indexer threading of GLM-5.2/5.3 (layers without indexer weights reuse the preceding full layer's selection) | parity-tested vs NumPy reference incl. cached decode, fixture reproduces the exact GLM-5.2 shared layout |
| **Qwen3 / Qwen3-MoE / Maple** | GQA, qk-norm, softmax routing | base support |
| **Qwen3.5/3.6 (Gated DeltaNet)** | linear attention + hybrid layers | base support |
| **Kimi Linear** (48B-A3B) | Kimi Delta Attention: delta-rule linear attention with one decay rate per key channel, low-rank decay and output gates, short convolutions, a fixed-size recurrent state; interleaved with MLA layers without positional encoding; DeepSeek-style MoE | parity-tested vs NumPy port of `modeling_kimi.py` and the FLA KDA kernels (incl. cached decode, rewound speculation and a restored prompt cache), HF and GGUF (`kimi-linear`) import |

FP8 checkpoints (`F8_E4M3` weights with blockwise inverse scales — the GLM-5.x-FP8
and GLM-5.3 layout) import transparently: codes are dequantised to f32 at load and
feed the same quantisation pipeline, verified byte-for-byte against real GLM-5.3
checkpoint shards.

Current limitations: Gemma 4 26B-A4B (a dense MLP plus routed experts in every layer)
and Gemma 4 GGUF files are not supported; loading them fails with a clear error. Gemma 4
runs text-only. Kimi Linear is verified on a tiny fixture, not yet on the real 48B
checkpoint; its KDA layers run the exact token-by-token recurrence (no chunked prefill
kernel). Its router adds the correction bias for expert selection only, as DeepSeek-V3,
vLLM and llama.cpp do (the HF remote code also adds it to the routing weights).

## Converting models

### HuggingFace → trit

```bash
trit convert path/to/hf-model model.trit
```

Conversion streams tensors one row at a time — a 15.7B model converts in minutes without
ever holding it wholly in RAM. Projections become packed 2-bit ternary with per-128-group
scales; embeddings, norms and the output head stay dense (f16 by default, `--dense-dtype`,
or 8-bit `--head-dtype q8` for bandwidth-starved machines).

**Honest warning:** naive PTQ ternarization of a regular bf16/fp16 model degrades its
quality — sometimes severely. Ternary inference shines for checkpoints that were *trained*
ternary (BitNet-b1.58-style) or fine-tuned into it; trit's training and LoRA pipeline
exists exactly for that. Architecture support and numerical correctness are verified
independently of this quality question.

### GGUF → trit

```bash
trit convert model.gguf model.trit
trit info model.gguf
```

Streaming import of GGUF v2/v3: llama, mistral, qwen2/qwen3, bitnet, glm4, plus the MLA/MoE
families (deepseek2/deepseek32/glm4moe — fused expert tensors are sliced per expert at
row granularity, split `attn_k_b`/`attn_v_b` are joined back) and Kimi Linear
(kimi-linear). Dequantizes `f32/f16/bf16`, `q8_0/q8_1`, `q4_0/q4_1`, `q5_0/q5_1`,
`q2_K`–`q6_K`, `tq1_0/tq2_0` and the importance-matrix `iq4_nl` row-by-row without
materializing the model in memory. The embedded tokenizer (`tokenizer.ggml.*`) is
extracted automatically — verified token-for-token identical to the reference
`tokenizer.json` — so conversion needs no extra flags, and YaRN rope-scaling metadata
maps exactly (attention factor bit-matched against the safetensors conversion).
Measured: a 15.7B-param MoE GGUF converts in 25 seconds on a 6-core CPU.

### Ternary models worth running

The conversion path is most meaningful for natively-ternary checkpoints. The README's
Russian version documents the PrismML Bonsai family (Qwen3-based) and Maple-Preview
(20B-A1.5B MoE) in detail, including measured x86 speeds and estimated Raspberry Pi 5
speeds.

## Mixture-of-experts

Expert layers (router + top-k SwiGLU experts) run inference with all selected experts of a
layer computed in two parallel passes (gate/up and down), so a token reads only its active
experts. Sigmoid routing with the aux-loss-free correction bias (DeepSeek/GLM), routed
scaling, shared experts, dense-first layers and group-limited routing are all supported
and parity-verified. MoE training is not supported (inference-only).

## Speculative decoding

Three sources of guesses: a draft model (`--draft`) or the model's multi-token prediction
head (`--mtp`) — one or the other — and prompt lookup for code edits and quotes
(`--lookup`, `--lookup-ngram`), which combines with either. Greedy output, and with prompt
lookup alone also sampled output, is token-for-token identical to plain decoding; when
sampling with `--draft` or `--mtp` the output keeps the model's distribution, but a seeded
run may produce different text. The KV cache supports verification rollback natively.

## Server for coding tools and agents

`trit serve` exposes an OpenAI-compatible subset (`/v1/chat/completions`, SSE streaming,
function calling with grammar-constrained tool arguments) plus prompt caching across
restarts — cached prefixes survive server restarts through a content-addressed state
store. Clients: anything OpenAI-compatible; see the Russian README for detailed recipes.

## Images (vision-language models)

The Qwen3.5 vision tower (Ternary-Bonsai 2/2.5) is supported: `--image` on generate/chat,
or base64 data-URIs through the server API.

## GPU acceleration (optional)

Build with `--features gpu` for the portable wgpu backend. The packed ternary projections
with int8 activations run on the GPU for any number of tokens — decode, prefill chunks,
speculative verification batches, the token batches of MoE experts. Packed 2-bit weights
are uploaded once per matrix and decoded in shader registers; each weight block is decoded
once per tile of up to 8 tokens and reused for all of them, as in the CPU tile kernels.
Attention, norms, routing and embeddings stay on the CPU.

* **Which matrices.** Those of at least 2²² weights (1 MiB packed; `TRIT_GPU_MIN_WEIGHTS`
  overrides), at every batch size; smaller ones stay on the CPU, which streams them in
  about the time of one GPU round trip. The threshold is an estimate, not a measurement on
  GPU hardware. It is per matrix, never per batch, so a speculative verification batch runs
  on the same device and through the same per-token arithmetic as single-token decoding
  (bit-identical outputs in the tests).
* **Transfers.** Weights once per matrix. Per call, the int8 activations go up
  (`tokens × cols` bytes and two floats per 128 columns and token) and the outputs come back
  (`tokens × rows` floats), with one submission and one wait for all projections of an input
  (q/k/v, gate/up, the experts of a layer). Buffers are allocated per call.
* **Accuracy.** With per-tensor weight scales and per-token activation scales (BitNet b1.58)
  the row sums are exact integers scaled as on the CPU: identical outputs. With block scales
  the per-block `f32` terms are summed in another order: within `1e-5` of the largest output
  (at most `1.3e-6` seen in the tests).
* **Adapters.** Hardware only by default: software rasterisers (llvmpipe/lavapipe, WARP) run
  the shader correctly but far slower than the CPU kernels. `TRIT_GPU=off` disables the
  backend, `TRIT_GPU=any` admits software adapters (to test the GPU path without a GPU).
  Without an adapter, for matrices beyond the device limits, or after a device error,
  products fall back to the CPU kernels.
* **Tests.** `cargo test --features gpu --test gpu_matvec --test gpu_dispatch` compares the GPU
  with the CPU kernels on any adapter, software Vulkan included (`mesa-vulkan-drivers`);
  without one the tests note on stderr that they are skipped (`TRIT_REQUIRE_GPU=1` fails
  them instead).

There are no GPU speed figures yet: the backend has run on lavapipe only, whose speed says
nothing about GPUs. Known costs: every group of projections is a CPU↔GPU round trip (the
rest of a layer runs on the CPU in between), activations are re-read from GPU memory for
every 8 rows rather than staged in workgroup memory, and the `f32`-activation path
(`ActQuant::None`) stays on the CPU.

## Raspberry Pi

Ternary inference is bandwidth-bound, which makes small ARM boards unusually effective
per watt. The Russian README carries an extensive Pi tuning guide (kernel choice on
Cortex-A72/A76, q8 heads, memory pressure, a full local coding-agent setup). Summary:
a ternary 20B-A1.5B MoE is estimated at ~13–20 tok/s on a Pi 5 — a class of model that
simply does not fit a Pi in bf16.

## Library: PyTorch-style API

```rust
use trit::prelude::*;

let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], [2, 2]).requires_grad_();
let w = Tensor::from_vec(vec![0.5; 4], [2, 2]).requires_grad_();
let y = x.matmul(&w);
y.sum().backward();
```

Tensors record operations into a local tape; `backward()` walks it in reverse. Module
parameters are shared and mutable, so optimizers update them in place. See `examples/`
and the rustdoc (`cargo doc --open`) for the full surface.

## How it works

* **Training**: weights are stored as latent f32 and fake-quantized in the forward pass
  (absmean scaling, straight-through estimator for gradients), exactly the BitNet b1.58
  recipe. Activations quantize to int8 per token (or per 128-block).
* **Inference**: weights pack to 2 bits (`w+1 ∈ {0,1,2}`, 128 weights per 32 bytes in a
  SIMD-friendly planar layout). The identity `Σwx = Σ(w+1)x − Σx` removes the offset
  without a decode buffer; integer dot products run in `vpdpbusd`/`maddubs`/`sdot`.
* **Formats**: `.trit` is mmap-friendly with a per-tensor CRC-32 (IEEE); GGUF and safetensors
  import streaming; everything converts both ways.

## How much can be trained

The optimizer state dominates training memory: AdamW keeps two f32 moments per latent
weight. As a rule of thumb on a 32 GB machine, from-scratch training is comfortable up to
~1B parameters; LoRA fine-tuning of frozen ternary weights goes far beyond that since only
the adapters train.

## Operational notes

* **Memory-mapped weight files** (`.trit`, GGUF, safetensors) are mapped read-only and
  must not be modified, replaced or truncated while in use: like every mmap-based engine,
  external mutation can corrupt state or crash the process. Copy models onto local
  storage before serving; do not serve directly off a network mount or a sync folder.
* **Server exposure.** `trit serve` binds `127.0.0.1` by default and accepts any API key
  (or none); `--api-key KEY` makes it require `Authorization: Bearer KEY` (or
  `x-api-key: KEY`) on every route but `/health`. Every response carries
  `Access-Control-Allow-Origin: *` (as ollama does), so any web page open in a browser on
  the same machine can call the server and read its replies. Set `TRIT_CORS_ORIGIN` to a
  specific origin and use `--api-key` when that matters or when binding beyond localhost
  (`--host 0.0.0.0`), and put it behind your own auth proxy in multi-user environments.
* **Trainer gradient skips**: when a non-finite gradient norm is detected, the optimizer
  step is skipped for that batch (and gradients are zeroed) rather than poisoning the
  latent weights — visible as a flat loss step in the log, not a failure.

## Contributing and license

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
