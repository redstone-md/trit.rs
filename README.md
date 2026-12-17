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
* **data / tokenizer** — mmap token datasets, supervised fine-tuning examples (JSON Lines,
  prompts left out of the loss), `DataLoader` with shuffling, epochs and a resumable
  position, trainable byte-level BPE, character tokenizer and HuggingFace `tokenizer.json` support
  (byte-level BPE: GPT-2, Qwen2/Qwen3, Llama 3, DeepSeek) with ids matching the
  `tokenizers` library (post-processors are not applied: put the BOS token that Llama 3
  adds into the prompt yourself).
* **models** — transformer inference with ternary projections and KV cache; parameter
  names match HuggingFace checkpoints; vision tower of Qwen3.5 (Ternary-Bonsai 2/2.5)
  with M-RoPE for images in the prompt.
* **kernels** — f32 GEMM, fused 2-bit ternary kernels (AVX2 `maddubs` / AVX-VNNI `vpdpbusd`,
  NEON `sdot` against int8 activations and FMA against f32; tiles of up to 4 tokens —
  speculative verification, prefill — share every unpacked weight block), a cache-blocked
  tiled f32 GEMM (vision encoders, LoRA input gradients decoded straight from the 2-bit
  codes), f16/bf16 kernels (F16C on x86-64, NEON on AArch64), attention with an f16/bf16/f32
  KV cache; short decode loops run on a custom spin thread pool, the rest on rayon.
* **io** — safetensors, training checkpoints, packed `.trit` (mmap, zero-copy for `ternary2`
  and f16/bf16 tensors, CRC-32 integrity), streaming GGUF import, streaming HuggingFace
  conversion (sharded, bf16 and FP8 checkpoints) that never materializes the whole model
  in RAM.
* **inference** — greedy/sampling with temperature, top-k/top-p/min-p, repetition penalty,
  speculative decoding (draft model, MTP head, prompt lookup), prompt caching across
  server restarts.
* **improve** — machine-checked task families, seeded rollouts and pass@1/pass@k/maj@k
  metrics (`trit eval-tasks`).
* **gpu** (optional, `--features gpu`) — portable wgpu backend (Vulkan/Metal/DX12) for the
  W2A8 projections of one token or a batch (prefill, speculative verification, MoE experts):
  the same packed 2-bit weights, uploaded once, decoded in shader registers and reused across
  a tile of tokens. Transparent CPU fallback.

## Documentation

| Page | Contents |
|---|---|
| [Ternary models](docs/models.md) | Bonsai (Qwen3, Qwen3.5/3.6 hybrids, 27B), Maple-Preview MoE: conversion, memory, speeds |
| [Speculative decoding](docs/speculative.md) | prompt lookup, draft models, the MTP head, measurements |
| [Server](docs/server.md) | OpenAI-compatible API, prompt caching, tool calling, client recipes |
| [Images](docs/vision.md) | the Qwen3.5 vision tower: CLI, server, accuracy and speed |
| [Raspberry Pi](docs/raspberry-pi.md) | a local coding assistant on a Pi 4/5, the Cortex-A72 kernel |
| [GPU](docs/gpu.md) | the optional wgpu backend |
| [Benchmarks](BENCHMARKS.md) | trit vs llama.cpp: methodology and results |
| [Architecture](ARCHITECTURE.md) | how the engine is built, the `.trit` format |
| [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) | repository rules, release notes |

## Building

```bash
cargo build --release
```

Binary: `target/release/trit` (the package is named `tritlm`; the binary and the library
are called `trit`). Tests: `cargo test`. Requires Rust 1.91 or newer.

SIMD kernels are picked at runtime: AVX2+FMA(+F16C) on x86-64 (the ternary int8 kernel uses
AVX-VNNI `vpdpbusd` when available: Alder Lake, Sapphire Rapids, Zen 5; the tiled f32 GEMM
uses AVX-512F when available), NEON on AArch64
(Raspberry Pi 4/5, Apple silicon, Graviton), using ARMv8.2 `sdot` where present (the
Cortex-A76 of the Pi 5). `trit bench` prints the selected ISA; `TRIT_ISA` (`scalar`,
`avx2`, `avxvnni`, `neon`, `neondot`) forces a simpler available one for the ternary and q8
weight kernels — e.g. to compare them. It covers the integer kernels of both and the
ternary kernel over f32 activations (with an ISA other than `avx2`/`avxvnni` that one
decodes each row to f32 first). The input gradient through ternary weights in LoRA
training follows it only for `scalar` (portable micro-kernel and panel decoding). All other
kernels (f16/bf16, dense and tiled f32, attention, the q8 dot over f32 activations) ignore it.

Optional GPU support (Vulkan/Metal/DX12 through wgpu), see [GPU](docs/gpu.md):

```bash
cargo build --release --features gpu
```

Cross-building for Raspberry Pi (64-bit OS) from an x86 machine:

```bash
rustup target add aarch64-unknown-linux-gnu
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc cargo build --release --target aarch64-unknown-linux-gnu
```

Binary: `target/aarch64-unknown-linux-gnu/release/trit`. On the Pi itself
`cargo build --release` is enough; for a Pi 4 build with `RUSTFLAGS="-C target-cpu=native"`
(or `cortex-a72` when cross-building), so that the prompt kernel does not spill its
accumulators to the stack, see [the kernel on Cortex-A72](docs/raspberry-pi.md#the-kernel-on-cortex-a72).

The NEON kernels can be tested on an x86 machine under QEMU user-mode emulation (`apt install
gcc-aarch64-linux-gnu qemu-user`), as CI does: `QEMU_CPU=max` has `sdot`, `QEMU_CPU=cortex-a72`
(Pi 4) only baseline NEON.

```bash
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER=qemu-aarch64
export QEMU_LD_PREFIX=/usr/aarch64-linux-gnu  # also for processes the tests start
QEMU_CPU=max cargo test --target aarch64-unknown-linux-gnu --lib --tests
```

## Quick start (CLI)

Train a tokenizer and prepare data:

```bash
trit tokenizer -i corpus/ -o tok.json --vocab-size 4096
trit tokenize -i corpus/ -o data.bin --tokenizer tok.json
```

Files named with `-i` are always read; directories are searched for `.txt`, `.md`, `.text`,
`.csv`, `.json` and `.jsonl` files (hidden entries are skipped). `--tokenizer` also takes a
model (`.trit`, GGUF, checkpoint, HuggingFace directory) whose tokenizer to use.

Train a ternary model from scratch (the checkpoint and `model.trit` appear in `runs/tiny`),
then continue training from the saved step and the next unseen batch:

```bash
trit train -d data.bin --tokenizer tok.json --preset tiny --seq-len 256 -b 16 --steps 2000 -o runs/tiny
trit train -d data.bin --resume runs/tiny/checkpoint.safetensors --steps 4000 -o runs/tiny
```

Generate, chat, measure perplexity:

```bash
trit generate -m runs/tiny/model.trit -p "Once upon a time" -n 200 --temp 0.8 --top-k 40 --top-p 0.95
trit chat -m runs/tiny/model.trit --system "You are a helpful assistant."
trit perplexity -m runs/tiny/model.trit -d data.bin
trit perplexity -m runs/tiny/model.trit --text valid.txt
```

The KV cache is stored in f16 by default (where the 16-bit kernels are vectorised: x86-64
with AVX2, FMA and F16C, or AArch64); `--cache-type f32|bf16|f16` changes it for
`generate`, `chat`, `serve`, `bench` and `eval-tasks`.

Serve over HTTP (OpenAI-compatible subset, see [Server](docs/server.md)):

```bash
trit serve -m runs/tiny/model.trit --port 8080
```

LoRA on top of frozen ternary weights (the base can be a `.trit` file, a GGUF file, a
checkpoint or a HuggingFace directory; supervised examples, layer ranges, resuming and
evaluation: [Fine-tuning and evaluation](#fine-tuning-and-evaluation)):

```bash
trit finetune -m model.trit -d data.bin --rank 8 --alpha 16 --targets q_proj,v_proj --steps 500 -o runs/lora
trit eval-tasks -m runs/lora/model.trit --family arith:2x2-4x3 --n 50
```

Find the largest model that can be trained in a memory budget (the peak-memory formula of a
training step is checked against allocator measurements to within 1–2%):

```bash
trit plan --memory 11GiB -b 1 --seq-len 1024
```

Model information and a kernel/generation benchmark; the global `-t N` flag sets the
number of threads:

```bash
trit info model.trit --tensors
trit bench --preset small
```

## Fine-tuning and evaluation

`trit finetune` trains LoRA adapters on frozen weights (mixture-of-experts models are
inference only). `-d data.bin` learns every token of a token stream; `--sft data.jsonl`
learns only the completions of supervised examples, one JSON object per line:

```json
{"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]}
{"prompt": "Q: 2+2?\nA:", "completion": " 4\n"}
{"prompt_ids": [101, 102, 103], "completion_ids": [104, 2]}
```

`messages` (with optional `tools`) is an OpenAI chat laid out with the chat template —
`--template`, `--no-think`, `--user-prefix`, `--assistant-prefix`, which apply only with
`--sft` — whose last message is the assistant reply to learn, up to its end-of-turn marker.
Where the template pre-fills an open `<think>` (ChatML models whose tokenizer knows it,
unless `--no-think` is given or the model's own chat template pre-fills an empty block),
the reply must carry its reasoning (`reasoning_content` or `reasoning`, or a
`<think>…</think>` block in its content); for replies without reasoning, pass `--no-think`.
`prompt`/`completion` text is encoded as it is, with nothing added (an empty prompt starts
from the end-of-text token); token ids are taken as they are. Examples longer than
`--seq-len` + 1 tokens are skipped, the last `--val-fraction` of them is held out, and each
is used once per epoch.

```bash
trit finetune -m model.trit --sft train.jsonl --targets all --lora-layers 14.. --steps 500 -o runs/lora
trit finetune -m model.trit --sft train.jsonl --resume runs/lora/checkpoint.safetensors --steps 1000 -o runs/lora
```

`--targets` names the projections to adapt (default `q_proj,k_proj,v_proj,o_proj`, `all`
for every one; an unknown name is an error listing the model's projections).
`--lora-layers` adapts a range of decoder layers (`14..`, the upper half of a 28-layer
model such as Bonsai-1.7B; `..8`, `4..12`, `3`; the end is exclusive, and a range that
selects no layer of the model is an error), and back-propagation stops below it, so upper
ranges train faster in less memory. `checkpoint.safetensors` is written every
`--save-every` steps and at the end, `model.trit` (base and adapters) at the end. With a
packed base (anything but a training checkpoint) the checkpoint holds only the adapters,
the optimizer state, the step and the data position; `--resume` continues such a run on the
same base and data, with the rank, alpha, targets and layer range of the checkpoint
(`--rank`, `--alpha`, `--targets` and `--lora-layers` cannot be given with it).

`trit eval-tasks` measures accuracy on generated, machine-checked tasks. `arith` asks for
the product of two integers at levels `2x1`, `2x2`, `3x2`, `3x3`, `4x3`, `4x4`, `5x4` and
`5x5` (digits per factor), selected as `arith` (all), `arith:4x3`, `arith:2x2-4x3` or
`arith:2x2+4x3`. Each task (`--n`, 100 per level) is answered greedily and with `--samples`
seeded samples (4, at `--temp 0.7`); the tasks and the samples' seeds derive from `--seed`,
so the same command gives the same replies, verdicts and metrics (only the timings differ).
A reply passes only if its last line is `Answer: <integer>` (thousands may be grouped:
`1,601,250`) with nothing after it and the marker appears nowhere else; replies cut at
`--max-new` (384 tokens) fail. Per level the table shows greedy pass@1, the per-sample pass
rate, the shares of well-formed, leniently right (last integer) and cut replies, mean reply
tokens, pass@k (the unbiased estimate) and maj@k (the share of tasks whose majority answer
among the first k samples is right), for k = 2, 4, 8, … below `--samples` and `--samples`
itself (no such columns with fewer than 2 samples). With the ChatML layout, models whose
tokenizer knows `<think>` answer after a pre-filled empty reasoning block; `--think`
pre-fills an open one so they reason first, except for models whose own chat template
always pre-fills an empty block (Ternary-Bonsai). `--json` saves every reply with its
tokens and verdict.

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
(packed against dense, cached against uncached decoding) and were compared with their
reference implementations during development ([Ternary models](docs/models.md)):

| Family | Key mechanics | Status |
|---|---|---|
| **Gemma 4** (E2B/E4B/31B) | heterogeneous hybrid attention (sliding + full layers with different head widths), K=V on full layers, partial/proportional RoPE, qk/v-norms, sandwich norms, trained `layer_scalar`, GeGLU, logit softcap; E2B/E4B: KV sharing (the last 20 of 35 / 18 of 42 layers attend over the keys and values of the last earlier layer of their type and cache nothing, so the KV cache is 57% / 43% smaller), per-layer token embeddings, double-wide MLP of the shared layers | parity-tested vs NumPy reference (cross-checked against HF `transformers` 5.27), incl. cached decode |
| **GLM-4.x / DeepSeek-style MoE** | sigmoid routing with selection-only correction bias, `routed_scaling_factor`, shared experts, dense-first layers, q/k/v biases | parity-tested vs NumPy reference |
| **MLA: GLM-4.7-Flash, GLM-5.x, DeepSeek-V2/V3, Kimi K2/K3** | multi-head latent attention: compressed latent KV cache (576 values/token at GLM-5 geometry vs 16384 expanded), absorbed-form attention (exact by associativity), interleaved RoPE, YaRN mscale, optional q-lora path, group-limited routing (DeepSeek-V3/GLM-5 `n_group`/`topk_group`) | parity-tested vs expanded-form reference; DeepSeek-V2-Lite 15.7B real-checkpoint smoke test (converts to 4.77 GiB `.trit`, generates at 10.8 tok/s on a 6-core CPU) |
| **DSA: GLM-5.x, DeepSeek-V3.2** | sparse attention indexer over MLA: lightning-indexer scoring (per-query causal ReLU dot products), per-query top-k selection, indexed attention; shared-indexer threading of GLM-5.2/5.3 (layers without indexer weights reuse the preceding full layer's selection) | parity-tested vs NumPy reference incl. cached decode, fixture reproduces the exact GLM-5.2 shared layout |
| **Qwen3 / Qwen3-MoE / Maple** | GQA, qk-norm, softmax routing, sliding-window and NoPE layers | base support |
| **Qwen3.5/3.6 (Gated DeltaNet)** | linear attention + hybrid layers, MLX packs, Hadamard-rotated weights | base support |
| **Kimi Linear** (48B-A3B) | Kimi Delta Attention: delta-rule linear attention with one decay rate per key channel, low-rank decay and output gates, short convolutions, a fixed-size recurrent state; interleaved with MLA layers without positional encoding; DeepSeek-style MoE | parity-tested vs NumPy port of `modeling_kimi.py` and the FLA KDA kernels (incl. cached decode, rewound speculation and a restored prompt cache), HF and GGUF (`kimi-linear`) import |

FP8 checkpoints (`F8_E4M3` weights with blockwise inverse scales — the GLM-5.x-FP8
and GLM-5.3 layout) import transparently: codes are dequantised to f32 at load and
feed the same quantisation pipeline, verified byte-for-byte against real GLM-5.3
checkpoint shards. Other FP8 formats and MXFP4 are not supported.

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
trit convert path/to/hf-model latent.safetensors   # checkpoint with latent weights, for training
```

A `.trit` file converts to another `.trit` but not to a latent checkpoint: its packed
weights cannot be turned back into latent ones. The same holds for GGUF files and ternary
MLX packs, whose projections always load packed.

Conversion streams tensors one row at a time — a 15.7B model converts in minutes without
ever holding it wholly in RAM. Projections become packed 2-bit ternary with per-128-group
scales; embeddings, norms and the output head stay dense (f16 by default, `--dense-dtype`,
or 8-bit `--head-dtype q8` for bandwidth-starved machines). Weights that are already
ternary in groups (Bonsai, ternary MLX packs) carry over losslessly; embedding and output
head tables that are ternary in groups are packed to 2 bits too. `--ternary-dtype ternary3`
stores the archival 3-bit layout instead (repacked to 2 bits on load).

The model's `tokenizer.json` is embedded in the `.trit` file in a compact form, with its
chat template; wherever `--tokenizer` is accepted, a HuggingFace `tokenizer.json` or a model
works too. Only byte-level BPE
tokenizers are supported (GPT-2, Qwen2/Qwen3, Llama 3, DeepSeek): with other kinds
(SentencePiece-style with `byte_fallback`, as in Llama 2 and Mistral) the weights load and
the tokenizer is skipped with a warning.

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
materializing the model in memory. Ternary tensors (`tq1_0/tq2_0`) keep their exact block
scales, and a token table whose every 128-group is ternary is packed to 2 bits as well. The
embedded tokenizer (`tokenizer.ggml.*`) is extracted automatically — verified
token-for-token identical to the reference `tokenizer.json` — so conversion needs no extra
flags, and YaRN rope-scaling metadata maps exactly (attention factor bit-matched against
the safetensors conversion). A GGUF file also runs directly (`trit generate -m model.gguf`),
converted at load. Measured: a 15.7B-param MoE GGUF converts in 25 seconds on a 6-core CPU.

## Ternary models worth running

The conversion path is most meaningful for natively ternary checkpoints.
[Ternary models](docs/models.md) covers the PrismML Bonsai family (Qwen3 and the
Qwen3.5/3.6 hybrids up to 27B) and Maple-Preview (20B-A1.5B MoE) in detail: conversion,
memory, measured x86 speeds and estimated Raspberry Pi 5 speeds.

Mixture-of-experts layers (router + top-k SwiGLU experts) compute all selected experts of a
layer in two parallel passes (gate/up and down), so a token reads only its active experts.
Softmax routing, sigmoid routing with the aux-loss-free correction bias (DeepSeek/GLM),
routed scaling, shared experts, dense-first layers and group-limited routing are
supported. MoE training is not supported (inference only).

## Speculative decoding

Three sources of guesses: a draft model (`--draft`) or the model's multi-token prediction
head (`--mtp`) — one or the other — and prompt lookup for code edits and quotes
(`--lookup`, `--lookup-ngram`), which combines with either. Greedy output, and with prompt
lookup alone also sampled output, is token-for-token identical to plain decoding; when
sampling with `--draft` or `--mtp` the output keeps the model's distribution, but a seeded
run may produce different text. The KV cache rolls back rejected guesses natively, and the
recurrent state of Gated DeltaNet layers returns exactly. Details and measurements:
[Speculative decoding](docs/speculative.md).

## Server for coding tools and agents

`trit serve` exposes an OpenAI-compatible subset (`/v1/chat/completions`,
`/v1/completions`, llama.cpp's `/completion`, SSE streaming, function calling and
`response_format` with grammar-constrained JSON) plus prompt caching: several
conversations kept in memory, message-boundary checkpoints for hybrid models, and context
files on disk that survive restarts. opencode, Continue, Cline, aider, the OpenAI Agents SDK
and LangChain work with it; recipes: [Server](docs/server.md).

## Images (vision-language models)

The Qwen3.5 vision tower (Qwen3.5, Ternary-Bonsai 2/2.5) is supported: `--image` on
`generate`/`chat`, or base64 data URLs through the server API. See [Images](docs/vision.md).

## Raspberry Pi

Ternary inference is bound by memory bandwidth, which makes small ARM boards unusually
effective per watt. [Raspberry Pi](docs/raspberry-pi.md) is a guide to running a local
coding assistant on a Pi 4/5 (which Bonsai 2 model to pick, memory, estimated speeds,
build flags, server and client setup) and documents the NEON kernel on the Cortex-A72. A
ternary 20B-A1.5B MoE is estimated at ~13–20 tok/s on a Pi 5 — a class of model that does
not fit a Pi in bf16.

## Library: PyTorch-style API

```rust
use trit::prelude::*;

let net = Sequential::new()
    .push(BitLinear::new(2, 16, false))   // ternary weights, STE
    .push(Activation::Gelu)
    .push(Linear::new(16, 1, true))
    .push(Activation::Sigmoid);
let mut opt = AdamW::from_params(net.named_parameters(), AdamWConfig { lr: 0.05, ..Default::default() });

let x = Tensor::from_vec(vec![0., 0., 0., 1., 1., 0., 1., 1.], [4, 2]);
let y = Tensor::from_vec(vec![0., 1., 1., 0.], [4, 1]);
for _ in 0..500 {
    opt.zero_grad();
    let loss = F::binary_cross_entropy(&net.forward(&x), &y);
    loss.backward();
    opt.step();
}
```

A whole language model (see `examples/tiny_lm.rs`):

```rust
let model = Transformer::new(TransformerConfig::preset("tiny", tokenizer.vocab_size())?)?;
let mut trainer = Trainer::new(&model, Box::new(optimizer), Box::new(schedule), TrainerConfig::default());
trainer.fit(&mut train_loader, Some(&mut val_loader), |event| { /* logging, saving */ })?;

export_trit("model.trit", &model, Some(&tokenizer), &ExportOptions::default())?;
let packed = load_model("model.trit", &LoadOptions::default())?.model;
let mut generator = Generator::new(&packed, 512)?;
let out = generator.generate(&tokenizer.encode("The "), &GenerationConfig::default(), |_| true)?;
```

Tensors record operations into a local tape; `backward()` walks it in reverse. Module
parameters are shared and mutable, so optimizers update them in place. Examples:
`cargo run --release --example xor`, `cargo run --release --example tiny_lm -- text.txt`;
the rustdoc (`cargo doc --open`) covers the full surface.

## How it works

* **Quantization.** Weights are ternarized by absmean (`RoundClip(W / mean|W|, -1, 1)`),
  activations by absmax to int8 per token (or per 128-value block). Training fake-quantizes
  latent f32 weights with a straight-through estimator (the BitNet b1.58 recipe); inference
  uses packed weights and integer kernels. Both use the same quantization functions, so the
  packed model reproduces the trained one numerically.
* **Packing.** Two layouts, chosen by `--ternary-dtype`:
  * `ternary2` (default, compute layout) — 2 bits per weight (`w+1 ∈ {0,1,2}`), blocks of 128
    weights in 32 bytes, byte `j` of a block holding weights `j, j+32, j+64, j+96`. The
    kernels unpack them with shifts and masks in registers and use the identity
    `Σwx = Σ(w+1)x − Σx` to run integer dot products (`vpdpbusd`/`maddubs`/`sdot`) without a
    decode buffer. At one token on an 8192² matrix (`trit bench --dim 8192`) this streams 16×
    less memory than the f32 GEMV and ran 14–18× faster in the original measurement (36× on a
    shared 4-vCPU Xeon VM at a load average of 9; the ratio depends on the machine).
  * `ternary3` (archival) — 2 weights per byte as one-hot 3-bit codes (`001=-1`, `010=0`,
    `100=+1`); any single bit flip is caught by a popcount check. It is repacked to
    `ternary2` on load.
* **Integrity.** Every `.trit` tensor carries a CRC-32 (IEEE, slicing-by-8), checked at open
  in parallel with the validation of the packed codes.
* **16-bit dense weights.** Frozen dense matrices (embeddings, a tied `lm_head`, dense
  projections of imported checkpoints) stay in f16/bf16 straight from the mmap and are
  multiplied by 16-bit kernels — half the traffic of f32.
* **A thread pool for decoding.** Generating one token is ~100 short parallel loops
  (projection groups, attention). Rayon parks its threads between them, and waking them
  costs as much as the work. trit's own pool (as in llama.cpp) keeps the threads spinning
  between loops: tasks are claimed from an atomic counter and the calling thread works
  too. Projections that share an input (q/k/v, gate/up) quantize it once and run in one
  pass.
* **f16 KV cache.** On a long context the cache is read in full for every token and
  outweighs the ternary weights; 16-bit storage halves both its memory and its traffic.
* **One model graph.** The architecture is described once and assembled through
  `ParamBuilder`: random initialization, a checkpoint, a `.trit` file, GGUF or HuggingFace
  are only different sources of tensors. LoRA is set in the config and wraps the chosen
  projections transparently.
* **Formats.** `.trit` (v5) is `TRIT` + version + a JSON header (config, tokenizer, tensor
  table) + 64-byte-aligned payloads, memory-mapped so that `ternary2` and 16-bit weights are
  never copied. GGUF and safetensors import streaming; every source converts to `.trit`,
  and HuggingFace directories and checkpoints also to a latent training checkpoint
  (`.trit` files, GGUF files and ternary MLX packs load their projections packed, which
  cannot be turned back into latent weights). The format is specified in
  [ARCHITECTURE.md](ARCHITECTURE.md#the-trit-file-format).

## How much can be trained

The peak memory of a training step in trit (CPU, f32) is ≈ 20 bytes per parameter (weights,
gradients, the two AdamW moments and the fake-quantized copy of the ternary weights), plus
activations `L·B·T·(11h + 4q + 3kv + 5f + Hq·T)` and logits `B·T·V` (in floats).
`trit plan` computes this exactly (default vocabulary 32000):

| Budget | micro-batch | Largest model (trit, CPU) |
|---|---|---|
| 11 GiB RAM | 1×1024 | ~387M (13 layers, hidden 1536) |
| 11 GiB RAM | 4×1024 | ~149M (10 layers, hidden 1024) |
| 6 GiB RAM | 1×512 | ~242M |

As a rule of thumb, on a 32 GB machine from-scratch training is comfortable up to ~1B
parameters; LoRA fine-tuning of frozen ternary weights goes far beyond that, since only the
adapters train. There is no GPU training (the optional GPU backend runs inference
projections only); a practical range for from-scratch training over days to weeks is
125–400M parameters.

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
  latent weights; the step still counts toward `--steps`. After 20 such steps in a row the
  run fails with `training diverged: no finite gradient norm in 20 consecutive steps (up
  to step N); lower the learning rate`, without the final save.

## Contributing and license

Repository rules (commits, branches, file sizes) are in [CONTRIBUTING.md](CONTRIBUTING.md).
Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
