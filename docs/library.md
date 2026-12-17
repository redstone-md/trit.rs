# Library: a PyTorch-style API

*[Русская версия](ru/library.md) · [README](../README.md)*

The `trit` command is built on a library crate (`use trit::prelude::*`) that can be used on
its own: N-dimensional tensors with autograd, `nn` modules with ternary layers, optimizers,
data loaders and tokenizers, and the same inference engine the command uses. This page lists
what each module offers and how training works; the rustdoc (`cargo doc --open`) covers
the full surface, and [ARCHITECTURE.md](../ARCHITECTURE.md#layers) the main types.

## Modules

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
  position, trainable byte-level BPE, character tokenizer and HuggingFace `tokenizer.json`
  support (byte-level BPE only, see [Tokenizers](conversion.md#tokenizers)).
* **models** — transformer inference with ternary projections and KV cache; parameter
  names match HuggingFace checkpoints; vision tower of Qwen3.5 (Ternary-Bonsai 2/2.5)
  with M-RoPE for images in the prompt. The families: [Supported architectures](architectures.md).
* **kernels** — f32 GEMM, fused 2-bit ternary kernels (AVX2 `maddubs` / AVX-VNNI `vpdpbusd`,
  NEON `sdot` against int8 activations and FMA against f32; tiles of up to 4 tokens —
  speculative verification, prefill — share every unpacked weight block), a cache-blocked
  tiled f32 GEMM (vision encoders, LoRA input gradients decoded straight from the 2-bit
  codes), f16/bf16 kernels (F16C on x86-64, NEON on AArch64), attention with an f16/bf16/f32
  KV cache; short decode loops run on a custom spin thread pool, the rest on rayon.
* **io** — safetensors, training checkpoints, packed `.trit` (mmap, zero-copy for `ternary2`
  and f16/bf16 tensors, CRC-32 integrity), streaming GGUF import, streaming HuggingFace
  conversion (sharded, bf16 and FP8 checkpoints) that never materializes the whole model
  in RAM, LoRA adapter files stored apart from their base model.
* **inference** — greedy/sampling with temperature, top-k/top-p/min-p, repetition penalty,
  speculative decoding (draft model, MTP head, prompt lookup), prompt caching across
  server restarts.
* **improve** — machine-checked task families, seeded rollouts and pass@1/pass@k/maj@k
  metrics (`trit eval-tasks`); self-improvement rounds that train LoRA adapters on verified
  replies and keep those a statistical gate accepts (`SelfTrainer`, `trit improve`). See
  [Self-improvement](improve.md).
* **gpu** (optional, `--features gpu`) — portable wgpu backend (Vulkan/Metal/DX12) for the
  W2A8 projections of one token or a batch (prefill, speculative verification, MoE experts):
  the same packed 2-bit weights, uploaded once, decoded in shader registers and reused across
  a tile of tokens. Transparent CPU fallback. See [GPU](gpu.md).

## A training loop

The README's [example](../README.md#use-it-as-a-library) trains a ternary hidden layer on
XOR; `examples/xor.rs` is the same network with a fixed seed and no weight decay, and prints
the loss and the predictions.

Tensors record operations into a local tape; `backward()` walks it in reverse. Module
parameters are shared and mutable, so optimizers update them in place.

## A whole language model

Train, export to `.trit`, load the packed model and generate (the whole program, with the
tokenizer, the data loaders, the optimizer and the schedule: `examples/tiny_lm.rs`):

```rust
let model = Transformer::new(TransformerConfig::preset("tiny", tokenizer.vocab_size())?)?;
let mut trainer = Trainer::new(&model, Box::new(optimizer), Box::new(schedule), TrainerConfig::default());
trainer.fit(&mut train_loader, Some(&mut val_loader), |event| { /* logging, saving */ })?;

export_trit("model.trit", &model, Some(&tokenizer), &ExportOptions::default())?;
let packed = load_model("model.trit", &LoadOptions::default())?.model;
let mut generator = Generator::new(&packed, 512)?;
let out = generator.generate(&tokenizer.encode("The "), &GenerationConfig::default(), |_| true)?;
```

## Running the examples

```bash
cargo run --release --example xor
cargo run --release --example tiny_lm -- text.txt
```
