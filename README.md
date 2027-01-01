<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
  <img alt="trit, with the three weight values −1, 0 and +1" src="docs/assets/banner-light.svg">
</picture>

**A ternary deep learning framework and a llama.cpp-style LLM engine, written in Rust.**<br>
Models with `{-1, 0, +1}` weights (BitNet b1.58): train them from scratch, fine-tune them with LoRA,
convert them from HuggingFace or GGUF and run them on an ordinary CPU: no BLAS, no GPU required.

[![CI](https://github.com/redstone-md/trit.rs/actions/workflows/ci.yml/badge.svg)](https://github.com/redstone-md/trit.rs/actions/workflows/ci.yml)
[![License: MIT or Apache-2.0](https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-59636e)](#license)
[![Rust 1.91+](https://img.shields.io/badge/rust-1.91%2B-c2410c?logo=rust)](docs/building.md)
[![Linux, macOS, Windows](https://img.shields.io/badge/os-Linux%20%7C%20macOS%20%7C%20Windows-0f766e)](.github/workflows/ci.yml)

[Quick start](#quick-start) · [What it does](#what-it-does) · [Models](#models) ·
[Library](#use-it-as-a-library) · [Documentation](#documentation)

**English** · [Русский](README.ru.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/demo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/demo-light.svg">
  <img alt="A terminal running trit generate -m bonsai.trit -p &quot;The capital of France is&quot; -n 32. It prints: The capital of France is Paris, which is known for its rich history and cultural significance. Paris has been a major city for centuries, and it is home to many famous landmarks, including. Then its timings: 5 prompt tokens at 74.64 tokens per second, 32 generated tokens at 44.85." src="docs/assets/demo-light.svg">
</picture>

<sub>Measured on 4 threads of a 4-vCPU Xeon VM at 2.3 GHz, shared with other jobs.</sub>

</div>

## Why trit

- **It trains ternary models, not only runs them.** Pretraining from scratch, LoRA
  fine-tuning into adapter files of megabytes, and evaluation share one binary with chat and
  an OpenAI-compatible server.
- **2-bit weights, integer arithmetic.** Every projection weight is −1, 0 or +1 with a scale,
  so a 1.7B model is a 439 MiB file and a matrix product becomes integer dot products on int8
  activations ([how it works](#how-it-works)).
- **An ordinary CPU is enough.** Ternary kernels for AVX2, VNNI and NEON are picked at
  runtime; the default build has no BLAS, no C code and needs no GPU.
- **One file, used in place.** A `.trit` file stores the weights in the layout the kernels
  read and is memory-mapped, so they are never copied.
- **Honest about quality.** Ternarizing a regular bf16 model degrades it; trit is at its best
  on models trained ternary, and its training and LoRA pipeline exists to make more of them
  ([why](docs/conversion.md#quality-an-honest-warning)).

## At a glance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/size-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/size-light.svg">
  <img alt="Ternary-Bonsai-1.7B on disk: 3,281 MiB in f16 (computed from 1.72 B parameters), 596 MiB as the published TQ2_0 GGUF, 439 MiB as a .trit file, 7.5 times smaller than f16, and 33 MiB for a rank-16 LoRA adapter on every projection." src="docs/assets/size-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/speed-light.svg">
  <img alt="trit against llama.cpp on the same Ternary-Bonsai-1.7B TQ2_0 GGUF on a shared 4-vCPU Xeon VM, median of 10 runs in tokens per second: decode of 128 tokens 13.76 against 8.01 on 1 thread (1.72 times, fastest runs 1.71) and 38.77 against 23.69 on 4 threads (1.64 times, fastest runs 1.63); prefill of 128 tokens 43.84 against 30.51 on 1 thread (1.44 times, fastest runs 1.60) and 138.29 against 113.56 on 4 threads (1.22 times, fastest runs 1.09); perplexity 33.475 against 33.471 on 5,100 WikiText-2 tokens." src="docs/assets/speed-light.svg">
</picture>

<sub>Measured on a shared cloud VM, 4 vCPUs of an Intel Xeon @ 2.10 GHz under KVM, with
nothing else running. trit ÷ llama.cpp, median of 10 interleaved runs (fastest runs in
brackets): decode 1.72× (1.71×) on 1 thread, 1.61× (1.58×) on 2 and 1.64× (1.63×) on 4;
prefill, measured again after the prefill work of `d3f5a53`, 1.44× (1.60×), 1.33× (1.31×)
and 1.22× (1.09×). Other tenants of the host make single runs vary by 8–56%, yet every
pair of runs went to trit, prefill and decode alike, decode partly because trit packs the
output head to 2 bits too. Method, every run and how to reproduce it:
[BENCHMARKS.md](BENCHMARKS.md).</sub>

## Quick start

Build the `trit` binary and fetch a ternary model (sha256-checked, into `models/`):

```bash
git clone https://github.com/redstone-md/trit.rs && cd trit.rs
cargo install --path .   # Rust 1.91 or newer
scripts/bench/fetch.sh   # Ternary-Bonsai-1.7B, 596 MiB
```

No bash? Download
[Ternary-Bonsai-1.7B-TQ2_0.gguf](https://huggingface.co/ewchampion/Ternary-Bonsai-1.7B-TQ2_0-GGUF)
into `models/`. Convert it once (2-bit weights, 439 MiB), then talk to it or serve it:

```bash
trit convert models/Ternary-Bonsai-1.7B-TQ2_0.gguf bonsai.trit
trit generate -m bonsai.trit -p "The capital of France is" -n 32
trit chat -m bonsai.trit
trit serve -m bonsai.trit --port 8080   # OpenAI-compatible API
```

```bash
curl localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user",
       "content": "Say hello in one word."}]}'
```

A GGUF file also runs as it is (`trit chat -m model.gguf` converts it at load). Every command:
[Command line](docs/cli.md); bigger ternary models, up to 27B: [Ternary models](docs/models.md).

Without a clone, `curl -fsSL https://raw.githubusercontent.com/redstone-md/trit.rs/main/scripts/install.sh | sh`
installs a prebuilt binary (or builds one), and this fetches the model (596 MiB):

```bash
curl -L --create-dirs -o models/Ternary-Bonsai-1.7B-TQ2_0.gguf https://huggingface.co/ewchampion/Ternary-Bonsai-1.7B-TQ2_0-GGUF/resolve/666db9813c38d60775c36ebe99c977b3bd9dbf0b/Ternary-Bonsai-1.7B-TQ2_0.gguf
```

No machine at hand? The
[quickstart notebook](notebooks/quickstart.ipynb) runs on the free CPU of Kaggle or Colab
([Free compute](docs/free-compute.md)): [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/redstone-md/trit.rs/blob/main/notebooks/quickstart.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/redstone-md/trit.rs/blob/main/notebooks/quickstart.ipynb)

<details>
<summary><b>Train a model from scratch instead</b></summary>

```bash
trit tokenizer -i corpus/ -o tok.json --vocab-size 4096
trit tokenize -i corpus/ -o data.bin --tokenizer tok.json
trit train -d data.bin --tokenizer tok.json --preset tiny \
  --seq-len 256 -b 16 --steps 2000 -o runs/tiny
trit generate -m runs/tiny/model.trit -p "Once upon a time"
```

`trit plan --memory 11GiB -b 1 --seq-len 1024` finds the largest model a memory budget can
train. More: [Training from scratch](docs/cli.md#training-from-scratch).

</details>

## What it does

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/pipeline-light.svg">
  <img alt="Pipeline: HuggingFace (safetensors or MLX) and GGUF models go through trit convert, a text corpus through trit tokenize and trit train, into one memory-mapped model.trit with 2-bit weights. It runs with generate, chat, serve, bench, perplexity and eval-tasks; trit finetune turns it into a LoRA adapter of megabytes, which --adapter applies." src="docs/assets/pipeline-light.svg">
</picture>

| | What you get |
|---|---|
| **Run** | `generate` and `chat`; speculative decoding with a draft model, an MTP head or prompt lookup; images for Qwen3.5 vision models → [CLI](docs/cli.md#generation-chat-and-perplexity) · [Speculative](docs/speculative.md) · [Images](docs/vision.md) |
| **Serve** | OpenAI-compatible API: streaming, tool calling, JSON output, prompt caching; works with opencode, Continue, Cline, aider → [Server](docs/server.md), [Tool calling](docs/tool-calling.md) |
| **Train** | ternary transformers from scratch on a CPU; `trit plan` fits a model to a memory budget → [CLI](docs/cli.md#training-from-scratch) · [Budgets](docs/how-it-works.md#how-much-can-be-trained) |
| **Fine-tune** | LoRA on frozen ternary weights, on token streams or supervised examples; adapter files of megabytes; pass@k with `eval-tasks` → [Fine-tuning](docs/training.md) |
| **Self-improve** | `improve`: LoRA adapters trained on the model's own verified answers to machine-checked tasks, each kept only if a statistical test on held-out tasks accepts it → [Self-improvement](docs/improve.md) |
| **Convert** | HuggingFace (bf16, FP8, MLX) and GGUF to `.trit`, streaming, never holding the whole model in RAM → [Conversion](docs/conversion.md) |
| **GPU** | optional wgpu backend (Vulkan, Metal, DX12) for the ternary projections, with a CPU fallback → [GPU](docs/gpu.md) |
| **Raspberry&nbsp;Pi** | NEON kernels; a local coding assistant on a Pi 4 or 5 → [Raspberry Pi](docs/raspberry-pi.md) |
| **Library** | a PyTorch-style crate: tensors with autograd, `nn`, `optim`, data loaders, tokenizers → [Library](docs/library.md) |

## Models

trit is at its best on models trained ternary; their weights carry over losslessly:

- **Ternary-Bonsai 1.7B, 4B and 8B** (Qwen3): `.trit` files of 439 MiB to 2.03 GiB that use
  ~0.5 GB (1.7B) to ~2.3 GB (8B) of memory.
- **Ternary-Bonsai 27B and 2.5-27B** (Qwen3.5/3.6 hybrids): 6.66 and 6.71 GiB, the strongest
  ternary models for code.
- **Maple-Preview 20B-A1.5B**, a mixture of experts: ~6.5 GB, with ~1.5B of its 20B parameters
  active per token.

Regular checkpoints convert too, from HuggingFace (bf16, FP8, MLX) or GGUF: Llama-style dense
models, the families below and the GGUF architectures in
[Converting models](docs/conversion.md#gguf--trit). Ternarizing them costs quality
([why](docs/conversion.md#quality-an-honest-warning)).

| Families | Status |
|---|---|
| Gemma 4 · GLM-4.x MoE · MLA: GLM-4.7-Flash, GLM-5.x, DeepSeek-V2/V3, Kimi K2/K3 · DSA: DeepSeek-V3.2 · Kimi Linear · GLM-5.3-Flash · Qwen4 MoE | parity-tested: logits match reference implementations |
| Qwen3, Qwen3-MoE, Maple · Qwen3.5/3.6 hybrids (Gated DeltaNet) | base support: self-consistency tests |

Commands, memory and speeds: [Ternary models](docs/models.md); mechanics, FP8 and limitations:
[Supported architectures](docs/architectures.md).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ternary-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/ternary-light.svg">
  <img alt="Four steps. 1: a checkpoint stores each weight in 16 bits. 2: each weight is divided by the mean absolute weight and rounded to −1, 0 or +1. 3: each ternary weight is stored in 2 bits, four to a byte, eight times fewer bits than f16. 4: on int8 activations, +1 adds, 0 skips and −1 subtracts, with the integer dot products of AVX2, AVX-VNNI and NEON." src="docs/assets/ternary-light.svg">
</picture>

Quantization, 2-bit packing, the kernels and the `.trit` format in detail:
[How it works](docs/how-it-works.md) · [Architecture](ARCHITECTURE.md).

## Use it as a library

```bash
cargo add tritlm --git https://github.com/redstone-md/trit.rs
```

The package is `tritlm`; the crate is imported as `trit`. A ternary hidden layer learns XOR,
PyTorch-style:

```rust
use trit::prelude::*;

fn main() {
    let net = Sequential::new()
        .push(BitLinear::new(2, 16, false)) // ternary weights
        .push(Activation::Gelu)
        .push(Linear::new(16, 1, true))
        .push(Activation::Sigmoid);
    let mut opt = AdamW::from_params(
        net.named_parameters(),
        AdamWConfig { lr: 0.05, ..Default::default() },
    );

    let x = Tensor::from_vec(
        vec![0., 0., 0., 1., 1., 0., 1., 1.], [4, 2]);
    let y = Tensor::from_vec(vec![0., 1., 1., 0.], [4, 1]);
    for _ in 0..500 {
        opt.zero_grad();
        let pred = net.forward(&x);
        let loss = F::binary_cross_entropy(&pred, &y);
        loss.backward();
        opt.step();
    }
    // close to [0, 1, 1, 0]
    println!("{:?}", no_grad(|| net.forward(&x)).to_vec());
}
```

A whole language model, trained, exported to `.trit` and sampled, is
[`examples/tiny_lm.rs`](examples/tiny_lm.rs); every module: [Library](docs/library.md).

## Documentation

| Page | Contents |
|---|---|
| [Command line](docs/cli.md) | every command, from data to a served model |
| [Free compute](docs/free-compute.md) | Kaggle, Colab, Codespaces, Oracle Cloud: the installer, what fits, long runs |
| [Building](docs/building.md) | release build, SIMD kernels and `TRIT_ISA`, GPU feature, Raspberry Pi cross-build, NEON under QEMU |
| [Converting models](docs/conversion.md) | HuggingFace and GGUF to `.trit`, storage options, tokenizers |
| [Supported architectures](docs/architectures.md) | Gemma 4, GLM, DeepSeek MLA/DSA, Qwen3/3.5, Kimi Linear; MoE, FP8, limitations |
| [Ternary models](docs/models.md) | Bonsai (Qwen3, Qwen3.5/3.6 hybrids, 27B), Maple-Preview MoE, BitNet b1.58: conversion, memory, speeds |
| [Fine-tuning and evaluation](docs/training.md) | LoRA on token streams and supervised examples, adapter files, `eval-tasks` |
| [Self-improvement](docs/improve.md) | `trit improve`: verified samples, a fresh adapter per round, the McNemar gate, resumable runs |
| [Server](docs/server.md) | OpenAI-compatible API, prompt caching, tool calling, client recipes |
| [The agent](docs/agent.md) | `trit agent`: a model that edits a project and runs its tests, in containers |
| [Speculative decoding](docs/speculative.md) | prompt lookup, draft models, the MTP head, measurements |
| [Images](docs/vision.md) | the Qwen3.5 vision tower: CLI, server, accuracy and speed |
| [GPU](docs/gpu.md) | the optional wgpu backend |
| [Raspberry Pi](docs/raspberry-pi.md) | a local coding assistant on a Pi 4/5, the Cortex-A72 kernel |
| [Library](docs/library.md) | the crate's modules and its PyTorch-style API |
| [How it works](docs/how-it-works.md) | quantization, 2-bit packing, kernels, formats, how much can be trained |
| [Operational notes](docs/operations.md) | mmap files, server exposure, gradient skips, closed pipes |
| [Architecture](ARCHITECTURE.md) | how the engine is built, the `.trit` file format |
| [Benchmarks](BENCHMARKS.md) | trit against llama.cpp: methodology and results |
| [Changelog](CHANGELOG.md) | release notes |

## Contributing

Repository rules (commits, branches, file sizes, documentation) are in
[CONTRIBUTING.md](CONTRIBUTING.md); `cargo test` runs the tests.

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
