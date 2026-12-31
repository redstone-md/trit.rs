# Ternary models worth running

*[Русская версия](ru/models.md) · [README](../README.md)*

Converting a regular bf16/fp16 model to ternary weights degrades it; the conversion path
is most meaningful for checkpoints that were trained ternary. This page covers the ones
trit has been run on: the PrismML Bonsai family (Qwen3 and Qwen3.5/3.6 based), the
Maple-Preview mixture of experts and the BitNet b1.58 family. Speeds marked *measured* were taken with 4 threads on
shared x86 hosts, with the build and on the date each table gives; Raspberry Pi 5 figures
are *estimates* (memory bandwidth divided by the bytes of weights read per token), not
measurements. How conversion works in general: [Converting models](conversion.md); every
supported family: [Supported architectures](architectures.md).

## Ternary Qwen3 (PrismML Bonsai)

trit imports HuggingFace checkpoints of Qwen3 ternarised in groups of 128 weights
(`prism-ml/Ternary-Bonsai-{1.7B,4B,8B}-unpacked`) directly: the ternary values and the f16
group scales carry over losslessly, and the embeddings and `lm_head` are packed to 2 bits
as well. `tokenizer.json`, `<|im_end|>` and the ChatML template are picked up
automatically. The model's own chat template is kept in the `.trit` file too; as it always
pre-fills an empty `<think>` block, replies skip reasoning by default, and `--no-think` (kept
in the examples below) is needed only for `.trit` files converted by earlier versions.

```bash
trit convert path/to/Ternary-Bonsai-8B-unpacked bonsai-8b.trit
trit chat -m bonsai-8b.trit --no-think
```

The GGUF files of the family work too (`PQ2_0`, `PTQ1_0`, `Q2_0`, `TQ2_0`; see
[GGUF → trit](conversion.md#gguf--trit)). The 1.7B, at a pinned revision:

```bash
curl -L -o Ternary-Bonsai-1.7B-TQ2_0.gguf https://huggingface.co/ewchampion/Ternary-Bonsai-1.7B-TQ2_0-GGUF/resolve/666db9813c38d60775c36ebe99c977b3bd9dbf0b/Ternary-Bonsai-1.7B-TQ2_0.gguf
```

| Model | `.trit` | Memory in use | x86, 4 threads (measured) | Raspberry Pi 5 (estimate) |
|---|---|---|---|---|
| Ternary-Bonsai-1.7B | 440 MB | ~0.5 GB | 34–39 tok/s decode (`cb6ac3d`, 2026-12-18) | ~15–20 tok/s |
| Ternary-Bonsai-8B | 2.03 GiB | ~2.3 GB | 6 tok/s (build of 2026-11-25) | ~4–5 tok/s |

The 1.7B range is that of the 4-thread decode medians measured on 18 December 2026 with
the release build of `cb6ac3d` on a 4-vCPU KVM Xeon @ 2.10 GHz that ran nothing else but
whose host is shared with other tenants: 38.77 and 39.05 tok/s in the two runs of
[BENCHMARKS.md](../BENCHMARKS.md#results) (on the GGUF, interleaved with llama.cpp), and
34.1 to 38.7 tok/s in bursts of a few runs of
`trit bench -m bonsai.trit -t 4 --no-kernels --prompt-tokens 128 --gen-tokens 128` over
the next hour, on a `.trit` converted from that GGUF. The spread comes from the shared
host, not the file: run alternately, the `.trit` and the GGUF decoded at the same speed.
Prompt processing of 128 tokens moved as much, with medians of 93 to 126 tok/s. The 8B
figure was measured with the build of 25 November 2026 (it came with commit `9e7ae21`) and
has not been re-measured since.

The Pi estimate is memory bandwidth (~11.8 GB/s while decoding) divided by the bytes of
weights read per token. Activations are quantised to int8 with a scale per 128 values (as
Q8 in llama.cpp); the exact f32 computation matches `transformers` to within 0.002 in the
logits.

## Hybrid Qwen3.5/3.6 models (Gated DeltaNet) and Bonsai 27B

The Qwen3.5 architecture is supported: three Gated DeltaNet linear-attention layers (a
fixed-size recurrent state instead of a KV cache) for every full-attention layer with an
output gate, partial RoPE and `x·(1+w)` norms. Qwen3.5-0.8B matches `transformers` to within
10⁻⁴ in the logits (370 tokens, with and without the cache). Both regular HF checkpoints
and MLX packs (`*-mlx-2bit`) import; ternary MLX matrices (codes 0..2, `bias = −scale`,
groups of 128) carry over losslessly. GGUF files of the text model import as well:
Ternary-Bonsai-2-2B `PQ2_0` was run on 28 December 2026, and tensors of the 2-9B and
2.5-27B files were compared with their MLX packs, not run. The strongest ternary model for code is
Ternary-Bonsai-27B (from Qwen3.6-27B):

```bash
trit convert path/to/Ternary-Bonsai-2.5-27B-mlx-2bit bonsai-25-27b.trit
trit serve -m bonsai-25-27b.trit --no-think
```

| Model | `.trit` | x86, 4 threads (measured) | Raspberry Pi 5 (estimate) |
|---|---|---|---|
| Ternary-Bonsai-27B | 6.66 GiB | 1.25 tok/s, prompt 3.9 tok/s (build of 2026-11-25) | ~1.2–1.5 tok/s (needs an 8–16 GB Pi) |
| Ternary-Bonsai-2.5-27B | 6.71 GiB | 1.56 tok/s, prompt 4.1 tok/s (build of 2026-11-26) | ~1.2–1.5 tok/s (needs an 8–16 GB Pi) |

These models, Ternary-Bonsai-2-2B and Qwen3.5 are asked for tool calls in the XML form they
are trained on ([Tool calling](tool-calling.md)), and reasoning can be switched for each
request, `--no-think` being only the default ([Thinking per
request](server.md#thinking-per-request)). Both need the chat template in the model file:
convert again files made by versions that kept none.

Both were measured with the builds of 25 and 26 November 2026 (the figures came with
commits `f746db1` and `88d1b27`) and have not been re-measured since.

A recurrent state cannot be rewound to an arbitrary position, so the generator snapshots
it at message boundaries (before `<|im_start|>`): at the end of the system prompt and
before the latest turns, including the reply header (`<|im_start|>assistant`; for
`/v1/completions`, before the last prompt token). A repeated request with the same
conversation (as agents send) continues from the latest snapshot even if the template
re-rendered the reply header, and an edit of an early message from the latest snapshot
before it. In an agent loop on Bonsai-2.5-27B the second step takes 258 of 326 prompt
tokens from the cache (29 s instead of 103 s on x86). A snapshot is as large as the state
(~157 MB for the 27B); `--checkpoints` sets how many are kept (default 4), and they count
in the memory estimate. See [prompt caching](server.md#prompt-caching-as-in-openai-and-anthropic).

Bonsai 2/2.5 were trained with a Hadamard rotation folded into the weights: before a
projection the input is multiplied by signs and goes through a normalised Walsh–Hadamard
transform in blocks of 1024 (`hadamard.json`, tensors `*.signs`). trit reads this at import
and applies the rotation once per group of projections that share an input (q/k/v,
gate/up); the embedding table gets the inverse rotation.

## Mixture-of-experts (Maple-Preview, Qwen3-MoE)

Expert layers (a router and top-k SwiGLU experts), sliding-window attention, layers without
positional encoding (NoPE) and partial RoPE are supported for inference. All selected
experts of a layer are computed in two parallel passes (gate/up and down), so a token
reads only its active experts. Example: the ternary MoE `deepgrove/maple-preview` (20B
parameters, ~1.5B active per token, 256 experts, 8 active):

```bash
trit convert path/to/maple-preview maple.trit
trit serve -m maple.trit --host 0.0.0.0
```

| | `.trit` | Memory in use | Raspberry Pi 5 (estimate) |
|---|---|---|---|
| Maple-Preview 20B-A1.5B | ~6.5 GB (~5.9 GB with `--head-dtype q8`) | ~7 GB (tight on an 8 GB Pi, comfortable on 16 GB) | ~13 tok/s, ~20 tok/s with a q8 head |

A token reads ~0.86 GB, 0.62 GB of which is the dense bf16 `lm_head`. With
`--head-dtype q8` the embeddings and the head are stored as 8-bit codes (int8 and an f16
scale per 32 values, like `Q8_0` in llama.cpp): the head reads 0.31 GB, the Pi 5 estimate
becomes ~20 tok/s, and in a 4-layer x86 check decoding is 25% faster at a KL divergence of
0.002 from the reference:

```bash
trit convert path/to/maple-preview maple.trit --head-dtype q8
```

The first four layers of Maple match an independent torch implementation of its
`modeling_maple.py` to within 3·10⁻⁵ in the logits (f32 activations, 645 tokens).
**Larger than the memory.** The weights are mapped from the file, so a mixture of experts also runs when
it does not fit in RAM: the chosen experts come from the disk, and the system keeps recently used ones.
On Linux and macOS trit has the experts of a layer read as soon as they are chosen, if the file is larger
than the available memory. Maple (5.5 GiB) under a memory limit, on a Ryzen 5 3600X with 6 threads and two
NVMe SSDs in RAID 1, 48 tokens for 2 GB and the last row, 96 for the others:

| Memory limit | Page faults only | Read ahead |
|---|---|---|
| 0.9 GB | 4.4 tok/s | 11.2 tok/s |
| 1.3 GB | 6.7 tok/s | 15.4 tok/s |
| 2 GB | 11.7 tok/s | 20.6 tok/s |
| fits | 40.0 tok/s | not used |

Qwen3-MoE (`Qwen3MoeForCausalLM`) imports the same way but only makes sense for ternary
checkpoints: ternarising a regular bf16 model without further training destroys its
quality. MoE training is not supported (inference only). The routing schemes of other
families (DeepSeek, GLM): [Supported architectures](architectures.md#mixture-of-experts).

## BitNet b1.58

The official HuggingFace checkpoints convert directly
([Packed 1.58-bit checkpoints](conversion.md#packed-158-bit-checkpoints)):

```bash
trit convert path/to/bitnet-b1.58-2B-4T bitnet-2b.trit
trit generate -m bitnet-2b.trit -p "The capital of France is" -n 24 --temp 0
```

Mean loss (nats per token) over the first tokens of one English text on 28 December 2026, beside
an independent NumPy implementation reading the same checkpoint. The figures check the
computation; a text this short says nothing about quality:

| Checkpoint | Tokens | trit | NumPy |
|---|---|---|---|
| BitNet b1.58 2B4T, packed safetensors | 128 | 1.8530 | 1.8552 |
| Falcon-E-1B-Base, packed safetensors | 128 | 2.2446 | 2.2440 |
| Falcon3-1B-Instruct-1.58bit, packed safetensors | 128 | 2.7821 | 2.7826 |
| Llama3-8B-1.58-100B-tokens, packed safetensors | 64 | 1.5990 | 1.5970 |
| bitnet_b1_58-large, latent safetensors | 129 | 4.4091 | 4.4206 |

The GGUF file of 2B4T (`i2_s`) gives 1.8588 when run directly. Left out of the
NumPy implementation, the sub-norms raise the loss of 2B4T to 15.8, and SiLU in place of the
squared ReLU raises it to 4.1: files that trit 0.3.0 or older converted from BitNet models with
sub-norms lack them and have to be converted again. `bitnet_b1_58-large`
has a SentencePiece-style tokenizer, which trit does not support: it takes token ids only.
Speeds were not measured.

## LoRA adapters on converted models

An adapter file (`trit finetune --adapter-out`, see [Adapter files](training.md#adapter-files))
records the base fingerprint of the model it was trained on, a hash of the values its
weights compute with rather than of how they are stored. It applies to that model and to its
lossless conversions: a `.trit` file converted again with `--dense-dtype f32`, a bf16
HuggingFace directory converted with `--dense-dtype bf16`, a checkpoint exported with
`--dense-dtype f32`. A conversion that changes the values makes another base, which refuses
the adapter: f32 values rounded to f16 (the default `--dense-dtype`), an 8-bit head
(`--head-dtype q8`); bf16 values convert to f16 exactly unless they are below 2⁻¹⁷ in
magnitude or beyond the range of f16. The refusal names the way out, baking the adapter into
the model it was trained on, which goes with any conversion options:

```bash
trit convert model.trit tuned.trit --adapter lora.safetensors --head-dtype q8
```

The output stores the adapter and its settings with the model. A checkpoint takes one too:
`trit convert <HuggingFace directory or checkpoint> out.safetensors --adapter lora.safetensors`
writes the latent weights with the adapter, when they compute as the model it was trained
on does (the latent weights of a 16-bit directory quantise to the ternary values that
`trit finetune` packs it into). Weights that are already ternary in groups (Ternary-Bonsai)
are the exception: the forward pass quantises latent weights again, with one absmean scale
per tensor, so their checkpoint computes otherwise than the directory with its group scales,
and the conversion refuses the adapter, naming such a weight; bake it into `.trit` output
instead. Such a checkpoint is a base of its own, and its `.trit` export (with its dense
values kept) computes as it does: an adapter trained on the checkpoint applies to the export
and bakes into it alike. GGUF and `.trit` sources never become checkpoints (their
projections load packed) and are refused before loading.
