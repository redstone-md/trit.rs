# How it works

*[Русская версия](ru/how-it-works.md) · [README](../README.md)*

A ternary model stores every projection weight as -1, 0 or +1 with a scale, so a weight takes
2 bits instead of the 16 of bf16 and a projection becomes integer dot products against int8
activations. This page explains, in
brief, how trit quantizes, packs and multiplies such weights, why decoding runs on a thread
pool of its own, how the formats fit together, and how large a model can be trained on a CPU.
The details, for contributors, are in [ARCHITECTURE.md](../ARCHITECTURE.md).

## Quantization

Weights are ternarized by absmean (`RoundClip(W / mean|W|, -1, 1)`), activations by absmax
to int8 per token (or per 128-value block). Training fake-quantizes latent f32 weights with
a straight-through estimator (the BitNet b1.58 recipe); inference uses packed weights and
integer kernels. Both use the same quantization functions, so the packed model reproduces
the trained one numerically ([the two faces of a
weight](../ARCHITECTURE.md#the-two-faces-of-a-weight)).

## Packing

Two layouts, chosen by `--ternary-dtype`:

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

The layout and its kernels: [Planar2](../ARCHITECTURE.md#packed-ternary-layout-planar2).

## Integrity

Every `.trit` tensor carries a CRC-32 (IEEE, slicing-by-8), checked at open in parallel
with the validation of the packed codes.

## 16-bit dense weights

Frozen dense matrices (embeddings, a tied `lm_head`, dense projections of imported
checkpoints) stay in f16/bf16 straight from the mmap and are multiplied by 16-bit kernels —
half the traffic of f32.

## A thread pool for decoding

Generating one token is ~100 short parallel loops (projection groups, attention). Rayon
parks its threads between them, and waking them costs as much as the work. trit's own pool
(as in llama.cpp) keeps the threads spinning between loops: tasks are claimed from an atomic
counter and the calling thread works too. Projections that share an input (q/k/v,
gate/up) quantize it once and run in one pass.

## f16 KV cache

On a long context the cache is read in full for every token and outweighs the ternary
weights; 16-bit storage halves both its memory and its traffic. `--cache-type` changes it
(see [Command line](cli.md#generation-chat-and-perplexity)).

While a prompt is read, many queries go over the same keys and values. On x86-64 with AVX2
or AVX-512, up to 16 query positions therefore run as one tile per kv head: a block of cache
rows is widened to f32 once, into 16 KiB that stay in L1, and serves every query of the tile.
Where many query heads share a kv head, or only a few tokens are read at once, this would save
too little and each position runs on its own.
Each query still sums exactly its own keys in key order, so its result is bit for bit that of
reading the prompt token by token.

## One model graph

The architecture is described once and assembled through `ParamBuilder`: random
initialization, a checkpoint, a `.trit` file, GGUF or HuggingFace are only different
sources of tensors. LoRA is set in the config and wraps the chosen projections
transparently.

## Formats

`.trit` (v5, or v6 for BitNet models with sub-norms) is `TRIT` + version + a JSON header (config, tokenizer, tensor table) +
64-byte-aligned payloads, memory-mapped so that `ternary2` and 16-bit weights are never
copied. GGUF and safetensors import streaming; every source converts to `.trit`, and
HuggingFace directories and checkpoints also to a latent training checkpoint (`.trit`
files, GGUF files and ternary MLX packs load their projections packed, which cannot be
turned back into latent weights). The format is specified in
[ARCHITECTURE.md](../ARCHITECTURE.md#the-trit-file-format); conversion is described in
[Converting models](conversion.md).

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
