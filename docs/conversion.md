# Converting models

*[Русская версия](ru/conversion.md) · [README](../README.md)*

`trit convert` turns a HuggingFace directory, a GGUF file, a training checkpoint or another
`.trit` file into a packed `.trit` model that is memory-mapped at load, streaming tensors so
that even a large model never has to fit in RAM. This page covers the HuggingFace and GGUF
paths, the storage options, tokenizers and what to expect from the quality of converted
models. Which
architectures load: [Supported architectures](architectures.md); which ternary models are
worth converting: [Ternary models](models.md).

| Source | → `.trit` | → latent checkpoint (`.safetensors`, for training) |
|---|---|---|
| HuggingFace directory | yes | yes (not ternary MLX packs) |
| training checkpoint | yes | yes |
| GGUF file | yes | no |
| `.trit` file | yes | no |

## HuggingFace → trit

```bash
trit convert path/to/hf-model model.trit
trit convert path/to/hf-model latent.safetensors   # checkpoint with latent weights, for training
```

A `.trit` file converts to another `.trit` but not to a latent checkpoint: its packed
weights cannot be turned back into latent ones. The same holds for GGUF files and ternary
MLX packs, whose projections always load packed. `--adapter FILE` stores a LoRA adapter
trained on the source in the output (see [LoRA adapters on converted
models](models.md#lora-adapters-on-converted-models)).

The output never replaces what the conversion reads: a path that names one of those files
(the source, `--tokenizer`, `--adapter`, `--mtp` or a `.safetensors` file of a source
directory), through `./`, `..` or a symbolic link too, is refused before anything is
written. A `.trit` file converted again keeps the `source` of its metadata, the model it was
first converted from.

Conversion streams tensors one row at a time — a 15.7B model converts in minutes without
ever holding it wholly in RAM. Projections become packed 2-bit ternary; embeddings, norms
and the output head stay dense (f16 by default, `--dense-dtype`, or 8-bit `--head-dtype q8`
for bandwidth-starved machines). Weights that are already ternary in groups (Bonsai, ternary
MLX packs) carry over losslessly with their 128-weight group scales; embedding and output
head tables that are ternary in groups are packed to 2 bits too. Other projections get an
absmean scale: one per 128-weight group of each row from GGUF, one per tensor from
HuggingFace (the BitNet b1.58 scheme). `--ternary-dtype ternary3`
stores the archival 3-bit layout instead (repacked to 2 bits on load). Sharded, bf16 and
FP8 checkpoints convert too ([FP8 checkpoints](architectures.md#fp8-checkpoints)); vision
towers have options of their own (`--vision-dtype`, `--no-vision`: [Images](vision.md)), and
`--mtp` adds a separately distributed multi-token prediction head ([Speculative
decoding](speculative.md)).

## GGUF → trit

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

## Tokenizers

The model's `tokenizer.json` is embedded in the `.trit` file in a compact form, with its
chat template; wherever `--tokenizer` is accepted, a HuggingFace `tokenizer.json` or a model
works too. Only byte-level BPE tokenizers are supported (GPT-2, Qwen2/Qwen3, Llama 3,
DeepSeek): with other kinds (SentencePiece-style with `byte_fallback`, as in Llama 2 and
Mistral) the weights load and the tokenizer is skipped with a warning. Token ids match the
`tokenizers` library, but post-processors are not applied: put the BOS token that Llama 3
adds into the prompt yourself.

## Quality: an honest warning

Naive PTQ ternarization of a regular bf16/fp16 model degrades its quality — sometimes
severely. Ternary inference shines for checkpoints that were *trained* ternary
(BitNet-b1.58-style) or fine-tuned into it; trit's training and LoRA pipeline exists
exactly for that ([Fine-tuning and evaluation](training.md)). Architecture support and
numerical correctness are verified independently of this quality question.
