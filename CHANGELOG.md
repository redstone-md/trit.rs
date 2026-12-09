# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/).

## [0.3.0] — unreleased

### Added

- **Gemma 4 support**: heterogeneous hybrid attention (sliding/full layers with
  per-layer head widths), K=V weight sharing on full layers, partial and
  proportional RoPE, trained per-layer `layer_scalar`, sandwich norms, GeGLU,
  embedding scaling, final logit softcap — parity-verified against a NumPy
  reference implementation including the cached decode path.
- **DeepSeek/GLM-style MoE**: sigmoid routing with selection-only correction
  bias, routed scaling factor, shared experts, dense-first layers, attention
  q/k/v biases — parity-verified.
- **Multi-head latent attention (MLA)** for DeepSeek-V2/V3, GLM-4.7-Flash,
  GLM-5.x and Kimi K2/K3: compressed latent KV cache, absorbed-form attention
  (mathematically exact), interleaved RoPE with YaRN mscale support, optional
  q-lora path — parity-verified against the expanded-form reference, plus an
  end-to-end smoke test converting and running the real DeepSeek-V2-Lite 15.7B
  checkpoint (4.77 GiB `.trit`, 10.8 tok/s on a 6-core CPU).
- **Group-limited expert routing** (DeepSeek-V3/GLM-5 `n_group`/`topk_group`) —
  parity-verified.
- **GGUF import of MLA/MoE architectures** (deepseek2/deepseek32/glm4moe):
  fused expert tensors sliced per expert at row granularity, router and
  correction-bias tensors, shared experts.
- **DeepSeek tokenizer chain** — byte-exact against the reference `tokenizers`
  library.
- **Optional GPU backend** (`--features gpu`): portable wgpu compute path for
  W2A8 projection matvecs with per-matrix weight upload caching and
  transparent CPU fallback. Correctness verified on software Vulkan.
- **DSA sparse-attention indexer** (GLM-5.x, DeepSeek-V3.2): lightning-indexer
  scoring, per-query top-k selection, indexed attention — parity-verified
  against the NumPy reference including cached decode. Shared-indexer threading
  of GLM-5.2/5.3: layers without indexer weights reuse the preceding full
  layer's selection, exactly matching the checkpoint layout.
- **FP8 import**: `F8_E4M3` safetensors weights with blockwise inverse scales
  (the GLM-5.x-FP8 / GLM-5.3 layout) dequantise transparently at load —
  verified byte-for-byte against real checkpoint shards.
- **GGUF tokenizer extraction**: the embedded `tokenizer.ggml.*` BPE is
  reassembled and written into the converted `.trit` — verified token-for-token
  identical to the reference `tokenizer.json`. GGUF YaRN rope scaling and
  `iq4_nl` dequantisation are supported; bool metadata parses correctly.
- **Streaming `.trit` export**: peak conversion memory no longer includes the
  whole output file — payloads encode and write one tensor at a time under an
  analytically-planned layout. Measured: a 15.7B-param MoE GGUF converts in
  25 seconds on a 6-core CPU.
- MIT and Apache-2.0 license texts, CI workflow (tests + aarch64 cross-build).

### Performance

Measured against llama.cpp (commit d264076, `llama-bench`) on Bonsai-1.7B
TQ2_0, 4-vCPU Xeon @ 2.30 GHz with AVX-VNNI, best of 5 interleaved runs;
perplexity matches llama.cpp (75.62 vs 75.60).

- **Decode is 1.3–1.6× faster than llama.cpp** (1 thread 13.3 vs 8.2 tok/s,
  2 threads 22.6 vs 15.6, 4 threads 36.5 vs 28.8): integer (AVX2/AVX-VNNI) q8
  dot products, ternary GGUF token tables packed as 2-bit weights (436 MiB of
  weights against llama.cpp's 590 MiB), work-sized parallel tasks, a run
  kernel per task of rows, and software prefetch of the weight stream.
- **Prefill** wins on 1 thread (32.6 vs 29.5 tok/s, 128 tokens) and is on par
  on 2 threads: tiles go through a task's rows while their activations stay
  in L1, matmul outputs are transposed inside each task, and element-wise
  work and activation quantisation run on the spinning pool instead of rayon.
  On 4 threads it is still ~10% behind.

### Fixed

- GGUF K-quant/ternary dequantization of rows wider than one superblock.
- GLM attention biases are exported in the module tree (previously dropped).
- DeepSeek YaRN mscale parsing (softmax scale × mscale²).
- `topk_method = "noaux_tc"` implies sigmoid routing (GLM-4.7/5).
- DeepSeek-style `n_routed_experts` config alias.
- Ternary GGUF tensors (`tq1_0`/`tq2_0`) are imported with their exact block
  scales; the absmean re-quantisation shrank every block by its own sparsity
  (Ternary-Bonsai-1.7B TQ2_0: perplexity 946 → 75.62, llama.cpp 75.60 on the
  same text).
- GGUF tokenizers use the pre-tokeniser of their family (Qwen2, Qwen3.5,
  Llama 3, GPT-2, DeepSeek) instead of GPT-2 for all of them.
- A GGUF without projection biases no longer resolves `*.bias` to the weight
  matrix of the same name.
- MSRV raised to 1.91 (`str::floor_char_boundary`).

### Changed

- Every source file is at most 500 lines: large modules became directory
  modules with unchanged public paths.
- The tree is `clippy -D warnings` clean with and without `--features gpu`;
  CI enforces fmt, clippy, the file-size limit, branch names and Conventional
  Commits (see `CONTRIBUTING.md`).

## [0.2.0]

The rebuild baseline: tensors with autograd, BitNet-style training, packed
2-bit inference kernels, `.trit` format, GGUF and safetensors import,
OpenAI-compatible server, speculative decoding, vision tower support.
