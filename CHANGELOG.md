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
- **Gemma 4 E2B/E4B**: KV sharing — the last `num_kv_shared_layers` layers
  attend with their own queries over the keys and values of the last earlier
  layer of their type and allocate no cache of their own (the KV cache is 57%
  smaller for E2B and 43% for E4B); per-layer token embeddings with their
  gated per-layer projections; the double-wide MLP of the shared layers. The
  NumPy reference and a new tiny fixture are cross-checked against HF
  `transformers` 5.27 (logits within 1.2e-5), and parity tests cover the full
  forward, cached decode and a `.trit` export with a saved and restored cache.
  `--head-dtype q8` also quantises the per-layer embedding table. Gemma 4
  configs with a mixture-of-experts block (26B-A4B) or bidirectional attention
  are rejected with a clear error.
- `trit info` shows the KV cache size per token and which layers share it.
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
  the W2A8 projections of one token or a batch — decode, prefill chunks,
  speculative verification, MoE expert batches. Packed weights (per-tensor or
  per-block scales) are uploaded once per matrix; a workgroup decodes each
  weight block once for a tile of 8 tokens (`dot4I8Packed`). Matrices of at
  least 2²² weights go to the GPU at every batch size (`TRIT_GPU_MIN_WEIGHTS`),
  projections sharing an input take one submission, software adapters are
  skipped unless `TRIT_GPU=any`, and the CPU kernels remain the fallback
  (no adapter, device limits, device errors). Verified against the CPU kernels
  on software Vulkan: identical outputs for per-tensor weights with per-token
  activations, within `1e-5` of the largest output with block scales, and
  batch outputs identical to single-token ones. No GPU speed figures yet.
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
- **Kimi Linear** (Kimi Delta Attention): KDA layers — the Gated DeltaNet
  delta rule with one decay rate per key channel, separate q/k/v projections
  and short convolutions, low-rank decay and output gates, a sigmoid-gated
  output norm — interleaved with MLA layers without positional encoding and a
  DeepSeek-style MoE. Both recurrences share one implementation, including
  the speculation trail and prompt-cache checkpoints. Imported from HF
  checkpoints and llama.cpp `kimi-linear` GGUF files — parity-verified against
  a NumPy port of `modeling_kimi.py` and the FLA KDA kernels (recurrent and
  chunked forms cross-checked), including cached decode, rewound speculation,
  a restored prompt cache and the GGUF import.
- GGUF MLA layers stored split for llama.cpp's absorbed attention
  (`attn_k_b`/`attn_v_b`, `*.key_length_mla`) are imported.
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
- Saving and restoring a KV cache whose layers have different widths (Gemma 4
  sliding and full layers) used one row size for all layers and panicked or
  restored wrong rows; the cache state records the width of every layer.
- Gemma 4 full-attention layers without `attention_k_eq_v` use
  `num_key_value_heads` (as HF does) instead of `num_attention_heads`.
- Parameter counts include the trained `layer_scalar` of each layer.
- Saving the KV cache of an MLA model (prompt caching) no longer panics: the
  latent rows, which serve as keys and values, are saved once.
- Memory pre-flight checks see the real RAM on Windows (`GlobalMemoryStatusEx`)
  and macOS (`sysctl` and the Mach VM statistics) instead of assuming 8 GiB.
- `--allow-image-files` accepts Windows paths (`C:\img\a.png`,
  `file:///C:/img/a.png`).

### Changed

- Every source file is at most 500 lines: large modules became directory
  modules with unchanged public paths.
- The tree is `clippy -D warnings` clean with and without `--features gpu`;
  CI enforces fmt, clippy, the file-size limit, branch names and Conventional
  Commits (see `CONTRIBUTING.md`).
- CI tests on Linux, macOS (Apple silicon) and Windows, and runs the AArch64
  test suite under QEMU on CPUs with and without `sdot`.

## [0.2.0]

The rebuild baseline: tensors with autograd, BitNet-style training, packed
2-bit inference kernels, `.trit` format, GGUF and safetensors import,
OpenAI-compatible server, speculative decoding, vision tower support.
