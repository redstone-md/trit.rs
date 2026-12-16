# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/).

## [0.3.0] — unreleased

### Added

- **GGUF import** (v2/v3, streamed row by row through `mmap`): llama, mistral,
  qwen2/qwen3, bitnet, glm4 and the MLA/MoE families deepseek2/deepseek32/glm4moe
  (fused expert tensors sliced per expert at row granularity, router and
  correction-bias tensors, shared experts, `attn_k_b`/`attn_v_b` stored split
  for llama.cpp's absorbed attention); `f32/f16/bf16`, `q4_0/1`, `q5_0/1`,
  `q8_0/1`, `q2_K`–`q6_K`, `iq4_nl` and `tq1_0/tq2_0`. Ternary tensors keep
  their exact block scales and token tables that are ternary in every
  128-group are packed to 2 bits. YaRN rope scaling is read from the
  metadata. A GGUF file also runs directly, converted at load.
- **GGUF tokenizer extraction**: the embedded `tokenizer.ggml.*` BPE is
  reassembled, with the pre-tokeniser of its family (Qwen2, Qwen3.5, Llama 3,
  GPT-2, DeepSeek), and written into the converted `.trit` — verified
  token-for-token identical to the reference `tokenizer.json`.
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
- **DeepSeek/GLM-style MoE**: sigmoid routing with selection-only correction
  bias (also implied by `topk_method = "noaux_tc"`), routed scaling factor,
  shared experts, dense-first layers, attention q/k/v biases, the
  `n_routed_experts` config name — parity-verified.
- **Multi-head latent attention (MLA)** for DeepSeek-V2/V3, GLM-4.7-Flash,
  GLM-5.x and Kimi K2/K3: a compressed latent KV cache stored once (576 values
  per token at GLM-5 geometry, also in prompt-cache files and the memory
  estimate), absorbed-form attention (mathematically exact), interleaved RoPE
  with DeepSeek's YaRN mscale, optional q-lora path — parity-verified against
  the expanded-form reference, plus an end-to-end smoke test converting and
  running the real DeepSeek-V2-Lite 15.7B checkpoint (4.77 GiB `.trit`,
  10.8 tok/s on a 6-core CPU).
- **Group-limited expert routing** (DeepSeek-V3/GLM-5 `n_group`/`topk_group`) —
  parity-verified.
- **DSA sparse-attention indexer** (GLM-5.x, DeepSeek-V3.2): lightning-indexer
  scoring, per-query top-k selection, indexed attention — parity-verified
  against the NumPy reference including cached decode. Shared-indexer threading
  of GLM-5.2/5.3: layers without indexer weights reuse the preceding full
  layer's selection, exactly matching the checkpoint layout.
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
- **DeepSeek tokenizer chain** — byte-exact against the reference `tokenizers`
  library.
- **FP8 import**: `F8_E4M3` safetensors weights with blockwise inverse scales
  (the GLM-5.x-FP8 / GLM-5.3 layout) dequantise transparently at load —
  verified byte-for-byte against real checkpoint shards.
- **Optional GPU backend** (`--features gpu`): portable wgpu compute path for
  the W2A8 projections of one token or a batch — decode, prefill chunks,
  speculative verification, MoE expert batches. Packed weights (per-tensor or
  per-block scales) are uploaded once per matrix; a workgroup decodes each
  weight block once for a tile of 8 tokens (`dot4I8Packed`). Matrices of at
  least 2²² weights go to the GPU at every batch size (`TRIT_GPU_MIN_WEIGHTS`),
  projections sharing an input take one submission, software adapters are
  skipped unless `TRIT_GPU=any`, and the CPU kernels remain the fallback (no
  adapter, device limits, a pipeline the driver rejects, device errors).
  Verified against the CPU kernels on software Vulkan: identical outputs for
  per-tensor weights with per-token activations, within `1e-5` of the largest
  output with block scales, and batch outputs identical to single-token ones.
  No GPU speed figures yet.
- `TRIT_CORS_ORIGIN` sets the server's `Access-Control-Allow-Origin` (default
  `*`, as before).
- Model descriptions (`trit info`, `run`, `serve`, `bench`, `train`) show the
  KV cache size per token and which layers share it.
- `scripts/bench/compare.sh` compares trit with llama.cpp on the same GGUF in
  interleaved runs (best and median tok/s, matched perplexity scoring), and
  `scripts/bench/fetch.sh` fetches the pinned model, text and llama.cpp; the
  methodology and results are in `BENCHMARKS.md`.
- MIT and Apache-2.0 license texts. CI on Linux, macOS (Apple silicon) and
  Windows: tests, fmt, clippy `-D warnings` with and without `--features gpu`,
  the GPU tests on software Vulkan, the AArch64 test suite under QEMU on CPUs
  with and without `sdot`, and the repository rules of `CONTRIBUTING.md`
  (file sizes, branch names, Conventional Commits).

### Performance

Provisional. The figures against llama.cpp (`d264076`, `llama-bench`) on
Bonsai-1.7B TQ2_0 were measured with earlier ad-hoc scripts on a shared
4-vCPU Xeon @ 2.30 GHz with AVX-VNNI, best of 5 interleaved runs, with
llama.cpp decoding from an empty context; perplexity matched llama.cpp's
(75.62 vs 75.60). `scripts/bench/compare.sh` replaces those scripts; on a
loaded 4-vCPU VM it reproduced the 1-thread decode ratio (1.63× best, 1.54×
median) and the perplexity (29.845 vs 29.865 on the first 10 WikiText-2
windows), while its 2- and 4-thread rows measured the oversubscription rather
than the kernels. Numbers to quote will come from a quiet machine
([BENCHMARKS.md](BENCHMARKS.md)).

- **Decode**: 1 thread 13.3 vs 8.2 tok/s, 2 threads 22.6 vs 15.6, 4 threads
  36.5 vs 28.8 — integer (AVX2/AVX-VNNI) q8 dot products on x86-64, ternary
  GGUF token tables packed as 2-bit weights (436 MiB of weights against
  llama.cpp's 590 MiB, so part of the gain is this format choice),
  work-sized parallel tasks, one kernel call per run of rows, and software
  prefetch of the weight stream.
- **Prefill** wins on 1 thread (32.6 vs 29.5 tok/s, 128 tokens) and is on par
  on 2 threads: tiles go through a task's rows while their activations stay
  in L1, matmul outputs are transposed inside each task, and element-wise
  work and activation quantisation run on the spinning pool instead of rayon.
  On 4 threads it was still ~10% behind.
- **Attention over an f16/bf16 KV cache** (x86-64 with AVX2, FMA and F16C)
  widens each key row once per pair of query heads and each value row once
  per group of up to four query heads, instead of once per query head, with
  bit-identical results: 2.3× in a 1-thread attention
  micro-benchmark (prefill of 256 tokens 17.2 → 7.4 ms, decode at 4096 keys
  4.26 → 1.83 ms) on a shared, loaded 4-vCPU Xeon.
- **Streaming `.trit` export**: peak conversion memory no longer includes the
  whole output file — payloads encode and write one tensor at a time under an
  analytically-planned layout. Measured: a 15.7B-param MoE GGUF converts in
  25 seconds on a 6-core CPU.

### Fixed

- The `.trit`, safetensors and GGUF readers use checked arithmetic for
  offsets and sizes, so a hostile header whose values wrap `usize` is rejected
  instead of passing the bounds checks.
- Memory pre-flight checks see the real RAM on Windows (`GlobalMemoryStatusEx`)
  and macOS (`sysctl` and the Mach VM statistics) instead of assuming 8 GiB.
- `--allow-image-files` accepts Windows paths (`C:\img\a.png`,
  `file:///C:/img/a.png`).

### Changed

- The package is named `tritlm` (`trit` is taken on crates.io); the binary
  and the library are still called `trit`.
- Rust 1.91 or newer is required (`rust-version` is declared;
  `str::floor_char_boundary`).
- Every source file is at most 500 lines: large modules became directory
  modules with unchanged public paths.

## [0.2.0]

The rebuild baseline: tensors with autograd, BitNet-style training, packed
2-bit inference kernels, `.trit` format, HuggingFace safetensors and MLX
import, OpenAI-compatible server, speculative decoding, vision tower support.
