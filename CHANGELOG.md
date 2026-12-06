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
- MIT and Apache-2.0 license texts, CI workflow (tests + aarch64 cross-build).

### Fixed

- GGUF K-quant/ternary dequantization of rows wider than one superblock.
- GLM attention biases are exported in the module tree (previously dropped).
- DeepSeek YaRN mscale parsing (softmax scale × mscale²).
- `topk_method = "noaux_tc"` implies sigmoid routing (GLM-4.7/5).
- DeepSeek-style `n_routed_experts` config alias.

## [0.2.0]

The rebuild baseline: tensors with autograd, BitNet-style training, packed
2-bit inference kernels, `.trit` format, GGUF and safetensors import,
OpenAI-compatible server, speculative decoding, vision tower support.
