# Supported architectures

*[Русская версия](ru/architectures.md) · [README](../README.md)*

Beyond Llama-like dense models, trit runs modern architectures directly from
HuggingFace checkpoints (safetensors) and GGUF. Families marked *parity-tested* are
verified by comparing logits against independent reference implementations
(`tests/*_parity.rs`, see [Verification
methodology](../ARCHITECTURE.md#verification-methodology)); the *base support* families are
covered by self-consistency tests (packed against dense, cached against uncached decoding)
and were compared with their reference implementations during development ([Ternary
models](models.md)). How to convert them: [Converting models](conversion.md).

| Family | Key mechanics | Status |
|---|---|---|
| **Gemma 4** (E2B/E4B/31B) | heterogeneous hybrid attention (sliding + full layers with different head widths), K=V on full layers, partial/proportional RoPE, qk/v-norms, sandwich norms, trained `layer_scalar`, GeGLU, logit softcap; E2B/E4B: KV sharing (the last 20 of 35 / 18 of 42 layers attend over the keys and values of the last earlier layer of their type and cache nothing, so the KV cache is 57% / 43% smaller), per-layer token embeddings, double-wide MLP of the shared layers | parity-tested vs NumPy reference (cross-checked against HF `transformers` 5.27), incl. cached decode |
| **GLM-4.x / DeepSeek-style MoE** | sigmoid routing with selection-only correction bias, `routed_scaling_factor`, shared experts, dense-first layers, q/k/v biases | parity-tested vs NumPy reference |
| **MLA: GLM-4.7-Flash, GLM-5.x, DeepSeek-V2/V3, Kimi K2/K3** | multi-head latent attention: compressed latent KV cache (576 values/token at GLM-5 geometry vs 16384 expanded), absorbed-form attention (exact by associativity), interleaved RoPE, YaRN mscale, optional q-lora path, group-limited routing (DeepSeek-V3/GLM-5 `n_group`/`topk_group`) | parity-tested vs expanded-form reference; DeepSeek-V2-Lite 15.7B real-checkpoint smoke test (converts to 4.77 GiB `.trit`, generates at 10.8 tok/s on a 6-core CPU) |
| **DSA: GLM-5.x, DeepSeek-V3.2** | sparse attention indexer over MLA: lightning-indexer scoring (per-query causal ReLU dot products), per-query top-k selection, indexed attention; shared-indexer threading of GLM-5.2/5.3 (layers without indexer weights reuse the preceding full layer's selection) | parity-tested vs NumPy reference incl. cached decode, fixture reproduces the exact GLM-5.2 shared layout |
| **BitNet b1.58** (2B4T, bitnet_b1_58-large, Falcon-E, Falcon3 and Llama3-8B 1.58-bit) | one ternary scale per matrix, int8 activations with one scale per token; in the BitNet models an RMSNorm before the attention output projection and one before the down projection (sub-norms); squared ReLU in 2B4T; official packed checkpoints ([Packed 1.58-bit checkpoints](conversion.md#packed-158-bit-checkpoints)) | parity-tested vs NumPy reference, incl. cached decode, packed and GGUF files; the real checkpoints: [Ternary models](models.md#bitnet-b158) |
| **Qwen3 / Qwen3-MoE / Maple** | GQA, qk-norm, softmax routing, sliding-window and NoPE layers | base support |
| **Qwen3.5/3.6 (Gated DeltaNet)** | linear attention + hybrid layers, MLX packs, Hadamard-rotated weights, text models from GGUF (`qwen35`) | base support |
| **Kimi Linear** (48B-A3B) | Kimi Delta Attention: delta-rule linear attention with one decay rate per key channel, low-rank decay and output gates, short convolutions, a fixed-size recurrent state; interleaved with MLA layers without positional encoding; DeepSeek-style MoE | parity-tested vs NumPy port of `modeling_kimi.py` and the FLA KDA kernels (incl. cached decode, rewound speculation and a restored prompt cache), HF and GGUF (`kimi-linear`) import |
| **GLM-5.3-Flash** (320B-A18B) | KDA layers with a decay bounded below, between MLA layers without positional encoding; a DSA indexer that scores groups of four tokens under one pooled key; four hyper-connected residual streams (mHC, Sinkhorn-normalised mixing); a clamped SwiGLU; 288 experts per layer. Not a ternary model: experts run in the codebook types of the GGUF file, other matrices in 8 bits | parity-tested vs the model code of transformers (incl. cached decode, rewound speculation and a restored prompt cache), HF and split GGUF (`glm5-next`) import |
| **Qwen4 MoE** (35B-A3B) | Gated DeltaNet layers between attention over the best groups of four tokens that a per-layer indexer scores (QSA); four residual streams read through low-rank gates, the only norms of a layer; hashed bigram and trigram embeddings, whose table is read from the file row by row and never loaded; 256 experts and a gated shared one. Not a ternary model: matrices run as for GLM-5.3-Flash | text models from GGUF (`qwen4exp`), parity-tested vs the model code of transformers (incl. cached decode, rewound speculation and a restored prompt cache); its multi-token prediction head guesses for `--mtp`; no `.trit` export or vision tower |

How the cache handles these layouts (per-layer geometry, MLA latents, KV sharing):
[Attention and the KV cache](../ARCHITECTURE.md#attention-and-the-kv-cache).

## Mixture of experts

Mixture-of-experts layers (a router and top-k SwiGLU experts) are inference only. Supported
routing: softmax, sigmoid with the aux-loss-free correction bias (DeepSeek/GLM), routed
scaling, shared experts, dense-first layers and group-limited routing. How experts are
computed, and a ternary MoE worth running:
[Maple-Preview](models.md#mixture-of-experts-maple-preview-qwen3-moe).

## FP8 checkpoints

FP8 checkpoints (`F8_E4M3` weights with blockwise inverse scales — the GLM-5.x-FP8
and GLM-5.3 layout) import transparently: codes are dequantised to f32 at load and
feed the same quantisation pipeline, verified byte-for-byte against real GLM-5.3
checkpoint shards. Other FP8 formats and MXFP4 are not supported.

## Current limitations

Models with sub-norms combine neither with expert layers nor with MLA or linear attention. An
activation function other than SiLU, squared ReLU and the tanh approximation of GELU is an
error that names it.

Gemma 4 26B-A4B (a dense MLP plus routed experts in every layer) and Gemma 4 GGUF files
are not supported; loading them fails with a clear error. Gemma 4 runs text-only. Kimi
Linear is verified on a tiny fixture, not yet on the real 48B checkpoint; its KDA layers
run the exact token-by-token recurrence (no chunked prefill kernel). Its router adds the
correction bias for expert selection only, as DeepSeek-V3, vLLM and llama.cpp do (the HF
remote code also adds it to the routing weights).
