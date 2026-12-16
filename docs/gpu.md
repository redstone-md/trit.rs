# GPU acceleration (optional)

*[Русская версия](ru/gpu.md) · [README](../README.md)*

Build with `--features gpu` for the portable wgpu backend (Vulkan/Metal/DX12):

```bash
cargo build --release --features gpu
```

The packed ternary projections with int8 activations run on the GPU for any number of
tokens — decode, prefill chunks, speculative verification batches, the token batches of
MoE experts. Packed 2-bit weights are uploaded once per matrix and decoded in shader
registers; each weight block is decoded once per tile of up to 8 tokens and reused for all
of them, as in the CPU tile kernels. Attention, norms, routing and embeddings stay on the
CPU. How the shader works: [ARCHITECTURE.md](../ARCHITECTURE.md#gpu-backend---features-gpu).

* **Which matrices.** Those of at least 2²² weights (1 MiB packed; `TRIT_GPU_MIN_WEIGHTS`
  overrides), at every batch size; smaller ones stay on the CPU, which streams them in
  about the time of one GPU round trip. The threshold is an estimate, not a measurement on
  GPU hardware. It is per matrix, never per batch, so a speculative verification batch runs
  on the same device and through the same per-token arithmetic as single-token decoding
  (bit-identical outputs in the tests).
* **Transfers.** Weights once per matrix. Per call, the int8 activations go up
  (`tokens × cols` bytes and two floats per 128 columns and token) and the outputs come back
  (`tokens × rows` floats), with one submission and one wait for all projections of an input
  (q/k/v, gate/up, the experts of a layer). Buffers are allocated per call.
* **Accuracy.** With per-tensor weight scales and per-token activation scales (BitNet b1.58)
  the row sums are exact integers scaled as on the CPU: identical outputs. With block scales
  the per-block `f32` terms are summed in another order: within `1e-5` of the largest output
  (at most `1.3e-6` seen in the tests).
* **Adapters.** Hardware only by default: software rasterisers (llvmpipe/lavapipe, WARP) run
  the shader correctly but far slower than the CPU kernels. `TRIT_GPU=off` disables the
  backend, `TRIT_GPU=any` admits software adapters (to test the GPU path without a GPU).
  Without an adapter, for matrices beyond the device limits, when the compute pipeline
  cannot be built, or after a device error, products fall back to the CPU kernels.
* **Tests.** `cargo test --features gpu --test gpu_matvec --test gpu_dispatch` compares the GPU
  with the CPU kernels on any adapter, software Vulkan included (`mesa-vulkan-drivers`);
  without one the tests note on stderr that they are skipped (`TRIT_REQUIRE_GPU=1` fails
  them instead).

There are no GPU speed figures yet: the backend has run on lavapipe only, whose speed says
nothing about GPUs. Known costs: every group of projections is a CPU↔GPU round trip (the
rest of a layer runs on the CPU in between), activations are re-read from GPU memory for
every 8 rows rather than staged in workgroup memory, and the `f32`-activation path
(`ActQuant::None`) stays on the CPU. There is no GPU training: the backend runs inference
projections only.
