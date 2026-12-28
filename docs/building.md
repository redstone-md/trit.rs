# Building

*[Русская версия](ru/building.md) · [README](../README.md)*

trit is one Rust crate whose default build depends on Rust crates only: no BLAS, no C
sources, no GPU SDK. This page covers the release build, the optional GPU feature, how the
SIMD kernels are chosen at runtime, cross-building for a Raspberry Pi and testing the ARM
kernels on an x86 machine.

## Release build

```bash
cargo build --release
```

Binary: `target/release/trit` (the package is named `tritlm`; the binary and the library
are called `trit`). Tests: `cargo test`. Requires Rust 1.91 or newer.

## Prebuilt binaries

`scripts/install.sh` installs the binary of the latest GitHub release, or builds one from
source when there is none for the system ([Free compute](free-compute.md#install)). The
releases come from [`.github/workflows/release.yml`](../.github/workflows/release.yml): pushing
a tag `vX.Y.Z` equal to the version in `Cargo.toml` builds x86-64 and AArch64 Linux,
x86-64 and Apple silicon macOS and x86-64 Windows archives and publishes them with a
`SHA256SUMS` file. Run by hand, the workflow only builds them unless its `publish` input is
set, and it never adds binaries to a release whose tag is on another commit.

The Linux binaries are linked against glibc 2.28 with
[cargo-zigbuild](https://github.com/rust-cross/cargo-zigbuild), so that they run on Debian 10,
Ubuntu 18.10, RHEL 8 and newer. On the 4-vCPU benchmark VM such a build prefilled and decoded
Ternary-Bonsai-1.7B as fast as one linked against the machine's glibc, with the same greedy
output; a static musl build decoded at half the speed, so none is published. The same build
by hand:

```bash
pip install ziglang cargo-zigbuild
cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.28   # or aarch64-unknown-linux-gnu.2.28
```

## SIMD kernels

SIMD kernels are picked at runtime: AVX2+FMA(+F16C) on x86-64 (the ternary int8 kernel uses
AVX-VNNI `vpdpbusd` when available: Alder Lake, Sapphire Rapids, Zen 5; and AVX-512 VNNI,
two weight rows per register: Cascade Lake, Ice Lake, Sapphire Rapids, Zen 4 and later; the
tiled f32 GEMM and the attention over a prompt use AVX-512F when available), NEON on AArch64
(Raspberry Pi 4/5, Apple silicon, Graviton), using ARMv8.2 `sdot` where present (the
Cortex-A76 of the Pi 5). `trit bench` prints the selected ISA; `TRIT_ISA` (`scalar`, `avx2`,
`avxvnni`, `avx512vnni`, `neon`, `neondot`) forces a simpler available one for the ternary
and q8 weight kernels — e.g. to compare them. It covers the integer kernels of both and the
ternary kernel over f32 activations (with `scalar` or on ARM that one decodes each row to
f32 first). The x86 ISAs but `scalar` give the same results bit for bit. The input gradient
through ternary weights in LoRA training follows it only for `scalar` (portable micro-kernel
and panel decoding). All other kernels (f16/bf16, dense and tiled f32, attention, the q8 dot
over f32 activations) ignore it.

How the kernels work: [How it works](how-it-works.md) and
[ARCHITECTURE.md](../ARCHITECTURE.md#packed-ternary-layout-planar2).

## GPU (optional)

Optional GPU support (Vulkan/Metal/DX12 through wgpu), see [GPU](gpu.md):

```bash
cargo build --release --features gpu
```

`gpu` is the crate's only feature; without it the build has no GPU code and no GPU
dependencies at all.

## Raspberry Pi and other AArch64 boards

Cross-building for Raspberry Pi (64-bit OS) from an x86 machine:

```bash
rustup target add aarch64-unknown-linux-gnu
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc cargo build --release --target aarch64-unknown-linux-gnu
```

Binary: `target/aarch64-unknown-linux-gnu/release/trit`. On the Pi itself
`cargo build --release` is enough; for a Pi 4 build with `RUSTFLAGS="-C target-cpu=native"`
(or `cortex-a72` when cross-building), so that the prompt kernel does not spill its
accumulators to the stack, see [the kernel on Cortex-A72](raspberry-pi.md#the-kernel-on-cortex-a72).

## Testing the NEON kernels on x86

The NEON kernels can be tested on an x86 machine under QEMU user-mode emulation (`apt install
gcc-aarch64-linux-gnu qemu-user`): `QEMU_CPU=max` has `sdot`, `QEMU_CPU=cortex-a72` (Pi 4) only
baseline NEON. CI runs all tests on a native ARM machine with `sdot`, there with debug assertions
and integer overflow checks, and only the kernel tests (`--lib kernels`) under QEMU, as a Cortex-A72.

```bash
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER=qemu-aarch64
export QEMU_LD_PREFIX=/usr/aarch64-linux-gnu  # also for processes the tests start
QEMU_CPU=max cargo test --target aarch64-unknown-linux-gnu --lib --tests
```
