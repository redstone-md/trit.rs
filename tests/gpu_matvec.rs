//! GPU W2A8 matvec correctness against the CPU kernels, on any adapter
//! `wgpu` finds — including the software Vulkan rasteriser (llvmpipe), so
//! the test needs no GPU hardware. Skipped silently without an adapter or
//! without the `gpu` feature.

#![cfg(feature = "gpu")]

use trit::gpu::Gpu;
use trit::kernels::ternary::{self, QuantizedRows};
use trit::quant::{ActQuant, PackedTernary, TernaryLayout};

/// Reference rows of a random matrix, both ways: the CPU i8 kernel and the
/// GPU shader must agree bit-closely (integer arithmetic is exact; the only
/// float ops are the per-block scale multiply-adds, ordered differently in
/// the reduction tree, so a small epsilon is expected).
fn check(rows: usize, cols: usize, seed: u64) {
    let Some(gpu) = Gpu::try_new() else {
        eprintln!("no GPU adapter, skipping");
        return;
    };
    // deterministic pseudo-random weights in [-1, 1]
    let mut state = seed;
    let mut rnd = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as f32 / (1u32 << 31) as f32 - 1.0
    };
    let weights: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
    let packed = PackedTernary::quantize_grouped(&weights, rows, cols, TernaryLayout::COMPUTE).expect("quantizes");

    // activations: quantize through the production path
    let x: Vec<f32> = (0..cols).map(|_| rnd()).collect();
    let q = QuantizedRows::quantize_with(&x, cols, ActQuant::Block);

    // CPU oracle
    let mut cpu_out = vec![0.0f32; rows];
    ternary::matmul_i8(&q, &packed, &mut cpu_out);

    // GPU
    let cols_padded = packed.blocks() * 128;
    let scales: &[u8] = packed.block_scales().expect("grouped scales");
    let matrix = gpu.upload(packed.bytes(), scales, rows, cols_padded);
    let gpu_out = gpu.matvec(&matrix, q.padded_row(0), q.scales_of(0), q.offsets_of(0)).expect("matvec dispatches");

    assert_eq!(gpu_out.len(), cpu_out.len());
    let max = gpu_out.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let magnitude = cpu_out.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1.0);
    assert!(
        max < 1e-3 * magnitude,
        "max difference {max} (magnitude {magnitude})\ncpu  {:?}\ngpu  {:?}",
        &cpu_out[..4.min(rows)],
        &gpu_out[..4.min(rows)]
    );
}

#[test]
fn gpu_matvec_small() {
    check(8, 256, 42);
}

#[test]
fn gpu_matvec_wide() {
    check(3, 4096, 1337);
}

#[test]
fn gpu_matvec_many_rows() {
    check(96, 1024, 7);
}
