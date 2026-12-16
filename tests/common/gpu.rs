//! Operands and the shared adapter of the GPU tests.

use std::io::Write;
use std::sync::{Arc, OnceLock};

use trit::dtype::{Half, HALF_BYTES};
use trit::gpu::Gpu;
use trit::kernels::ternary::{self, QuantizedRows};
use trit::quant::{ActQuant, PackedTernary, TernaryLayout};
use trit::storage::ByteStorage;
use trit::testing::randn_vec;

/// The test adapter — any, software rasterisers included — or `None` when
/// the machine has none. Which one it is, or that the GPU tests are skipped,
/// is written to the process's stderr once: libtest captures `eprintln!` of
/// passing tests, and a silently skipped GPU test looks like a passing one.
/// With `TRIT_REQUIRE_GPU` set, a missing adapter fails the tests instead.
pub fn gpu() -> Option<Arc<Gpu>> {
    static GPU: OnceLock<Option<Arc<Gpu>>> = OnceLock::new();
    GPU.get_or_init(|| {
        let gpu = Gpu::try_new();
        let note = match &gpu {
            Some(gpu) => format!("GPU tests run on {}", gpu.describe()),
            None if std::env::var_os("TRIT_REQUIRE_GPU").is_some() => panic!("TRIT_REQUIRE_GPU is set but wgpu finds no adapter"),
            None => "no GPU adapter: GPU tests SKIPPED (a software Vulkan driver such as lavapipe is enough to run them)".into(),
        };
        writeln!(std::io::stderr(), "note: {note}").ok();
        gpu
    })
    .clone()
}

/// A `[rows, cols]` ternary matrix: per-tensor scaled (absmean), or with
/// `f16` block scales and a tensor scale on top.
pub fn matrix(rows: usize, cols: usize, block_scales: bool, seed: u64) -> PackedTernary {
    let levels: Vec<i8> = randn_vec(rows * cols, seed).iter().map(|&v| (v * 1.5).round().clamp(-1.0, 1.0) as i8).collect();
    let w = PackedTernary::from_ternary(&levels, rows, cols, 0.75, TernaryLayout::Planar2).expect("ternary levels");
    if !block_scales {
        return w;
    }
    let scales: Vec<f32> = randn_vec(rows * w.blocks(), seed + 1).iter().map(|v| 0.25 + v.abs()).collect();
    let mut bytes = vec![0u8; scales.len() * HALF_BYTES];
    Half::F16.encode_into(&scales, &mut bytes);
    w.with_block_scales(ByteStorage::owned(bytes)).expect("one scale per block")
}

/// `tokens` activation rows of width `cols` with a few outliers.
pub fn inputs(tokens: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut x = randn_vec(tokens * cols, seed);
    x.iter_mut().step_by(97).for_each(|v| *v *= 20.0);
    x
}

/// [`inputs`] quantised.
pub fn activations(tokens: usize, cols: usize, mode: ActQuant, seed: u64) -> QuantizedRows {
    QuantizedRows::quantize_with(&inputs(tokens, cols, seed), cols, mode)
}

/// The CPU kernels' `x · wᵀ`.
pub fn cpu(x: &QuantizedRows, w: &PackedTernary) -> Vec<f32> {
    let mut y = vec![0.0; x.tokens() * w.rows()];
    ternary::matmul_i8(x, w, &mut y);
    y
}

/// Whether the CPU kernels scale `x · wᵀ` once per output (one activation
/// scale per token, no weight block scales): integer row sums, so the GPU
/// must match them exactly.
pub fn integer(x: &QuantizedRows, w: &PackedTernary) -> bool {
    x.mode() == ActQuant::Token && w.block_scales().is_none()
}

/// Tolerance of block-scaled outputs, relative to the largest output: the
/// GPU adds the same `f32` block terms as the CPU, in another order.
pub const TOLERANCE: f32 = 1e-5;

/// Assert that `gpu` equals `cpu` (exactly for [`integer`] products, else
/// within [`TOLERANCE`] of the largest output magnitude).
#[track_caller]
pub fn assert_matches(gpu: &[f32], cpu: &[f32], exact: bool, what: &str) {
    assert_eq!(gpu.len(), cpu.len(), "{what}: output length");
    if exact {
        assert!(gpu == cpu, "{what}: integer products must match the CPU exactly");
        return;
    }
    let magnitude = cpu.iter().fold(1f32, |m, v| m.max(v.abs()));
    let (i, diff) =
        gpu.iter().zip(cpu).map(|(a, b)| (a - b).abs()).enumerate().fold((0, 0f32), |m, (i, d)| if d > m.1 { (i, d) } else { m });
    assert!(
        diff <= TOLERANCE * magnitude,
        "{what}: output {i} differs by {diff} (largest output {magnitude}): gpu {} cpu {}",
        gpu[i],
        cpu[i]
    );
}
