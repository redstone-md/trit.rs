//! Matrix kernels for packed ternary weights.
//!
//! A ternary dot product needs no multiplications: every weight either adds,
//! subtracts or skips an activation. With int8 activations the AVX2 path uses
//! `vpsignb` (`x · sign(w)`), which is exactly a ternary multiply, followed by
//! `vpmaddubsw`/`vpmaddwd` horizontal accumulation into `i32` lanes.
//!
//! With the 2-bit [`TernaryLayout::Planar2`] layout the int8 kernel works on
//! the packed bytes directly: a 32-byte load holds 128 weights, four
//! shift-and-mask steps turn it into four vectors of 32 consecutive codes
//! `w + 1 ∈ {0, 1, 2}`, and `vpmaddubsw` (or `sdot` on ARM) multiplies them
//! with the activations. `Σ (w + 1)·x − Σ x` then gives the ternary dot
//! product without any decode buffer, so the kernel streams weights at memory
//! bandwidth (as in bitnet.cpp's I2_S). Several tokens share every unpacked
//! block (see [`super::planar2`]). Other paths decode a row once (256-entry
//! tables) and reuse it for every token in the batch.

mod backward;
mod int8;
mod quantized;
#[cfg(test)]
mod tests;
mod tiles;
#[cfg(target_arch = "x86_64")]
mod x86;

use std::sync::OnceLock;

#[cfg(target_arch = "aarch64")]
use super::neon;
use super::par::for_each_output;
use super::vector::dot;
use crate::quant::{PackedTernary, TernaryLayout};
pub use int8::{matmul_i8, matmul_i8_grouped, matmul_i8_many, matmul_i8_routed};
pub use quantized::{QuantizedRows, RowOperands};
#[cfg(target_arch = "x86_64")]
use x86::{dot_i8_avx2, dot_planar2_f32_avx2};

/// Which implementation the ternary dot products dispatch to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    /// AVX2 with FMA (every AVX2 CPU since Haswell / Zen).
    #[cfg(target_arch = "x86_64")]
    Avx2,
    /// AVX2 with the AVX-VNNI `vpdpbusd` dot product (Alder Lake, Sapphire
    /// Rapids, Zen 5 and later).
    #[cfg(target_arch = "x86_64")]
    AvxVnni,
    /// AVX2 with the 512-bit `vpdpbusd` of AVX-512 VNNI: two rows per register
    /// (Cascade Lake, Ice Lake, Sapphire Rapids, Zen 4 and later).
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    /// Baseline AArch64 NEON (e.g. Cortex-A72 in the Raspberry Pi 4).
    #[cfg(target_arch = "aarch64")]
    Neon,
    /// NEON with the ARMv8.2 `sdot` dot product (e.g. Cortex-A76 in the Pi 5).
    #[cfg(target_arch = "aarch64")]
    NeonDot,
}

/// Best instruction set available on this CPU (detected once), or the one
/// named by the `TRIT_ISA` environment variable (e.g. `avx2`, `neon`), to
/// compare implementations.
pub fn isa() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        let best = *detected().last().expect("scalar is always available");
        let Ok(name) = std::env::var("TRIT_ISA") else { return best };
        detected().iter().copied().find(|isa| format!("{isa:?}").eq_ignore_ascii_case(&name)).unwrap_or_else(|| {
            eprintln!("warning: TRIT_ISA={name} is not available on this CPU {:?}; using {best:?}", detected());
            best
        })
    })
}

/// [`Isa::available`], detected once.
fn detected() -> &'static [Isa] {
    static ISAS: OnceLock<Vec<Isa>> = OnceLock::new();
    ISAS.get_or_init(Isa::available)
}

impl Isa {
    /// Whether this CPU can run this implementation.
    #[inline]
    pub fn supported(self) -> bool {
        detected().contains(&self)
    }

    /// Every implementation this CPU can run, from the most portable to the best.
    pub fn available() -> Vec<Isa> {
        let mut isas = vec![Isa::Scalar];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            isas.push(Isa::Avx2);
            if std::arch::is_x86_feature_detected!("avxvnni") {
                isas.push(Isa::AvxVnni);
            }
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vnni")
            {
                isas.push(Isa::Avx512Vnni);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            isas.push(Isa::Neon);
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                isas.push(Isa::NeonDot);
            }
        }
        isas
    }

    /// Whether this is AVX2 or an implementation on top of it.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn avx2(self) -> bool {
        matches!(self, Isa::Avx2 | Isa::AvxVnni | Isa::Avx512Vnni)
    }
}

/// `Σ x[i] · w[i]` for int8 activations and ternary weights.
#[inline]
pub fn dot_i8(x: &[i8], w: &[i8]) -> i32 {
    match isa() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: AVX2 support was verified at runtime by `isa()`.
        Isa::Avx2 | Isa::AvxVnni | Isa::Avx512Vnni => unsafe { dot_i8_avx2(x, w) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is part of every AArch64 CPU.
        Isa::Neon | Isa::NeonDot => unsafe { neon::dot_i8(x, w) },
        Isa::Scalar => dot_i8_scalar(x, w),
    }
}

#[inline]
pub fn dot_i8_scalar(x: &[i8], w: &[i8]) -> i32 {
    x.iter().zip(w).map(|(&a, &b)| a as i32 * b as i32).sum()
}

/// `Σ_i x[i] · W[i]` for `f32` activations `x` (exactly the row's `cols`
/// values, not padded) and one `Planar2` row.
#[inline]
pub fn dot_planar2_f32(x: &[f32], row: &[u8]) -> f32 {
    match isa() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: AVX2 and FMA support was verified at runtime by `isa()`.
        Isa::Avx2 | Isa::AvxVnni | Isa::Avx512Vnni => unsafe { dot_planar2_f32_avx2(x, row) },
        #[cfg(target_arch = "aarch64")]
        Isa::Neon | Isa::NeonDot => dot_planar2_f32_scalar(x, row),
        Isa::Scalar => dot_planar2_f32_scalar(x, row),
    }
}

pub fn dot_planar2_f32_scalar(x: &[f32], row: &[u8]) -> f32 {
    planar2_f32_tail(x, row, 0)
}

/// Whether [`dot_planar2_f32`] has a SIMD implementation on this CPU.
fn has_fused_f32() -> bool {
    #[cfg(target_arch = "x86_64")]
    return isa().avx2();
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Scalar `Σ x[i] · W[i]` over columns `from..x.len()` (`from` block-aligned).
fn planar2_f32_tail(x: &[f32], row: &[u8], from: usize) -> f32 {
    (from..x.len())
        .map(|col| {
            let (byte, shift) = TernaryLayout::Planar2.locate(col);
            x[col] * (((row[byte] >> shift) & 0b11) as f32 - 1.0)
        })
        .sum()
}

/// `y[t, j] = scale · Σ_i x[t, i] · W[j, i]` with `f32` activations.
///
/// With AVX2 every token reads each `Planar2` row straight from its 2-bit
/// codes; otherwise each row is decoded once to `f32` and reused for every
/// token. Either way a token's outputs do not depend on the other tokens
/// (speculative decoding relies on a pass over several tokens giving the
/// logits of single-token passes, bit for bit).
pub fn matmul_f32(x: &[f32], tokens: usize, w: &PackedTernary, y: &mut [f32]) {
    let inp = w.cols();
    assert_eq!(x.len(), tokens * inp, "input buffer has wrong size");
    let scale = w.scale();
    // Elsewhere decoding whole rows (block LUT + vectorised dot) is faster.
    if w.layout() == TernaryLayout::Planar2 && w.block_scales().is_none() && has_fused_f32() {
        return for_each_output(
            w.rows(),
            inp,
            tokens,
            y,
            || (),
            |_, j, col| {
                for (t, dst) in col.iter_mut().enumerate() {
                    *dst = scale * dot_planar2_f32(&x[t * inp..(t + 1) * inp], w.row(j));
                }
            },
        );
    }
    for_each_output(
        w.rows(),
        inp,
        tokens,
        y,
        || (vec![0i8; inp], vec![0.0f32; inp]),
        |(levels, row), j, col| {
            w.dequantize_row(j, levels, row);
            for (t, dst) in col.iter_mut().enumerate() {
                *dst = dot(&x[t * inp..(t + 1) * inp], row);
            }
        },
    );
}

/// `dx[t, i] += Σ_j dy[t, j] · W[j, i]` with the scaled weights (the
/// gradient w.r.t. the input of `x · Wᵀ`), on the kernels of [`isa`]: a
/// cache-blocked product decoding `Planar2` codes as it goes, or a
/// row-by-row one for other layouts.
pub fn matmul_transposed_f32(dy: &[f32], tokens: usize, w: &PackedTernary, dx: &mut [f32]) {
    backward::matmul_transposed_with(isa(), dy, tokens, w, dx)
}
