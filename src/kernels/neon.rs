//! AArch64 NEON kernels (Raspberry Pi 4/5, Apple silicon, Graviton, ...).
//!
//! Baseline AArch64 always has NEON and half-precision conversion, so the
//! 16-bit kernels and the int8 ternary kernel need no runtime detection. The
//! `sdot` instruction (ARMv8.2 dot product, e.g. Cortex-A76 in the Pi 5) is
//! detected at runtime and roughly halves the instruction count of the
//! ternary kernel. Instructions whose intrinsics are not yet stable in Rust
//! (`sdot`, `fcvtl`) are emitted with inline assembly.
//!
//! Safety contract of every function here: the CPU must have the features
//! named in its `target_feature` (only `dotprod` needs checking), and the
//! 16-bit operand `w` must hold at least as many elements as `x` / `y`.
//!
//! All loads go through byte pointers (`vld1q_u8` / `vld1q_s8`), so 16-bit
//! data need not be aligned; lanes are little-endian, as on every common
//! AArch64 system.

use std::arch::aarch64::*;
use std::arch::asm;

use crate::quant::{PLANAR_BLOCK, PLANAR_BLOCK_BYTES};

/// `acc += Σ a[4i..4i+4] · b[4i..4i+4]` per `i32` lane (`sdot`).
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut acc = acc;
    asm!("sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b", acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, nostack));
    acc
}

/// `acc += Σ a · b` widened through `i16` (baseline NEON, no `sdot`).
#[inline]
#[target_feature(enable = "neon")]
unsafe fn mull_acc(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    let hi = vmull_high_s8(a, b);
    vpadalq_s16(vpadalq_s16(acc, lo), hi)
}

/// `Σ code · x` over whole `Planar2` blocks: byte `j` of a block holds the
/// codes (`w + 1`, 0..=2) of weights `j`, `j + 32`, `j + 64` and `j + 96`.
macro_rules! planar2_dot {
    ($name:ident, $features:literal, $acc:ident) => {
        #[target_feature(enable = $features)]
        pub unsafe fn $name(x: &[i8], row: &[u8]) -> i32 {
            assert!(x.len() >= row.len() * 4, "activation row must be padded to whole blocks");
            let mask = vdupq_n_u8(0b11);
            let mut acc = [vdupq_n_s32(0); 2];
            for (blk, bytes) in row.chunks_exact(PLANAR_BLOCK_BYTES).enumerate() {
                let packed = [vld1q_u8(bytes.as_ptr()), vld1q_u8(bytes.as_ptr().add(16))];
                let xb = x.as_ptr().add(blk * PLANAR_BLOCK);
                for (half, &p) in packed.iter().enumerate() {
                    let codes =
                        [vandq_u8(p, mask), vandq_u8(vshrq_n_u8::<2>(p), mask), vandq_u8(vshrq_n_u8::<4>(p), mask), vshrq_n_u8::<6>(p)];
                    for (k, &c) in codes.iter().enumerate() {
                        let xv = vld1q_s8(xb.add(k * PLANAR_BLOCK_BYTES + 16 * half));
                        acc[half] = $acc(acc[half], vreinterpretq_s8_u8(c), xv);
                    }
                }
            }
            vaddvq_s32(vaddq_s32(acc[0], acc[1]))
        }
    };
}

planar2_dot!(dot_planar2_dotprod, "neon,dotprod", sdot);
planar2_dot!(dot_planar2, "neon", mull_acc);

/// `Σ_b scales[b] · Σ_{i ∈ b} code · x` over whole `Planar2` blocks.
macro_rules! planar2_dot_scaled {
    ($name:ident, $features:literal, $acc:ident) => {
        #[target_feature(enable = $features)]
        pub unsafe fn $name(x: &[i8], row: &[u8], scales: &[f32]) -> f32 {
            assert!(x.len() >= row.len() * 4, "activation row must be padded to whole blocks");
            let mask = vdupq_n_u8(0b11);
            let mut total = vdupq_n_f32(0.0);
            for (blk, bytes) in row.chunks_exact(PLANAR_BLOCK_BYTES).enumerate() {
                let packed = [vld1q_u8(bytes.as_ptr()), vld1q_u8(bytes.as_ptr().add(16))];
                let xb = x.as_ptr().add(blk * PLANAR_BLOCK);
                let mut acc = [vdupq_n_s32(0); 2];
                for (half, &p) in packed.iter().enumerate() {
                    let codes =
                        [vandq_u8(p, mask), vandq_u8(vshrq_n_u8::<2>(p), mask), vandq_u8(vshrq_n_u8::<4>(p), mask), vshrq_n_u8::<6>(p)];
                    for (k, &c) in codes.iter().enumerate() {
                        let xv = vld1q_s8(xb.add(k * PLANAR_BLOCK_BYTES + 16 * half));
                        acc[half] = $acc(acc[half], vreinterpretq_s8_u8(c), xv);
                    }
                }
                let block = vcvtq_f32_s32(vaddq_s32(acc[0], acc[1]));
                total = vfmaq_n_f32(total, block, *scales.get_unchecked(blk));
            }
            vaddvq_f32(total)
        }
    };
}

planar2_dot_scaled!(dot_planar2_scaled_dotprod, "neon,dotprod", sdot);
planar2_dot_scaled!(dot_planar2_scaled, "neon", mull_acc);

/// `Σ x[i] · w[i]` for int8 activations and decoded ternary weights.
#[target_feature(enable = "neon")]
pub unsafe fn dot_i8(x: &[i8], w: &[i8]) -> i32 {
    let n = x.len().min(w.len());
    let mut acc = vdupq_n_s32(0);
    let mut i = 0;
    while i + 16 <= n {
        acc = mull_acc(acc, vld1q_s8(x.as_ptr().add(i)), vld1q_s8(w.as_ptr().add(i)));
        i += 16;
    }
    vaddvq_s32(acc) + x[i..n].iter().zip(&w[i..n]).map(|(&a, &b)| a as i32 * b as i32).sum::<i32>()
}

/// Eight little-endian 16-bit floats at element `i` of `w`, widened to `f32`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load8(w: *const u8, i: usize, bf16: bool) -> [float32x4_t; 2] {
    let h = vreinterpretq_u16_u8(vld1q_u8(w.add(2 * i)));
    if bf16 {
        [vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h))), vreinterpretq_f32_u32(vshll_high_n_u16::<16>(h))]
    } else {
        let (lo, hi): (float32x4_t, float32x4_t);
        asm!(
            "fcvtl {lo:v}.4s, {h:v}.4h",
            "fcvtl2 {hi:v}.4s, {h:v}.8h",
            lo = out(vreg) lo,
            hi = out(vreg) hi,
            h = in(vreg) h,
            options(pure, nomem, nostack),
        );
        [lo, hi]
    }
}

/// `Σ x[i] · w[i]` over whole groups of eight; returns the sum and the
/// number of elements consumed.
#[target_feature(enable = "neon")]
pub unsafe fn half_dot(x: &[f32], w: &[u8], bf16: bool) -> (f32, usize) {
    let n = x.len() / 8 * 8;
    let mut acc = [vdupq_n_f32(0.0); 4];
    let mut i = 0;
    while i + 16 <= n {
        let (a, b) = (load8(w.as_ptr(), i, bf16), load8(w.as_ptr(), i + 8, bf16));
        acc[0] = vfmaq_f32(acc[0], vld1q_f32(x.as_ptr().add(i)), a[0]);
        acc[1] = vfmaq_f32(acc[1], vld1q_f32(x.as_ptr().add(i + 4)), a[1]);
        acc[2] = vfmaq_f32(acc[2], vld1q_f32(x.as_ptr().add(i + 8)), b[0]);
        acc[3] = vfmaq_f32(acc[3], vld1q_f32(x.as_ptr().add(i + 12)), b[1]);
        i += 16;
    }
    if i < n {
        let a = load8(w.as_ptr(), i, bf16);
        acc[0] = vfmaq_f32(acc[0], vld1q_f32(x.as_ptr().add(i)), a[0]);
        acc[1] = vfmaq_f32(acc[1], vld1q_f32(x.as_ptr().add(i + 4)), a[1]);
    }
    (vaddvq_f32(vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3]))), n)
}

/// `y[i] += a · w[i]` over whole groups of eight; returns the elements consumed.
#[target_feature(enable = "neon")]
pub unsafe fn half_axpy(a: f32, w: &[u8], y: &mut [f32], bf16: bool) -> usize {
    let n = y.len() / 8 * 8;
    let va = vdupq_n_f32(a);
    for i in (0..n).step_by(8) {
        let h = load8(w.as_ptr(), i, bf16);
        let p = y.as_mut_ptr().add(i);
        vst1q_f32(p, vfmaq_f32(vld1q_f32(p), va, h[0]));
        vst1q_f32(p.add(4), vfmaq_f32(vld1q_f32(p.add(4)), va, h[1]));
    }
    n
}

/// `Σ x[i] · w[i]` for int8 `codes` with an `f16` scale per 32 values (Q8 rows).
#[target_feature(enable = "neon")]
pub unsafe fn q8_dot(x: &[f32], codes: &[i8], scales: &[u8]) -> f32 {
    use crate::dtype::Half;
    use crate::quant::Q8_BLOCK;
    let full = x.len() / Q8_BLOCK;
    let mut total = vdupq_n_f32(0.0);
    for b in 0..full {
        let (xb, cb) = (x.as_ptr().add(b * Q8_BLOCK), codes.as_ptr().add(b * Q8_BLOCK));
        let mut acc = vdupq_n_f32(0.0);
        for half in 0..2 {
            let c = vld1q_s8(cb.add(16 * half));
            let (lo, hi) = (vmovl_s8(vget_low_s8(c)), vmovl_high_s8(c));
            for (k, w) in
                [vmovl_s16(vget_low_s16(lo)), vmovl_high_s16(lo), vmovl_s16(vget_low_s16(hi)), vmovl_high_s16(hi)].into_iter().enumerate()
            {
                acc = vfmaq_f32(acc, vld1q_f32(xb.add(16 * half + 4 * k)), vcvtq_f32_s32(w));
            }
        }
        total = vfmaq_n_f32(total, acc, Half::F16.get(scales, b));
    }
    vaddvq_f32(total) + crate::kernels::q8::tail(x, codes, scales, full * Q8_BLOCK)
}
