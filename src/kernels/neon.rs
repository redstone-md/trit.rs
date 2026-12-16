//! AArch64 NEON kernels (Raspberry Pi 4/5, Apple silicon, Graviton, ...).
//!
//! Baseline AArch64 always has NEON and half-precision conversion, so the
//! 16-bit kernels and the int8 ternary kernel need no runtime detection. The
//! `sdot` instruction (ARMv8.2 dot product, e.g. Cortex-A76 in the Pi 5) is
//! detected at runtime and roughly halves the instruction count of the
//! ternary kernel. Instructions whose intrinsics are not yet stable in Rust
//! (`sdot`, `fcvtl`) are emitted with inline assembly. The `Planar2` tile
//! kernels of [`super::planar2`] come in an `sdot` and a baseline variant.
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

use super::planar2::{Partial, ScaledToken};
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

/// Codes (`w + 1`, 0..=2) of 16 bytes of a `Planar2` block: byte `j` of a
/// block holds weights `j`, `j + 32`, `j + 64` and `j + 96`, so vector `k`
/// holds 16 consecutive weights of group `k`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn unpack(p: uint8x16_t) -> [int8x16_t; 4] {
    let mask = vdupq_n_u8(0b11);
    [
        vreinterpretq_s8_u8(vandq_u8(p, mask)),
        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(p), mask)),
        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(p), mask)),
        vreinterpretq_s8_u8(vshrq_n_u8::<6>(p)),
    ]
}

/// Which of the two accumulators of a tile token half `half` of a block goes
/// to: tiles of fewer than four tokens spread every sum over two, so that
/// enough independent chains are in flight.
const fn part<const T: usize>(half: usize) -> usize {
    if T < 4 {
        half
    } else {
        0
    }
}

/// Add `Σ code · x` of the block at `$bytes` to the lanes of `$acc`
/// (`[[int32x4_t; 2]; T]`) for every token (`$x[t]` points at the token's block), with
/// `sdot`. A macro rather than a function: it must be inlined into the
/// `target_feature` tile kernels, which `#[inline]` alone does not guarantee.
macro_rules! block_dot {
    ($bytes:expr, $x:expr, $acc:expr) => {
        block_dot!(@half 0, $bytes, $x, $acc);
        block_dot!(@half 1, $bytes, $x, $acc);
    };
    (@half $half:literal, $bytes:expr, $x:expr, $acc:expr) => {
        let codes = unpack(vld1q_u8($bytes.add(16 * $half)));
        for (k, &c) in codes.iter().enumerate() {
            for (a, &x) in $acc.iter_mut().zip($x) {
                let p = &mut a[part::<T>($half)];
                *p = sdot(*p, c, vld1q_s8(x.add(k * PLANAR_BLOCK_BYTES + 16 * $half)));
            }
        }
    };
}

/// `i16` accumulator of a token that the low (`hi = 0`) or high half of the
/// `smlal` products of block half `half` go to in [`block_mull`]. A single
/// token spreads them over four chains. With several tokens every token keeps
/// one: the multiply-accumulate forwarding of the Cortex-A72 still issues one
/// `smlal` per cycle, and tiles spill fewer accumulators (llvm-mca, built
/// for the Cortex-A72: 17.2–17.5 instead of 18.3–21.4 cycles per block and
/// token in [`mull::scaled`] tiles of two to four tokens). A build for generic
/// AArch64 schedules the loads differently and spills more (22.5–27.4).
const fn chain<const T: usize>(half: usize, hi: usize) -> usize {
    if T == 1 {
        2 * half + hi
    } else {
        0
    }
}

/// [`block_dot`] for baseline NEON: `smlal` into `i16` lanes (codes ≤ 2 and
/// |x| ≤ 128, so the sixteen products per lane stay below 2¹³), widened once
/// per block with `sadalp`.
macro_rules! block_mull {
    ($bytes:expr, $x:expr, $acc:expr) => {
        let mut wide = [[vdupq_n_s16(0); 4]; T];
        block_mull!(@half 0, $bytes, $x, wide);
        block_mull!(@half 1, $bytes, $x, wide);
        for (a, w) in $acc.iter_mut().zip(&wide) {
            if T == 1 {
                a[0] = vpadalq_s16(vpadalq_s16(a[0], w[0]), w[1]);
                a[1] = vpadalq_s16(vpadalq_s16(a[1], w[2]), w[3]);
            } else {
                a[0] = vpadalq_s16(a[0], w[0]);
            }
        }
    };
    (@half $half:literal, $bytes:expr, $x:expr, $wide:expr) => {
        let codes = unpack(vld1q_u8($bytes.add(16 * $half)));
        let (lo, hi) = (chain::<T>($half, 0), chain::<T>($half, 1));
        for (k, &c) in codes.iter().enumerate() {
            for (w, &x) in $wide.iter_mut().zip($x) {
                let xv = vld1q_s8(x.add(k * PLANAR_BLOCK_BYTES + 16 * $half));
                w[lo] = vmlal_s8(w[lo], vget_low_s8(c), vget_low_s8(xv));
                w[hi] = vmlal_high_s8(w[hi], c, xv);
            }
        }
    };
}

/// Tile kernels of [`crate::kernels::planar2`] for one way (`$block`) of
/// accumulating a block.
macro_rules! planar2_tiles {
    ($module:ident, $features:literal, $block:ident) => {
        pub mod $module {
            use super::*;

            /// Blocks sharing one vector of scales.
            const GROUP: usize = 4;

            /// `Σ code · x` over the row for every token.
            #[target_feature(enable = $features)]
            pub unsafe fn sums<const T: usize>(row: &[u8], x: &[&[i8]; T]) -> [i32; T] {
                let mut ptrs = x.map(|x| x.as_ptr());
                let mut acc = [[vdupq_n_s32(0); 2]; T];
                for bytes in row.as_chunks::<PLANAR_BLOCK_BYTES>().0 {
                    $block!(bytes.as_ptr(), &ptrs, acc);
                    for p in &mut ptrs {
                        *p = p.add(PLANAR_BLOCK);
                    }
                }
                let mut out = [0; T];
                for (o, a) in out.iter_mut().zip(&acc) {
                    *o = vaddvq_s32(vaddq_s32(a[0], a[1]));
                }
                out
            }

            /// Add `Σ_b s_w(b) · (s_x(t, b) · Σ_{i ∈ b} code · x − o(t, b))` to the
            /// first four lanes of the partial sum of every token. Pairwise adds
            /// gather the sums of four blocks into one vector, so a group costs
            /// one convert and one multiply-add per token.
            #[target_feature(enable = $features)]
            pub unsafe fn scaled<const T: usize>(row: &[u8], w_scales: &[f32], x: &[ScaledToken; T], partials: &mut [Partial; T]) {
                let blocks = row.len() / PLANAR_BLOCK_BYTES;
                let mut ptrs = x.map(|t| t.x.as_ptr());
                let mut total: [float32x4_t; T] = std::array::from_fn(|t| vld1q_f32(partials[t].as_ptr()));
                // Lanes of `Σ code · x` of block `first + $i` for every token
                // (zero past `first + $n`).
                macro_rules! block {
                    ($first:expr, $i:expr, $n:expr) => {{
                        let mut acc = [[vdupq_n_s32(0); 2]; T];
                        if $i < $n {
                            $block!(row.as_ptr().add(($first + $i) * PLANAR_BLOCK_BYTES), &ptrs, acc);
                            for p in &mut ptrs {
                                *p = p.add(PLANAR_BLOCK);
                            }
                        }
                        acc
                    }};
                }
                // Blocks `first..first + $n` (`$n` ≤ GROUP), each pair folded with
                // `addp` as soon as it is done.
                macro_rules! group {
                    ($first:expr, $n:expr) => {
                        let (a, b) = (block!($first, 0, $n), block!($first, 1, $n));
                        let low: [int32x4_t; T] = std::array::from_fn(|t| vpaddq_s32(vaddq_s32(a[t][0], a[t][1]), vaddq_s32(b[t][0], b[t][1])));
                        let (a, b) = (block!($first, 2, $n), block!($first, 3, $n));
                        let sw = vld1q_f32(w_scales.as_ptr().add($first));
                        for (t, (y, s)) in total.iter_mut().zip(x).enumerate() {
                            let high = vpaddq_s32(vaddq_s32(a[t][0], a[t][1]), vaddq_s32(b[t][0], b[t][1]));
                            let block_sums = vcvtq_f32_s32(vpaddq_s32(low[t], high));
                            let combined = vmulq_f32(sw, vld1q_f32(s.scales.as_ptr().add($first)));
                            *y = vfmsq_f32(vfmaq_f32(*y, block_sums, combined), sw, vld1q_f32(s.offsets.as_ptr().add($first)));
                        }
                    };
                }
                let full = blocks / GROUP * GROUP;
                for first in (0..full).step_by(GROUP) {
                    group!(first, GROUP);
                }
                if full < blocks {
                    group!(full, blocks - full);
                }
                for (p, y) in partials.iter_mut().zip(total) {
                    vst1q_f32(p.as_mut_ptr(), y);
                }
            }
        }
    };
}

planar2_tiles!(dotprod, "neon,dotprod", block_dot);
planar2_tiles!(mull, "neon", block_mull);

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

/// `y[i] += a · w[i]` (`ACC`) or `y[i] = a · w[i]` over whole groups of
/// eight; returns the elements consumed.
#[target_feature(enable = "neon")]
pub unsafe fn half_axpy<const ACC: bool>(a: f32, w: &[u8], y: &mut [f32], bf16: bool) -> usize {
    let n = y.len() / 8 * 8;
    let va = vdupq_n_f32(a);
    for i in (0..n).step_by(8) {
        let h = load8(w.as_ptr(), i, bf16);
        let p = y.as_mut_ptr().add(i);
        if ACC {
            vst1q_f32(p, vfmaq_f32(vld1q_f32(p), va, h[0]));
            vst1q_f32(p.add(4), vfmaq_f32(vld1q_f32(p.add(4)), va, h[1]));
        } else {
            vst1q_f32(p, vmulq_f32(va, h[0]));
            vst1q_f32(p.add(4), vmulq_f32(va, h[1]));
        }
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
