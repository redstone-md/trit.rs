//! Ternary quantisation primitives (BitNet b1.58 absmean scheme).
//!
//! This module is the single source of truth for how real-valued weights map to
//! `{-1, 0, +1}` and how activations map to int8. Training (straight-through
//! fake-quantisation) and inference (packed kernels) both call into it, which
//! guarantees that a model behaves identically before and after packing.

mod packed;

pub use packed::{PackedTernary, CODE_NEG, CODE_POS, CODE_ZERO};

use rayon::prelude::*;

/// Smallest admissible absmean scale; keeps all-zero tensors well defined and
/// prevents denormal scales from slowing down kernels.
pub const SCALE_EPS: f32 = 1e-6;

/// Largest int8 magnitude used for activations (symmetric, so `-128` is never produced).
pub const ACT_QMAX: f32 = 127.0;

const PAR_LEN: usize = 1 << 16;

/// A single ternary value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i8)]
pub enum Ternary {
    Neg = -1,
    Zero = 0,
    Pos = 1,
}

impl Ternary {
    pub fn from_i8(v: i8) -> Option<Self> {
        match v {
            -1 => Some(Self::Neg),
            0 => Some(Self::Zero),
            1 => Some(Self::Pos),
            _ => None,
        }
    }

    pub fn to_i8(self) -> i8 {
        self as i8
    }

    /// `RoundClip(w / scale, -1, 1)`.
    #[inline]
    pub fn quantize(w: f32, scale: f32) -> Self {
        let q = (w / scale).round();
        if q >= 1.0 {
            Self::Pos
        } else if q <= -1.0 {
            Self::Neg
        } else {
            Self::Zero
        }
    }

    /// One-hot 3-bit code: `001 = -1`, `010 = 0`, `100 = +1`.
    #[inline]
    pub const fn code(self) -> u8 {
        match self {
            Self::Neg => CODE_NEG,
            Self::Zero => CODE_ZERO,
            Self::Pos => CODE_POS,
        }
    }

    #[inline]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            CODE_NEG => Some(Self::Neg),
            CODE_ZERO => Some(Self::Zero),
            CODE_POS => Some(Self::Pos),
            _ => None,
        }
    }
}

/// `mean(|w|)` clamped to [`SCALE_EPS`].
pub fn absmean_scale(w: &[f32]) -> f32 {
    if w.is_empty() {
        return 1.0;
    }
    let sum: f32 = if w.len() >= PAR_LEN {
        w.par_chunks(4096).map(|c| c.iter().map(|x| x.abs()).sum::<f32>()).sum()
    } else {
        w.iter().map(|x| x.abs()).sum()
    };
    (sum / w.len() as f32).max(SCALE_EPS)
}

/// Quantise weights to ternary values with a shared absmean scale.
pub fn quantize_absmean(w: &[f32]) -> (Vec<i8>, f32) {
    let scale = absmean_scale(w);
    let q = w.iter().map(|&x| Ternary::quantize(x, scale).to_i8()).collect();
    (q, scale)
}

/// Fake-quantised weights: `RoundClip(w / s, -1, 1) * s`.
pub fn fake_quantize_absmean(w: &[f32]) -> (Vec<f32>, f32) {
    let scale = absmean_scale(w);
    let map = |&x: &f32| Ternary::quantize(x, scale).to_i8() as f32 * scale;
    let out = if w.len() >= PAR_LEN { w.par_iter().map(map).collect() } else { w.iter().map(map).collect() };
    (out, scale)
}

/// Symmetric per-row absmax int8 quantisation. Returns the dequantisation scale
/// (`x ≈ q * scale`).
#[inline]
pub fn quantize_row_i8(x: &[f32], out: &mut [i8]) -> f32 {
    let absmax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if absmax == 0.0 {
        out.fill(0);
        return 0.0;
    }
    let inv = ACT_QMAX / absmax;
    for (o, &v) in out.iter_mut().zip(x) {
        *o = (v * inv).round().clamp(-ACT_QMAX, ACT_QMAX) as i8;
    }
    absmax / ACT_QMAX
}

/// Fake-quantise a row to int8 precision in place (`round(x * 127 / absmax) * absmax / 127`).
#[inline]
pub fn fake_quantize_row_i8(x: &[f32], out: &mut [f32]) {
    let absmax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if absmax == 0.0 {
        out.fill(0.0);
        return;
    }
    let inv = ACT_QMAX / absmax;
    let scale = absmax / ACT_QMAX;
    for (o, &v) in out.iter_mut().zip(x) {
        *o = (v * inv).round().clamp(-ACT_QMAX, ACT_QMAX) * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ternary_conversions() {
        for t in [Ternary::Neg, Ternary::Zero, Ternary::Pos] {
            assert_eq!(Ternary::from_i8(t.to_i8()), Some(t));
            assert_eq!(Ternary::from_code(t.code()), Some(t));
        }
        assert_eq!(Ternary::from_i8(2), None);
        assert_eq!(Ternary::from_code(0b011), None);
    }

    #[test]
    fn absmean_quantisation() {
        let w = [2.0, -2.0, 0.5, -0.5, 0.0, 1.0];
        let (q, s) = quantize_absmean(&w);
        assert!((s - 1.0).abs() < 1e-6);
        assert_eq!(q, vec![1, -1, 1, -1, 0, 1]);
        let (fq, _) = fake_quantize_absmean(&w);
        assert_eq!(fq, vec![1.0, -1.0, 1.0, -1.0, 0.0, 1.0]);
    }

    #[test]
    fn zero_weights_are_stable() {
        let (q, s) = quantize_absmean(&[0.0; 8]);
        assert_eq!(s, SCALE_EPS);
        assert!(q.iter().all(|&v| v == 0));
    }

    #[test]
    fn int8_row_quantisation_matches_fake_quant() {
        let x = [0.3f32, -1.7, 0.05, 2.2];
        let mut q = [0i8; 4];
        let s = quantize_row_i8(&x, &mut q);
        let mut f = [0f32; 4];
        fake_quantize_row_i8(&x, &mut f);
        for i in 0..4 {
            assert!((q[i] as f32 * s - f[i]).abs() < 1e-6);
        }
        assert_eq!(q[3], 127);
    }
}
