//! Ternary quantisation primitives (BitNet b1.58 absmean scheme).
//!
//! This module is the single source of truth for how real-valued weights map to
//! `{-1, 0, +1}` and how activations map to int8. Training (straight-through
//! fake-quantisation) and inference (packed kernels) both call into it, which
//! guarantees that a model behaves identically before and after packing.

mod codebook;
mod half;
mod layout;
mod packed;
mod q8;

#[cfg(test)]
pub(crate) use codebook::tests::arbitrary_codebook_bytes;
pub use codebook::{
    Codebook, CodebookMatrix, Factors, Levels, Packed, Scales, Signs, Unpack, CODEBOOK_BLOCK, FACTOR_GROUP, GROUPS, NONLINEAR_LEVELS,
};
pub use half::HalfMatrix;
pub use layout::{TernaryLayout, CODE_NEG, CODE_POS, CODE_ZERO, PLANAR_BLOCK, PLANAR_BLOCK_BYTES};
pub use packed::{PackedTernary, SCALE_BLOCK};
pub use q8::{Q8Matrix, Q8_BLOCK};

use serde::{Deserialize, Serialize};

use crate::kernels::par::{par_map, par_sum_by};
use crate::kernels::softmax::abs_max;
use crate::kernels::vector::in_vectors;
use crate::storage::ByteStorage;
use crate::{bail, Result};

/// Smallest admissible absmean scale; keeps all-zero tensors well defined and
/// prevents denormal scales from slowing down kernels.
pub const SCALE_EPS: f32 = 1e-6;

/// Largest int8 magnitude used for activations (symmetric, so `-128` is never produced).
pub const ACT_QMAX: f32 = 127.0;

/// Elements per activation scale in [`ActQuant::Block`] mode; equal to the
/// weight block of the `Planar2` layout, so one block is one scale pair.
pub const ACT_BLOCK: usize = PLANAR_BLOCK;

/// How the inputs of a ternary projection are quantised.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ActQuant {
    /// Full-precision activations.
    None,
    /// BitNet b1.58: int8 absmax with one scale per token.
    #[default]
    Token,
    /// int8 absmax with one scale per [`ACT_BLOCK`] elements of a token (as
    /// llama.cpp's Q8 activations); for models trained with ternary weights
    /// only, whose activations carry outliers.
    Block,
}

impl From<bool> for ActQuant {
    /// `true` is BitNet's per-token int8, `false` keeps full precision.
    fn from(quantize: bool) -> Self {
        Self::new(quantize, false)
    }
}

impl ActQuant {
    /// The mode for a model that quantises activations (`quantize`) per token
    /// or per block (`blocks`).
    pub fn new(quantize: bool, blocks: bool) -> Self {
        match (quantize, blocks) {
            (false, _) => Self::None,
            (true, false) => Self::Token,
            (true, true) => Self::Block,
        }
    }

    /// Elements sharing one scale in a `width`-wide row.
    pub fn group(self, width: usize) -> usize {
        match self {
            Self::Block => ACT_BLOCK,
            _ => width.max(1),
        }
    }
}

/// Items in `rows` rows of `per_row` items (`None`: a row alone overflows
/// `usize`) of a `[rows, cols]` matrix. The total is computed without
/// overflow: a wrapped product would let a huge shape claim a small buffer.
fn matrix_len(what: &str, (rows, cols): (usize, usize), per_row: Option<usize>, unit: &str) -> Result<usize> {
    match per_row.and_then(|n| rows.checked_mul(n)) {
        Some(len) => Ok(len),
        None => bail!(Shape, "{what} [{rows}, {cols}] has more {unit} than fit in usize"),
    }
}

/// A [`matrix_len`] for an infallible constructor, which panics when the size
/// overflows, as `vec!` does past `isize::MAX` bytes.
fn alloc_len(len: Result<usize>) -> usize {
    len.unwrap_or_else(|e| panic!("{e}"))
}

/// Fail unless `got` items are exactly the [`matrix_len`] of a matrix.
fn check_size(what: &str, dims: (usize, usize), per_row: Option<usize>, unit: &str, got: usize) -> Result<()> {
    match matrix_len(what, dims, per_row, unit)? {
        need if need == got => Ok(()),
        need => bail!(Shape, "{what} [{}, {}] needs {need} {unit}, got {got}", dims.0, dims.1),
    }
}

/// The `rows` of a matrix, whose raw rows `row` gives, one after another.
fn gather_rows<'a>(rows: &[u32], row: impl Fn(usize) -> &'a [u8]) -> ByteStorage {
    ByteStorage::owned(rows.iter().flat_map(|&r| row(r as usize)).copied().collect())
}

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

/// One NaN or infinite weight wrecks the absmean scale of all the others.
pub(crate) fn check_finite(weights: &[f32]) -> Result<()> {
    if weights.iter().any(|w| !w.is_finite()) {
        bail!(Format, "weights must be finite");
    }
    Ok(())
}

/// `mean(|w|)` clamped to [`SCALE_EPS`].
pub fn absmean_scale(w: &[f32]) -> f32 {
    if w.is_empty() {
        return 1.0;
    }
    (par_sum_by(w, f32::abs) / w.len() as f32).max(SCALE_EPS)
}

/// Ternary level of `w` as an integer.
#[inline]
fn ternary_level(w: f32, scale: f32) -> i8 {
    Ternary::quantize(w, scale).to_i8()
}

/// Quantise weights to ternary values with a shared absmean scale.
pub fn quantize_absmean(w: &[f32]) -> (Vec<i8>, f32) {
    let scale = absmean_scale(w);
    (w.iter().map(|&x| ternary_level(x, scale)).collect(), scale)
}

/// The value a latent weight `w` takes in the forward pass with ternary
/// scale `scale`: `RoundClip(w / scale, -1, 1) * scale`.
#[inline]
pub fn fake_quantize(w: f32, scale: f32) -> f32 {
    ternary_level(w, scale) as f32 * scale
}

/// Fake-quantised weights ([`fake_quantize`] with their absmean scale).
pub fn fake_quantize_absmean(w: &[f32]) -> (Vec<f32>, f32) {
    let scale = absmean_scale(w);
    (par_map(w, |x| fake_quantize(x, scale)), scale)
}

/// The int8 level nearest to `x`, halves away from zero. `f32::round` is a
/// call where the target has no instruction for it, as baseline x86-64;
/// this vectorises.
#[inline(always)]
pub(crate) fn nearest_level(x: f32) -> i32 {
    /// The number before one half: adding one half itself would round it up too.
    const HALF: f32 = 0.5f32.next_down();
    (x + HALF.copysign(x)).clamp(-ACT_QMAX, ACT_QMAX) as i32
}

in_vectors! {
    /// Int8 levels of a row; returns the dequantisation scale.
    pub fn quantize_row_i8(x: &[f32], out: &mut [i8]) -> f32 {
        let n = x.len().min(out.len());
        let (x, out) = (&x[..n], &mut out[..n]);
        let absmax = abs_max(x);
        // A row of zeros has the scale zero.
        let inv = if absmax > 0.0 { ACT_QMAX / absmax } else { 0.0 };
        for i in 0..n {
            out[i] = nearest_level(x[i] * inv) as i8;
        }
        absmax / ACT_QMAX
    }
}

/// Fake-quantise a row to int8 precision (`round(x · 127 / absmax) · absmax / 127`).
#[inline]
pub fn fake_quantize_row_i8(x: &[f32], out: &mut [f32]) {
    let absmax = abs_max(x);
    let (inv, scale) = (if absmax > 0.0 { ACT_QMAX / absmax } else { 0.0 }, absmax / ACT_QMAX);
    out.iter_mut().zip(x).for_each(|(o, &v)| *o = nearest_level(v * inv) as f32 * scale);
}

/// Relative spread of non-zero magnitudes tolerated in a ternary group.
/// Exported ternary models occasionally hold two adjacent `f16` values for
/// one scale, and k-quant GGUF files round the 8-bit scale of every 16-value
/// sub-block: a ternary q6_K token table (Ternary-Bonsai) spreads by 1/127
/// typically and up to 4% where a sub-block scale is small. Non-ternary
/// weights spread by orders of magnitude, so they never pass.
pub const GROUP_TOLERANCE: f32 = 0.05;

/// The ternary levels and scale of a group whose values are `{-m, 0, +m}`
/// (non-zero magnitudes within [`GROUP_TOLERANCE`] of each other; `m` is
/// their mean), or `None` if the group is not ternary.
pub fn ternary_group(values: &[f32], levels: &mut [i8]) -> Option<f32> {
    let (mut lo, mut hi, mut sum, mut count) = (f32::INFINITY, 0.0f32, 0.0f32, 0usize);
    for (l, &v) in levels.iter_mut().zip(values) {
        *l = if v > 0.0 {
            1
        } else if v < 0.0 {
            -1
        } else {
            0
        };
        if v != 0.0 {
            let m = v.abs();
            (lo, hi, sum, count) = (lo.min(m), hi.max(m), sum + m, count + 1);
        }
    }
    if count == 0 {
        return Some(0.0);
    }
    (hi - lo <= GROUP_TOLERANCE * lo && hi.is_finite()).then_some(sum / count as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_level_rounds_halves_away_from_zero() {
        let near = |x: f32| [x.next_down(), x, x.next_up()];
        let halves = (-260..=260).flat_map(|i| near(i as f32 / 2.0));
        for x in halves.chain((-140_000..140_000).map(|i| i as f32 * 1.0007e-3)) {
            assert_eq!(nearest_level(x), x.round().clamp(-ACT_QMAX, ACT_QMAX) as i32, "{x:?}");
        }
    }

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
    fn exact_groups_are_recognised() {
        let mut levels = [0i8; 4];
        assert_eq!(ternary_group(&[0.5, -0.5, 0.0, 0.5], &mut levels), Some(0.5));
        assert_eq!(levels, [1, -1, 0, 1]);
        assert_eq!(ternary_group(&[0.0; 4], &mut levels), Some(0.0));
        assert_eq!(ternary_group(&[0.5, 0.25, 0.0, 0.5], &mut levels), None);
        let m = ternary_group(&[0.5, -0.502, 0.0, 0.5], &mut levels).unwrap();
        assert!((m - 0.5007).abs() < 1e-3 && levels == [1, -1, 0, 1]);
        // Rounded k-quant sub-block scales (4% apart) are one magnitude;
        // a 10% spread is not ternary.
        assert!(ternary_group(&[0.25, -0.26, 0.0, 0.25], &mut levels).is_some());
        assert_eq!(ternary_group(&[0.25, -0.275, 0.0, 0.25], &mut levels), None);
        assert_eq!(ActQuant::new(true, true), ActQuant::Block);
        assert_eq!(ActQuant::Token.group(300), 300);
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
    fn matrices_whose_size_overflows_are_refused() {
        use crate::dtype::DType;
        fn overflows<R>(f: impl FnOnce() -> R) -> bool {
            crate::testing::panic_message(f).is_some_and(|m| m.contains("than fit in usize"))
        }
        let empty = || ByteStorage::owned(Vec::new());
        let (top, huge) = (1usize << (usize::BITS - 1), 1usize << (usize::BITS / 2));
        // Packed bytes, block scales and q8 codes and scales of `tall` rows of
        // `wide` columns all wrap to 0, yet a row of `wide` floats is small.
        let (tall, wide) = (top >> 9, 1024 * PLANAR_BLOCK);
        // Every size below wraps to 0, the length of the empty buffer.
        assert!(HalfMatrix::from_storage(empty(), top, 1, DType::F16).is_err());
        assert!(Q8Matrix::from_storage(empty(), empty(), top, 2).is_err());
        assert!(Q8Matrix::quantize(&[], huge, huge).is_err());
        for layout in [TernaryLayout::OneHot3, TernaryLayout::Planar2] {
            let rows = top / layout.row_bytes(PLANAR_BLOCK) * 2;
            assert!(PackedTernary::from_storage(empty(), rows, PLANAR_BLOCK, 1.0, layout).is_err(), "{layout:?}");
            // The padded width of `usize::MAX` columns wraps to 0 bytes a row.
            assert!(PackedTernary::from_storage(empty(), 1, usize::MAX, 1.0, layout).is_err(), "{layout:?}");
            assert!(PackedTernary::from_ternary(&[], huge, huge, 1.0, layout).is_err(), "{layout:?}");
            assert!(PackedTernary::from_dense(&[], huge, huge, layout).is_err(), "{layout:?}");
            assert!(PackedTernary::quantize_grouped(&[], huge, huge, layout).is_err(), "{layout:?}");
            assert!(PackedTernary::from_ternary_group_rows(tall, wide, layout, |_, _| {}).is_err(), "{layout:?}");
            assert!(PackedTernary::from_group_rows(tall, wide, layout, |_, _| {}).is_err(), "{layout:?}");
            assert!(overflows(|| PackedTernary::zeros(rows, PLANAR_BLOCK, layout)), "{layout:?}");
            assert_eq!(layout.packed_len(rows, PLANAR_BLOCK), usize::MAX, "{layout:?}");
        }
        assert!(overflows(|| Q8Matrix::quantize_rows(tall, wide, |_, _| {})));
        let half = HalfMatrix::from_storage(ByteStorage::owned(vec![0; 12]), 2, 3, DType::BF16).unwrap();
        assert_eq!(half.shape(), (2, 3));
    }

    #[test]
    fn int8_row_quantisation_matches_fake_quant() {
        let x = [0.3f32, -1.7, 0.05, 2.2];
        let mut q = [0i8; 4];
        let s = quantize_row_i8(&x, &mut q);
        let mut f = [0f32; 4];
        fake_quantize_row_i8(&x, &mut f);
        let dequant: Vec<f32> = q.iter().map(|&v| v as f32 * s).collect();
        crate::testing::assert_close(&dequant, &f, 1e-6);
        assert_eq!(q[3], 127);
    }
}
