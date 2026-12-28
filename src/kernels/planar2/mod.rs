//! Tile kernels of the int8 × [`TernaryLayout::Planar2`] product: one packed
//! weight row against a tile of up to [`MAX_TILE`] tokens.
//!
//! Every 32-byte block (128 weights) is unpacked into four vectors of codes
//! `w + 1 ∈ {0, 1, 2}` once and multiplied with the activations of every
//! token of the tile while the codes stay in registers, so a batch of a few
//! tokens (speculative verification, prefill chunks) costs little more than
//! one token in unpacking and weight traffic. A single token is a tile of one.
//!
//! A tile goes through a run of rows in one call ([`scaled_tile`]), reading
//! its activations again for every row, so they must stay in L1D. A tile too
//! wide for it (four tokens of the 17408 columns of a 27B MLP down projection
//! take 68 KiB) goes through the rows in column [`chunks`] instead, which needs no change of arithmetic: [`sums`] adds to
//! its integer outputs, and [`scaled`] carries its vector accumulators across
//! calls as [`Partial`] sums, reduced once by [`finish`]. A token therefore
//! gets the same result whatever batch it is in.
//!
//! Two forms cover both scaling modes:
//!
//! * [`sums`] — `Σ code · x` over the whole row for every token, for one scale
//!   per token and matrix (the caller subtracts `Σ x` and scales);
//! * [`scaled`] — `Σ_b s_w(b) · (s_x(t, b) · Σ_{i ∈ b} code · x − o(t, b))`
//!   with weight and activation scales per 128-element block, where the
//!   activation offset `o = s_x · Σ_{i ∈ b} x` removes the `+1` of the codes.
//!
//! The per-block scale work is vectorised over groups of blocks: one multiply
//! of the weight and activation scale vectors and one fused offset
//! subtraction per group and token. NEON then gathers the sums of four blocks
//! into one vector with pairwise adds (one convert and one multiply-add per
//! four blocks, as the Cortex-A76 converts on one pipe only); AVX2 converts
//! the lanes of every block and adds them with a broadcast scale, and AVX-512
//! does so for two rows of a run at once ([`scaled_rows`]).
//!
//! [`TernaryLayout::Planar2`]: crate::quant::TernaryLayout::Planar2

#[cfg(target_arch = "x86_64")]
mod avx512;
mod scalar;
#[cfg(test)]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

use std::ops::Range;

use super::covers;
use super::ternary::Isa;
use crate::quant::{PLANAR_BLOCK, PLANAR_BLOCK_BYTES};
use scalar::{scaled_scalar, sums_scalar};
#[cfg(target_arch = "x86_64")]
use x86::{avx2, evex, vnni};

/// Most tokens per tile: four keep every accumulator of the NEON and AVX2
/// kernels in registers (larger tiles spill and cost more per token).
pub const MAX_TILE: usize = 4;
/// Per-block scale arrays ([`ScaledToken`], weight scales) are padded with
/// zeros to a multiple of this many blocks, so kernels load whole vectors.
pub const SCALE_PAD: usize = 8;

/// Blocks (128 columns) per column chunk: the activations of four tokens over
/// one chunk take 24 KiB, half of a 48 KiB L1D. A multiple of [`SCALE_PAD`]
/// and of the block groups of every kernel, so that a chunk boundary never
/// splits a group.
pub const CHUNK_BLOCKS: usize = 48;
const _: () = assert!(CHUNK_BLOCKS.is_multiple_of(SCALE_PAD));

/// Column chunks of a row of `blocks` blocks, as block ranges.
pub fn chunks(blocks: usize) -> impl Iterator<Item = Range<usize>> {
    (0..blocks).step_by(CHUNK_BLOCKS).map(move |b| b..blocks.min(b + CHUNK_BLOCKS))
}

/// Vector lanes of a token's running [`scaled`] sum (lanes a kernel does not
/// use stay zero); start from zeros and reduce with [`finish`].
pub type Partial = [f32; 8];

/// The sum of a [`Partial`].
pub fn finish(partial: &Partial) -> f32 {
    partial.iter().sum()
}

/// Block-scaled operands of one token of a tile.
#[derive(Clone, Copy, Debug)]
pub struct ScaledToken<'a> {
    /// Int8 levels, zero padded to whole blocks.
    pub x: &'a [i8],
    /// Activation scale of every block, padded to [`SCALE_PAD`].
    pub scales: &'a [f32],
    /// `scale · Σ x` of every block, padded likewise.
    pub offsets: &'a [f32],
}

impl<'a> ScaledToken<'a> {
    /// The operands from block `first` on (a multiple of [`SCALE_PAD`]).
    pub fn from_block(self, first: usize) -> Self {
        debug_assert_eq!(first % SCALE_PAD, 0, "chunks start at whole scale vectors");
        Self { x: &self.x[first * PLANAR_BLOCK..], scales: &self.scales[first..], offsets: &self.offsets[first..] }
    }
}

/// Split `tokens` into tiles of at most [`MAX_TILE`] tokens of near-equal
/// size; yields `(first token, tokens in the tile)`.
pub fn tiles(tokens: usize) -> impl Iterator<Item = (usize, usize)> {
    let count = tokens.div_ceil(MAX_TILE).max(1);
    let (base, extra) = (tokens / count, tokens % count);
    (0..count).scan(0, move |first, i| {
        let n = base + usize::from(i < extra);
        let tile = (*first, n);
        *first += n;
        Some(tile)
    })
}

/// Call `$f::<T>(args)` with the run-time tile size `$n` as a constant `T`.
macro_rules! with_tile {
    ($n:expr, $f:ident($($arg:expr),*)) => {
        match $n {
            1 => $f::<1>($($arg),*),
            2 => $f::<2>($($arg),*),
            3 => $f::<3>($($arg),*),
            4 => $f::<4>($($arg),*),
            n => panic!("tile of {n} tokens (at most {MAX_TILE})"),
        }
    };
}

/// Blocks of a packed row, checking that every activation row covers them.
fn blocks_of(row: &[u8], xs: impl Iterator<Item = usize>) -> usize {
    assert_eq!(row.len() % PLANAR_BLOCK_BYTES, 0, "Planar2 rows hold whole blocks");
    let blocks = row.len() / PLANAR_BLOCK_BYTES;
    for len in xs {
        assert!(len >= blocks * PLANAR_BLOCK, "activation row must be padded to whole blocks");
    }
    blocks
}

/// Panic unless this CPU can run `isa`: the kernels below execute its
/// instructions, and calling them on a CPU without them is undefined.
#[inline]
fn check(isa: Isa) {
    assert!(isa.supported(), "{isa:?} is not supported by this CPU");
}

/// `out[t] += Σ_i code(row, i) · x[t][i]` for a tile of `x.len()` tokens.
pub fn sums(isa: Isa, row: &[u8], x: &[&[i8]], out: &mut [i32]) {
    check(isa);
    assert_eq!(x.len(), out.len(), "one output per token");
    blocks_of(row, x.iter().map(|x| x.len()));
    fn run<const T: usize>(isa: Isa, row: &[u8], x: &[&[i8]], out: &mut [i32]) {
        let x: &[&[i8]; T] = x.try_into().expect("tile size");
        let sums = match isa {
            Isa::Scalar => sums_scalar(row, x),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `check` found AVX2; operand lengths were checked.
            Isa::Avx2 => unsafe { avx2::sums(row, x) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `check` found AVX-VNNI; operand lengths were checked.
            Isa::AvxVnni => unsafe { vnni::sums(row, x) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `check` found AVX-512 VNNI; operand lengths were checked.
            Isa::Avx512Vnni => unsafe { evex::sums(row, x) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is baseline; operand lengths were checked.
            Isa::Neon => unsafe { super::neon::mull::sums(row, x) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `check` found `dotprod`; operand lengths were checked.
            Isa::NeonDot => unsafe { super::neon::dotprod::sums(row, x) },
        };
        out.iter_mut().zip(sums).for_each(|(o, s)| *o += s);
    }
    with_tile!(x.len(), run(isa, row, x, out))
}

/// Add `Σ_b w_scales[b] · (s_x(t, b) · Σ_{i ∈ b} code · x[t][i] − o(t, b))`
/// to the running sums `acc[t]` of a tile of `x.len()` tokens; `w_scales` is
/// padded to [`SCALE_PAD`]. A row gives the same partial sums in one call as
/// in calls over its [`chunks`] with the same `isa`.
pub fn scaled(isa: Isa, row: &[u8], w_scales: &[f32], x: &[ScaledToken], acc: &mut [Partial]) {
    let rows = TileRows { bytes: row, rows: 1, stride: row.len(), len: row.len(), scales: w_scales, scale_stride: 0 };
    scaled_tile(isa, rows, x, acc, x.len());
}

/// Rows of [`scaled_tile`]: row `r` is `bytes[r * stride..][..len]` and its
/// weight scales (padded to [`SCALE_PAD`]) start at `scales[r * scale_stride..]`.
#[derive(Clone, Copy, Debug)]
pub struct TileRows<'a> {
    pub bytes: &'a [u8],
    pub rows: usize,
    pub stride: usize,
    pub len: usize,
    pub scales: &'a [f32],
    pub scale_stride: usize,
}

impl TileRows<'_> {
    fn row(&self, r: usize) -> &[u8] {
        &self.bytes[r * self.stride..][..self.len]
    }

    fn scales(&self, r: usize) -> &[f32] {
        &self.scales[r * self.scale_stride..]
    }

    /// `kernel(row, scales, tile outputs)` of every row.
    fn each<const T: usize>(&self, acc: &mut [Partial], stride: usize, mut kernel: impl FnMut(&[u8], &[f32], &mut [Partial; T])) {
        for r in 0..self.rows {
            kernel(self.row(r), self.scales(r), tile_acc(acc, r, stride));
        }
    }
}

/// The outputs `acc[r * stride..][..T]` of row `r` of a tile of `T` tokens.
fn tile_acc<const T: usize>(acc: &mut [Partial], r: usize, stride: usize) -> &mut [Partial; T] {
    (&mut acc[r * stride..][..T]).try_into().expect("tile size")
}

/// [`scaled`] of every row of `w` against one tile, adding row `r` to
/// `acc[r * acc_stride..][..x.len()]`: one call for a tile and a run of rows,
/// with the same sums as a call per row.
pub fn scaled_tile(isa: Isa, w: TileRows, x: &[ScaledToken], acc: &mut [Partial], acc_stride: usize) {
    check(isa);
    if w.rows == 0 {
        return;
    }
    // Offsets are checked without overflow (a wrapped product would pass):
    // the SIMD kernels load whole vectors of every row's scales unchecked.
    assert!(w.len <= w.stride || w.rows == 1, "rows must not overlap");
    assert!(covers(w.bytes.len(), w.rows, w.stride, w.len), "{} weight rows out of range", w.rows);
    let padded = blocks_of(w.row(w.rows - 1), x.iter().map(|t| t.x.len())).next_multiple_of(SCALE_PAD);
    assert!(covers(w.scales.len(), w.rows, w.scale_stride, padded), "weight scales must be padded to {SCALE_PAD} blocks");
    assert!(x.iter().all(|t| t.scales.len() >= padded && t.offsets.len() >= padded), "activation scales must be padded");
    assert!(covers(acc.len(), w.rows, acc_stride, x.len()), "one output per row and token");
    fn run<const T: usize>(isa: Isa, w: TileRows, x: &[ScaledToken], acc: &mut [Partial], acc_stride: usize) {
        let x: &[ScaledToken; T] = x.try_into().expect("tile size");
        match isa {
            Isa::Scalar => w.each(acc, acc_stride, |row, s, acc| scaled_scalar(row, s, x, acc)),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `check` found AVX2 and FMA; operand lengths were checked.
            Isa::Avx2 => unsafe { avx2::scaled_tile(w, x, acc, acc_stride) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `check` found AVX-VNNI; operand lengths were checked.
            Isa::AvxVnni => unsafe { vnni::scaled_tile(w, x, acc, acc_stride) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `check` found AVX-512 VNNI; operand lengths were checked.
            Isa::Avx512Vnni => unsafe { evex::scaled_tile(w, x, acc, acc_stride) },
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is baseline; operand lengths were checked.
            Isa::Neon => w.each(acc, acc_stride, |row, s, acc| unsafe { super::neon::mull::scaled(row, s, x, acc) }),
            #[cfg(target_arch = "aarch64")]
            // SAFETY: `check` found `dotprod`; operand lengths were checked.
            Isa::NeonDot => w.each(acc, acc_stride, |row, s, acc| unsafe { super::neon::dotprod::scaled(row, s, x, acc) }),
        }
    }
    with_tile!(x.len(), run(isa, w, x, acc, acc_stride))
}

/// Block-scale source of [`scaled_rows`]: one `f16` scale per block of every
/// row (little-endian, rows after each other) times the tensor scale, or the
/// tensor scale alone.
#[derive(Clone, Copy, Debug)]
pub struct RowScales<'a> {
    pub blocks: Option<&'a [u8]>,
    pub tensor: f32,
}

/// [`scaled`] then [`finish`] for each of the consecutive `rows` (each
/// `row_bytes` long), writing `out[r * x.len() + t]`, in one call that keeps
/// every per-row step in registers. The outputs equal those of the per-row
/// path bit for bit. Returns `false`, leaving `out` alone, where `isa` has no
/// such kernel (it then needs F16C, and rows of whole [`SCALE_PAD`] groups
/// when they have block scales).
pub fn scaled_rows(isa: Isa, rows: &[u8], row_bytes: usize, scales: RowScales, x: &[ScaledToken], out: &mut [f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let blocks = row_bytes / PLANAR_BLOCK_BYTES;
        let usable = isa.avx2() && crate::kernels::half::has_simd() && (scales.blocks.is_none() || blocks.is_multiple_of(SCALE_PAD));
        if !usable {
            return false;
        }
        check(isa);
        assert_eq!(row_bytes % PLANAR_BLOCK_BYTES, 0, "Planar2 rows hold whole blocks");
        let n = rows.len() / row_bytes.max(1);
        assert_eq!(out.len(), n * x.len(), "one output per row and token");
        assert!(scales.blocks.is_none_or(|b| b.len() >= n * blocks * crate::dtype::HALF_BYTES), "block scales of every row");
        let padded = blocks.next_multiple_of(SCALE_PAD);
        assert!(x.iter().all(|t| t.x.len() >= blocks * PLANAR_BLOCK && t.scales.len() >= padded && t.offsets.len() >= padded));
        fn run<const T: usize>(isa: Isa, rows: &[u8], row_bytes: usize, scales: RowScales, x: &[ScaledToken], out: &mut [f32]) {
            let x: &[ScaledToken; T] = x.try_into().expect("tile size");
            // SAFETY: `check` found the instruction set and `usable` F16C;
            // operand lengths were checked above.
            unsafe {
                match isa {
                    Isa::Avx512Vnni => avx512::scaled_rows(rows, row_bytes, scales.blocks, scales.tensor, x, out),
                    Isa::AvxVnni => vnni::scaled_rows(rows, row_bytes, scales.blocks, scales.tensor, x, out),
                    _ => avx2::scaled_rows(rows, row_bytes, scales.blocks, scales.tensor, x, out),
                }
            }
        }
        with_tile!(x.len(), run(isa, rows, row_bytes, scales, x, out));
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (isa, rows, row_bytes, scales, x, out);
        false
    }
}
