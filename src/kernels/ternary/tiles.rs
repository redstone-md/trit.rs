//! Operands and outputs of the [`planar2`] tile kernels for one activation
//! batch and one matrix.

use std::cell::RefCell;
use std::ops::Range;

use super::quantized::blockwise;
use super::{Isa, QuantizedRows};
use crate::dtype::Half;
use crate::kernels::planar2::{self, ScaledToken};
use crate::quant::{PackedTernary, PLANAR_BLOCK, PLANAR_BLOCK_BYTES};

/// Activation bytes of a tile that stay in L1D (48 KiB on recent x86, 64 KiB
/// on the Cortex-A76) next to the streamed weights; wider tiles go through
/// the rows in column chunks (see [`Planar2Tiles::chunks`]).
const L1_ACTIVATIONS: usize = 40 << 10;

/// Operands of the [`planar2`] tile kernels for one activation batch and one
/// matrix, shared by all parallel tasks.
pub(super) struct Planar2Tiles<'a> {
    x: &'a QuantizedRows,
    w: &'a PackedTernary,
    /// `(first token, tokens)` of every tile.
    tiles: Vec<(usize, usize)>,
    /// Column ranges (in blocks) visited one after the other: the whole row
    /// when the activations of a tile fit in L1, so that the weights stream
    /// row by row; else [`planar2::chunks`], each tile going through all rows
    /// of a task over one chunk while its activations are in L1. Either way
    /// gives the same sums.
    chunks: Vec<Range<usize>>,
    /// Operands of every token, per chunk.
    tokens: TileTokens<'a>,
}

/// Per-token operands of [`Planar2Tiles`] for either scaling mode.
enum TileTokens<'a> {
    /// Padded levels (one scale per token and matrix).
    Levels(Vec<Vec<&'a [i8]>>),
    /// Block-scaled operands.
    Scaled(Vec<Vec<ScaledToken<'a>>>),
}

/// Scratch of [`Planar2Tiles::outputs`], one per thread and reused from task
/// to task: small batches split a matrix into thousands of short tasks, for
/// which allocating it every time was a measurable share of the work.
#[derive(Default)]
struct TileScratch {
    /// Integer sums of every output (`Levels`).
    sums: Vec<i32>,
    /// Partial sums of every output (`Scaled`).
    partials: Vec<planar2::Partial>,
    /// Outputs of one tile (`Scaled` whole rows of several tiles).
    tile: Vec<f32>,
    /// Weight scales of every row of the task, each zero padded to
    /// [`SCALE_PAD`].
    ///
    /// [`SCALE_PAD`]: planar2::SCALE_PAD
    w_scales: Vec<f32>,
}

thread_local! {
    static SCRATCH: RefCell<TileScratch> = RefCell::default();
}

impl<'a> Planar2Tiles<'a> {
    pub(super) fn new(x: &'a QuantizedRows, w: &'a PackedTernary) -> Self {
        let blocks = w.blocks();
        let chunks: Vec<Range<usize>> = if x.tokens().min(planar2::MAX_TILE) * x.stride <= L1_ACTIVATIONS {
            std::iter::once(0..blocks).collect()
        } else {
            planar2::chunks(blocks).collect()
        };
        let tokens = if blockwise(x, w) {
            TileTokens::Scaled(chunks.iter().map(|c| (0..x.tokens()).map(|t| x.scaled_token(t).from_block(c.start)).collect()).collect())
        } else {
            TileTokens::Levels(
                chunks.iter().map(|c| (0..x.tokens()).map(|t| &x.padded_row(t)[c.start * PLANAR_BLOCK..]).collect()).collect(),
            )
        };
        Self { x, w, tiles: planar2::tiles(x.tokens()).collect(), chunks, tokens }
    }

    /// Outputs of rows `first..` for every token (one `tokens`-long column
    /// per row), in tiles of tokens that share each unpacked block of a row:
    /// `y[j, t] = Σ_b s_x(t, b) · s_w(j, b) · Σ_{i ∈ b} q[t, i] · W[j, i]`.
    pub(super) fn outputs(&self, isa: Isa, first: usize, out: &mut [f32]) {
        // A task never runs another one inside, so the scratch is free.
        SCRATCH.with_borrow_mut(|scratch| self.outputs_with(isa, first, out, scratch))
    }

    fn outputs_with(&self, isa: Isa, first: usize, out: &mut [f32], scratch: &mut TileScratch) {
        let (x, w, tokens) = (self.x, self.w, self.x.tokens());
        let row = |r: usize, blocks: &Range<usize>| &w.row(first + r)[blocks.start * PLANAR_BLOCK_BYTES..blocks.end * PLANAR_BLOCK_BYTES];
        match &self.tokens {
            TileTokens::Levels(operands) => {
                let sums = &mut scratch.sums;
                sums.clear();
                sums.resize(out.len(), 0);
                for (blocks, xs) in self.chunks.iter().zip(operands) {
                    for &(t, n) in &self.tiles {
                        for (r, acc) in sums.chunks_mut(tokens).enumerate() {
                            planar2::sums(isa, row(r, blocks), &xs[t..t + n], &mut acc[t..t + n]);
                        }
                    }
                }
                for (col, acc) in out.chunks_mut(tokens).zip(sums.chunks(tokens)) {
                    for (t, (y, &sum)) in col.iter_mut().zip(acc).enumerate() {
                        *y = (sum - x.sums[t]) as f32 * x.scale(t, 0) * w.scale();
                    }
                }
            }
            TileTokens::Scaled(operands) => {
                // Whole rows: the run kernel, which keeps every per-row step
                // in registers, once per tile.
                if let [blocks] = self.chunks.as_slice() {
                    debug_assert_eq!(blocks.len(), w.blocks());
                    if self.run_tiles(isa, first, &operands[0], out, &mut scratch.tile) {
                        return;
                    }
                }
                let (partials, w_scales) = (&mut scratch.partials, &mut scratch.w_scales);
                partials.clear();
                partials.resize(out.len(), planar2::Partial::default());
                // Weight scales of every row (`stride` apart), else the
                // tensor scale of the first row's slot for all of them.
                let rows = out.len() / tokens;
                let stride = self.x.scale_stride;
                w_scales.clear();
                let stride = if w.row_block_scales(first).is_some() {
                    w_scales.resize(rows * stride, 0.0);
                    for (r, scales) in w_scales.chunks_mut(stride).take(rows).enumerate() {
                        let raw = w.row_block_scales(first + r).expect("every row has block scales");
                        crate::kernels::half::scale(Half::F16, w.scale(), raw, &mut scales[..w.blocks()]);
                    }
                    stride
                } else {
                    // The tensor scale, zero padded.
                    w_scales.resize(stride, 0.0);
                    w_scales[..w.blocks()].fill(w.scale());
                    0
                };
                // Tiles outside rows: a tile's activations over one chunk stay
                // in L1 while the rows of the task stream past them.
                let run = w.row_run(first, rows);
                let row_bytes = run.len() / rows;
                for (blocks, xs) in self.chunks.iter().zip(operands) {
                    let tile_rows = planar2::TileRows {
                        bytes: &run[blocks.start * PLANAR_BLOCK_BYTES..],
                        rows,
                        stride: row_bytes,
                        len: blocks.len() * PLANAR_BLOCK_BYTES,
                        scales: &w_scales[blocks.start..],
                        scale_stride: stride,
                    };
                    for &(t, n) in &self.tiles {
                        planar2::scaled_tile(isa, tile_rows, &xs[t..t + n], &mut partials[t..], tokens);
                    }
                }
                out.iter_mut().zip(partials.iter()).for_each(|(y, p)| *y = planar2::finish(p));
            }
        }
    }

    /// [`planar2::scaled_rows`] of the rows from `first` (one `tokens`-long
    /// column of `out` per row) for every tile in turn, through `tile` when
    /// there are several; `false`, leaving `out` alone, where the instruction
    /// set has no such kernel.
    fn run_tiles(&self, isa: Isa, first: usize, xs: &[ScaledToken], out: &mut [f32], tile: &mut Vec<f32>) -> bool {
        let (w, tokens) = (self.w, self.x.tokens());
        let rows = out.len() / tokens;
        let scales = planar2::RowScales { blocks: w.block_scale_run(first, rows), tensor: w.scale() };
        let (run, row_bytes) = (w.row_run(first, rows), w.row_run(0, 1).len());
        if let [(0, n)] = self.tiles.as_slice() {
            return planar2::scaled_rows(isa, run, row_bytes, scales, &xs[..*n], out);
        }
        for &(t, n) in &self.tiles {
            tile.resize(rows * n, 0.0);
            if !planar2::scaled_rows(isa, run, row_bytes, scales, &xs[t..t + n], tile) {
                return false;
            }
            for (col, outs) in out.chunks_mut(tokens).zip(tile.chunks(n)) {
                col[t..t + n].copy_from_slice(outs);
            }
        }
        true
    }
}
