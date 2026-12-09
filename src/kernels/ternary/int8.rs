//! Int8-activation matrix products against packed ternary matrices.

use std::sync::Mutex;

use super::quantized::blockwise;
use super::tiles::Planar2Tiles;
use super::{dot_i8, isa, Isa, QuantizedRows};
use crate::kernels::gemm::transpose;
use crate::kernels::par::{for_each_output, for_each_output_run, rows_per_task};
use crate::kernels::pool;
use crate::quant::{PackedTernary, TernaryLayout, PLANAR_BLOCK};

/// Output `j` of a decoded (`OneHot3`) row for every token.
fn decoded_output(x: &QuantizedRows, w: &PackedTernary, j: usize, row: &[i8], col: &mut [f32]) {
    for (t, dst) in col.iter_mut().enumerate() {
        let q = x.row(t);
        *dst = if blockwise(x, w) {
            q.chunks(PLANAR_BLOCK)
                .zip(row.chunks(PLANAR_BLOCK))
                .enumerate()
                .map(|(b, (q, r))| dot_i8(q, r) as f32 * x.scale(t, b) * w.scale_of(j, b))
                .sum()
        } else {
            dot_i8(q, row) as f32 * x.scale(t, 0) * w.scale()
        };
    }
}

/// `y[t, j] = Σ_i (s_x · q[t, i]) · W[j, i]` with int8 activations.
pub fn matmul_i8(x: &QuantizedRows, w: &PackedTernary, y: &mut [f32]) {
    matmul_i8_with(isa(), x, w, y)
}

/// [`matmul_i8`] with the `Planar2` tiles of a given instruction set.
pub(super) fn matmul_i8_with(isa: Isa, x: &QuantizedRows, w: &PackedTernary, y: &mut [f32]) {
    assert_eq!(x.width, w.cols(), "activation width mismatch");
    match w.layout() {
        TernaryLayout::Planar2 => {
            let tiles = Planar2Tiles::new(x, w);
            let scratch = || tiles.scratch();
            for_each_output_run(w.rows(), w.cols(), x.tokens(), y, scratch, |scratch, first, out| tiles.outputs(isa, first, out, scratch))
        }
        TernaryLayout::OneHot3 => for_each_output(
            w.rows(),
            w.cols(),
            x.tokens(),
            y,
            || vec![0i8; w.cols()],
            |row, j, col| {
                w.decode_row(j, row);
                decoded_output(x, w, j, row, col)
            },
        ),
    }
}

/// [`matmul_i8`] of one activation batch against several matrices of the same
/// width (e.g. the q/k/v projections), returning one `[tokens, rows]` output
/// per matrix, in a single parallel pass (see [`matmul_i8_grouped`]).
pub fn matmul_i8_many(x: &QuantizedRows, ws: &[&PackedTernary]) -> Vec<Vec<f32>> {
    matmul_i8_grouped(&ws.iter().map(|w| (x, *w)).collect::<Vec<_>>())
}

/// [`matmul_i8`] of several `(activations, matrix)` pairs, each with its own
/// tokens (e.g. the active experts of a mixture-of-experts layer), returning
/// one `[tokens, rows]` output per pair. `Planar2` matrices share a single
/// parallel pass, which saves a thread-pool round trip per matrix in batch-1
/// decoding.
pub fn matmul_i8_grouped(pairs: &[(&QuantizedRows, &PackedTernary)]) -> Vec<Vec<f32>> {
    matmul_i8_grouped_with(isa(), pairs)
}

/// [`matmul_i8_grouped`] with the `Planar2` tiles of a given instruction set.
pub(super) fn matmul_i8_grouped_with(isa: Isa, pairs: &[(&QuantizedRows, &PackedTernary)]) -> Vec<Vec<f32>> {
    let separate = |&(x, w): &(&QuantizedRows, &PackedTernary)| {
        let mut y = vec![0.0; x.tokens() * w.rows()];
        matmul_i8_with(isa, x, w, &mut y);
        y
    };
    if pairs.iter().any(|(_, w)| w.layout() != TernaryLayout::Planar2) {
        return pairs.iter().map(separate).collect();
    }
    assert!(pairs.iter().all(|(x, w)| x.width == w.cols()), "activation width mismatch");
    // Outputs are built transposed (`[rows, tokens]`) so that every task owns
    // a contiguous run of rows of one pair.
    let mut outs: Vec<Vec<f32>> = pairs.iter().map(|(x, w)| vec![0.0; w.rows() * x.tokens()]).collect();
    let mut tasks = Vec::new();
    for (p, ((x, w), out)) in pairs.iter().zip(outs.iter_mut()).enumerate() {
        let (tokens, per_task) = (x.tokens(), rows_per_task(w.rows(), w.cols(), x.tokens()));
        if tokens == 0 {
            continue;
        }
        for (k, chunk) in out.chunks_mut(per_task * tokens).enumerate() {
            tasks.push((p, k * per_task, Mutex::new(chunk)));
        }
    }
    let tiles: Vec<Planar2Tiles> = pairs.iter().map(|&(x, w)| Planar2Tiles::new(x, w)).collect();
    pool::run(tasks.len(), |i| {
        let (p, first, chunk) = &tasks[i];
        let mut chunk = chunk.lock().unwrap_or_else(|e| e.into_inner());
        tiles[*p].outputs(isa, *first, &mut chunk, &mut tiles[*p].scratch());
    });
    drop(tasks);
    outs.into_iter().zip(pairs).map(|(yt, (x, w))| if x.tokens() > 1 { transpose(&yt, w.rows(), x.tokens()) } else { yt }).collect()
}
