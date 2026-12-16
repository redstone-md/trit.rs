//! Int8-activation matrix products against packed ternary matrices.

use std::sync::Arc;

use super::quantized::blockwise;
use super::tiles::Planar2Tiles;
use super::{dot_i8, isa, Isa, QuantizedRows};
use crate::kernels::par::{for_each_output, for_each_output_run, rows_per_task, RowRuns};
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
    // Every task owns a run of rows of one pair.
    let mut outs: Vec<Vec<f32>> = pairs.iter().map(|(x, w)| vec![0.0; x.tokens() * w.rows()]).collect();
    let runs: Vec<RowRuns> = outs.iter_mut().zip(pairs).map(|(y, (x, w))| RowRuns::new(y, w.rows(), x.tokens())).collect();
    let mut tasks = Vec::new();
    for (p, (x, w)) in pairs.iter().enumerate() {
        if x.tokens() == 0 {
            continue;
        }
        let per_task = rows_per_task(w.rows(), w.cols(), x.tokens());
        tasks.extend((0..w.rows()).step_by(per_task).map(|first| (p, first, per_task.min(w.rows() - first))));
    }
    let tiles: Vec<Planar2Tiles> = pairs.iter().map(|&(x, w)| Planar2Tiles::new(x, w)).collect();
    pool::run(tasks.len(), |i| {
        let (p, first, n) = tasks[i];
        // SAFETY: task `i` alone writes these rows of pair `p`.
        unsafe { runs[p].fill(first, n, |out| tiles[p].outputs(isa, first, out, &mut tiles[p].scratch())) };
    });
    drop(runs);
    outs
}

/// [`matmul_i8_grouped`] of pairs whose matrices are shared (`Arc`), which an
/// accelerator may keep a copy of: with the `gpu` feature, the pairs the
/// GPU dispatcher (`gpu::Dispatcher`) takes run on the GPU in one
/// submission, the others on the CPU kernels. Every int8 projection of a
/// model goes through here.
pub fn matmul_i8_routed(pairs: &[(&QuantizedRows, &Arc<PackedTernary>)]) -> Vec<Vec<f32>> {
    let offloaded = offload(pairs);
    let rest: Vec<(&QuantizedRows, &PackedTernary)> =
        pairs.iter().zip(&offloaded).filter(|(_, y)| y.is_none()).map(|(&(x, w), _)| (x, w.as_ref())).collect();
    let mut cpu = match rest[..] {
        [(x, w)] => {
            let mut y = vec![0.0; x.tokens() * w.rows()];
            matmul_i8(x, w, &mut y);
            vec![y]
        }
        _ => matmul_i8_grouped(&rest),
    }
    .into_iter();
    offloaded.into_iter().map(|y| y.unwrap_or_else(|| cpu.next().expect("one output per pair"))).collect()
}

/// The GPU outputs of the pairs the process-wide dispatcher takes, `None`
/// for the others.
#[cfg(feature = "gpu")]
fn offload(pairs: &[(&QuantizedRows, &Arc<PackedTernary>)]) -> Vec<Option<Vec<f32>>> {
    match crate::gpu::Dispatcher::global() {
        Some(gpu) => gpu.matmul_many(pairs),
        None => vec![None; pairs.len()],
    }
}

/// Without the `gpu` feature every pair stays on the CPU.
#[cfg(not(feature = "gpu"))]
fn offload(pairs: &[(&QuantizedRows, &Arc<PackedTernary>)]) -> Vec<Option<Vec<f32>>> {
    vec![None; pairs.len()]
}
