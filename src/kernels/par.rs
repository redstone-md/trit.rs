//! Size-gated rayon helpers shared by element-wise code paths.

use rayon::prelude::*;

use super::gemm::transpose;
use super::pool;

/// Element count above which element-wise loops run in parallel.
pub const PAR_ELEMS: usize = 1 << 15;
/// Elements per parallel task in reductions.
const SUM_CHUNK: usize = 4096;

/// `src.map(f)`, in parallel for large inputs.
pub fn par_map(src: &[f32], f: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
    if src.len() >= PAR_ELEMS {
        src.par_iter().map(|&x| f(x)).collect()
    } else {
        src.iter().map(|&x| f(x)).collect()
    }
}

/// `zip(a, b).map(f)`, in parallel for large inputs.
pub fn par_zip_map(a: &[f32], b: &[f32], f: impl Fn(f32, f32) -> f32 + Sync) -> Vec<f32> {
    if a.len() >= PAR_ELEMS {
        a.par_iter().zip(b.par_iter()).map(|(&x, &y)| f(x, y)).collect()
    } else {
        a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect()
    }
}

/// `Σ f(x)`, in parallel for large inputs.
pub fn par_sum_by(src: &[f32], f: impl Fn(f32) -> f32 + Sync) -> f32 {
    if src.len() >= PAR_ELEMS {
        src.par_chunks(SUM_CHUNK).map(|c| c.iter().map(|&x| f(x)).sum::<f32>()).sum()
    } else {
        src.iter().map(|&x| f(x)).sum()
    }
}

/// Minimum output rows per task in row-parallel matrix kernels.
const MIN_ROWS_PER_TASK: usize = 8;
/// Minimum multiply-accumulates per task. Memory-bound GEMV balances best with
/// many small tasks claimed dynamically, but each must outweigh claiming it.
const MIN_TASK_MACS: usize = 1 << 14;

/// Rows of a `rows × cols` matrix applied to `tokens` inputs handled per task.
pub(crate) fn rows_per_task(cols: usize, tokens: usize) -> usize {
    MIN_TASK_MACS.div_ceil((cols * tokens).max(1)).max(MIN_ROWS_PER_TASK)
}

/// Evaluate `f(state, j, out_column)` for every row `j` of a `rows × cols`
/// weight matrix, writing a `[tokens, rows]` result in parallel tasks of at
/// least [`MIN_TASK_MACS`] on the spinning [`pool`]; `init` creates per-task scratch.
pub fn for_each_output<S>(
    rows: usize,
    cols: usize,
    tokens: usize,
    y: &mut [f32],
    init: impl Fn() -> S + Sync + Send,
    f: impl Fn(&mut S, usize, &mut [f32]) + Sync + Send,
) {
    for_each_output_run(rows, cols, tokens, y, init, |state, first, block| {
        for (i, col) in block.chunks_mut(tokens).enumerate() {
            f(state, first + i, col);
        }
    })
}

/// [`for_each_output`] with `f(state, first, outputs)` called once per task
/// for its whole run of rows `first..`: `outputs` holds one `tokens`-long
/// column per row, for kernels that order their loops over several rows.
pub fn for_each_output_run<S>(
    rows: usize,
    cols: usize,
    tokens: usize,
    y: &mut [f32],
    init: impl Fn() -> S + Sync + Send,
    f: impl Fn(&mut S, usize, &mut [f32]) + Sync + Send,
) {
    assert_eq!(y.len(), tokens * rows, "output buffer has wrong size");
    if rows == 0 || tokens == 0 {
        return;
    }
    let per_task = rows_per_task(cols, tokens);
    let run = |yt: &mut [f32]| pool::for_each_chunk(yt, per_task * tokens, |k, block| f(&mut init(), k * per_task, block));
    if tokens == 1 {
        run(y);
    } else {
        let mut yt = vec![0.0; rows * tokens];
        run(&mut yt);
        y.copy_from_slice(&transpose(&yt, rows, tokens));
    }
}
