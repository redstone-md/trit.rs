//! Size-gated rayon helpers shared by element-wise code paths.

use rayon::prelude::*;

use super::gemm::transpose;
use super::pool;

/// Element count above which element-wise loops run in parallel.
pub const PAR_ELEMS: usize = 1 << 15;
/// Elements per parallel task in reductions.
const SUM_CHUNK: usize = 4096;

/// [`transpose`] of a `[rows, cols]` matrix, in parallel for large inputs
/// (each task writes a run of whole output rows).
pub fn par_transpose(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    if src.len() < PAR_ELEMS {
        return transpose(src, rows, cols);
    }
    let mut out = vec![0.0; rows * cols];
    let per_task = cols.div_ceil(rayon::current_num_threads() * 4);
    pool::for_each_chunk(&mut out, per_task * rows, |k, block| {
        let first = k * per_task;
        let n = block.len() / rows;
        for (r, src) in src.chunks_exact(cols).enumerate() {
            for (c, &v) in src[first..first + n].iter().enumerate() {
                block[c * rows + r] = v;
            }
        }
    });
    out
}

/// Elements per task of [`par_map`] and [`par_zip_map`] for `len` elements.
fn map_chunk(len: usize) -> usize {
    len.div_ceil(rayon::current_num_threads() * 4).max(SUM_CHUNK)
}

/// `src.map(f)`, in parallel (on the [`pool`], whose spinning workers would
/// otherwise compete with rayon's) for large inputs.
pub fn par_map(src: &[f32], f: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
    if src.len() < PAR_ELEMS {
        return src.iter().map(|&x| f(x)).collect();
    }
    let mut out = vec![0.0; src.len()];
    let chunk = map_chunk(src.len());
    pool::for_each_chunk(&mut out, chunk, |k, out| {
        out.iter_mut().zip(&src[k * chunk..]).for_each(|(y, &x)| *y = f(x));
    });
    out
}

/// `zip(a, b).map(f)`, in parallel for large inputs (as [`par_map`]).
pub fn par_zip_map(a: &[f32], b: &[f32], f: impl Fn(f32, f32) -> f32 + Sync) -> Vec<f32> {
    let len = a.len().min(b.len());
    if len < PAR_ELEMS {
        return a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect();
    }
    let mut out = vec![0.0; len];
    let chunk = map_chunk(len);
    pool::for_each_chunk(&mut out, chunk, |k, out| {
        out.iter_mut().zip(&a[k * chunk..]).zip(&b[k * chunk..]).for_each(|((y, &x), &z)| *y = f(x, z));
    });
    out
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
/// Minimum multiply-accumulates per task, so that claiming a task never
/// outweighs its work.
const MIN_TASK_MACS: usize = 1 << 14;
/// Multiply-accumulates a task aims for. Claiming a task is an atomic
/// increment on a cache line every thread contends for, and each task sets up
/// its operands: at the minimum size a batch-1 GEMV of 2048 columns spent as
/// much time on that as on its eight rows.
const TASK_MACS: usize = 1 << 17;
/// Tasks per thread kept at least, so that dynamic claiming still balances
/// uneven progress (and wide batches, whose rows are costly, keep small tasks).
const TASKS_PER_THREAD: usize = 8;

/// Rows of a `rows × cols` matrix applied to `tokens` inputs handled per task.
pub(crate) fn rows_per_task(rows: usize, cols: usize, tokens: usize) -> usize {
    let macs_per_row = (cols * tokens).max(1);
    let balanced = rows.div_ceil(rayon::current_num_threads() * TASKS_PER_THREAD);
    TASK_MACS.div_ceil(macs_per_row).min(balanced).max(MIN_TASK_MACS.div_ceil(macs_per_row)).max(MIN_ROWS_PER_TASK)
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
    let per_task = rows_per_task(rows, cols, tokens);
    let run = |yt: &mut [f32]| pool::for_each_chunk(yt, per_task * tokens, |k, block| f(&mut init(), k * per_task, block));
    if tokens == 1 {
        run(y);
    } else {
        let mut yt = vec![0.0; rows * tokens];
        run(&mut yt);
        y.copy_from_slice(&par_transpose(&yt, rows, tokens));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn par_transpose_matches_transpose() {
        for (rows, cols) in [(3, 5), (2048, 17), (1000, 64), (64, 1000)] {
            let src: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
            assert_eq!(par_transpose(&src, rows, cols), transpose(&src, rows, cols), "{rows} × {cols}");
        }
    }
}
