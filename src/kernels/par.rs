//! Size-gated rayon helpers shared by element-wise code paths.

use rayon::prelude::*;

use std::cell::Cell;
use std::marker::PhantomData;

use super::{buffers, pool};
use crate::dtype::F32_BYTES;

/// Element count above which element-wise loops run in parallel.
pub const PAR_ELEMS: usize = 1 << 15;
/// Elements per parallel task in reductions.
const SUM_CHUNK: usize = 4096;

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
    let mut out = buffers::output(src.len());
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
    let mut out = buffers::output(len);
    let chunk = map_chunk(len);
    pool::for_each_chunk(&mut out, chunk, |k, out| {
        out.iter_mut().zip(&a[k * chunk..]).zip(&b[k * chunk..]).for_each(|((y, &x), &z)| *y = f(x, z));
    });
    out
}

/// `Σ f(x)`, in parallel for large inputs. The sums of the chunks are added
/// in order, so the result is the same on any number of threads: rayon adds
/// them in a tree shaped by where it steals work, which moves the last bits
/// (of ternary scales, for instance, which must not vary from run to run).
pub fn par_sum_by(src: &[f32], f: impl Fn(f32) -> f32 + Sync) -> f32 {
    if src.len() >= PAR_ELEMS {
        let sums: Vec<f32> = src.par_chunks(SUM_CHUNK).map(|c| c.iter().map(|&x| f(x)).sum::<f32>()).collect();
        sums.into_iter().sum()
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
/// Bytes per cache line. A task of a batch writes a run of its rows in every
/// token's output row: whole lines (16 `f32`), or tasks on other threads
/// write the rest of a line at the same time (and fault in the same fresh
/// pages), once per token.
const LINE_BYTES: usize = 64;
const LINE_ROWS: usize = LINE_BYTES / F32_BYTES;

/// Rows of a matrix with `cols` columns applied to `tokens` inputs handled per
/// task of a pass over `macs` multiply-accumulates: whole cache lines of
/// output for a batch. Small matrices computed together are not split as far
/// as each would be alone: the next rows of a task are read ahead by the CPU,
/// the first ones of every task are waited for.
fn rows_per_task(macs: usize, cols: usize, tokens: usize) -> usize {
    let macs_per_row = (cols * tokens).max(1);
    let balanced = macs.div_ceil(macs_per_row * rayon::current_num_threads() * TASKS_PER_THREAD);
    let n = TASK_MACS.div_ceil(macs_per_row).min(balanced).max(MIN_TASK_MACS.div_ceil(macs_per_row)).max(MIN_ROWS_PER_TASK);
    if tokens > 1 {
        n.next_multiple_of(LINE_ROWS)
    } else {
        n
    }
}

/// Evaluate `f(state, j, out_column)` for every row `j` of a `rows × cols`
/// weight matrix, writing a `[tokens, rows]` result in parallel tasks of at
/// least `MIN_TASK_MACS` on the spinning [`pool`]; `init` creates per-task scratch.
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
    let out = RowRuns::new(y, rows, tokens);
    let tasks = out.tasks(cols, rows * cols * tokens);
    pool::run(tasks.count(), |k| {
        let (first, n) = tasks.get(k);
        // SAFETY: task `k` alone writes rows `first..first + n`.
        unsafe { out.fill(first, n, |block| f(&mut init(), first, block)) }
    });
}

/// The `[tokens, rows]` outputs of several products of the given `(rows,
/// cols, tokens)` in one parallel pass, which saves a thread-pool round trip
/// per matrix: `f(p, first, outputs)` computes a run of rows of product `p`,
/// as in [`for_each_output_run`].
pub(crate) fn grouped_outputs(shapes: &[(usize, usize, usize)], f: impl Fn(usize, usize, &mut [f32]) + Sync) -> Vec<Vec<f32>> {
    let mut outs: Vec<Vec<f32>> = shapes.iter().map(|(rows, _, tokens)| buffers::output(rows * tokens)).collect();
    let runs: Vec<RowRuns> = outs.iter_mut().zip(shapes).map(|(y, &(rows, _, tokens))| RowRuns::new(y, rows, tokens)).collect();
    let macs = shapes.iter().map(|(rows, cols, tokens)| rows * cols * tokens).sum();
    // Every task owns a run of rows of one product.
    let mut tasks = Vec::new();
    for (p, (run, &(_, cols, tokens))) in runs.iter().zip(shapes).enumerate() {
        if tokens > 0 {
            let split = run.tasks(cols, macs);
            tasks.extend((0..split.count()).map(|k| (p, split.get(k))));
        }
    }
    pool::run(tasks.len(), |i| {
        let (p, (first, n)) = tasks[i];
        // SAFETY: task `i` alone writes these rows of product `p`.
        unsafe { runs[p].fill(first, n, |out| f(p, first, out)) };
    });
    drop(runs);
    outs
}

/// How the rows of a [`RowRuns`] output split into parallel tasks:
/// `per_task` rows each, but the first, which also takes the `lead` rows
/// before the first cache-line boundary of the output rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowTasks {
    rows: usize,
    per_task: usize,
    lead: usize,
}

impl RowTasks {
    pub(crate) fn count(&self) -> usize {
        match self.rows {
            0 => 0,
            rows => rows.saturating_sub(self.lead).div_ceil(self.per_task).max(1),
        }
    }

    /// The rows `(first, n)` of task `k < count()`.
    pub(crate) fn get(&self, k: usize) -> (usize, usize) {
        let start = |k: usize| if k == 0 { 0 } else { (self.lead + k * self.per_task).min(self.rows) };
        (start(k), start(k + 1) - start(k))
    }
}

/// A `[tokens, rows]` output that parallel tasks fill by disjoint runs of
/// rows, each computed as one `tokens`-long column per row and transposed
/// into place while it is still in cache.
pub(crate) struct RowRuns<'a> {
    ptr: *mut f32,
    rows: usize,
    tokens: usize,
    _out: PhantomData<&'a mut [f32]>,
}

// SAFETY: tasks write disjoint rows (see `fill`); `f32` is `Send`.
unsafe impl Send for RowRuns<'_> {}
// SAFETY: as for `Send`: a shared `RowRuns` is written only through `fill`.
unsafe impl Sync for RowRuns<'_> {}

impl<'a> RowRuns<'a> {
    pub(crate) fn new(y: &'a mut [f32], rows: usize, tokens: usize) -> Self {
        assert_eq!(y.len(), rows * tokens, "output buffer has wrong size");
        Self { ptr: y.as_mut_ptr(), rows, tokens, _out: PhantomData }
    }

    /// The tasks filling this output, for rows of `cols` inputs, in a pass
    /// over `macs` multiply-accumulates. When every
    /// token's output row is whole cache lines, a batch's task boundaries fall
    /// on line boundaries.
    pub(crate) fn tasks(&self, cols: usize, macs: usize) -> RowTasks {
        let per_task = rows_per_task(macs, cols, self.tokens);
        let lead = if self.tokens > 1 && self.rows.is_multiple_of(LINE_ROWS) {
            (LINE_BYTES - self.ptr.addr() % LINE_BYTES) % LINE_BYTES / F32_BYTES
        } else {
            0
        };
        RowTasks { rows: self.rows, per_task, lead }
    }

    /// Rows `first..first + n`, computed by `f` into `[n, tokens]` columns
    /// (in place for a single token).
    ///
    /// # Safety
    ///
    /// No other call may write any of these rows at the same time.
    pub(crate) unsafe fn fill(&self, first: usize, n: usize, f: impl FnOnce(&mut [f32])) {
        assert!(first + n <= self.rows, "rows out of range");
        if self.tokens == 1 {
            // SAFETY: rows `first..first + n` are in bounds and, by the
            // caller's guarantee, written by this call alone.
            return f(unsafe { std::slice::from_raw_parts_mut(self.ptr.add(first), n) });
        }
        // The thread's buffer, reused from task to task (taken, so that a
        // nested call would get a fresh one).
        let mut block = BLOCK.take();
        block.clear();
        block.resize(n * self.tokens, 0.0);
        f(&mut block);
        for t in 0..self.tokens {
            for (r, &v) in block[t..].iter().step_by(self.tokens).enumerate() {
                // SAFETY: as above, element `(t, first + r)` of the output.
                unsafe { *self.ptr.add(t * self.rows + first + r) = v };
            }
        }
        BLOCK.set(block);
    }
}

thread_local! {
    /// Columns of [`RowRuns::fill`] before they are transposed into place.
    static BLOCK: Cell<Vec<f32>> = const { Cell::new(Vec::new()) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_sums_are_the_same_on_any_number_of_threads() {
        let values: Vec<f32> = (0..3 * PAR_ELEMS + 7).map(|i| ((i * 7919 % 1013) as f32 - 506.0) * 1e-3).collect();
        let in_order = values.chunks(SUM_CHUNK).map(|c| c.iter().sum::<f32>()).fold(0.0f32, |s, c| s + c);
        for threads in [1, 2, 3, 4] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            assert_eq!(pool.install(|| par_sum_by(&values, |x| x)).to_bits(), in_order.to_bits(), "{threads} threads");
        }
    }

    /// The tasks of a batch cover every row once and write whole cache lines
    /// of every token's output row, whatever the alignment of the output;
    /// single tokens keep runs of `rows_per_task` rows from the first.
    #[test]
    fn batch_tasks_cover_whole_cache_lines() {
        for (rows, tokens) in [(2048, 1), (40, 1), (2048, 2), (2048, 128), (6144, 256), (1024, 7), (40, 3), (24, 5), (17, 4)] {
            let mut y = vec![0.0f32; (rows + LINE_ROWS) * tokens];
            for skew in 0..LINE_ROWS {
                let at = y[skew..].as_ptr().addr();
                let tasks = RowRuns::new(&mut y[skew..skew + rows * tokens], rows, tokens).tasks(2048, rows * 2048 * tokens);
                let per_task = rows_per_task(rows * 2048 * tokens, 2048, tokens);
                let mut next = 0;
                for k in 0..tasks.count() {
                    let (first, n) = tasks.get(k);
                    assert_eq!(first, next, "{rows}×{tokens}, skew {skew}: task {k}");
                    assert!(n > 0);
                    next = first + n;
                    if k > 0 && tokens > 1 && rows % LINE_ROWS == 0 {
                        assert_eq!((at + first * F32_BYTES) % LINE_BYTES, 0, "{rows}×{tokens}, skew {skew}: task {k}");
                    }
                    if tokens == 1 {
                        assert_eq!(first, k * per_task);
                    }
                }
                assert_eq!(next, rows, "{rows}×{tokens}, skew {skew}");
                assert!(tokens == 1 || per_task.is_multiple_of(LINE_ROWS));
            }
        }
    }

    /// Maps into recycled buffers (NaN in tests) give what maps into new ones do.
    #[test]
    fn maps_overwrite_recycled_outputs() {
        let a: Vec<f32> = (0..PAR_ELEMS + 5).map(|i| i as f32 * 0.25 - 100.0).collect();
        let b: Vec<f32> = a.iter().map(|x| x.sin()).collect();
        let maps = || (par_map(&a, |x| x * 2.0 + 1.0), par_zip_map(&a, &b, |x, y| x * y));
        let fresh = buffers::unrecycled(maps);
        let _scope = buffers::Recycling::enter();
        for _ in 0..2 {
            buffers::recycle(vec![0.0; a.len()]);
        }
        assert_eq!(maps(), fresh);
    }
}
