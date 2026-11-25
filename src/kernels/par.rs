//! Size-gated rayon helpers shared by element-wise code paths.

use rayon::prelude::*;

use super::gemm::transpose;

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

/// Output rows per rayon task in row-parallel matrix kernels.
const MIN_ROWS_PER_TASK: usize = 8;

/// Evaluate `f(state, j, out_column)` for every weight row `j < rows` in
/// parallel, writing a `[tokens, rows]` result. `init` creates per-task scratch.
pub fn for_each_output<S>(
    rows: usize,
    tokens: usize,
    y: &mut [f32],
    init: impl Fn() -> S + Sync + Send,
    f: impl Fn(&mut S, usize, &mut [f32]) + Sync + Send,
) {
    assert_eq!(y.len(), tokens * rows, "output buffer has wrong size");
    let run = |yt: &mut [f32]| {
        yt.par_chunks_mut(tokens).enumerate().with_min_len(MIN_ROWS_PER_TASK).for_each_init(&init, |state, (j, col)| f(state, j, col));
    };
    if tokens == 1 {
        run(y);
    } else {
        let mut yt = vec![0.0; rows * tokens];
        run(&mut yt);
        y.copy_from_slice(&transpose(&yt, rows, tokens));
    }
}
