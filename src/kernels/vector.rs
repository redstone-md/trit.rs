//! Level-1 vector routines shared by all kernels.
//!
//! The routines are generic over the element type of the second operand so
//! that `f32 × f32` and `f32 × i8` (ternary) variants share one unrolled body;
//! monomorphisation produces the same code as hand-written copies.

const LANES: usize = 8;

/// 8-lane unrolled dot product (auto-vectorises to AVX/NEON).
#[inline(always)]
pub fn dot_with<T: Copy + Into<f32>>(a: &[f32], b: &[T]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0f32; LANES];
    let chunks = n / LANES;
    for c in 0..chunks {
        let (x, y) = (&a[c * LANES..(c + 1) * LANES], &b[c * LANES..(c + 1) * LANES]);
        for l in 0..LANES {
            acc[l] += x[l] * y[l].into();
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for i in chunks * LANES..n {
        s += a[i] * b[i].into();
    }
    s
}

/// `Σ a[i] · b[i]`.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    dot_with(a, b)
}

/// `y += alpha · x`.
#[inline(always)]
pub fn axpy_with<T: Copy + Into<f32>>(alpha: f32, x: &[T], y: &mut [f32]) {
    y.iter_mut().zip(x).for_each(|(y, &x)| *y += alpha * x.into());
}

/// Element-wise loops for the widest vectors of the CPU: on x86-64 a copy
/// compiled for AVX2 runs where there is one, with the same results. Their
/// bodies index, since iterators are not inlined into that copy.
macro_rules! in_vectors {
    ($(#[$doc:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)? $body:block) => {
        $(#[$doc])*
        #[inline]
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn portable($($arg: $ty),*) $(-> $ret)? $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                unsafe fn avx2($($arg: $ty),*) $(-> $ret)? {
                    portable($($arg),*)
                }
                if $crate::kernels::half::has_simd() {
                    // SAFETY: AVX2 was detected.
                    return unsafe { avx2($($arg),*) };
                }
            }
            portable($($arg),*)
        }
    };
}
pub(crate) use in_vectors;

in_vectors! {
    /// `y += alpha · x`.
    pub fn axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
        let n = x.len().min(y.len());
        let (x, y) = (&x[..n], &mut y[..n]);
        for i in 0..n {
            y[i] += alpha * x[i];
        }
    }
}

in_vectors! {
    /// `y += alpha · (scale · x)`.
    pub fn axpy_scaled(alpha: f32, scale: f32, x: &[f32], y: &mut [f32]) {
        let n = x.len().min(y.len());
        let (x, y) = (&x[..n], &mut y[..n]);
        for i in 0..n {
            y[i] += alpha * (x[i] * scale);
        }
    }
}

in_vectors! {
    /// `y = scale · y + alpha · x`.
    pub fn scale_add(scale: f32, alpha: f32, x: &[f32], y: &mut [f32]) {
        let n = x.len().min(y.len());
        let (x, y) = (&x[..n], &mut y[..n]);
        for i in 0..n {
            y[i] = y[i] * scale + alpha * x[i];
        }
    }
}

/// `dst += src`.
#[inline]
pub fn add_assign(dst: &mut [f32], src: &[f32]) {
    dst.iter_mut().zip(src).for_each(|(d, s)| *d += s);
}

/// Add every `width`-long row of `src` into `dst`.
#[inline]
pub fn sum_rows_into(src: &[f32], width: usize, dst: &mut [f32]) {
    src.chunks(width).for_each(|row| add_assign(dst, row));
}

/// `out[index[i]] += values[i]` into a fresh buffer of `len` elements.
pub fn scatter_add(values: &[f32], index: &[usize], len: usize) -> Vec<f32> {
    let mut out = vec![0.0; len];
    for (v, &i) in values.iter().zip(index) {
        out[i] += v;
    }
    out
}

/// `dx[t, i] += Σ_j dy[t, j] · W[j, i]` for a `(rows, cols)` matrix whose
/// rows `row(j, out)` dequantises.
pub fn accumulate_rows(dy: &[f32], tokens: usize, (out, inp): (usize, usize), row: impl Fn(usize, &mut [f32]), dx: &mut [f32]) {
    assert_eq!(dy.len(), tokens * out);
    assert_eq!(dx.len(), tokens * inp);
    let mut values = vec![0.0f32; inp];
    for j in 0..out {
        row(j, &mut values);
        for (t, dst) in dx.chunks_mut(inp).enumerate() {
            let g = dy[t * out + j];
            if g != 0.0 {
                axpy(g, &values, dst);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn element_wise_loops() {
        let (x, y): (Vec<f32>, Vec<f32>) = (0..37).map(|i| (i as f32 * 0.3 - 4.0, 2.0 - i as f32 * 0.1)).unzip();
        let check = |run: &dyn Fn(&mut [f32]), one: &dyn Fn(f32, f32) -> f32| {
            let mut got = y.clone();
            run(&mut got);
            assert_eq!(got, x.iter().zip(&y).map(|(&x, &y)| one(x, y)).collect::<Vec<_>>());
        };
        check(&|y| axpy(1.7, &x, y), &|x, y| y + 1.7 * x);
        check(&|y| axpy_scaled(1.7, 0.9, &x, y), &|x, y| y + 1.7 * (x * 0.9));
        check(&|y| scale_add(0.9, 1.7, &x, y), &|x, y| y * 0.9 + 1.7 * x);
    }

    #[test]
    fn generic_dot_matches_for_both_types() {
        let a: Vec<f32> = (0..19).map(|i| i as f32 * 0.5).collect();
        let w: Vec<i8> = (0..19).map(|i| (i % 3) as i8 - 1).collect();
        let wf: Vec<f32> = w.iter().map(|&v| v as f32).collect();
        assert_eq!(dot_with(&a, &w), dot(&a, &wf));
        let mut y = vec![1.0; 3];
        axpy_with(2.0, &[1i8, -1, 0], &mut y);
        assert_eq!(y, vec![3.0, -1.0, 1.0]);
        let mut s = vec![0.0; 2];
        sum_rows_into(&[1.0, 2.0, 3.0, 4.0], 2, &mut s);
        assert_eq!(s, vec![4.0, 6.0]);
        assert_eq!(scatter_add(&[1.0, 2.0, 3.0], &[1, 0, 1], 2), vec![2.0, 4.0]);
    }
}
