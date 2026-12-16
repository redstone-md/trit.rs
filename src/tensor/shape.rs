//! Tensor shapes, dimension normalisation and broadcasting.

use std::fmt;

use crate::kernels::vector::{scatter_add, sum_rows_into};
use crate::{bail, Result};

/// Dimensions of a contiguous row-major tensor.
#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct Shape(Vec<usize>);

impl Shape {
    pub fn new(dims: Vec<usize>) -> Self {
        Self(dims)
    }

    pub fn scalar() -> Self {
        Self(Vec::new())
    }

    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    pub fn ndim(&self) -> usize {
        self.0.len()
    }

    /// Number of elements; panics where [`Shape::checked_numel`] is `None`.
    pub fn numel(&self) -> usize {
        self.checked_numel().unwrap_or_else(|| panic!("shape {self} has too many elements for usize"))
    }

    /// Number of elements, or `None` if the product of the nonzero sizes
    /// overflows `usize`: an empty shape such as `[0, 2^40, 2^40]` is refused
    /// too, as products of its sizes (strides, splits around an axis) would
    /// overflow.
    pub fn checked_numel(&self) -> Option<usize> {
        let nonzero = self.0.iter().filter(|&&d| d != 0).try_fold(1usize, |n, &d| n.checked_mul(d))?;
        Some(if self.0.contains(&0) { 0 } else { nonzero })
    }

    /// Size of dimension `dim` (negative values count from the end).
    pub fn size(&self, dim: isize) -> usize {
        self.0[self.normalize(dim)]
    }

    /// Size of the last dimension (1 for scalars).
    pub fn last(&self) -> usize {
        self.0.last().copied().unwrap_or(1)
    }

    /// Row-major strides in elements.
    pub fn strides(&self) -> Vec<usize> {
        let mut strides = vec![1; self.0.len()];
        for i in (0..self.0.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * self.0[i + 1];
        }
        strides
    }

    /// Resolve a possibly negative dimension index for a tensor of `rank`
    /// dimensions (`None` when out of range).
    pub fn normalize_for_rank(dim: isize, rank: usize) -> Option<usize> {
        let n = rank as isize;
        let d = if dim < 0 { dim + n } else { dim };
        (d >= 0 && d < n.max(1)).then_some(d as usize)
    }

    /// Resolve a possibly negative dimension index.
    pub fn normalize(&self, dim: isize) -> usize {
        Self::normalize_for_rank(dim, self.ndim()).unwrap_or_else(|| panic!("dimension {dim} out of range for shape {self}"))
    }

    /// Split around `dim` into `(outer, size, inner)` for lane-wise kernels.
    pub fn split_at_dim(&self, dim: usize) -> DimSplit {
        let outer = self.0[..dim].iter().product();
        let inner = self.0[dim + 1..].iter().product();
        DimSplit { outer, size: self.0[dim], inner }
    }

    /// Normalise `dim` and split around it.
    pub fn dim_split(&self, dim: isize) -> (usize, DimSplit) {
        let d = self.normalize(dim);
        (d, self.split_at_dim(d))
    }

    /// Shape with `dim` replaced (or removed when `keepdim` is false).
    pub fn reduced(&self, dim: usize, keepdim: bool) -> Shape {
        let mut d = self.0.clone();
        if keepdim {
            d[dim] = 1;
        } else {
            d.remove(dim);
        }
        Shape(d)
    }

    /// NumPy-style broadcast of two shapes.
    pub fn broadcast(&self, other: &Shape) -> Result<Shape> {
        let n = self.ndim().max(other.ndim());
        let mut out = vec![0; n];
        for (i, o) in out.iter_mut().enumerate() {
            let a = self.dim_from_end(n - 1 - i);
            let b = other.dim_from_end(n - 1 - i);
            *o = match (a, b) {
                (x, y) if x == y => x,
                (1, y) => y,
                (x, 1) => x,
                _ => bail!(Shape, "cannot broadcast {self} with {other}"),
            };
        }
        Ok(Shape(out))
    }

    fn dim_from_end(&self, k: usize) -> usize {
        if k < self.0.len() {
            self.0[self.0.len() - 1 - k]
        } else {
            1
        }
    }

    /// Dimensions with leading singleton axes removed.
    fn trimmed(&self) -> &[usize] {
        let lead = self.0.iter().take_while(|&&d| d == 1).count();
        &self.0[lead..]
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Shape{:?}", self.0)
    }
}

impl From<Vec<usize>> for Shape {
    fn from(v: Vec<usize>) -> Self {
        Self(v)
    }
}

impl From<&[usize]> for Shape {
    fn from(v: &[usize]) -> Self {
        Self(v.to_vec())
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(v: [usize; N]) -> Self {
        Self(v.to_vec())
    }
}

impl From<&Shape> for Shape {
    fn from(s: &Shape) -> Self {
        s.clone()
    }
}

impl From<usize> for Shape {
    fn from(n: usize) -> Self {
        Self(vec![n])
    }
}

impl From<()> for Shape {
    fn from(_: ()) -> Self {
        Self::scalar()
    }
}

/// A shape viewed as `[outer, size, inner]` around one dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DimSplit {
    pub outer: usize,
    pub size: usize,
    pub inner: usize,
}

impl DimSplit {
    /// Elements of one outer block.
    pub fn block(&self) -> usize {
        self.size * self.inner
    }

    /// Copy the sub-range `start..start + len` of the split dimension out of
    /// `src` (`[outer, size, inner]` → `[outer, len, inner]`).
    pub fn extract(&self, src: &[f32], start: usize, len: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.outer * len * self.inner);
        for o in 0..self.outer {
            let from = o * self.block() + start * self.inner;
            out.extend_from_slice(&src[from..from + len * self.inner]);
        }
        out
    }

    /// Inverse of [`DimSplit::extract`]: write `part` (`[outer, len, inner]`)
    /// into `dst` at `start` along the split dimension.
    pub fn insert(&self, dst: &mut [f32], part: &[f32], start: usize, len: usize) {
        let chunk = len * self.inner;
        for o in 0..self.outer {
            let to = o * self.block() + start * self.inner;
            dst[to..to + chunk].copy_from_slice(&part[o * chunk..(o + 1) * chunk]);
        }
    }
}

/// Linear offsets visited by a row-major walk over `dims`, where advancing
/// dimension `d` moves the offset by `strides[d]` (an N-d "odometer").
pub(crate) fn strided_offsets(dims: &[usize], strides: &[usize]) -> Vec<usize> {
    let n = dims.len();
    let total: usize = dims.iter().product();
    let mut out = Vec::with_capacity(total);
    let mut counter = vec![0usize; n];
    let mut offset = 0usize;
    for _ in 0..total {
        out.push(offset);
        for d in (0..n).rev() {
            counter[d] += 1;
            offset += strides[d];
            if counter[d] < dims[d] {
                break;
            }
            offset -= strides[d] * dims[d];
            counter[d] = 0;
        }
    }
    out
}

/// Mapping from an output (broadcast) linear index to an input linear index.
#[derive(Clone, Debug)]
pub(crate) enum BroadcastMap {
    /// Input has the output shape.
    Same,
    /// Input is the output's trailing block repeated: `i % n`.
    Cycle(usize),
    /// Arbitrary broadcast, precomputed.
    Index(Vec<usize>),
}

impl BroadcastMap {
    pub fn new(out: &Shape, input: &Shape) -> Self {
        if out == input {
            return Self::Same;
        }
        let trimmed = input.trimmed();
        let od = out.dims();
        if trimmed.len() <= od.len() && od[od.len() - trimmed.len()..] == *trimmed {
            return Self::Cycle(trimmed.iter().product::<usize>().max(1));
        }
        let n = out.ndim();
        let pad = n - input.ndim();
        let in_strides = input.strides();
        let eff: Vec<usize> = (0..n).map(|i| if i < pad || input.dims()[i - pad] == 1 { 0 } else { in_strides[i - pad] }).collect();
        Self::Index(strided_offsets(od, &eff))
    }

    #[inline]
    pub fn at(&self, i: usize) -> usize {
        match self {
            Self::Same => i,
            Self::Cycle(n) => i % n,
            Self::Index(v) => v[i],
        }
    }

    /// Sum `grad` (output-shaped) down to an input with `numel` elements.
    pub fn reduce(&self, grad: &[f32], numel: usize) -> Vec<f32> {
        match self {
            Self::Same => grad.to_vec(),
            Self::Cycle(n) => {
                let mut out = vec![0.0; numel];
                sum_rows_into(grad, *n, &mut out);
                out
            }
            Self::Index(v) => scatter_add(grad, v, numel),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcasting_rules() {
        let a = Shape::from([2, 1, 3]);
        let b = Shape::from([4, 1]);
        assert_eq!(a.broadcast(&b).unwrap(), Shape::from([2, 4, 3]));
        assert!(Shape::from([2, 3]).broadcast(&Shape::from([4])).is_err());
    }

    #[test]
    fn broadcast_map_general() {
        let out = Shape::from([2, 3]);
        let col = Shape::from([2, 1]);
        let m = BroadcastMap::new(&out, &col);
        let idx: Vec<usize> = (0..6).map(|i| m.at(i)).collect();
        assert_eq!(idx, vec![0, 0, 0, 1, 1, 1]);
        assert_eq!(m.reduce(&[1.0; 6], 2), vec![3.0, 3.0]);
        let row = BroadcastMap::new(&out, &Shape::from([1, 3]));
        assert!(matches!(row, BroadcastMap::Cycle(3)));
    }

    #[test]
    fn element_counts_that_overflow_are_refused() {
        use crate::tensor::Tensor;
        let huge = 1usize << (usize::BITS / 2);
        assert_eq!(Shape::from([2, 3, 4]).checked_numel(), Some(24));
        assert_eq!(Shape::from([2, 0, 4]).checked_numel(), Some(0));
        assert_eq!(Shape::scalar().checked_numel(), Some(1));
        // `huge²` wraps to 0, the length of the empty data.
        for dims in [vec![huge, huge], vec![0, huge, huge], vec![huge, huge, 0]] {
            assert_eq!(Shape::new(dims.clone()).checked_numel(), None, "{dims:?}");
            assert!(Tensor::try_from_vec(vec![], dims.clone()).is_err(), "{dims:?}");
        }
        let message = crate::testing::panic_message(|| Shape::new(vec![huge, huge]).numel());
        assert!(message.is_some_and(|m| m.contains("too many elements")));
    }

    #[test]
    fn strides_and_split() {
        let s = Shape::from([2, 3, 4]);
        assert_eq!(s.strides(), vec![12, 4, 1]);
        assert_eq!(s.split_at_dim(1), DimSplit { outer: 2, size: 3, inner: 4 });
        let blk = DimSplit { outer: 2, size: 3, inner: 1 };
        let part = blk.extract(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], 1, 2);
        assert_eq!(part, vec![1.0, 2.0, 4.0, 5.0]);
        let mut back = vec![0.0; 6];
        blk.insert(&mut back, &part, 1, 2);
        assert_eq!(back, vec![0.0, 1.0, 2.0, 0.0, 4.0, 5.0]);
        assert_eq!(s.normalize(-1), 2);
        assert_eq!(s.reduced(1, false), Shape::from([2, 4]));
    }
}
