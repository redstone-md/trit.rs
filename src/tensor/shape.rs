//! Tensor shapes, dimension normalisation and broadcasting.

use std::fmt;

use crate::{Result, TritError};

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

    pub fn numel(&self) -> usize {
        self.0.iter().product()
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

    /// Resolve a possibly negative dimension index.
    pub fn normalize(&self, dim: isize) -> usize {
        let n = self.0.len() as isize;
        let d = if dim < 0 { dim + n } else { dim };
        assert!(d >= 0 && d < n.max(1), "dimension {dim} out of range for shape {self}");
        d as usize
    }

    /// Split around `dim` into `(outer, size, inner)` for lane-wise kernels.
    pub fn split_at_dim(&self, dim: usize) -> (usize, usize, usize) {
        let outer = self.0[..dim].iter().product();
        let inner = self.0[dim + 1..].iter().product();
        (outer, self.0[dim], inner)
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
                _ => return Err(TritError::shape(format!("cannot broadcast {self} with {other}"))),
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
        let mut idx = Vec::with_capacity(out.numel());
        let mut counter = vec![0usize; n];
        let mut offset = 0usize;
        for _ in 0..out.numel() {
            idx.push(offset);
            for d in (0..n).rev() {
                counter[d] += 1;
                offset += eff[d];
                if counter[d] < od[d] {
                    break;
                }
                offset -= eff[d] * od[d];
                counter[d] = 0;
            }
        }
        Self::Index(idx)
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
                for chunk in grad.chunks(*n) {
                    out.iter_mut().zip(chunk).for_each(|(o, g)| *o += g);
                }
                out
            }
            Self::Index(v) => {
                let mut out = vec![0.0; numel];
                for (g, &i) in grad.iter().zip(v) {
                    out[i] += g;
                }
                out
            }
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
    fn strides_and_split() {
        let s = Shape::from([2, 3, 4]);
        assert_eq!(s.strides(), vec![12, 4, 1]);
        assert_eq!(s.split_at_dim(1), (2, 3, 4));
        assert_eq!(s.normalize(-1), 2);
        assert_eq!(s.reduced(1, false), Shape::from([2, 4]));
    }
}
