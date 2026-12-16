//! Views and layout: reshapes, permutations, slices and concatenation.

use crate::tensor::shape::strided_offsets;
use crate::tensor::{Backward, Ctx, DimSplit, PassThrough, Shape, Tensor};

struct PermuteBackward {
    out_shape: Shape,
    inverse: Vec<usize>,
}

impl Backward for PermuteBackward {
    fn name(&self) -> &'static str {
        "PermuteBackward"
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        vec![Some(permute_data(grad, &self.out_shape, &self.inverse).0)]
    }
}

/// Copy `data` (shape `shape`) into the axis order `perm`.
pub(crate) fn permute_data(data: &[f32], shape: &Shape, perm: &[usize]) -> (Vec<f32>, Shape) {
    let dims = shape.dims();
    let out_dims: Vec<usize> = perm.iter().map(|&p| dims[p]).collect();
    let in_strides = shape.strides();
    let src_strides: Vec<usize> = perm.iter().map(|&p| in_strides[p]).collect();
    let nd = out_dims.len();
    if nd == 0 || data.is_empty() {
        return (data.to_vec(), Shape::new(out_dims));
    }
    // Walk all leading output axes; the last one is a tight strided inner loop.
    let (last, last_stride) = (out_dims[nd - 1], src_strides[nd - 1]);
    let mut out = Vec::with_capacity(data.len());
    for base in strided_offsets(&out_dims[..nd - 1], &src_strides[..nd - 1]) {
        out.extend((0..last).map(|j| data[base + j * last_stride]));
    }
    (out, Shape::new(out_dims))
}

struct NarrowBackward {
    split: DimSplit,
    start: usize,
    len: usize,
}

impl Backward for NarrowBackward {
    fn name(&self) -> &'static str {
        "NarrowBackward"
    }

    fn backward(&self, _ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let mut out = vec![0.0; self.split.outer * self.split.block()];
        self.split.insert(&mut out, grad, self.start, self.len);
        vec![Some(out)]
    }
}

struct CatBackward {
    /// Split of the concatenated output around the cat dimension.
    split: DimSplit,
    sizes: Vec<usize>,
}

impl Backward for CatBackward {
    fn name(&self) -> &'static str {
        "CatBackward"
    }

    fn backward(&self, ctx: &Ctx<'_>, grad: &[f32]) -> Vec<Option<Vec<f32>>> {
        let mut offset = 0;
        self.sizes
            .iter()
            .enumerate()
            .map(|(i, &len)| {
                let start = offset;
                offset += len;
                ctx.grad_for(i, || self.split.extract(grad, start, len))
            })
            .collect()
    }
}

impl Tensor {
    /// Same data, new shape (shares storage).
    pub fn reshape(&self, shape: impl Into<Shape>) -> Tensor {
        let shape = shape.into();
        assert_eq!(shape.numel(), self.numel(), "cannot reshape {} into {shape}", self.shape());
        self.view_op(shape, PassThrough("ReshapeBackward"))
    }

    /// Flatten to 1-D.
    pub fn flatten(&self) -> Tensor {
        self.reshape(self.numel())
    }

    /// Insert a singleton dimension at `dim`.
    pub fn unsqueeze(&self, dim: isize) -> Tensor {
        let d = Shape::normalize_for_rank(dim, self.ndim() + 1)
            .unwrap_or_else(|| panic!("unsqueeze dimension {dim} out of range for shape {}", self.shape()));
        let mut dims = self.dims().to_vec();
        dims.insert(d, 1);
        self.reshape(dims)
    }

    /// Remove a singleton dimension.
    pub fn squeeze(&self, dim: isize) -> Tensor {
        let d = self.shape().normalize(dim);
        assert_eq!(self.dims()[d], 1, "squeeze of non-singleton dimension");
        let mut dims = self.dims().to_vec();
        dims.remove(d);
        self.reshape(dims)
    }

    /// Reorder axes: output axis `i` is input axis `perm[i]`, and `perm`
    /// must name every axis exactly once.
    pub fn permute(&self, perm: &[usize]) -> Tensor {
        let n = self.ndim();
        assert_eq!(perm.len(), n, "permute(): {perm:?} does not order the {n} axes of shape {}", self.shape());
        let mut inverse = vec![usize::MAX; n];
        for (i, &p) in perm.iter().enumerate() {
            assert!(p < n, "permute(): axis {p} out of range for shape {}", self.shape());
            assert!(inverse[p] == usize::MAX, "permute(): axis {p} repeated in {perm:?}");
            inverse[p] = i;
        }
        let (data, shape) = permute_data(&self.data(), self.shape(), perm);
        let op = PermuteBackward { out_shape: shape.clone(), inverse };
        Tensor::from_op(data, shape, op, vec![self.clone()])
    }

    /// Swap two axes.
    pub fn transpose(&self, d0: isize, d1: isize) -> Tensor {
        let (a, b) = (self.shape().normalize(d0), self.shape().normalize(d1));
        let mut perm: Vec<usize> = (0..self.ndim()).collect();
        perm.swap(a, b);
        self.permute(&perm)
    }

    /// Matrix transpose of a 2-D tensor.
    pub fn t(&self) -> Tensor {
        assert_eq!(self.ndim(), 2, "t() expects a 2-D tensor");
        self.transpose(0, 1)
    }

    /// Slice `len` elements starting at `start` along `dim`.
    pub fn narrow(&self, dim: isize, start: usize, len: usize) -> Tensor {
        let (d, split) = self.shape().dim_split(dim);
        assert!(start + len <= split.size, "narrow out of range");
        let out = split.extract(&self.data(), start, len);
        let mut dims = self.dims().to_vec();
        dims[d] = len;
        Tensor::from_op(out, dims, NarrowBackward { split, start, len }, vec![self.clone()])
    }

    /// Split into chunks of `size` along `dim` (last chunk may be smaller).
    pub fn split(&self, size: usize, dim: isize) -> Vec<Tensor> {
        let total = self.size(dim);
        (0..total).step_by(size).map(|s| self.narrow(dim, s, size.min(total - s))).collect()
    }

    /// Concatenate tensors along `dim`.
    pub fn cat(tensors: &[Tensor], dim: isize) -> Tensor {
        assert!(!tensors.is_empty(), "cat of an empty list");
        let first = tensors[0].shape();
        let d = first.normalize(dim);
        for t in tensors {
            let ok = t.ndim() == first.ndim() && t.dims().iter().zip(first.dims()).enumerate().all(|(i, (a, b))| i == d || a == b);
            assert!(ok, "cat shape mismatch: {} vs {}", t.shape(), first);
        }
        let sizes: Vec<usize> = tensors.iter().map(|t| t.dims()[d]).collect();
        let mut dims = first.dims().to_vec();
        dims[d] = sizes.iter().sum();
        let split = Shape::new(dims.clone()).split_at_dim(d);
        let mut out = vec![0.0; split.outer * split.block()];
        let mut start = 0;
        for (t, &len) in tensors.iter().zip(&sizes) {
            split.insert(&mut out, &t.data(), start, len);
            start += len;
        }
        Tensor::from_op(out, dims, CatBackward { split, sizes }, tensors.to_vec())
    }

    /// Stack equally shaped tensors along a new leading dimension.
    pub fn stack(tensors: &[Tensor]) -> Tensor {
        let parts: Vec<Tensor> = tensors.iter().map(|t| t.unsqueeze(0)).collect();
        Tensor::cat(&parts, 0)
    }
}
