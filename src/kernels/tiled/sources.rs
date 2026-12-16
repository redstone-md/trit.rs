//! [`PanelSource`]s of `f32`, `f16` / `bf16` and `q8` matrices.

use super::{PanelSource, KC, NR};
use crate::dtype::{Half, HALF_BYTES};
use crate::kernels::half;
use crate::quant::{HalfMatrix, Q8Matrix, Q8_BLOCK};

/// Pack a panel from row segments: `segment(j, k0, out)` widens `B[j][k0 .. k0 + out.len()]`.
fn pack_rows(j0: usize, width: usize, k0: usize, depth: usize, panel: &mut [f32], segment: impl Fn(usize, usize, &mut [f32])) {
    let mut row = [0.0f32; KC];
    for c in 0..width {
        segment(j0 + c, k0, &mut row[..depth]);
        for (kk, &v) in row[..depth].iter().enumerate() {
            panel[kk * NR + c] = v;
        }
    }
}

/// Row-major `f32` rows: `B[j][k] = data[offset + j · stride + k]`.
pub struct Rows<'a> {
    pub data: &'a [f32],
    pub rows: usize,
    pub depth: usize,
    pub stride: usize,
    pub offset: usize,
}

impl<'a> Rows<'a> {
    /// A contiguous `rows × depth` matrix.
    pub fn new(data: &'a [f32], rows: usize, depth: usize) -> Self {
        assert_eq!(rows.checked_mul(depth), Some(data.len()), "matrix buffer has wrong size");
        Self { data, rows, depth, stride: depth, offset: 0 }
    }
}

impl PanelSource for Rows<'_> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn depth(&self) -> usize {
        self.depth
    }

    fn pack(&self, j0: usize, width: usize, k0: usize, depth: usize, panel: &mut [f32]) {
        pack_rows(j0, width, k0, depth, panel, |j, k0, out| {
            let at = self.offset + j * self.stride + k0;
            out.copy_from_slice(&self.data[at..at + out.len()]);
        })
    }
}

/// The transpose of row-major `f32` data: `B[j][k] = data[offset + k · stride + j]`
/// (e.g. the values of attention, `O = P · V`).
pub struct Columns<'a> {
    pub data: &'a [f32],
    pub rows: usize,
    pub depth: usize,
    pub stride: usize,
    pub offset: usize,
}

impl PanelSource for Columns<'_> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn depth(&self) -> usize {
        self.depth
    }

    fn pack(&self, j0: usize, width: usize, k0: usize, depth: usize, panel: &mut [f32]) {
        for kk in 0..depth {
            let at = self.offset + (k0 + kk) * self.stride + j0;
            panel[kk * NR..kk * NR + width].copy_from_slice(&self.data[at..at + width]);
        }
    }
}

impl PanelSource for HalfMatrix {
    fn rows(&self) -> usize {
        HalfMatrix::rows(self)
    }

    fn depth(&self) -> usize {
        self.cols()
    }

    fn pack(&self, j0: usize, width: usize, k0: usize, depth: usize, panel: &mut [f32]) {
        let h = self.half();
        pack_rows(j0, width, k0, depth, panel, |j, k0, out| {
            out.fill(0.0);
            // A SIMD widening (`out += 1 · w`).
            half::axpy(h, 1.0, &self.row(j)[k0 * HALF_BYTES..], out);
        })
    }
}

impl PanelSource for Q8Matrix {
    fn rows(&self) -> usize {
        Q8Matrix::rows(self)
    }

    fn depth(&self) -> usize {
        self.cols()
    }

    fn pack(&self, j0: usize, width: usize, k0: usize, depth: usize, panel: &mut [f32]) {
        pack_rows(j0, width, k0, depth, panel, |j, k0, out| {
            let (codes, scales) = (self.row(j), self.row_scales(j));
            for (i, o) in out.iter_mut().enumerate() {
                let k = k0 + i;
                *o = codes[k] as f32 * Half::F16.get(scales, k / Q8_BLOCK);
            }
        })
    }
}
