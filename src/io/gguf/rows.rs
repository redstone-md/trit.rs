//! Row access to a stored matrix, in the row order of the model's parameters.

use super::dequant::dequantize_row;
use super::tensor::TensorInfo;
use crate::storage::ByteStorage;
use crate::Result;

/// Where llama.cpp's converter moved the rows of a matrix (or the values of
/// a bias).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RowOrder {
    /// q and k rows of `llama` models: ggml rotates neighbouring pairs of a
    /// head's `width` rows, HuggingFace (and trit) rows `width / 2` apart.
    Rotary { width: usize },
}

impl RowOrder {
    /// The order of the q or k projection of `heads` heads with `rows` rows,
    /// unless they do not split into heads of even width (such a tensor
    /// fails the shape check of its projection).
    pub(super) fn rotary(rows: usize, heads: usize) -> Option<Self> {
        let width = rows.checked_div(heads)?;
        (rows.is_multiple_of(heads) && width.is_multiple_of(2) && width > 0).then_some(Self::Rotary { width })
    }

    /// The stored row that holds row `row` of the parameter.
    fn stored(self, row: usize) -> usize {
        match self {
            Self::Rotary { width } => {
                let (head, i) = (row - row % width, row % width);
                head + if i < width / 2 { 2 * i } else { 2 * i - width + 1 }
            }
        }
    }
}

/// The rows of one stored matrix.
pub(super) struct Rows {
    ty: u32,
    bytes: ByteStorage,
    row_bytes: usize,
    rows: usize,
    cols: usize,
    order: Option<RowOrder>,
}

impl Rows {
    /// The rows of `t`, whose data is `bytes`, stored in `order`.
    pub(super) fn new(t: &TensorInfo, bytes: ByteStorage, order: Option<RowOrder>) -> Result<Self> {
        let (rows, cols) = t.matrix_shape()?;
        Ok(Self { ty: t.ty, row_bytes: t.encoded_row_bytes(cols)?, bytes, rows, cols, order })
    }

    pub(super) fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Dequantise row `row` of the parameter into `out`.
    pub(super) fn read(&self, row: usize, out: &mut [f32]) {
        let r = self.order.map_or(row, |o| o.stored(row));
        let bytes = &self.bytes[r * self.row_bytes..(r + 1) * self.row_bytes];
        dequantize_row(self.ty, bytes, out).expect("validated GGUF tensor row");
    }

    /// Every value; the order of a vector is that of its values.
    pub(super) fn to_vec(&self) -> Vec<f32> {
        let mut out = vec![0.0; self.rows * self.cols];
        match self.order {
            Some(order) if self.rows == 1 => {
                let mut stored = out.clone();
                dequantize_row(self.ty, &self.bytes, &mut stored).expect("validated GGUF tensor row");
                out.iter_mut().enumerate().for_each(|(i, x)| *x = stored[order.stored(i)]);
            }
            _ => out.chunks_exact_mut(self.cols).enumerate().for_each(|(r, dst)| self.read(r, dst)),
        }
        out
    }
}
