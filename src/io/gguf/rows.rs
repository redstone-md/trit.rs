//! Row access to a stored matrix, in the row and column order of the model's
//! parameters.

use super::dequant::{dequantize_i2_s, dequantize_row, i2_s_scale};
use super::names::{QWEN35, QWEN4};
use super::tensor::{codebook_of, TensorInfo, I2_S};
use super::GgufModel;
use crate::nn::RowTable;
use crate::quant::CodebookMatrix;
use crate::storage::ByteStorage;
use crate::{Result, TritError};

/// Where llama.cpp's converter moved the rows (or columns) of a matrix, or
/// the values of a vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Order {
    /// q and k rows of `llama` models: ggml rotates neighbouring pairs of a
    /// head's `width` rows, HuggingFace (and trit) rows `width / 2` apart.
    Rotary { width: usize },
    /// Value heads of Gated DeltaNet, `width` rows each from row `first` on:
    /// trit keeps the `per_key` heads of a key head together, ggml repeats
    /// the `key_heads` key heads `per_key` times.
    ValueHeads { first: usize, key_heads: usize, per_key: usize, width: usize },
}

impl Order {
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
            Self::ValueHeads { first, .. } if row < first => row,
            Self::ValueHeads { first, key_heads, per_key, width } => {
                let (head, i) = ((row - first) / width, (row - first) % width);
                first + (head % per_key * key_heads + head / per_key) * width + i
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
    order: Option<Order>,
    columns: Option<Order>,
    /// Scale of the whole matrix, for `i2_s`.
    scale: Option<f32>,
}

impl Rows {
    /// The rows of `t`, whose data is `bytes`, stored with its rows and
    /// columns in the orders `(rows, columns)`.
    fn new(t: &TensorInfo, bytes: ByteStorage, (order, columns): (Option<Order>, Option<Order>)) -> Result<Self> {
        let (rows, cols) = t.matrix_shape()?;
        let row_bytes = t.encoded_row_bytes(cols)?;
        let scale = (t.ty == I2_S).then(|| i2_s_scale(&bytes, rows * row_bytes)).transpose()?;
        Ok(Self { ty: t.ty, row_bytes, bytes, rows, cols, order, columns, scale })
    }

    pub(super) fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Dequantise row `row` of the parameter into `out`.
    pub(super) fn read(&self, row: usize, out: &mut [f32]) {
        self.read_stored(self.order.map_or(row, |o| o.stored(row)), out);
        if let Some(columns) = self.columns {
            let stored = out.to_vec();
            out.iter_mut().enumerate().for_each(|(i, x)| *x = stored[columns.stored(i)]);
        }
    }

    /// Dequantise the row stored at `r` into `out`.
    fn read_stored(&self, r: usize, out: &mut [f32]) {
        let bytes = &self.bytes[r * self.row_bytes..(r + 1) * self.row_bytes];
        match self.scale {
            Some(scale) => dequantize_i2_s(bytes, scale, out),
            None => dequantize_row(self.ty, bytes, out).expect("validated GGUF tensor row"),
        }
    }

    /// Whether the columns are in another order than the parameter's.
    pub(super) fn columns_moved(&self) -> bool {
        self.columns.is_some()
    }

    /// The matrix in the codebook encoding it is stored in, if it is one: used
    /// in place, or from a copy with its rows in the parameter's order.
    pub(super) fn codebook(self) -> Option<Result<CodebookMatrix>> {
        let codebook = codebook_of(self.ty)?;
        if self.columns.is_some() {
            return Some(Err(TritError::format("the columns of a matrix in a codebook encoding cannot be reordered")));
        }
        let bytes = match self.order {
            Some(order) => {
                let row = |r: usize| &self.bytes[order.stored(r) * self.row_bytes..][..self.row_bytes];
                ByteStorage::owned((0..self.rows).flat_map(row).copied().collect())
            }
            None => self.bytes,
        };
        Some(CodebookMatrix::from_storage(bytes, codebook, self.rows, self.cols))
    }

    /// Every value; the order of a vector is that of its values.
    pub(super) fn to_vec(&self) -> Vec<f32> {
        let mut out = vec![0.0; self.rows * self.cols];
        match self.order {
            Some(order) if self.rows == 1 => {
                let mut stored = out.clone();
                self.read_stored(0, &mut stored);
                out.iter_mut().enumerate().for_each(|(i, x)| *x = stored[order.stored(i)]);
            }
            _ => out.chunks_exact_mut(self.cols).enumerate().for_each(|(r, dst)| self.read(r, dst)),
        }
        out
    }
}

impl RowTable for Rows {
    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    fn read_ahead(&self, rows: &[usize]) {
        rows.iter().for_each(|r| self.bytes.advise(r * self.row_bytes..(r + 1) * self.row_bytes));
    }

    fn read(&self, row: usize, out: &mut [f32]) {
        Rows::read(self, row, out);
    }
}

impl GgufModel {
    /// The rows of `t`, holding the parameter `name`.
    pub(super) fn rows(&self, name: &str, t: &TensorInfo) -> Result<Rows> {
        Rows::new(t, self.storage(t), self.orders(name, t))
    }

    /// The orders llama.cpp's converter gave the rows and columns of the
    /// parameter `name`, where it moved them.
    pub(super) fn orders(&self, name: &str, t: &TensorInfo) -> (Option<Order>, Option<Order>) {
        let Ok((rows, cols)) = t.matrix_shape() else { return (None, None) };
        // The values of a vector move as the rows of a matrix do.
        let rows = if rows == 1 { cols } else { rows };
        let Some((module, leaf)) = name.strip_prefix("layers.").and_then(|n| n.split_once('.')?.1.split_once('.')) else {
            return (None, None);
        };
        let c = &self.config;
        match (self.arch.as_str(), module, leaf) {
            ("llama", "self_attn", "q_proj.weight" | "q_proj.bias") => (Order::rotary(rows, c.num_heads), None),
            ("llama", "self_attn", "k_proj.weight" | "k_proj.bias") => (Order::rotary(rows, c.num_kv_heads), None),
            (QWEN35 | QWEN4, "linear_attn", _) => {
                let Some(l) = c.linear_attention else { return (None, None) };
                let order = |first: usize, width: usize, len: usize| {
                    let per_key = l.value_heads / l.key_heads;
                    // A tensor of another size fails the shape check of its parameter.
                    (per_key > 1 && len == first + l.value_heads * width).then_some(Order::ValueHeads {
                        first,
                        key_heads: l.key_heads,
                        per_key,
                        width,
                    })
                };
                match leaf {
                    "in_proj_qkv.weight" | "conv1d.weight" => (order(2 * l.key_size(), l.value_dim, rows), None),
                    "in_proj_z.weight" => (order(0, l.value_dim, rows), None),
                    "in_proj_a.weight" | "in_proj_b.weight" | "A_log" | "dt_bias" => (order(0, 1, rows), None),
                    // A weight folded with a Hadamard rotation of its inputs
                    // cannot have them reordered: the converter left it as it was.
                    "out_proj.weight" if !self.is_folded(name) => (None, order(0, l.value_dim, cols)),
                    _ => (None, None),
                }
            }
            _ => (None, None),
        }
    }
}
