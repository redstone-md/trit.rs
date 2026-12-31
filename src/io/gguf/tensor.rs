//! GGUF tensor descriptors and the table of supported encodings.

use std::collections::BTreeMap;

use crate::quant::Codebook;
use crate::{bail, Result, TritError};

#[derive(Debug, Clone)]
pub(super) struct TensorInfo {
    /// GGML dimensions (`ne[0]` is contiguous); matrices are exposed reversed.
    pub(super) dims: Vec<usize>,
    pub(super) ty: u32,
    /// Of its data within that of its file, the `shard`-th of the model.
    pub(super) offset: usize,
    pub(super) shard: usize,
}

impl TensorInfo {
    pub(super) fn matrix_shape(&self) -> Result<(usize, usize)> {
        // Higher ranks are matrices when all but two dimensions are units: a
        // depthwise convolution stored as [kernel, 1, channels, 1], a
        // per-head vector as [1, heads, 1, 1].
        let dims: Vec<usize> =
            if self.dims.len() > 2 { self.dims.iter().copied().filter(|&d| d != 1).collect() } else { self.dims.clone() };
        match dims[..] {
            [] => Ok((1, 1)),
            [cols] => Ok((1, cols)),
            [cols, rows] => Ok((rows, cols)),
            _ => bail!(Format, "GGUF tensors with shape {:?} are not supported for language-model weights", self.dims),
        }
    }

    /// The same bytes as a matrix of `ne[0]`-wide rows (every higher
    /// dimension folded into the rows).
    pub(super) fn rows_view(&self) -> Self {
        Self { dims: vec![self.dims[0], self.dims[1..].iter().product()], ..self.clone() }
    }

    /// `(experts, rows per expert, columns)` of a fused expert tensor (`ffn_*_exps`).
    pub(super) fn expert_shape(&self) -> Result<(usize, usize, usize)> {
        match self.dims[..] {
            [cols, rows, experts] => Ok((experts, rows, cols)),
            ref d => bail!(Format, "GGUF expert tensor shape {d:?} is not [cols, rows, experts]"),
        }
    }

    /// Bytes of one row of `cols` values in this tensor's encoding (an error,
    /// never a wrapped size, for a width whose byte count overflows).
    pub(super) fn encoded_row_bytes(&self, cols: usize) -> Result<usize> {
        let (bs, ts, _) = type_spec(self.ty).ok_or_else(|| TritError::format(format!("unknown GGUF type {}", self.ty)))?;
        if !cols.is_multiple_of(bs) {
            bail!(Format, "GGUF tensor width {cols} is not a multiple of block size {bs}");
        }
        (cols / bs).checked_mul(ts).ok_or_else(|| TritError::format(format!("GGUF tensor width {cols} overflows its byte size")))
    }

    /// Bytes of the whole tensor, every dimension included (`None` for an
    /// unsupported or misaligned encoding, or a size that overflows).
    pub(super) fn byte_len(&self) -> Option<usize> {
        let (&cols, rest) = self.dims.split_first()?;
        let rows = rest.iter().try_fold(self.encoded_row_bytes(cols).ok()?, |n, &d| n.checked_mul(d))?;
        rows.checked_add(if self.ty == I2_S { I2_S_TRAILER } else { 0 })
    }

    /// A view restricted to expert `e` of a fused `ffn_*_exps` tensor: the
    /// experts are contiguous, so the slice is the same encoding starting at
    /// a row-aligned offset with the third dimension collapsed.
    pub(super) fn expert_view(&self, e: usize) -> Result<Self> {
        let (experts, rows, cols) = self.expert_shape()?;
        if e >= experts {
            bail!(Format, "expert {e} of {experts} is out of range");
        }
        let first = e.checked_mul(rows).ok_or_else(|| TritError::format(format!("expert {e} of a {:?} tensor overflows", self.dims)))?;
        self.row_view(first, rows, cols)
    }

    /// A view of the `rows` rows of `cols` values from row `first` on.
    fn row_view(&self, first: usize, rows: usize, cols: usize) -> Result<Self> {
        let offset = self.encoded_row_bytes(cols)?.checked_mul(first).and_then(|n| n.checked_add(self.offset));
        let offset =
            offset.ok_or_else(|| TritError::format(format!("row {first} of a {:?} tensor overflows the file offset", self.dims)))?;
        Ok(Self { dims: vec![cols, rows], ty: self.ty, offset, shard: self.shard })
    }

    /// The first `rows` rows of a matrix, or those after them if `rest`.
    pub(super) fn split_view(&self, rows: usize, rest: bool) -> Result<Self> {
        let (total, cols) = self.matrix_shape()?;
        // The scale of an `I2_S` matrix follows all of its rows.
        if rows >= total || self.ty == I2_S {
            bail!(Format, "GGUF {} tensor of {total} rows does not split at row {rows}", type_name(self.ty));
        }
        if rest {
            self.row_view(rows, total - rows, cols)
        } else {
            self.row_view(0, rows, cols)
        }
    }
}

/// GGML id, values per block, bytes per block and mnemonic of every supported
/// tensor type.
const TYPES: &[(u32, usize, usize, &str)] = &[
    (0, 1, 4, "f32"),
    (1, 1, 2, "f16"),
    (30, 1, 2, "bf16"),
    (2, 32, 18, "q4_0"),
    (3, 32, 20, "q4_1"),
    (6, 32, 22, "q5_0"),
    (7, 32, 24, "q5_1"),
    (8, 32, 34, "q8_0"),
    (9, 32, 36, "q8_1"),
    (20, 32, 18, "iq4_nl"),
    (10, 256, 84, "q2_k"),
    (11, 256, 110, "q3_k"),
    (12, 256, 144, "q4_k"),
    (13, 256, 176, "q5_k"),
    (14, 256, 210, "q6_k"),
    (16, 256, 66, "iq2_xxs"),
    (22, 256, 82, "iq2_s"),
    (18, 256, 98, "iq3_xxs"),
    (23, 256, 136, "iq4_xs"),
    (34, 256, 54, "tq1_0"),
    (35, 256, 66, "tq2_0"),
    (I2_S, 128, 32, "i2_s"),
    (41, 128, 18, "q1_0"),
    (Q2_0, 64, 18, "q2_0"),
    (PQ2_0, 128, 34, "pq2_0"),
    (143, 128, 28, "ptq1_0"),
];

/// bitnet.cpp's 2-bit codes, whose one scale follows those of the whole matrix.
pub(super) const I2_S: u32 = 36;
/// Bytes after the codes of an [`I2_S`] matrix: the `f32` scale and padding.
const I2_S_TRAILER: usize = 32;
/// ggml's 2-bit type of 64-value blocks. PrismML's older files give the same
/// number to blocks of 128 values: see [`settle_q2_blocks`].
const Q2_0: u32 = 42;
/// PrismML's 2-bit type of 128-value blocks.
const PQ2_0: u32 = 142;

/// The codebook encoding of a GGUF tensor type, if it is one.
pub(super) fn codebook_of(ty: u32) -> Option<Codebook> {
    match ty {
        16 => Some(Codebook::Iq2Xxs),
        22 => Some(Codebook::Iq2S),
        18 => Some(Codebook::Iq3Xxs),
        23 => Some(Codebook::Iq4Xs),
        11 => Some(Codebook::Q3K),
        12 => Some(Codebook::Q4K),
        13 => Some(Codebook::Q5K),
        14 => Some(Codebook::Q6K),
        _ => None,
    }
}

/// `(values per block, bytes per block, mnemonic)` of a GGUF tensor type.
pub(super) fn type_spec(ty: u32) -> Option<(usize, usize, &'static str)> {
    TYPES.iter().find(|t| t.0 == ty).map(|&(_, values, bytes, name)| (values, bytes, name))
}

pub(super) fn type_name(ty: u32) -> &'static str {
    type_spec(ty).map(|(_, _, n)| n).unwrap_or("unknown")
}

/// Mnemonics of the supported tensor types, for messages.
pub(super) fn supported_types() -> String {
    TYPES.iter().map(|t| t.3).collect::<Vec<_>>().join(", ")
}

/// Tell the two encodings that share the type number 42 apart by the space
/// the file leaves for each tensor (up to the next one, or the end of its
/// `data_len` bytes), and give the 128-value blocks their own type,
/// [`PQ2_0`]. An error if the tensors fit neither.
pub(super) fn settle_q2_blocks(tensors: &mut BTreeMap<String, TensorInfo>, data_len: usize, alignment: usize) -> Result<()> {
    let mut offsets: Vec<usize> = tensors.values().map(|t| t.offset).collect();
    offsets.sort_unstable();
    let next = |offset: usize| offsets.get(offsets.partition_point(|&o| o <= offset)).copied();
    let mut spaces: Vec<(&TensorInfo, usize)> =
        tensors.values().filter(|t| t.ty == Q2_0).filter_map(|t| Some((t, next(t.offset)? - t.offset))).collect();
    // The end of the file only decides when nothing else can: it moves when a
    // download is cut short, which the bounds check reports.
    if spaces.is_empty() {
        spaces.extend(tensors.values().filter(|t| t.ty == Q2_0).map(|t| (t, data_len.saturating_sub(t.offset))));
    }
    let fits = |ty: u32| {
        spaces.iter().all(|&(t, space)| {
            let len = TensorInfo { ty, ..t.clone() }.byte_len();
            len.is_some_and(|len| len <= space && space - len < alignment)
        })
    };
    if fits(Q2_0) {
        return Ok(());
    }
    if !fits(PQ2_0) {
        bail!(Format, "the q2_0 (type 42) tensors fit neither blocks of 64 values nor of 128");
    }
    tensors.values_mut().filter(|t| t.ty == Q2_0).for_each(|t| t.ty = PQ2_0);
    Ok(())
}
