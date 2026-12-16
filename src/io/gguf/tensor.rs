//! GGUF tensor descriptors and the table of supported encodings.

use crate::{bail, Result, TritError};

#[derive(Debug, Clone)]
pub(super) struct TensorInfo {
    /// GGML dimensions (`ne[0]` is contiguous); matrices are exposed reversed.
    pub(super) dims: Vec<usize>,
    pub(super) ty: u32,
    pub(super) offset: usize,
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

    /// Bytes of the whole tensor, if its encoding is known.
    pub(super) fn nbytes(&self) -> Option<usize> {
        let (bs, ts, _) = type_spec(self.ty)?;
        let (cols, rest) = self.dims.split_first()?;
        Some(cols / bs * ts * rest.iter().product::<usize>())
    }

    /// Bytes of one row of `cols` values in this tensor's encoding.
    pub(super) fn encoded_row_bytes(&self, cols: usize) -> Result<usize> {
        let (bs, ts, _) = type_spec(self.ty).ok_or_else(|| TritError::format(format!("unknown GGUF type {}", self.ty)))?;
        if !cols.is_multiple_of(bs) {
            bail!(Format, "GGUF tensor width {cols} is not a multiple of block size {bs}");
        }
        Ok(cols / bs * ts)
    }

    /// Bytes of the whole tensor, every dimension included (`None` for an
    /// unsupported or misaligned encoding, or a size that overflows).
    pub(super) fn byte_len(&self) -> Option<usize> {
        let (&cols, rest) = self.dims.split_first()?;
        rest.iter().try_fold(self.encoded_row_bytes(cols).ok()?, |n, &d| n.checked_mul(d))
    }

    /// A view restricted to expert `e` of a fused `ffn_*_exps` tensor: the
    /// experts are contiguous, so the slice is the same encoding starting at
    /// a row-aligned offset with the third dimension collapsed.
    pub(super) fn expert_view(&self, e: usize) -> Result<Self> {
        let (experts, rows, cols) = self.expert_shape()?;
        if e >= experts {
            bail!(Format, "expert {e} of {experts} is out of range");
        }
        let offset = self.encoded_row_bytes(cols)?.checked_mul(rows).and_then(|stride| stride.checked_mul(e)?.checked_add(self.offset));
        let offset =
            offset.ok_or_else(|| TritError::format(format!("expert {e} of a {:?} tensor overflows the file offset", self.dims)))?;
        Ok(Self { dims: vec![cols, rows], ty: self.ty, offset })
    }
}

/// `(values per block, bytes per block, mnemonic)` of a GGUF tensor type.
pub(super) fn type_spec(ty: u32) -> Option<(usize, usize, &'static str)> {
    Some(match ty {
        0 => (1, 4, "f32"),
        1 => (1, 2, "f16"),
        2 => (32, 18, "q4_0"),
        3 => (32, 20, "q4_1"),
        6 => (32, 22, "q5_0"),
        7 => (32, 24, "q5_1"),
        8 => (32, 34, "q8_0"),
        9 => (32, 36, "q8_1"),
        20 => (32, 18, "iq4_nl"),
        10 => (256, 84, "q2_k"),
        11 => (256, 110, "q3_k"),
        12 => (256, 144, "q4_k"),
        13 => (256, 176, "q5_k"),
        14 => (256, 210, "q6_k"),
        30 => (1, 2, "bf16"),
        34 => (256, 54, "tq1_0"),
        35 => (256, 66, "tq2_0"),
        _ => return None,
    })
}

pub(super) fn type_supported(ty: u32) -> bool {
    type_spec(ty).is_some()
}

pub(super) fn type_name(ty: u32) -> &'static str {
    type_spec(ty).map(|(_, _, n)| n).unwrap_or("unknown")
}
