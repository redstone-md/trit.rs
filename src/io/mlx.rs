//! MLX affine quantisation of safetensors weights (mlx-lm and mlx-vlm
//! checkpoints): `w = scale · q + bias` per `group` columns, with `bits`-bit
//! codes packed little-endian into `u32` words.

use serde_json::Value;

use crate::quant::Q8Matrix;
use crate::storage::ByteStorage;
use crate::tensor::Tensor;
use crate::{bail, Result, TritError};

/// Settings of MLX affine quantisation.
#[derive(Debug, Clone, Copy)]
pub(super) struct MlxQuant {
    group: usize,
    bits: usize,
}

impl MlxQuant {
    /// Settings of a `quantization` config entry, if it has any.
    pub(super) fn parse(q: &Value) -> Result<Option<Self>> {
        let Some((bits, group)) = q["bits"].as_u64().zip(q["group_size"].as_u64()) else { return Ok(None) };
        let m = Self { group: group as usize, bits: bits as usize };
        if !matches!(m.bits, 2 | 4 | 8) || m.group == 0 || q["mode"].as_str().is_some_and(|mode| mode != "affine") {
            bail!(Config, "MLX quantisation {q} is not supported (affine 2/4/8-bit only)");
        }
        Ok(Some(m))
    }
}

/// One MLX-quantised matrix.
pub(super) struct MlxMatrix {
    codes: ByteStorage,
    scales: Tensor,
    biases: Tensor,
    rows: usize,
    cols: usize,
    q: MlxQuant,
}

impl MlxMatrix {
    /// The matrix stored as `<base>.weight` (`codes`: its safetensors dtype,
    /// shape and bytes) with `<base>.scales` and `<base>.biases`, which
    /// `side` finds by their full names.
    pub(super) fn new(
        base: &str,
        (dtype, shape, codes): (&str, &[usize], ByteStorage),
        q: MlxQuant,
        side: impl Fn(&str) -> Option<Result<Tensor>>,
    ) -> Result<Self> {
        let &[rows, words] = shape else { bail!(Shape, "'{base}.weight': MLX weights must be 2-D") };
        if dtype != "U32" {
            bail!(Format, "'{base}.weight': MLX weights must be U32, got {dtype}");
        }
        if codes.len() != rows * words * 4 {
            bail!(Shape, "'{base}.weight': [{rows}, {words}] u32 words need {} bytes, got {}", rows * words * 4, codes.len());
        }
        let cols = words * 32 / q.bits;
        if cols == 0 || !cols.is_multiple_of(q.group) {
            bail!(Shape, "'{base}.weight': {cols} columns are not a positive multiple of the group size {}", q.group);
        }
        let side = |s: &str| -> Result<Tensor> {
            let name = format!("{base}.{s}");
            let t = side(&name).ok_or_else(|| TritError::MissingTensor(name.clone()))??;
            if t.numel() != rows * (cols / q.group) {
                bail!(Shape, "'{name}' has {} values, [{rows}, {}] expected", t.numel(), cols / q.group);
            }
            Ok(t)
        };
        let (scales, biases) = (side("scales")?, side("biases")?);
        Ok(Self { codes, scales, biases, rows, cols, q })
    }

    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    pub(super) fn cols(&self) -> usize {
        self.cols
    }

    /// Dequantised row `r` into `out`.
    pub(super) fn row(&self, r: usize, out: &mut [f32]) {
        let (bits, per_word) = (self.q.bits, 32 / self.q.bits);
        let words = self.cols / per_word;
        let mask = (1u32 << bits) - 1;
        let bytes = &self.codes[r * words * 4..(r + 1) * words * 4];
        let groups = self.cols / self.q.group;
        let (s, b) = (&self.scales.data()[r * groups..(r + 1) * groups], &self.biases.data()[r * groups..(r + 1) * groups]);
        for (j, o) in out[..self.cols].iter_mut().enumerate() {
            let w = j / per_word;
            let word = u32::from_le_bytes([bytes[4 * w], bytes[4 * w + 1], bytes[4 * w + 2], bytes[4 * w + 3]]);
            let q = (word >> (bits * (j % per_word))) & mask;
            let g = j / self.q.group;
            *o = q as f32 * s[g] + b[g];
        }
    }

    /// The dequantised matrix.
    pub(super) fn to_tensor(&self) -> Result<Tensor> {
        let mut out = vec![0.0; self.rows * self.cols];
        out.chunks_mut(self.cols).enumerate().for_each(|(r, row)| self.row(r, row));
        Tensor::try_from_vec(out, vec![self.rows, self.cols])
    }

    /// The matrix requantised to 8 bits per weight.
    pub(super) fn to_q8(&self) -> Q8Matrix {
        Q8Matrix::quantize_rows(self.rows, self.cols, |r, out| self.row(r, out))
    }
}
