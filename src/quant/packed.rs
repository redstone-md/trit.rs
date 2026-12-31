//! Packed ternary matrices (see [`TernaryLayout`] for the bit formats).

use super::layout::{TernaryLayout, PLANAR_BLOCK};
use crate::dtype::{Half, HALF_BYTES};
use crate::quant::{alloc_len, check_finite, check_size, matrix_len, quantize_absmean, ternary_group, Ternary};
use rayon::prelude::*;

use crate::storage::ByteStorage;
use crate::tensor::Tensor;
use crate::{bail, Result};

/// A `[rows, cols]` ternary matrix with a tensor scale and optional block scales.
///
/// Weight `(r, c)` is `t(r, c) · scale · block_scale(r, c / 128)`, where the
/// block scales (one `f16` per row and [`PLANAR_BLOCK`] columns, stored
/// little-endian) are 1 when absent. BitNet b1.58 models use the tensor scale
/// alone; models ternarised in groups (e.g. Bonsai) carry block scales.
#[derive(Clone, Debug)]
pub struct PackedTernary {
    data: ByteStorage,
    rows: usize,
    cols: usize,
    scale: f32,
    layout: TernaryLayout,
    block_scales: Option<ByteStorage>,
}

/// Columns sharing one block scale.
pub const SCALE_BLOCK: usize = PLANAR_BLOCK;

impl PackedTernary {
    /// All-zero matrix with scale 1.
    ///
    /// # Panics
    /// If its packed size overflows `usize`.
    pub fn zeros(rows: usize, cols: usize, layout: TernaryLayout) -> Self {
        let data = vec![layout.zero_byte(); alloc_len(Self::data_len(rows, cols, layout))];
        Self { data: ByteStorage::owned(data), rows, cols, scale: 1.0, layout, block_scales: None }
    }

    /// Quantise dense row-major weights with the absmean scheme and pack them.
    /// Weights that are not finite are an error.
    pub fn quantize(weights: &[f32], rows: usize, cols: usize, layout: TernaryLayout) -> Result<Self> {
        check_finite(weights)?;
        let (q, scale) = quantize_absmean(weights);
        Self::from_ternary(&q, rows, cols, scale, layout)
    }

    /// Pack a `[out, in]` weight tensor with [`PackedTernary::from_dense`].
    pub fn from_weight(weight: &Tensor, layout: TernaryLayout) -> Result<Self> {
        Self::from_matrix(weight, |w, rows, cols| Self::from_dense(w, rows, cols, layout))
    }

    /// Pack a `[out, in]` latent weight tensor with the values the forward
    /// pass computes with ([`crate::nn::functional::ternary_ste`]): one
    /// absmean scale for the whole tensor ([`PackedTernary::quantize`]),
    /// also where the weights are ternary in groups, whose group scales
    /// [`PackedTernary::from_weight`] would keep.
    pub fn from_latent(weight: &Tensor, layout: TernaryLayout) -> Result<Self> {
        Self::from_matrix(weight, |w, rows, cols| Self::quantize(w, rows, cols, layout))
    }

    /// `pack(values, rows, cols)` of a 2-D tensor.
    fn from_matrix(weight: &Tensor, pack: impl FnOnce(&[f32], usize, usize) -> Result<Self>) -> Result<Self> {
        if weight.ndim() != 2 {
            bail!(Shape, "ternary weights must be 2-D, got {}", weight.shape());
        }
        pack(&weight.data(), weight.size(0), weight.size(1))
    }

    /// Pack already-ternary values (`-1`, `0`, `1`).
    pub fn from_ternary(values: &[i8], rows: usize, cols: usize, scale: f32, layout: TernaryLayout) -> Result<Self> {
        check_size("ternary", (rows, cols), Some(cols), "values", values.len())?;
        let rb = layout.row_bytes(cols);
        let mut data = vec![0u8; Self::data_len(rows, cols, layout)?];
        if cols > 0 {
            for (row, out) in values.chunks_exact(cols).zip(data.chunks_exact_mut(rb.max(1))) {
                layout.encode_row(row, out)?;
            }
        }
        Ok(Self { data: ByteStorage::owned(data), rows, cols, scale, layout, block_scales: None })
    }

    /// Wrap existing packed bytes, validating every byte.
    pub fn from_storage(data: ByteStorage, rows: usize, cols: usize, scale: f32, layout: TernaryLayout) -> Result<Self> {
        check_size("packed", (rows, cols), Some(layout.row_bytes(cols)), "bytes", data.len())?;
        layout.validate(&data)?;
        Ok(Self { data, rows, cols, scale, layout, block_scales: None })
    }

    /// Pack dense weights: losslessly with block scales when they are ternary
    /// in groups, else with the BitNet absmean scheme.
    pub fn from_dense(weights: &[f32], rows: usize, cols: usize, layout: TernaryLayout) -> Result<Self> {
        match Self::from_ternary_groups(weights, rows, cols, layout)? {
            Some(p) => Ok(p),
            None => Self::quantize(weights, rows, cols, layout),
        }
    }

    /// Dense weights whose every [`SCALE_BLOCK`]-column group of a row holds
    /// `{-m, 0, +m}` (models ternarised in groups; see [`ternary_group`]),
    /// packed with `m` as the block scale. `None` if any group is not ternary.
    pub fn from_ternary_groups(weights: &[f32], rows: usize, cols: usize, layout: TernaryLayout) -> Result<Option<Self>> {
        check_size("dense", (rows, cols), Some(cols), "values", weights.len())?;
        Self::from_ternary_group_rows(rows, cols, layout, |r, out| out.copy_from_slice(&weights[r * cols..(r + 1) * cols]))
    }

    /// [`PackedTernary::from_ternary_groups`] over rows produced by `row(r, out)`,
    /// so large matrices never exist in `f32` all at once. When every group
    /// shares one magnitude, it becomes the tensor scale and no block scales
    /// are stored.
    pub fn from_ternary_group_rows(
        rows: usize,
        cols: usize,
        layout: TernaryLayout,
        row: impl Fn(usize, &mut [f32]) + Sync,
    ) -> Result<Option<Self>> {
        let (rb, blocks) = (layout.row_bytes(cols), Self::blocks_of(cols));
        let (mut data, mut scales) = (vec![0u8; Self::data_len(rows, cols, layout)?], vec![0u16; rows * blocks]);
        let ok = data.par_chunks_mut(rb.max(1)).zip(scales.par_chunks_mut(blocks.max(1))).enumerate().take(rows).try_for_each_init(
            || (vec![0.0f32; cols], vec![0i8; cols]),
            |(values, levels), (r, (out, s))| {
                row(r, values);
                for (b, (group, lv)) in values.chunks(SCALE_BLOCK).zip(levels.chunks_mut(SCALE_BLOCK)).enumerate() {
                    let m = ternary_group(group, lv).ok_or(())?;
                    s[b] = Half::F16.encode(m);
                    // A non-zero magnitude must survive f16 (no underflow to 0, no overflow).
                    let back = Half::F16.decode(s[b]);
                    if m != 0.0 && (back == 0.0 || !back.is_finite()) {
                        return Err(());
                    }
                }
                layout.encode_row(levels, out).map_err(|_| ())
            },
        );
        if ok.is_err() {
            return Ok(None);
        }
        let mut nonzero = scales.iter().copied().filter(|&s| s != 0);
        let first = nonzero.next().unwrap_or(0);
        let packed = Self { data: ByteStorage::owned(data), rows, cols, scale: 1.0, layout, block_scales: None };
        if nonzero.all(|s| s == first) {
            return Ok(Some(Self { scale: if first == 0 { 1.0 } else { Half::F16.decode(first) }, ..packed }));
        }
        let bytes = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        packed.with_block_scales(ByteStorage::owned(bytes)).map(Some)
    }

    /// Rows produced by `row(r, out)`, packed losslessly when every group is
    /// already ternary ([`PackedTernary::from_ternary_group_rows`]: models
    /// stored ternary, such as `tq1_0`/`tq2_0` GGUF tensors) and otherwise with
    /// one absmean scale per group ([`PackedTernary::quantize_grouped_rows`]).
    ///
    /// Absmean must not be used on ternary data: a `{-m, 0, +m}` group with a
    /// fraction `p` of non-zeros has absmean `p·m`, so every block would be
    /// scaled down by its own sparsity.
    pub fn from_group_rows(rows: usize, cols: usize, layout: TernaryLayout, row: impl Fn(usize, &mut [f32]) + Sync) -> Result<Self> {
        match Self::from_ternary_group_rows(rows, cols, layout, &row)? {
            Some(packed) => Ok(packed),
            None => Self::quantize_grouped_rows(rows, cols, layout, row),
        }
    }

    /// Quantise dense row-major weights with one absmean scale per
    /// [`SCALE_BLOCK`]-column group of every row. This is the accurate import
    /// path for weights that were not trained ternary: a single tensor scale is
    /// too coarse for the varying magnitudes of ordinary fp16/GGUF checkpoints.
    pub fn quantize_grouped(weights: &[f32], rows: usize, cols: usize, layout: TernaryLayout) -> Result<Self> {
        check_size("dense", (rows, cols), Some(cols), "values", weights.len())?;
        Self::quantize_grouped_rows(rows, cols, layout, |r, out| out.copy_from_slice(&weights[r * cols..(r + 1) * cols]))
    }

    /// [`PackedTernary::quantize_grouped`] over rows produced by `row(r, out)`,
    /// so conversion of large matrices streams one row at a time.
    pub fn quantize_grouped_rows(rows: usize, cols: usize, layout: TernaryLayout, row: impl Fn(usize, &mut [f32]) + Sync) -> Result<Self> {
        let (rb, blocks) = (layout.row_bytes(cols), Self::blocks_of(cols));
        let (mut data, mut scales) = (vec![0u8; Self::data_len(rows, cols, layout)?], vec![0u16; rows * blocks]);
        data.par_chunks_mut(rb.max(1)).zip(scales.par_chunks_mut(blocks.max(1))).enumerate().take(rows).try_for_each_init(
            || (vec![0.0f32; cols], vec![0i8; cols]),
            |(values, levels), (r, (out, s))| {
                row(r, values);
                for (b, (group, lv)) in values.chunks(SCALE_BLOCK).zip(levels.chunks_mut(SCALE_BLOCK)).enumerate() {
                    check_finite(group)?;
                    let scale = crate::quant::absmean_scale(group);
                    for (dst, &w) in lv.iter_mut().zip(group) {
                        *dst = Ternary::quantize(w, scale).to_i8();
                    }
                    s[b] = Half::F16.encode(if group.iter().all(|&w| w == 0.0) { 0.0 } else { scale });
                    let back = Half::F16.decode(s[b]);
                    if s[b] != 0 && (back == 0.0 || !back.is_finite()) {
                        return Err(crate::TritError::format("block scale does not fit f16"));
                    }
                }
                layout.encode_row(levels, out)
            },
        )?;
        let bytes = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        Self::from_storage(ByteStorage::owned(data), rows, cols, 1.0, layout)?.with_block_scales(ByteStorage::owned(bytes))
    }

    /// Attach block scales (`f16`, `[rows, ceil(cols / 128)]`, little-endian).
    pub fn with_block_scales(mut self, scales: ByteStorage) -> Result<Self> {
        check_size("block scales", self.shape(), Some(self.blocks() * HALF_BYTES), "bytes", scales.len())?;
        self.block_scales = Some(scales);
        Ok(self)
    }

    /// Bytes of the packed data of a `[rows, cols]` matrix. A row has at least
    /// as many bytes as scale blocks, so `rows * blocks` fits when this does.
    fn data_len(rows: usize, cols: usize, layout: TernaryLayout) -> Result<usize> {
        matrix_len("packed", (rows, cols), Some(layout.row_bytes(cols)), "bytes")
    }

    fn blocks_of(cols: usize) -> usize {
        cols.div_ceil(SCALE_BLOCK)
    }

    /// Scale blocks per row.
    pub fn blocks(&self) -> usize {
        Self::blocks_of(self.cols)
    }

    /// All block scales, if any.
    pub fn block_scales(&self) -> Option<&ByteStorage> {
        self.block_scales.as_ref()
    }

    /// Raw block scales of one row (`f16`, little-endian), if any.
    #[inline]
    pub fn row_block_scales(&self, row: usize) -> Option<&[u8]> {
        let n = self.blocks() * HALF_BYTES;
        self.block_scales.as_ref().map(|s| &s[row * n..(row + 1) * n])
    }

    /// Effective scale of block `block` in row `row` (tensor × block scale).
    #[inline]
    pub fn scale_of(&self, row: usize, block: usize) -> f32 {
        self.row_block_scales(row).map_or(self.scale, |s| self.scale * Half::F16.get(s, block))
    }

    /// Dequantised row `row` into `out` (`out.len() >= cols`).
    pub fn dequantize_row(&self, row: usize, levels: &mut [i8], out: &mut [f32]) {
        self.decode_row(row, levels);
        for (b, (o, l)) in out[..self.cols].chunks_mut(SCALE_BLOCK).zip(levels[..self.cols].chunks(SCALE_BLOCK)).enumerate() {
            let s = self.scale_of(row, b);
            o.iter_mut().zip(l).for_each(|(o, &l)| *o = l as f32 * s);
        }
    }

    /// The same weights in another layout (shares storage when it already matches).
    pub fn to_layout(&self, layout: TernaryLayout) -> Self {
        if layout == self.layout {
            return self.clone();
        }
        let mut out = Self::from_ternary(&self.to_i8(), self.rows, self.cols, self.scale, layout).expect("decoded values are ternary");
        out.block_scales = self.block_scales.clone();
        out
    }

    /// Consuming form of [`PackedTernary::to_layout`].
    pub fn into_layout(self, layout: TernaryLayout) -> Self {
        if layout == self.layout {
            self
        } else {
            self.to_layout(layout)
        }
    }

    pub fn layout(&self) -> TernaryLayout {
        self.layout
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn numel(&self) -> usize {
        self.rows * self.cols
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn set_scale(&mut self, scale: f32) {
        self.scale = scale;
    }

    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    pub fn storage(&self) -> &ByteStorage {
        &self.data
    }

    /// [`ByteStorage::read_ahead`] of the whole matrix.
    pub fn read_ahead(&self) {
        self.data.read_ahead();
        self.block_scales.iter().for_each(ByteStorage::read_ahead);
    }

    /// Packed bytes of one row.
    #[inline]
    pub fn row(&self, row: usize) -> &[u8] {
        let rb = self.layout.row_bytes(self.cols);
        &self.data[row * rb..(row + 1) * rb]
    }

    /// Bytes of rows `first..first + n`, one after the other.
    pub fn row_run(&self, first: usize, n: usize) -> &[u8] {
        let rb = self.layout.row_bytes(self.cols);
        &self.data[first * rb..(first + n) * rb]
    }

    /// Block scales of rows `first..first + n`, one after the other, if any.
    pub fn block_scale_run(&self, first: usize, n: usize) -> Option<&[u8]> {
        let per_row = self.blocks() * HALF_BYTES;
        self.block_scales.as_ref().map(|s| &s[first * per_row..(first + n) * per_row])
    }

    /// Weight at `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> Ternary {
        self.layout.get(self.row(row), col)
    }

    /// Dequantised weight at `(row, col)`, as [`Self::dequantize_row`] gives it.
    pub fn value(&self, row: usize, col: usize) -> f32 {
        self.get(row, col).to_i8() as f32 * self.scale_of(row, col / SCALE_BLOCK)
    }

    /// Overwrite the weight at `(row, col)` (copy-on-write for mapped storage).
    pub fn set(&mut self, row: usize, col: usize, value: Ternary) {
        let rb = self.layout.row_bytes(self.cols);
        let mut bytes = self.data.to_vec();
        self.layout.set(&mut bytes[row * rb..(row + 1) * rb], col, value);
        self.data = ByteStorage::owned(bytes);
    }

    /// Decode one row into `out` (`out.len() >= cols`).
    #[inline]
    pub fn decode_row(&self, row: usize, out: &mut [i8]) {
        self.layout.decode_row(self.row(row), self.cols, out);
    }

    /// All weights as `i8` values (row-major).
    pub fn to_i8(&self) -> Vec<i8> {
        let mut out = vec![0i8; self.numel()];
        for (r, row) in out.chunks_exact_mut(self.cols.max(1)).enumerate().take(self.rows) {
            self.decode_row(r, row);
        }
        out
    }

    /// Dequantised weights (row-major).
    pub fn to_f32(&self) -> Vec<f32> {
        let (mut levels, mut out) = (vec![0i8; self.cols], vec![0.0; self.numel()]);
        for (r, row) in out.chunks_exact_mut(self.cols.max(1)).enumerate().take(self.rows) {
            self.dequantize_row(r, &mut levels, row);
        }
        out
    }

    /// Fraction of zero weights.
    pub fn sparsity(&self) -> f32 {
        if self.numel() == 0 {
            return 0.0;
        }
        self.to_i8().iter().filter(|&&v| v == 0).count() as f32 / self.numel() as f32
    }
}

impl std::fmt::Display for PackedTernary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PackedTernary([{}, {}], {:?}, scale={:.5}, {} bytes)", self.rows, self.cols, self.layout, self.scale, self.data.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TritError;

    const BOTH: [TernaryLayout; 2] = [TernaryLayout::OneHot3, TernaryLayout::Planar2];

    #[test]
    fn pack_roundtrip_odd_cols() {
        let vals: Vec<i8> = vec![1, -1, 0, 1, 0, -1, -1, -1, 1];
        for layout in BOTH {
            let m = PackedTernary::from_ternary(&vals, 3, 3, 0.5, layout).unwrap();
            assert_eq!(m.bytes().len(), layout.packed_len(3, 3));
            assert_eq!(m.to_i8(), vals);
            assert_eq!(m.get(2, 2), Ternary::Pos);
            layout.validate(m.bytes()).unwrap();
        }
        assert_eq!(TernaryLayout::OneHot3.packed_len(3, 3), 6);
    }

    #[test]
    fn ternary_groups_pack_losslessly() {
        let (rows, cols) = (3, 300);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let m = [0.5, 0.125, 2.0][(i % cols) / SCALE_BLOCK];
                [m, 0.0, -m][(i * 7) % 3]
            })
            .collect();
        for layout in BOTH {
            let p = PackedTernary::from_ternary_groups(&w, rows, cols, layout).unwrap().unwrap();
            assert_eq!(p.blocks(), 3);
            assert_eq!(p.to_f32(), w);
            assert_eq!(p.to_layout(TernaryLayout::Planar2).to_f32(), w);
        }
        let mut bad = w.clone();
        bad[1] = 0.3;
        assert!(PackedTernary::from_ternary_groups(&bad, rows, cols, TernaryLayout::Planar2).unwrap().is_none());
    }

    #[test]
    fn group_rows_keep_ternary_magnitudes() {
        // Same magnitude, different sparsity per group: absmean would give each
        // group a different (wrong) scale.
        let (rows, cols) = (2, 256);
        let w: Vec<f32> = (0..rows * cols).map(|i| if i % (1 + (i % cols) / SCALE_BLOCK * 3) == 0 { 0.25 } else { 0.0 }).collect();
        let row = |r: usize, out: &mut [f32]| out.copy_from_slice(&w[r * cols..(r + 1) * cols]);
        assert_eq!(PackedTernary::from_group_rows(rows, cols, TernaryLayout::Planar2, row).unwrap().to_f32(), w);
        assert_ne!(PackedTernary::quantize_grouped_rows(rows, cols, TernaryLayout::Planar2, row).unwrap().to_f32(), w);

        let dense: Vec<f32> = (0..rows * cols).map(|i| (i as f32 * 0.37).sin()).collect();
        let row = |r: usize, out: &mut [f32]| out.copy_from_slice(&dense[r * cols..(r + 1) * cols]);
        let grouped = PackedTernary::quantize_grouped_rows(rows, cols, TernaryLayout::Planar2, row).unwrap();
        assert_eq!(PackedTernary::from_group_rows(rows, cols, TernaryLayout::Planar2, row).unwrap().to_f32(), grouped.to_f32());
    }

    #[test]
    fn quantize_and_relayout() {
        let w = [1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0];
        let m = PackedTernary::quantize(&w, 2, 4, TernaryLayout::OneHot3).unwrap();
        assert_eq!(m.to_i8(), vec![1, -1, 0, 1, -1, 0, 1, -1]);
        let p = m.to_layout(TernaryLayout::Planar2);
        assert_eq!((p.layout(), p.to_i8(), p.scale()), (TernaryLayout::Planar2, m.to_i8(), m.scale()));
    }

    #[test]
    fn non_finite_weights_are_errors() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut w = vec![0.5; 2 * 128];
            w[130] = bad;
            let t = Tensor::from_vec(w.clone(), [2, 128]);
            for layout in BOTH {
                let packed = [
                    PackedTernary::from_weight(&t, layout),
                    PackedTernary::from_latent(&t, layout),
                    PackedTernary::quantize_grouped(&w, 2, 128, layout),
                ];
                for p in packed {
                    assert!(p.unwrap_err().to_string().contains("weights must be finite"), "{bad}");
                }
            }
        }
    }

    #[test]
    fn onehot_bit_flip_is_detected() {
        let m = PackedTernary::quantize(&[1.0, -1.0, 0.5, -0.2], 2, 2, TernaryLayout::OneHot3).unwrap();
        for bit in 0..8 {
            let mut bytes = m.bytes().to_vec();
            bytes[1] ^= 1 << bit;
            let err = TernaryLayout::OneHot3.validate(&bytes).unwrap_err();
            assert!(matches!(err, TritError::InvalidPackedWeight { byte_index: 1, .. }));
        }
    }

    #[test]
    fn set_updates_single_weight() {
        for layout in BOTH {
            let mut m = PackedTernary::zeros(2, 3, layout);
            m.set(1, 1, Ternary::Neg);
            assert_eq!(m.to_i8(), vec![0, 0, 0, 0, -1, 0]);
        }
    }

    #[test]
    fn from_storage_checks_size_and_bits() {
        let l = TernaryLayout::OneHot3;
        assert!(PackedTernary::from_storage(ByteStorage::owned(vec![0x48; 3]), 2, 2, 1.0, l).is_err());
        assert!(PackedTernary::from_storage(ByteStorage::owned(vec![0xFF; 2]), 2, 2, 1.0, l).is_err());
        let ok = PackedTernary::from_storage(ByteStorage::owned(vec![0x48; 2]), 2, 2, 1.0, l).unwrap();
        assert_eq!(ok.to_i8(), vec![0; 4]);
    }
}
