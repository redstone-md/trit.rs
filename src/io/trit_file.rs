//! `.trit` v5: a self-contained, memory-mapped inference file.
//!
//! ```text
//! 0x00  4   magic "TRIT"
//! 0x04  4   version (u32 LE) = 5 (2 to 4 are still read)
//! 0x08  8   header length N (u64 LE)
//! 0x10  N   JSON header: config, tokenizer, tensor index, metadata
//! ...       zero padding to a 64-byte boundary
//! data      tensor payloads, each 64-byte aligned
//! ```
//!
//! Ternary tensors are stored either in the 2-bit compute layout (`ternary2`,
//! used straight from the mapping, zero copy) or in the 3-bit popcount-validated
//! archival layout (`ternary3`, repacked to 2 bits on load). Every payload
//! carries a CRC-32 and every packed byte is validated on open. Ternary
//! tensors ternarised in 128-column groups carry a companion
//! `<name>.block_scales` tensor (`f16`, `[rows, ceil(cols / 128)]`); packed
//! embeddings and output heads use the same records. Dense tensors are stored
//! as `f32`, `f16` or `bf16`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::TensorSource;
use crate::dtype::DType;
use crate::models::names::{EMBED_TOKENS, LM_HEAD, MTP};
use crate::models::vision_names::{POS_EMBED, VISUAL};
use crate::models::{Transformer, TransformerConfig};
use crate::nn::names::WEIGHT;
use crate::nn::{join_path, Buffer, Module, ParamKind};
use crate::quant::{HalfMatrix, PackedTernary, Q8Matrix, TernaryLayout};
use crate::storage::{crc32, write_atomic, ByteStorage, MappedFile};
use crate::tensor::Tensor;
use crate::tokenizer::AnyTokenizer;
use crate::{bail, Result, TritError};

pub const MAGIC: &[u8; 4] = b"TRIT";
/// Version written by this build: v3 added the `ternary2` dtype and per-tensor
/// CRC32, v4 per-block scales of ternary tensors (`<name>.block_scales`), v5
/// attention layouts and mixture-of-experts settings in the config.
pub const VERSION: u32 = 5;
/// Oldest version that can still be read (v2 files simply lack both additions).
pub const MIN_VERSION: u32 = 2;
const ALIGN: usize = 64;
/// Offset of the header length (after magic and version).
const LEN_AT: usize = 8;
const PREAMBLE: usize = LEN_AT + 8;
/// Suffix of the `f16` `[rows, ceil(cols / 128)]` companion tensor holding a
/// ternary tensor's block scales.
pub const BLOCK_SCALES_SUFFIX: &str = ".block_scales";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorRecord {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
    /// Absmean scale of ternary tensors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f32>,
    /// CRC-32 of the payload, verified on open.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crc32: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Header {
    config: TransformerConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tokenizer: Option<serde_json::Value>,
    tensors: BTreeMap<String, TensorRecord>,
    #[serde(default)]
    metadata: BTreeMap<String, String>,
}

/// An opened (memory-mapped) `.trit` file.
pub struct TritFile {
    file: MappedFile,
    header: Header,
    data_start: usize,
}

impl TritFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = MappedFile::open(path)?;
        let map = file.bytes();
        if map.len() < PREAMBLE || &map[..MAGIC.len()] != MAGIC {
            return Err(file.error("not a .trit file"));
        }
        let version = u32::from_le_bytes(map[MAGIC.len()..LEN_AT].try_into().expect("4 bytes"));
        if !(MIN_VERSION..=VERSION).contains(&version) {
            return Err(file.error(format!("unsupported version {version} (expected {MIN_VERSION}..={VERSION})")));
        }
        let header_range = file.length_prefixed(LEN_AT)?;
        let header: Header = serde_json::from_slice(&map[header_range.clone()])?;
        let data_start = header_range.end.next_multiple_of(ALIGN);
        for (name, r) in &header.tensors {
            if data_start + (r.offset + r.nbytes) as usize > file.len() {
                return Err(file.error(format!("tensor '{name}' is out of bounds")));
            }
        }
        let trit = Self { file, header, data_start };
        trit.header.tensors.par_iter().try_for_each(|(name, r)| {
            let fail = |e: String| trit.file.error(format!("tensor '{name}': {e}"));
            if let Some(expected) = r.crc32 {
                let actual = crc32(&trit.storage(r));
                if actual != expected {
                    return Err(fail(format!("checksum mismatch (stored {expected:08x}, computed {actual:08x})")));
                }
            }
            match trit.packed(name) {
                Some(Err(e)) => Err(fail(e.to_string())),
                _ => Ok(()),
            }
        })?;
        Ok(trit)
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.header.config
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.header.metadata
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorRecord> {
        &self.header.tensors
    }

    pub fn tokenizer(&self) -> Result<Option<AnyTokenizer>> {
        self.header.tokenizer.clone().map(|v| Ok(serde_json::from_value(v)?)).transpose()
    }

    pub fn file_size(&self) -> usize {
        self.file.len()
    }

    /// Absolute byte range of a tensor's payload within the file.
    pub fn data_range(&self, name: &str) -> Option<std::ops::Range<usize>> {
        self.header.tensors.get(name).map(|r| self.record_range(r))
    }

    fn record_range(&self, r: &TensorRecord) -> std::ops::Range<usize> {
        let start = self.data_start + r.offset as usize;
        start..start + r.nbytes as usize
    }

    fn storage(&self, r: &TensorRecord) -> ByteStorage {
        self.file.storage(self.record_range(r))
    }

    /// Load the file as an inference model.
    pub fn to_model(&self) -> Result<Transformer> {
        Transformer::build(self.config().clone(), &mut super::SourceBuilder::new(self))
    }
}

impl TensorSource for TritFile {
    fn describe(&self) -> String {
        ".trit file".into()
    }

    fn dense(&self, name: &str) -> Option<Result<Tensor>> {
        let r = self.header.tensors.get(name)?;
        r.dtype.float_size().is_some().then(|| Tensor::try_from_vec(r.dtype.decode_f32(&self.storage(r))?, r.shape.clone()))
    }

    fn half(&self, name: &str) -> Option<Result<HalfMatrix>> {
        let r = self.header.tensors.get(name)?;
        match (r.dtype, &r.shape[..]) {
            (DType::F16 | DType::BF16, &[rows, cols]) => Some(HalfMatrix::from_storage(self.storage(r), rows, cols, r.dtype)),
            _ => None,
        }
    }

    fn q8(&self, name: &str) -> Option<Result<Q8Matrix>> {
        let r = self.header.tensors.get(name).filter(|r| r.dtype == DType::Q8)?;
        let [rows, cols] = r.shape[..] else { return Some(Err(TritError::shape(format!("q8 tensor '{name}' must be 2-D")))) };
        let scales = self.header.tensors.get(&format!("{name}{BLOCK_SCALES_SUFFIX}"));
        Some(match scales {
            Some(s) if s.dtype == DType::F16 => Q8Matrix::from_storage(self.storage(r), self.storage(s), rows, cols),
            _ => Err(TritError::format(format!("q8 tensor '{name}' needs f16 block scales"))),
        })
    }

    fn packed(&self, name: &str) -> Option<Result<PackedTernary>> {
        let r = self.header.tensors.get(name)?;
        let layout = TernaryLayout::from_dtype(r.dtype)?;
        let [rows, cols] = r.shape[..] else { return Some(Err(TritError::shape(format!("ternary tensor '{name}' must be 2-D")))) };
        let packed = PackedTernary::from_storage(self.storage(r), rows, cols, r.scale.unwrap_or(1.0), layout);
        Some(match self.header.tensors.get(&format!("{name}{BLOCK_SCALES_SUFFIX}")) {
            Some(s) if s.dtype != DType::F16 => Err(TritError::format(format!("block scales of '{name}' must be f16"))),
            Some(s) => packed.and_then(|p| p.with_block_scales(self.storage(s))),
            None => packed,
        })
    }
}

/// Options for [`export_trit`].
#[derive(Debug, Clone)]
pub struct ExportOptions {
    /// Storage type of dense tensors (embeddings, norms, adapters).
    pub dense_dtype: DType,
    /// Bit layout of ternary tensors.
    pub ternary_layout: TernaryLayout,
    /// Storage of the token embedding table, the output head and the
    /// matrices of a multi-token prediction head when they are dense: `None`
    /// keeps them like other dense tensors, `Some(DType::Q8)` stores 8-bit
    /// codes (half the memory traffic of `f16`).
    pub head_dtype: Option<DType>,
    /// Storage of the vision tower's weight matrices: `None` keeps them like
    /// other dense tensors, `Some(DType::Q8)` stores 8-bit codes (half the
    /// memory and bandwidth of `f16`).
    pub vision_dtype: Option<DType>,
    pub metadata: BTreeMap<String, String>,
}

impl ExportOptions {
    /// Dense tensors are stored as `f16` unless requested otherwise.
    pub const DEFAULT_DENSE_DTYPE: DType = DType::F16;
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            dense_dtype: Self::DEFAULT_DENSE_DTYPE,
            ternary_layout: TernaryLayout::COMPUTE,
            head_dtype: None,
            vision_dtype: None,
            metadata: BTreeMap::new(),
        }
    }
}

/// Statistics of an export.
#[derive(Debug, Clone, Default)]
pub struct ExportSummary {
    pub ternary_tensors: usize,
    pub dense_tensors: usize,
    pub ternary_params: usize,
    pub dense_params: usize,
    pub file_bytes: u64,
}

/// One tensor waiting to be written.
struct Payload {
    name: String,
    record: TensorRecord,
    bytes: ByteStorage,
}

impl Payload {
    fn new(name: String, dtype: DType, shape: Vec<usize>, scale: Option<f32>, bytes: ByteStorage) -> Self {
        let record = TensorRecord { dtype, shape, offset: 0, nbytes: bytes.len() as u64, scale, crc32: Some(crc32(&bytes)) };
        Self { name, record, bytes }
    }

    /// 8-bit codes and their block scales.
    fn q8(name: String, q: &Q8Matrix) -> Vec<Self> {
        let scales = Self::new(
            format!("{name}{BLOCK_SCALES_SUFFIX}"),
            DType::F16,
            vec![q.rows(), Q8Matrix::blocks_of(q.cols())],
            None,
            q.scales().clone(),
        );
        vec![Self::new(name, DType::Q8, vec![q.rows(), q.cols()], None, q.codes().clone()), scales]
    }

    /// A dense 2-D matrix given by `row(r, out)` as 8-bit codes when it is an
    /// embedding table, output head or matrix of a prediction head and
    /// `head_dtype` asks for that, or a weight matrix of the vision tower and
    /// `vision_dtype` does; else `None`.
    fn head(name: &str, rows: usize, cols: usize, opts: &ExportOptions, row: impl Fn(usize, &mut [f32]) + Sync) -> Option<Vec<Self>> {
        let is_head = [EMBED_TOKENS, LM_HEAD].iter().any(|h| name == join_path(h, WEIGHT)) || name.starts_with(&format!("{MTP}."));
        let is_vision = name.starts_with(&format!("{VISUAL}.")) && name.ends_with(&format!(".{WEIGHT}")) && !name.contains(POS_EMBED);
        let q8 = (is_head && opts.head_dtype == Some(DType::Q8)) || (is_vision && opts.vision_dtype == Some(DType::Q8));
        q8.then(|| Self::q8(name.to_string(), &Q8Matrix::quantize_rows(rows, cols, row)))
    }

    /// The packed weights and, if any, their block scales.
    fn packed(name: String, p: &PackedTernary) -> Vec<Self> {
        let scales = p
            .block_scales()
            .map(|s| Self::new(format!("{name}{BLOCK_SCALES_SUFFIX}"), DType::F16, vec![p.rows(), p.blocks()], None, s.clone()));
        std::iter::once(Self::new(name, p.layout().dtype(), vec![p.rows(), p.cols()], Some(p.scale()), p.storage().clone()))
            .chain(scales)
            .collect()
    }
}

/// Write `model` as a packed `.trit` file. Latent ternary weights are
/// quantised; already packed weights are copied verbatim.
pub fn export_trit(
    path: impl AsRef<Path>,
    model: &Transformer,
    tokenizer: Option<&AnyTokenizer>,
    opts: &ExportOptions,
) -> Result<ExportSummary> {
    if opts.dense_dtype.is_ternary() {
        bail!(Config, "dense tensors cannot be stored as ternary");
    }
    let mut summary = ExportSummary::default();
    let mut payloads: Vec<Payload> = Vec::new();
    for p in model.named_params() {
        let t = &p.tensor;
        match p.kind {
            ParamKind::Ternary => {
                summary.ternary_tensors += 1;
                summary.ternary_params += t.numel();
                payloads.extend(Payload::packed(p.name, &PackedTernary::from_weight(t, opts.ternary_layout)?));
            }
            ParamKind::Dense => {
                summary.dense_tensors += 1;
                summary.dense_params += t.numel();
                let data = t.data();
                let q8 = (t.ndim() == 2).then(|| {
                    Payload::head(&p.name, t.size(0), t.size(-1), opts, |r, out| {
                        out.copy_from_slice(&data[r * out.len()..(r + 1) * out.len()])
                    })
                });
                if let Some(Some(q8)) = q8 {
                    payloads.extend(q8);
                    continue;
                }
                let bytes = ByteStorage::owned(opts.dense_dtype.encode_f32(&data)?);
                payloads.push(Payload::new(p.name, opts.dense_dtype, t.dims().to_vec(), None, bytes));
            }
        }
    }
    for (name, buffer) in model.named_buffers() {
        match buffer {
            Buffer::Packed(packed) => {
                summary.ternary_tensors += 1;
                summary.ternary_params += packed.numel();
                payloads.extend(Payload::packed(name, &packed.to_layout(opts.ternary_layout)));
            }
            Buffer::Q8(q) => {
                summary.dense_tensors += 1;
                summary.dense_params += q.numel();
                match opts.head_dtype {
                    Some(DType::Q8) | None => payloads.extend(Payload::q8(name, &q)),
                    Some(dtype) if dtype.float_size().is_none() => bail!(Config, "{dtype} is not a storage type for '{name}'"),
                    Some(dtype) => payloads.push(Payload::new(
                        name,
                        dtype,
                        vec![q.rows(), q.cols()],
                        None,
                        ByteStorage::owned(dtype.encode_f32(&q.to_f32())?),
                    )),
                }
            }
            Buffer::Half(h) => {
                summary.dense_tensors += 1;
                summary.dense_params += h.numel();
                if let Some(q8) = Payload::head(&name, h.rows(), h.cols(), opts, |r, out| h.row_f32(r, out)) {
                    payloads.extend(q8);
                    continue;
                }
                let bytes = if h.dtype() == opts.dense_dtype {
                    h.storage().clone()
                } else {
                    ByteStorage::owned(opts.dense_dtype.encode_f32(&h.to_f32())?)
                };
                payloads.push(Payload::new(name, opts.dense_dtype, vec![h.rows(), h.cols()], None, bytes));
            }
        }
    }

    let mut tensors = BTreeMap::new();
    let mut offset = 0u64;
    for p in &mut payloads {
        p.record.offset = offset;
        offset = (offset + p.record.nbytes).next_multiple_of(ALIGN as u64);
        tensors.insert(p.name.clone(), p.record.clone());
    }
    let tokenizer = tokenizer.map(serde_json::to_value).transpose()?;
    let header = Header { config: model.config().clone(), tokenizer, tensors, metadata: opts.metadata.clone() };
    let header = serde_json::to_vec(&header)?;

    let mut written = 0usize;
    write_atomic(path, |w| {
        // Each block is followed by zero padding up to the next 64-byte boundary.
        let mut block = |w: &mut BufWriter<File>, parts: &[&[u8]]| -> Result<()> {
            for part in parts {
                w.write_all(part)?;
                written += part.len();
            }
            let pad = written.next_multiple_of(ALIGN) - written;
            w.write_all(&vec![0u8; pad])?;
            written += pad;
            Ok(())
        };
        block(w, &[MAGIC, &VERSION.to_le_bytes(), &(header.len() as u64).to_le_bytes(), &header])?;
        for p in &payloads {
            block(w, &[&p.bytes])?;
        }
        Ok(())
    })?;
    summary.file_bytes = written as u64;
    Ok(summary)
}
