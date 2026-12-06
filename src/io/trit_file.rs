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
            // Checked arithmetic throughout: a hostile header can carry offsets
            // and sizes whose sums wrap usize in release builds.
            let end = r.offset.checked_add(r.nbytes).and_then(|x| usize::try_from(x).ok()).and_then(|x| x.checked_add(data_start));
            match end {
                Some(end) if end <= file.len() => {}
                _ => return Err(file.error(format!("tensor '{name}' is out of bounds"))),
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
/// Whether `name` is stored as 8-bit codes: an embedding table, output head
/// or prediction-head matrix with `head_dtype` q8, or a vision-tower weight
/// with `vision_dtype` q8.
fn q8_head(name: &str, opts: &ExportOptions) -> bool {
    let is_head = [EMBED_TOKENS, LM_HEAD].iter().any(|h| name == join_path(h, WEIGHT)) || name.starts_with(&format!("{MTP}."));
    let is_vision = name.starts_with(&format!("{VISUAL}.")) && name.ends_with(&format!(".{WEIGHT}")) && !name.contains(POS_EMBED);
    (is_head && opts.head_dtype == Some(DType::Q8)) || (is_vision && opts.vision_dtype == Some(DType::Q8))
}

/// One output tensor described analytically — everything except the CRC,
/// which the streaming writer fills in once the bytes exist.
struct Out {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    scale: Option<f32>,
    nbytes: u64,
}

impl Out {
    fn new(name: String, dtype: DType, shape: Vec<usize>, scale: Option<f32>, nbytes: usize) -> Self {
        Self { name, dtype, shape, scale, nbytes: nbytes as u64 }
    }
}

/// One encoding unit: outputs of a job encode together (the 8-bit codes and
/// their scales come out of one quantization), but file order and sizes are
/// fixed before any encoding starts.
struct Job {
    outs: Vec<Out>,
    encode: Box<dyn FnOnce() -> Result<Vec<ByteStorage>>>,
}

/// Write `model` as a packed `.trit` file. Latent ternary weights are
/// quantised; already packed weights are copied verbatim.
///
/// Streaming: tensor bytes are encoded and written one job at a time and
/// dropped immediately, so peak memory is the resident model plus the largest
/// single tensor rather than plus the whole output file. This is possible
/// because every record's size is a pure function of shape and dtype: offsets
/// are assigned analytically, the header reservation uses maximum-width CRC
/// placeholders, and the real header — never larger — is patched in
/// space-padded after the last payload lands.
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
    let mut jobs: Vec<Job> = Vec::new();
    let dense_dtype = opts.dense_dtype;

    let packed_job = |name: String, packed: PackedTernary| -> Job {
        let mut outs = vec![Out::new(
            name.clone(),
            packed.layout().dtype(),
            vec![packed.rows(), packed.cols()],
            Some(packed.scale()),
            packed.storage().len(),
        )];
        if let Some(s) = packed.block_scales() {
            outs.push(Out::new(format!("{name}{BLOCK_SCALES_SUFFIX}"), DType::F16, vec![packed.rows(), packed.blocks()], None, s.len()));
        }
        Job {
            outs,
            encode: Box::new(move || {
                let mut v = vec![packed.storage().clone()];
                if let Some(s) = packed.block_scales() {
                    v.push(s.clone());
                }
                Ok(v)
            }),
        }
    };
    let q8_outs = |name: &str, rows: usize, cols: usize| -> Vec<Out> {
        let blocks = Q8Matrix::blocks_of(cols);
        vec![
            Out::new(name.to_string(), DType::Q8, vec![rows, cols], None, rows * cols),
            Out::new(format!("{name}{BLOCK_SCALES_SUFFIX}"), DType::F16, vec![rows, blocks], None, rows * blocks * 2),
        ]
    };

    for p in model.named_params() {
        let t = p.tensor;
        match p.kind {
            ParamKind::Ternary => {
                summary.ternary_tensors += 1;
                summary.ternary_params += t.numel();
                let packed = PackedTernary::from_weight(&t, opts.ternary_layout)?;
                jobs.push(packed_job(p.name, packed));
            }
            ParamKind::Dense => {
                summary.dense_tensors += 1;
                summary.dense_params += t.numel();
                let q8_head = t.ndim() == 2 && q8_head(&p.name, opts);
                if q8_head {
                    let (rows, cols) = (t.size(0), t.size(-1));
                    let outs = q8_outs(&p.name, rows, cols);
                    jobs.push(Job {
                        outs,
                        encode: Box::new(move || {
                            let data = t.data();
                            let q = Q8Matrix::quantize_rows(rows, cols, |r, out| out.copy_from_slice(&data[r * cols..(r + 1) * cols]));
                            Ok(vec![q.codes().clone(), q.scales().clone()])
                        }),
                    });
                    continue;
                }
                let nbytes = t.numel() * opts.dense_dtype.float_size().expect("a float type");
                jobs.push(Job {
                    outs: vec![Out::new(p.name, opts.dense_dtype, t.dims().to_vec(), None, nbytes)],
                    encode: Box::new(move || Ok(vec![ByteStorage::owned(dense_dtype.encode_f32(&t.data())?)])),
                });
            }
        }
    }
    for (name, buffer) in model.named_buffers() {
        match buffer {
            Buffer::Packed(packed) => {
                summary.ternary_tensors += 1;
                summary.ternary_params += packed.numel();
                jobs.push(packed_job(name, packed.to_layout(opts.ternary_layout)));
            }
            Buffer::Q8(q) => {
                summary.dense_tensors += 1;
                summary.dense_params += q.numel();
                match opts.head_dtype {
                    Some(DType::Q8) | None => {
                        let outs = q8_outs(&name, q.rows(), q.cols());
                        jobs.push(Job { outs, encode: Box::new(move || Ok(vec![q.codes().clone(), q.scales().clone()])) });
                    }
                    Some(dtype) if dtype.float_size().is_none() => bail!(Config, "{dtype} is not a storage type for '{name}'"),
                    Some(dtype) => {
                        let nbytes = q.numel() * dtype.float_size().unwrap();
                        jobs.push(Job {
                            outs: vec![Out::new(name, dtype, vec![q.rows(), q.cols()], None, nbytes)],
                            encode: Box::new(move || Ok(vec![ByteStorage::owned(dtype.encode_f32(&q.to_f32())?)])),
                        });
                    }
                }
            }
            Buffer::Half(h) => {
                summary.dense_tensors += 1;
                summary.dense_params += h.numel();
                if q8_head(&name, opts) {
                    let (rows, cols) = (h.rows(), h.cols());
                    let outs = q8_outs(&name, rows, cols);
                    jobs.push(Job {
                        outs,
                        encode: Box::new(move || {
                            let q = Q8Matrix::quantize_rows(rows, cols, |r, out| h.row_f32(r, out));
                            Ok(vec![q.codes().clone(), q.scales().clone()])
                        }),
                    });
                    continue;
                }
                let nbytes = h.numel() * opts.dense_dtype.float_size().expect("a float type");
                let passthrough = h.dtype() == opts.dense_dtype;
                jobs.push(Job {
                    outs: vec![Out::new(name, opts.dense_dtype, vec![h.rows(), h.cols()], None, nbytes)],
                    encode: Box::new(move || {
                        if passthrough {
                            Ok(vec![h.storage().clone()])
                        } else {
                            Ok(vec![ByteStorage::owned(dense_dtype.encode_f32(&h.to_f32())?)])
                        }
                    }),
                });
            }
        }
    }

    // ── offsets analytically, worst-case header reservation ─────────────
    let mut names = Vec::new();
    let mut records = Vec::new();
    let mut offset = 0u64;
    for job in &jobs {
        for out in &job.outs {
            names.push(out.name.clone());
            records.push(TensorRecord {
                dtype: out.dtype,
                shape: out.shape.clone(),
                offset,
                nbytes: out.nbytes,
                scale: out.scale,
                crc32: Some(u32::MAX),
            });
            offset = (offset + out.nbytes).next_multiple_of(ALIGN as u64);
        }
    }
    let tokenizer = tokenizer.map(serde_json::to_value).transpose()?;
    let header_cap = {
        let tensors: BTreeMap<String, TensorRecord> = names.iter().cloned().zip(records.iter().cloned()).collect();
        serde_json::to_vec(&Header {
            config: model.config().clone(),
            tokenizer: tokenizer.clone(),
            tensors,
            metadata: opts.metadata.clone(),
        })?
        .len()
    };

    // ── stream: encode one job, write it, drop the bytes ────────────────
    let mut written = 0usize;
    let mut write_err = None;
    let path = path.as_ref();
    write_atomic(path, |w| {
        let pad_block = |w: &mut BufWriter<File>, parts: &[&[u8]], written: &mut usize| -> Result<()> {
            for part in parts {
                w.write_all(part)?;
                *written += part.len();
            }
            let pad = written.next_multiple_of(ALIGN) - *written;
            w.write_all(&vec![0u8; pad])?;
            *written += pad;
            Ok(())
        };
        let reservation = vec![0u8; header_cap];
        pad_block(w, &[MAGIC, &VERSION.to_le_bytes(), &(header_cap as u64).to_le_bytes(), &reservation], &mut written)?;
        drop(reservation);
        let mut next = 0usize;
        for job in jobs {
            let encoded = match (job.encode)() {
                Ok(e) => e,
                Err(e) => {
                    write_err = Some(e);
                    return Ok(());
                }
            };
            assert_eq!(encoded.len(), job.outs.len(), "encoding produced a different number of payloads than analysis");
            for (bytes, out) in encoded.iter().zip(&job.outs) {
                assert_eq!(bytes.len() as u64, out.nbytes, "encoded size of '{}' differs from the analytic size", out.name);
                records[next].crc32 = Some(crc32(bytes));
                next += 1;
                if let Err(e) = pad_block(w, &[bytes], &mut written) {
                    write_err = Some(e);
                    return Ok(());
                }
            }
        }
        Ok(())
    })?;
    if let Some(e) = write_err {
        return Err(e);
    }
    // Patch the real header into the reservation with a fresh handle: mixing
    // seeks around a large BufWriter stream inside the closure is fragile, so
    // the atomic rename completes first and the patch lands on the final file.
    // Space padding is valid trailing JSON whitespace; the length prefix is
    // fixed, so the file layout never changes.
    let tensors: BTreeMap<String, TensorRecord> = names.iter().cloned().zip(records.iter().cloned()).collect();
    let real = serde_json::to_vec(&Header {
        config: model.config().clone(),
        tokenizer: tokenizer.clone(),
        tensors,
        metadata: opts.metadata.clone(),
    })?;
    assert!(real.len() <= header_cap, "header grew past its reservation");
    use std::io::{Seek, SeekFrom};
    let mut file = std::fs::OpenOptions::new().write(true).open(path)?;
    file.seek(SeekFrom::Start(PREAMBLE as u64))?;
    file.write_all(&real)?;
    file.write_all(&vec![b' '; header_cap - real.len()])?;
    file.flush()?;
    summary.file_bytes = written as u64;
    Ok(summary)
}
