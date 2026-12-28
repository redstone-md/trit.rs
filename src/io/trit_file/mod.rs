//! `.trit` v6: a self-contained, memory-mapped inference file.
//!
//! ```text
//! 0x00  4   magic "TRIT"
//! 0x04  4   version (u32 LE), the oldest that has what the file uses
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

mod export;

use std::collections::BTreeMap;
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::TensorSource;
use crate::dtype::DType;
use crate::models::{Transformer, TransformerConfig};
use crate::quant::{HalfMatrix, PackedTernary, Q8Matrix, TernaryLayout};
use crate::storage::{crc32, ByteStorage, MappedFile};
use crate::tensor::Tensor;
use crate::tokenizer::AnyTokenizer;
use crate::{Result, TritError};

pub use export::{export_trit, ExportOptions, ExportSummary};

pub const MAGIC: &[u8; 4] = b"TRIT";
/// Newest version: v3 added the `ternary2` dtype and per-tensor CRC32, v4
/// per-block scales of ternary tensors (`<name>.block_scales`), v5 attention
/// layouts and mixture-of-experts settings in the config, v6 sub-norms.
pub const VERSION: u32 = 6;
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

/// Version of a file of `config`: v6 only for the models that need it. Readers
/// of v5 ignore the sub-norms and would compute another model without a word;
/// everything else they read as before.
fn version_of(config: &TransformerConfig) -> u32 {
    if config.sub_norms {
        VERSION
    } else {
        5
    }
}

/// An opened (memory-mapped) `.trit` file.
pub struct TritFile {
    file: MappedFile,
    header: Header,
    data_start: usize,
}

impl TritFile {
    /// Open the file at `path`, checking its layout, every tensor and that
    /// its configuration is valid ([`TransformerConfig::validate`]); errors
    /// name the file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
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
        let header: Header = serde_json::from_slice(&map[header_range.clone()]).map_err(|e| file.error(e))?;
        header.config.validate().map_err(|e| e.at(path))?;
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
