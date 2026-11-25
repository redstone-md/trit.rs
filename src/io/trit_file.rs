//! `.trit` v2: a self-contained, memory-mapped inference file.
//!
//! ```text
//! 0x00  4   magic "TRIT"
//! 0x04  4   version (u32 LE) = 2
//! 0x08  8   header length N (u64 LE)
//! 0x10  N   JSON header: config, tokenizer, tensor index, metadata
//! ...       zero padding to a 64-byte boundary
//! data      tensor payloads, each 64-byte aligned
//! ```
//!
//! Ternary tensors are stored in the 3-bit popcount-validated packing and are
//! used straight from the mapping (zero copy); every packed byte is validated
//! on open. Dense tensors are stored as `f32`, `f16` or `bf16`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use super::TensorSource;
use crate::dtype::DType;
use crate::models::{Transformer, TransformerConfig};
use crate::nn::{Buffer, Module, ParamKind};
use crate::quant::PackedTernary;
use crate::storage::ByteStorage;
use crate::tensor::Tensor;
use crate::tokenizer::AnyTokenizer;
use crate::{Result, TritError};

pub const MAGIC: &[u8; 4] = b"TRIT";
pub const VERSION: u32 = 2;
const ALIGN: usize = 64;
const PREAMBLE: usize = 16;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorRecord {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
    /// Absmean scale of ternary tensors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f32>,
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
    map: Arc<Mmap>,
    header: Header,
    data_start: usize,
}

impl TritFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)?;
        // SAFETY: read-only mapping of a file that is not modified while open.
        let map = unsafe { Mmap::map(&file)? };
        let bad = |m: String| TritError::format(format!("{}: {m}", path.display()));
        if map.len() < PREAMBLE || &map[..4] != MAGIC {
            return Err(bad("not a .trit file".into()));
        }
        let version = u32::from_le_bytes(map[4..8].try_into().expect("4 bytes"));
        if version != VERSION {
            return Err(bad(format!("unsupported version {version} (expected {VERSION})")));
        }
        let len = u64::from_le_bytes(map[8..16].try_into().expect("8 bytes")) as usize;
        let end = PREAMBLE.checked_add(len).filter(|&e| e <= map.len()).ok_or_else(|| bad("truncated header".into()))?;
        let header: Header = serde_json::from_slice(&map[PREAMBLE..end])?;
        let data_start = end.next_multiple_of(ALIGN);
        for (name, r) in &header.tensors {
            if data_start + (r.offset + r.nbytes) as usize > map.len() {
                return Err(bad(format!("tensor '{name}' is out of bounds")));
            }
        }
        let file = Self { map: Arc::new(map), header, data_start };
        for name in file.header.tensors.keys() {
            if let Some(p) = file.packed(name) {
                p.map_err(|e| bad(format!("tensor '{name}': {e}")))?;
            }
        }
        Ok(file)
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
        self.map.len()
    }

    fn storage(&self, r: &TensorRecord) -> ByteStorage {
        let start = self.data_start + r.offset as usize;
        ByteStorage::mapped(self.map.clone(), start..start + r.nbytes as usize)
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
        (r.dtype != DType::Ternary3).then(|| Tensor::try_from_vec(r.dtype.decode_f32(&self.storage(r))?, r.shape.clone()))
    }

    fn packed(&self, name: &str) -> Option<Result<PackedTernary>> {
        let r = self.header.tensors.get(name)?;
        (r.dtype == DType::Ternary3).then(|| {
            let (rows, cols) = match r.shape[..] {
                [rows, cols] => (rows, cols),
                _ => return Err(TritError::shape(format!("ternary tensor '{name}' must be 2-D"))),
            };
            PackedTernary::from_storage(self.storage(r), rows, cols, r.scale.unwrap_or(1.0))
        })
    }
}

/// Options for [`export_trit`].
#[derive(Debug, Clone)]
pub struct ExportOptions {
    /// Storage type of dense tensors (embeddings, norms, adapters).
    pub dense_dtype: DType,
    pub metadata: BTreeMap<String, String>,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self { dense_dtype: DType::F16, metadata: BTreeMap::new() }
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
        let record = TensorRecord { dtype, shape, offset: 0, nbytes: bytes.len() as u64, scale };
        Self { name, record, bytes }
    }

    fn packed(name: String, p: &PackedTernary) -> Self {
        Self::new(name, DType::Ternary3, vec![p.rows(), p.cols()], Some(p.scale()), p.storage().clone())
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
    if opts.dense_dtype == DType::Ternary3 {
        return Err(TritError::config("dense tensors cannot be stored as ternary"));
    }
    let mut summary = ExportSummary::default();
    let mut payloads: Vec<Payload> = Vec::new();
    for p in model.named_params() {
        let t = &p.tensor;
        let payload = match p.kind {
            ParamKind::Ternary => {
                summary.ternary_tensors += 1;
                summary.ternary_params += t.numel();
                Payload::packed(p.name, &PackedTernary::quantize(&t.data(), t.size(0), t.size(1))?)
            }
            ParamKind::Dense => {
                summary.dense_tensors += 1;
                summary.dense_params += t.numel();
                Payload::new(p.name, opts.dense_dtype, t.dims().to_vec(), None, ByteStorage::owned(opts.dense_dtype.encode_f32(&t.data())?))
            }
        };
        payloads.push(payload);
    }
    for (name, Buffer::Packed(packed)) in model.named_buffers() {
        summary.ternary_tensors += 1;
        summary.ternary_params += packed.numel();
        payloads.push(Payload::packed(name, &packed));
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

    let path = path.as_ref();
    let tmp = path.with_extension("tmp");
    let mut w = BufWriter::new(File::create(&tmp)?);
    w.write_all(MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    w.write_all(&(header.len() as u64).to_le_bytes())?;
    w.write_all(&header)?;
    let mut written = PREAMBLE + header.len();
    let pad_to = |w: &mut BufWriter<File>, written: &mut usize| -> Result<()> {
        let target = written.next_multiple_of(ALIGN);
        w.write_all(&vec![0u8; target - *written])?;
        *written = target;
        Ok(())
    };
    pad_to(&mut w, &mut written)?;
    for p in &payloads {
        w.write_all(&p.bytes)?;
        written += p.bytes.len();
        pad_to(&mut w, &mut written)?;
    }
    w.flush()?;
    drop(w);
    std::fs::rename(&tmp, path)?;
    summary.file_bytes = written as u64;
    Ok(summary)
}
