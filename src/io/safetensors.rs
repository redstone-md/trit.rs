//! Reader and writer for the safetensors format.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use serde_json::{json, Map, Value};

use crate::dtype::DType;
use crate::quant::HalfMatrix;
use crate::storage::{write_atomic, ByteStorage, MappedFile};
use crate::tensor::Tensor;
use crate::{Result, TritError};

#[derive(Debug, Clone)]
struct Entry {
    dtype: DType,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// An integer tensor (e.g. MLX-packed quantised weights), kept as raw bytes.
#[derive(Debug, Clone)]
struct RawEntry {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// A memory-mapped safetensors file.
pub struct SafeTensors {
    file: MappedFile,
    data_start: usize,
    entries: BTreeMap<String, Entry>,
    raw: BTreeMap<String, RawEntry>,
    metadata: BTreeMap<String, String>,
}

impl SafeTensors {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = MappedFile::open(path)?;
        let header_range = file.length_prefixed(0)?;
        let data_start = header_range.end;
        let header: Value = serde_json::from_slice(&file.bytes()[header_range])?;
        let err = |m: &str| file.error(m);
        let obj = header.as_object().ok_or_else(|| err("header is not an object"))?;

        let mut entries = BTreeMap::new();
        let mut raw = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (name, info) in obj {
            if name == "__metadata__" {
                if let Some(m) = info.as_object() {
                    for (k, v) in m {
                        metadata.insert(k.clone(), v.as_str().unwrap_or_default().to_string());
                    }
                }
                continue;
            }
            let dtype_name = info["dtype"].as_str().ok_or_else(|| err("missing dtype"))?;
            let shape: Vec<usize> =
                info["shape"].as_array().ok_or_else(|| err("missing shape"))?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
            let offs = info["data_offsets"].as_array().ok_or_else(|| err("missing data_offsets"))?;
            let (start, end) = (offs[0].as_u64().unwrap_or(0) as usize, offs[1].as_u64().unwrap_or(0) as usize);
            if start > end || data_start + end > file.len() {
                return Err(err(&format!("tensor '{name}' is out of bounds")));
            }
            match DType::from_safetensors_name(dtype_name) {
                Ok(dtype) => {
                    entries.insert(name.clone(), Entry { dtype, shape, start, end });
                }
                // Integer tensors are not float weights but may hold packed ones.
                Err(_) => {
                    raw.insert(name.clone(), RawEntry { dtype: dtype_name.to_string(), shape, start, end });
                }
            }
        }
        Ok(Self { file, data_start, entries, raw, metadata })
    }

    /// Names of the floating-point tensors.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Names of the integer tensors (see [`SafeTensors::raw`]).
    pub fn raw_names(&self) -> impl Iterator<Item = &str> {
        self.raw.keys().map(String::as_str)
    }

    /// An integer tensor as `(safetensors dtype, shape, bytes)`.
    pub fn raw(&self, name: &str) -> Option<(&str, &[usize], ByteStorage)> {
        let e = self.raw.get(name)?;
        Some((e.dtype.as_str(), e.shape.as_slice(), self.file.storage(self.data_start + e.start..self.data_start + e.end)))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.entries.get(name).map(|e| e.shape.as_slice())
    }

    pub fn dtype(&self, name: &str) -> Option<DType> {
        self.entries.get(name).map(|e| e.dtype)
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries.get(name).ok_or_else(|| TritError::MissingTensor(name.to_string()))
    }

    /// Zero-copy view of a tensor's bytes.
    pub fn storage(&self, name: &str) -> Result<ByteStorage> {
        Ok(self.file.storage(self.range(self.entry(name)?)))
    }

    /// Decode a floating-point tensor to `f32`.
    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        let e = self.entry(name)?;
        Tensor::try_from_vec(e.dtype.decode_f32(&self.file.bytes()[self.range(e)])?, e.shape.clone())
    }

    /// A 2-D `f16`/`bf16` tensor as a zero-copy [`HalfMatrix`] (`None` for other types).
    pub fn half(&self, name: &str) -> Option<Result<HalfMatrix>> {
        let e = self.entries.get(name)?;
        match (e.dtype, &e.shape[..]) {
            (DType::F16 | DType::BF16, &[rows, cols]) => {
                Some(HalfMatrix::from_storage(self.file.storage(self.range(e)), rows, cols, e.dtype))
            }
            _ => None,
        }
    }

    /// Absolute byte range of an entry in the file.
    fn range(&self, e: &Entry) -> std::ops::Range<usize> {
        self.data_start + e.start..self.data_start + e.end
    }
}

/// One tensor to be written: name, element type, shape and encoded bytes.
pub struct RawTensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl RawTensor {
    pub fn from_tensor(name: impl Into<String>, t: &Tensor, dtype: DType) -> Result<Self> {
        Ok(Self { name: name.into(), dtype, shape: t.dims().to_vec(), bytes: dtype.encode_f32(&t.data())? })
    }
}

/// Write tensors and string metadata to a safetensors file.
pub fn save(path: impl AsRef<Path>, tensors: &[RawTensor], metadata: &BTreeMap<String, String>) -> Result<()> {
    let mut header = Map::new();
    if !metadata.is_empty() {
        header.insert("__metadata__".into(), json!(metadata));
    }
    let mut offset = 0usize;
    for t in tensors {
        let end = offset + t.bytes.len();
        header.insert(t.name.clone(), json!({ "dtype": t.dtype.safetensors_name(), "shape": t.shape, "data_offsets": [offset, end] }));
        offset = end;
    }
    let mut header = serde_json::to_vec(&Value::Object(header))?;
    while header.len() % 8 != 0 {
        header.push(b' ');
    }
    write_atomic(path, |w| {
        w.write_all(&(header.len() as u64).to_le_bytes())?;
        w.write_all(&header)?;
        for t in tensors {
            w.write_all(&t.bytes)?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_with_metadata() {
        let dir = crate::testing::TempDir::new("st");
        let path = dir.file("a.safetensors");
        let a = Tensor::from_vec(vec![1.0, -2.0, 3.5, 0.25], [2, 2]);
        let b = Tensor::from_vec(vec![0.5; 3], [3]);
        let meta = BTreeMap::from([("k".to_string(), "v".to_string())]);
        save(&path, &[RawTensor::from_tensor("a", &a, DType::F32).unwrap(), RawTensor::from_tensor("b", &b, DType::F16).unwrap()], &meta)
            .unwrap();
        let st = SafeTensors::open(&path).unwrap();
        assert_eq!(st.tensor("a").unwrap().to_vec(), a.to_vec());
        assert_eq!(st.tensor("b").unwrap().to_vec(), b.to_vec());
        assert_eq!(st.dtype("b"), Some(DType::F16));
        assert_eq!(st.metadata()["k"], "v");
        assert!(st.tensor("c").is_err());
    }
}
