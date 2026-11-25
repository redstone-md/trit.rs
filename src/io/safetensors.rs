//! Reader and writer for the safetensors format.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use serde_json::{json, Map, Value};

use crate::dtype::DType;
use crate::storage::ByteStorage;
use crate::tensor::Tensor;
use crate::{Result, TritError};

#[derive(Debug, Clone)]
struct Entry {
    dtype: DType,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// A memory-mapped safetensors file.
pub struct SafeTensors {
    map: Arc<Mmap>,
    data_start: usize,
    entries: BTreeMap<String, Entry>,
    metadata: BTreeMap<String, String>,
}

impl SafeTensors {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)?;
        // SAFETY: read-only mapping of a file that is not modified while open.
        let map = unsafe { Mmap::map(&file)? };
        let err = |m: &str| TritError::format(format!("{}: {m}", path.display()));
        if map.len() < 8 {
            return Err(err("file too small"));
        }
        let header_len = u64::from_le_bytes(map[..8].try_into().expect("8 bytes")) as usize;
        let data_start = 8usize.checked_add(header_len).filter(|&e| e <= map.len()).ok_or_else(|| err("header exceeds file"))?;
        let header: Value = serde_json::from_slice(&map[8..data_start])?;
        let obj = header.as_object().ok_or_else(|| err("header is not an object"))?;

        let mut entries = BTreeMap::new();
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
            // Integer buffers (e.g. position ids) are not model weights: skip them.
            let Ok(dtype) = DType::from_safetensors_name(dtype_name) else { continue };
            let shape =
                info["shape"].as_array().ok_or_else(|| err("missing shape"))?.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect();
            let offs = info["data_offsets"].as_array().ok_or_else(|| err("missing data_offsets"))?;
            let (start, end) = (offs[0].as_u64().unwrap_or(0) as usize, offs[1].as_u64().unwrap_or(0) as usize);
            if start > end || data_start + end > map.len() {
                return Err(err(&format!("tensor '{name}' is out of bounds")));
            }
            entries.insert(name.clone(), Entry { dtype, shape, start, end });
        }
        Ok(Self { map: Arc::new(map), data_start, entries, metadata })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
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
        let e = self.entry(name)?;
        Ok(ByteStorage::mapped(self.map.clone(), self.data_start + e.start..self.data_start + e.end))
    }

    /// Decode a floating-point tensor to `f32`.
    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        let e = self.entry(name)?;
        let bytes = &self.map[self.data_start + e.start..self.data_start + e.end];
        Tensor::try_from_vec(e.dtype.decode_f32(bytes)?, e.shape.clone())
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
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(&(header.len() as u64).to_le_bytes())?;
    w.write_all(&header)?;
    for t in tensors {
        w.write_all(&t.bytes)?;
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_with_metadata() {
        let dir = std::env::temp_dir().join(format!("trit-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.safetensors");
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
        std::fs::remove_dir_all(dir).ok();
    }
}
