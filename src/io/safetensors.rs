//! Reader and writer for the safetensors format.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use serde_json::{json, Map, Value};

use super::TensorEntry;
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
        let header: Value = serde_json::from_slice(&file.bytes()[header_range]).map_err(|e| file.error(e))?;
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
            let shape = sizes(&info["shape"]).ok_or_else(|| err(&format!("tensor '{name}': shape must be a list of sizes")))?;
            let Some(&[start, end]) = sizes(&info["data_offsets"]).as_deref() else {
                return Err(err(&format!("tensor '{name}': data_offsets must be [start, end]")));
            };
            let bounded = end.checked_add(data_start).is_some_and(|x| x <= file.len());
            if start > end || !bounded {
                return Err(err(&format!("tensor '{name}' is out of bounds")));
            }
            // Every reader slices and decodes by the shape: it must describe the bytes exactly.
            let expected = element_size(dtype_name).map(|size| shape.iter().try_fold(size, |n, &d| n.checked_mul(d)));
            if expected.is_some_and(|n| n != Some(end - start)) {
                return Err(err(&format!("tensor '{name}': {} bytes do not hold {dtype_name} {shape:?}", end - start)));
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

    /// Every tensor as stored, by name.
    pub fn tensor_entries(&self) -> Vec<TensorEntry> {
        let floats = self.entries.iter().map(|(n, e)| (n, e.dtype.safetensors_name(), &e.shape, e.end - e.start));
        let raw = self.raw.iter().map(|(n, e)| (n, e.dtype.as_str(), &e.shape, e.end - e.start));
        let mut all: Vec<TensorEntry> = floats
            .chain(raw)
            .map(|(name, dtype, shape, n)| TensorEntry {
                name: name.clone(),
                dtype: dtype.into(),
                shape: shape.clone(),
                nbytes: Some(n as u64),
            })
            .collect();
        all.sort_by(|a, b| a.name.cmp(&b.name));
        all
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

    /// Decode a floating-point tensor to `f32`. FP8 (`F8_E4M3`) weights are
    /// dequantised with their blockwise `{name}_scale_inv` companion: the
    /// scale grid is f32 `[ceil(rows/128), ceil(cols/128)]` and each element
    /// multiplies the fp8 codes of its block — the block dimensions are
    /// derived from the shape ratio, which cannot disagree with the data.
    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        if let Some(e) = self.entries.get(name) {
            return Tensor::try_from_vec(e.dtype.decode_f32(&self.file.bytes()[self.range(e)])?, e.shape.clone());
        }
        if let Some(re) = self.raw.get(name) {
            if re.dtype == "F8_E4M3" {
                return self.fp8_tensor(name, re);
            }
            return Err(self.file.error(format!("tensor '{name}' is stored as {}, an unsupported packing", re.dtype)));
        }
        Err(TritError::MissingTensor(name.to_string()))
    }

    /// `F8_E4M3` tensor scaled by its blockwise inverse-scale companion.
    fn fp8_tensor(&self, name: &str, re: &RawEntry) -> Result<Tensor> {
        let [rows, cols] = re.shape.as_slice() else {
            return Err(self.file.error(format!("fp8 tensor '{name}' is not a matrix")));
        };
        let (rows, cols) = (*rows, *cols);
        let scale_name = format!("{name}_scale_inv");
        let se = self.entries.get(&scale_name).ok_or_else(|| self.file.error(format!("fp8 tensor '{name}' has no '{scale_name}'")))?;
        let scales = se.dtype.decode_f32(&self.file.bytes()[self.range(se)])?;
        let [sr, sc] = se.shape.as_slice() else {
            return Err(self.file.error(format!("fp8 scale '{scale_name}' is not a matrix")));
        };
        let (sr, sc) = (*sr, *sc);
        if sr == 0 || sc == 0 || rows % sr != 0 || cols % sc != 0 {
            return Err(self.file.error(format!("fp8 scale '{scale_name}' grid {sr}x{sc} does not divide {rows}x{cols}")));
        }
        let (br, bc) = (rows / sr, cols / sc);
        // `open` checked both byte lengths against their shapes.
        let codes = &self.file.bytes()[self.data_start + re.start..self.data_start + re.end];
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let srow = (r / br) * sc;
            let wrow = r * cols;
            for c in 0..cols {
                out[wrow + c] = decode_e4m3(codes[wrow + c]) * scales[srow + c / bc];
            }
        }
        Tensor::try_from_vec(out, re.shape.clone())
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

/// A JSON array of non-negative integers (`None` for anything else).
fn sizes(v: &Value) -> Option<Vec<usize>> {
    v.as_array()?.iter().map(|x| x.as_u64().and_then(|x| usize::try_from(x).ok())).collect()
}

/// Bytes per element of a safetensors dtype (`None` for types trit does not know).
fn element_size(dtype: &str) -> Option<usize> {
    Some(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1,
        "U16" | "I16" | "F16" | "BF16" => 2,
        "U32" | "I32" | "F32" => 4,
        "U64" | "I64" | "F64" => 8,
        _ => return None,
    })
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

/// Decode one `e4m3fn` byte (OCP FP8: sign, 4 exponent bits bias 7, 3 mantissa
/// bits; no infinity — `exp 15, mantissa 7` is NaN, maximum magnitude 448).
pub fn decode_e4m3(byte: u8) -> f32 {
    let sign = byte >> 7;
    let exp = (byte >> 3) & 0xF;
    let man = byte & 0x7;
    let v = if exp == 0 {
        // Subnormals: mantissa/8 · 2^-6, no implicit leading one.
        man as f32 * 0.001953125
    } else {
        (1.0 + man as f32 / 8.0) * 2f32.powi(exp as i32 - 7)
    };
    let v = if exp == 15 && man == 7 { f32::NAN } else { v };
    if sign == 1 {
        -v
    } else {
        v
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

    /// A safetensors file with a hand-written JSON header.
    fn write_raw(path: &Path, header: &str, data: &[u8]) {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        std::fs::write(path, bytes).unwrap();
    }

    /// The error `SafeTensors::open` reports for a file.
    fn open_error(path: &Path) -> String {
        SafeTensors::open(path).err().expect("malformed header accepted").to_string()
    }

    /// Short, long or non-integer data_offsets, non-integer shapes and byte
    /// ranges that do not match the shape are format errors naming the
    /// tensor, never an index panic or a silently zeroed value.
    #[test]
    fn malformed_entries_are_rejected() {
        let dir = crate::testing::TempDir::new("st-malformed");
        let path = dir.file("m.safetensors");
        for (entry, msg) in [
            (r#""dtype":"F32","shape":[1],"data_offsets":[]"#, "data_offsets must be [start, end]"),
            (r#""dtype":"F32","shape":[1],"data_offsets":[0]"#, "data_offsets must be [start, end]"),
            (r#""dtype":"F32","shape":[1],"data_offsets":[0,4,8]"#, "data_offsets must be [start, end]"),
            (r#""dtype":"F32","shape":[1],"data_offsets":[0,"4"]"#, "data_offsets must be [start, end]"),
            (r#""dtype":"F32","shape":[-1],"data_offsets":[0,4]"#, "shape must be a list of sizes"),
            (r#""dtype":"F32","shape":[2],"data_offsets":[0,4]"#, "4 bytes do not hold F32 [2]"),
            (r#""dtype":"BF16","shape":[1],"data_offsets":[0,4]"#, "4 bytes do not hold BF16 [1]"),
            (r#""dtype":"U32","shape":[1,2],"data_offsets":[0,4]"#, "4 bytes do not hold U32 [1, 2]"),
        ] {
            write_raw(&path, &format!(r#"{{"a":{{{entry}}}}}"#), &[0; 8]);
            let err = open_error(&path);
            assert!(err.contains(&format!("tensor 'a': {msg}")), "{entry}: {err}");
        }
    }

    /// An fp8 scale grid must hold the values its shape promises: checked at
    /// open, so dequantisation never indexes past the decoded scales.
    #[test]
    fn fp8_scale_grid_must_match_its_bytes() {
        let dir = crate::testing::TempDir::new("st-fp8");
        let path = dir.file("w.safetensors");
        let header = |grid: &str, scale_end: usize| {
            format!(
                r#"{{"w":{{"dtype":"F8_E4M3","shape":[2,2],"data_offsets":[0,4]}},"w_scale_inv":{{"dtype":"F32","shape":{grid},"data_offsets":[4,{scale_end}]}}}}"#
            )
        };
        let mut data = vec![0x38u8; 4]; // four fp8 ones
        data.extend_from_slice(&2.0f32.to_le_bytes());
        data.extend_from_slice(&3.0f32.to_le_bytes());
        for scale_end in [4, 12] {
            write_raw(&path, &header("[1,1]", scale_end), &data);
            assert!(open_error(&path).contains("tensor 'w_scale_inv'"), "scale record ending at {scale_end}");
        }
        // An empty grid holds its zero bytes, so only the load can refuse it.
        write_raw(&path, &header("[0,1]", 4), &data);
        let err = SafeTensors::open(&path).unwrap().tensor("w").unwrap_err().to_string();
        assert!(err.contains("grid 0x1 does not divide 2x2"), "{err}");
        write_raw(&path, &header("[1,1]", 8), &data);
        assert_eq!(SafeTensors::open(&path).unwrap().tensor("w").unwrap().to_vec(), [2.0; 4]);
    }
}

#[cfg(test)]
mod fp8_tests {
    use super::decode_e4m3;

    #[test]
    fn e4m3_reference_values() {
        assert_eq!(decode_e4m3(0x00), 0.0);
        assert_eq!(decode_e4m3(0x80), -0.0f32.copysign(-1.0) * 0.0);
        assert_eq!(decode_e4m3(0x38), 1.0, "exp 7 (bias) man 0");
        assert_eq!(decode_e4m3(0x7E), 448.0, "maximum magnitude");
        assert_eq!(decode_e4m3(0xFE), -448.0);
        assert!(decode_e4m3(0x7F).is_nan(), "s=0 e=15 m=7 is NaN");
        assert!(decode_e4m3(0xFF).is_nan());
        assert_eq!(decode_e4m3(0x01), 2f32.powi(-9), "smallest subnormal");
        assert_eq!(decode_e4m3(0x07), 7.0 * 2f32.powi(-9), "largest subnormal");
        assert_eq!(decode_e4m3(0x08), 2f32.powi(-6), "smallest normal");
        assert_eq!(decode_e4m3(0xB8), -1.0);
    }
}
