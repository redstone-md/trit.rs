//! Hand-written GGUF files.

use trit::io::GgufModel;

pub fn s(out: &mut Vec<u8>, v: &str) {
    out.extend_from_slice(&(v.len() as u64).to_le_bytes());
    out.extend_from_slice(v.as_bytes());
}
pub fn kv_u32(out: &mut Vec<u8>, k: &str, v: u32) {
    s(out, k);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}
pub fn kv_u64(out: &mut Vec<u8>, k: &str, v: u64) {
    s(out, k);
    out.extend_from_slice(&10u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}
pub fn kv_str(out: &mut Vec<u8>, k: &str, v: &str) {
    s(out, k);
    out.extend_from_slice(&8u32.to_le_bytes());
    s(out, v);
}

/// A crafted GGUF file: metadata entries and tensor headers are counted as
/// they are added, then written with aligned tensor data (zeros where none is
/// given).
#[derive(Default)]
pub struct Crafted {
    kvs: Vec<u8>,
    kv_count: u64,
    infos: Vec<u8>,
    tensor_count: u64,
    data: Vec<u8>,
}

impl Crafted {
    /// `general.architecture` plus `<arch>.<key>` u32 entries.
    pub fn arch(arch: &str, keys: &[(&str, u32)]) -> Self {
        let mut g = Self::default().kv(|b| kv_str(b, "general.architecture", arch));
        for &(k, v) in keys {
            g = g.kv(|b| kv_u32(b, &format!("{arch}.{k}"), v));
        }
        g
    }

    /// Metadata of a two-layer llama (hidden 64, 4 heads, 2 KV heads, vocabulary 100).
    pub fn llama() -> Self {
        Self::arch(
            "llama",
            &[
                ("embedding_length", 64),
                ("block_count", 2),
                ("feed_forward_length", 192),
                ("attention.head_count", 4),
                ("context_length", 2048),
                ("vocab_size", 100),
                ("attention.head_count_kv", 2),
            ],
        )
    }

    /// One more metadata entry, written by `write` (key, type and value).
    pub fn kv(mut self, write: impl FnOnce(&mut Vec<u8>)) -> Self {
        write(&mut self.kvs);
        self.kv_count += 1;
        self
    }

    pub fn tensor(mut self, name: &str, dims: &[u64], ty: u32, offset: u64) -> Self {
        tensor_header(&mut self.infos, name, dims, ty, offset);
        self.tensor_count += 1;
        self
    }

    /// A tensor with its bytes, after the data added so far.
    pub fn stored(mut self, name: &str, dims: &[u64], ty: u32, bytes: &[u8]) -> Self {
        let offset = self.data.len().next_multiple_of(32);
        self.data.resize(offset, 0);
        self.data.extend_from_slice(bytes);
        self.tensor(name, dims, ty, offset as u64)
    }

    /// Write the file with at least `data_len` bytes of tensor data.
    pub fn write(&self, path: &std::path::Path, data_len: usize) {
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&self.tensor_count.to_le_bytes());
        b.extend_from_slice(&self.kv_count.to_le_bytes());
        b.extend_from_slice(&self.kvs);
        b.extend_from_slice(&self.infos);
        b.resize(b.len().next_multiple_of(32), 0);
        let end = b.len() + data_len;
        b.extend_from_slice(&self.data);
        b.resize(end.max(b.len()), 0);
        std::fs::write(path, b).unwrap();
    }

    /// What `GgufModel::open` makes of the file (`tag` names its directory).
    pub fn open(&self, tag: &str, data_len: usize) -> trit::Result<GgufModel> {
        let dir = temp_dir(tag);
        let path = dir.join("crafted.gguf");
        self.write(&path, data_len);
        let model = GgufModel::open(&path);
        std::fs::remove_dir_all(dir).ok();
        model
    }

    /// The error `GgufModel::open` reports for the file.
    pub fn open_error(&self, tag: &str, data_len: usize) -> String {
        self.open(tag, data_len).err().expect("crafted GGUF must be rejected").to_string()
    }
}

pub fn kv_f32(out: &mut Vec<u8>, k: &str, v: f32) {
    s(out, k);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn tensor_header(out: &mut Vec<u8>, name: &str, dims: &[u64], ty: u32, offset: u64) {
    s(out, name);
    out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for d in dims {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&ty.to_le_bytes());
    out.extend_from_slice(&offset.to_le_bytes());
}

pub fn kv_strs(out: &mut Vec<u8>, k: &str, items: &[&str]) {
    s(out, k);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
    items.iter().for_each(|v| s(out, v));
}

pub fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("trit-gguf-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn kv_bool(out: &mut Vec<u8>, k: &str, v: bool) {
    s(out, k);
    out.extend_from_slice(&7u32.to_le_bytes());
    out.push(v.into());
}

/// An array of `i32`, as llama.cpp's converter writes integer lists.
pub fn kv_i32s(out: &mut Vec<u8>, k: &str, items: &[i32]) {
    s(out, k);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&5u32.to_le_bytes());
    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
    items.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
}
