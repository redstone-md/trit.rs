//! Recognising model files, and what listings show of their tensors.

use std::path::Path;

use super::{gguf, hf, trit_file};
use crate::{Result, TritError};

/// A tensor as stored in a model file, for listings (`trit info --tensors`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    /// Storage type, named as in the file (`BF16`, `q4_k`, ...).
    pub dtype: String,
    /// Dimensions, outermost first.
    pub shape: Vec<usize>,
    /// Bytes in the file (`None` for an encoding the crate does not know).
    pub nbytes: Option<u64>,
}

/// On-disk model formats understood by [`load_model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    /// Packed inference file (`.trit`).
    Trit,
    /// Training checkpoint (safetensors with latent weights).
    Checkpoint,
    /// HuggingFace directory (`config.json` + `*.safetensors`).
    HuggingFace,
    /// llama.cpp GGUF file.
    Gguf,
}

impl ModelFormat {
    /// The format of the model at `path`, judged from its contents, or `None`
    /// for anything else (a tokenizer JSON, a text file, ...).
    pub fn sniff(path: &Path) -> Result<Option<Self>> {
        if path.is_dir() {
            return Ok(path.join(hf::CONFIG_FILE).exists().then_some(Self::HuggingFace));
        }
        let at = |e| TritError::io_at(path, e);
        let file = std::fs::File::open(path).map_err(at)?;
        let size = file.metadata().map_err(at)?.len();
        // A magic number, or the start of a safetensors file: the `u64`
        // length of its JSON header, then the `{` opening it.
        let mut head = Vec::with_capacity(9);
        std::io::Read::read_to_end(&mut std::io::Read::take(file, 9), &mut head).map_err(at)?;
        let safetensors = head.len() == 9 && head[8] == b'{' && u64::from_le_bytes(head[..8].try_into().expect("8 bytes")) <= size - 8;
        Ok(if head.starts_with(trit_file::MAGIC) {
            Some(Self::Trit)
        } else if head.starts_with(&gguf::MAGIC) {
            Some(Self::Gguf)
        } else {
            safetensors.then_some(Self::Checkpoint)
        })
    }

    /// Detect the format of `path` from its contents.
    pub fn detect(path: &Path) -> Result<Self> {
        Self::sniff(path)?.ok_or_else(|| match path.is_dir() {
            true => TritError::format_at(path, format!("directory without {}", hf::CONFIG_FILE)),
            false => TritError::format_at(path, "not a model (expected a .trit, GGUF or safetensors file)"),
        })
    }
}
