//! Model structures and .trit file format.
//!
//! Defines the binary format for ternary models and provides
//! memory-mapped loading via memmap2.

use std::path::{Path, PathBuf};
use std::fs::File;
use std::io::{Write, BufWriter};

use crate::quant::TernaryMatrix;
use crate::{TritError, Result};

/// Magic bytes for .trit file format
pub const TRIT_MAGIC: &[u8; 4] = b"TRIT";

/// Current format version
pub const TRIT_VERSION: u32 = 1;

/// File format flags
pub const FLAG_HAS_SCALE: u32 = 1 << 0;
pub const FLAG_BIT_WIDTH_3: u32 = 1 << 1;

/// Model configuration
#[derive(Debug, Clone)]
pub struct ModelConfig {
    /// Number of transformer layers
    pub n_layers: u32,
    /// Hidden dimension
    pub hidden_dim: u32,
    /// Number of attention heads
    pub n_heads: u32,
    /// Number of KV heads (for GQA)
    pub n_kv_heads: u32,
    /// Head dimension
    pub head_dim: u32,
    /// Vocabulary size
    pub vocab_size: u32,
    /// Maximum sequence length
    pub max_seq_len: u32,
}

impl ModelConfig {
    /// Create a new model config
    pub fn new(
        n_layers: u32,
        hidden_dim: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        vocab_size: u32,
        max_seq_len: u32,
    ) -> Self {
        Self {
            n_layers,
            hidden_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_seq_len,
        }
    }

    /// Calculate KV cache size per token (in bytes)
    pub fn kv_cache_per_token(&self) -> usize {
        // 2 (K and V) × n_layers × n_kv_heads × head_dim × sizeof(f16)
        2 * self.n_layers as usize * self.n_kv_heads as usize * self.head_dim as usize * 2
    }

    /// Calculate maximum sequence length given memory budget
    pub fn max_seq_len_for_budget(&self, available_bytes: usize) -> usize {
        let per_token = self.kv_cache_per_token();
        if per_token == 0 {
            return self.max_seq_len as usize;
        }
        let max = available_bytes / per_token;
        max.min(self.max_seq_len as usize).max(512)
    }
}

impl Default for ModelConfig {
    /// Default config for a small model (for testing)
    fn default() -> Self {
        Self {
            n_layers: 6,
            hidden_dim: 384,
            n_heads: 6,
            n_kv_heads: 2,
            head_dim: 64,
            vocab_size: 32000,
            max_seq_len: 2048,
        }
    }
}

/// Tensor entry in the .trit file
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct TensorEntry {
    /// Offset to packed weight data (from file start)
    pub data_offset: u64,
    /// Size of packed data in bytes
    pub data_size: u64,
    /// Offset to fp16 scale value
    pub scale_offset: u64,
    /// Number of rows
    pub rows: u32,
    /// Number of columns
    pub cols: u32,
}

impl TensorEntry {
    const SIZE: usize = 32; // 8+8+8+4+4
}

/// Loaded model with memory-mapped weights
pub struct Model {
    /// Model configuration
    pub config: ModelConfig,
    /// Weight matrices (one per layer × type)
    pub tensors: Vec<TernaryMatrix>,
    /// Memory-mapped file (kept alive)
    _mmap: Option<memmap2::Mmap>,
    /// Source file path
    path: PathBuf,
}

impl Model {
    /// Get model configuration
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Get tensor by index
    pub fn tensor(&self, idx: usize) -> Option<&TernaryMatrix> {
        self.tensors.get(idx)
    }

    /// Get number of tensors
    pub fn num_tensors(&self) -> usize {
        self.tensors.len()
    }

    /// Get source file path
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Save model to .trit file
    pub fn save(path: impl AsRef<Path>, config: &ModelConfig, tensors: &[TernaryMatrix]) -> Result<()> {
        let file = File::create(path.as_ref())?;
        let mut writer = BufWriter::new(file);

        // Write header
        writer.write_all(TRIT_MAGIC)?;
        writer.write_all(&TRIT_VERSION.to_le_bytes())?;
        writer.write_all(&FLAG_HAS_SCALE.to_le_bytes())?;
        writer.write_all(&FLAG_BIT_WIDTH_3.to_le_bytes())?;
        writer.write_all(&config.n_layers.to_le_bytes())?;
        writer.write_all(&config.hidden_dim.to_le_bytes())?;
        writer.write_all(&config.n_heads.to_le_bytes())?;
        writer.write_all(&config.n_kv_heads.to_le_bytes())?;
        writer.write_all(&config.head_dim.to_le_bytes())?;
        writer.write_all(&config.vocab_size.to_le_bytes())?;
        writer.write_all(&config.max_seq_len.to_le_bytes())?;
        writer.write_all(&0u32.to_le_bytes())?; // reserved

        // Calculate offsets for tensor table
        let header_size = 4 + 4 + 4 + 4 + 4*7 + 4; // magic + version + flags + reserved + 7 config fields + reserved
        let table_size = tensors.len() * TensorEntry::SIZE;
        let data_start = (header_size + table_size) as u64;

        // Write tensor table (with placeholder offsets)
        let mut current_offset = data_start;
        let mut entries = Vec::new();

        for tensor in tensors {
            let (rows, cols) = tensor.shape();
            let packed_size = tensor.packed_data().len() as u64;
            let scale_size = 2u64; // fp16 = 2 bytes

            let entry = TensorEntry {
                data_offset: current_offset,
                data_size: packed_size,
                scale_offset: current_offset + packed_size,
                rows: rows as u32,
                cols: cols as u32,
            };
            entries.push(entry);

            current_offset += packed_size + scale_size;
        }

        // Write tensor entries
        for entry in &entries {
            writer.write_all(&entry.data_offset.to_le_bytes())?;
            writer.write_all(&entry.data_size.to_le_bytes())?;
            writer.write_all(&entry.scale_offset.to_le_bytes())?;
            writer.write_all(&entry.rows.to_le_bytes())?;
            writer.write_all(&entry.cols.to_le_bytes())?;
        }

        // Write tensor data (packed weights + scale)
        for tensor in tensors.iter() {
            writer.write_all(tensor.packed_data())?;

            // Write scale as fp16 (convert f32 to f16)
            let scale = tensor.scale();
            let f16_val = f32_to_f16(scale);
            writer.write_all(&f16_val.to_le_bytes())?;
        }

        Ok(())
    }

    /// Load model from .trit file (memory-mapped)
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let mmap = unsafe { memmap2::Mmap::map(&file)? };

        // Read header
        if mmap.len() < 44 {
            return Err(TritError::InvalidModelFormat("File too small for header".into()));
        }

        // Validate magic
        if &mmap[0..4] != TRIT_MAGIC {
            return Err(TritError::InvalidModelFormat("Invalid magic bytes".into()));
        }

        let version = u32::from_le_bytes(mmap[4..8].try_into().unwrap());
        if version != TRIT_VERSION {
            return Err(TritError::InvalidModelFormat(format!("Unsupported version: {}", version)));
        }

        let _flags = u32::from_le_bytes(mmap[8..12].try_into().unwrap());
        let _reserved = u32::from_le_bytes(mmap[12..16].try_into().unwrap());

        let config = ModelConfig {
            n_layers: u32::from_le_bytes(mmap[16..20].try_into().unwrap()),
            hidden_dim: u32::from_le_bytes(mmap[20..24].try_into().unwrap()),
            n_heads: u32::from_le_bytes(mmap[24..28].try_into().unwrap()),
            n_kv_heads: u32::from_le_bytes(mmap[28..32].try_into().unwrap()),
            head_dim: u32::from_le_bytes(mmap[32..36].try_into().unwrap()),
            vocab_size: u32::from_le_bytes(mmap[36..40].try_into().unwrap()),
            max_seq_len: u32::from_le_bytes(mmap[40..44].try_into().unwrap()),
        };

        // Read tensor table
        let _header_size = 44;
        let num_tensors = config.n_layers as usize * 3; // Q, K, V projections per layer (simplified)

        // For now, create empty tensors (full loading would parse tensor entries)
        let mut tensors = Vec::new();
        for _ in 0..num_tensors {
            // Placeholder - actual loading would parse entries
            tensors.push(TernaryMatrix::new(0, 0));
        }

        Ok(Self {
            config,
            tensors,
            _mmap: Some(mmap),
            path,
        })
    }
}

/// Convert f32 to f16 (half-precision)
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xFF) as i32;
    let mantissa = (bits >> 13) & 0x3FF;

    if exponent == 0 {
        // Zero
        sign
    } else if exponent < -14 {
        // Underflow to zero (simplified - no denormals)
        sign
    } else if exponent > 127 + 15 {
        // Overflow to infinity
        sign | 0x7C00
    } else {
        // Normal number
        let new_exponent = (exponent - 127 + 15) as u16;
        sign | (new_exponent << 10) | mantissa as u16
    }
}

/// Convert f16 to f32
#[allow(dead_code)]
fn f16_to_f32(val: u16) -> f32 {
    let sign = ((val >> 15) & 1) as u32;
    let exponent = ((val >> 10) & 0x1F) as i32;
    let mantissa = (val & 0x3FF) as u32;

    if exponent == 0 {
        if mantissa == 0 {
            // Zero
            f32::from_bits(sign << 31)
        } else {
            // Denormal
            f32::from_bits((sign << 31) | ((mantissa + 1024) << 13))
        }
    } else if exponent == 31 {
        if mantissa == 0 {
            // Infinity
            f32::from_bits((sign << 31) | 0x7F800000)
        } else {
            // NaN
            f32::from_bits((sign << 31) | 0x7FC00000)
        }
    } else {
        // Normal number
        let new_exponent = (exponent - 15 + 127) as u32;
        f32::from_bits((sign << 31) | (new_exponent << 23) | (mantissa << 13))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_config_defaults() {
        let config = ModelConfig::default();
        assert_eq!(config.n_layers, 6);
        assert_eq!(config.hidden_dim, 384);
        assert_eq!(config.max_seq_len, 2048);
    }

    #[test]
    fn test_kv_cache_per_token() {
        let config = ModelConfig::default();
        let per_token = config.kv_cache_per_token();
        // 2 * 6 * 2 * 64 * 2 = 3072 bytes per token
        assert_eq!(per_token, 3072);
    }

    #[test]
    fn test_max_seq_len_for_budget() {
        let config = ModelConfig::default();
        let per_token = config.kv_cache_per_token();

        // 8MB budget
        let budget = 8 * 1024 * 1024;
        let max_seq = config.max_seq_len_for_budget(budget);

        // Should be limited by max_seq_len
        assert_eq!(max_seq, 2048);
    }

    #[test]
    fn test_f16_conversion() {
        let test_cases = [0.0f32, 1.0, -1.0, 0.5, 2.0, 0.001];
        for &val in &test_cases {
            let f16 = f32_to_f16(val);
            let back = f16_to_f32(f16);
            // f16 has limited precision, so check relative error
            if val != 0.0 {
                assert!(
                    ((back - val) / val).abs() < 0.01,
                    "f16 conversion failed for {}: got {}",
                    val, back
                );
            }
        }
    }
}
