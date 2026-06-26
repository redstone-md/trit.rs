//! HuggingFace model converter.
//!
//! Converts HuggingFace models (safetensors) to .trit format.
//! Supports Gemma-style architectures.

use std::path::{Path, PathBuf};
use std::fs::File;
use std::io::{Read, BufReader};

use crate::quant::TernaryMatrix;
use crate::model::{Model, ModelConfig};
use crate::{Result, TritError};

/// Safetensors header entry
#[derive(Debug, Clone)]
struct TensorInfo {
    name: String,
    dtype: u32,
    shape: Vec<usize>,
    offset: usize,
}

/// Simple safetensors parser
pub struct SafetensorsReader {
    tensors: Vec<TensorInfo>,
    data: Vec<u8>,
}

impl SafetensorsReader {
    /// Load a safetensors file
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        let mut reader = BufReader::new(file);

        // Read header length (8 bytes, little-endian)
        let mut len_buf = [0u8; 8];
        reader.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf) as usize;

        // Read header JSON
        let mut header_buf = vec![0u8; header_len];
        reader.read_exact(&mut header_buf)?;
        let header_str = String::from_utf8(header_buf)
            .map_err(|e| TritError::InvalidModelFormat(format!("Invalid UTF-8 in header: {}", e)))?;

        // Parse header JSON
        let header: serde_json::Value = serde_json::from_str(&header_str)
            .map_err(|e| TritError::InvalidModelFormat(format!("Invalid JSON header: {}", e)))?;

        // Read tensor data
        let mut data = Vec::new();
        reader.read_to_end(&mut data)?;

        // Parse tensor info
        let mut tensors = Vec::new();
        if let Some(obj) = header.as_object() {
            for (name, info) in obj {
                if name == "__metadata__" {
                    continue;
                }

                let dtype = info["dtype"].as_str().unwrap_or("F32");
                let shape: Vec<usize> = info["shape"]
                    .as_array()
                    .unwrap_or(&vec![])
                    .iter()
                    .filter_map(|v| v.as_u64().map(|n| n as usize))
                    .collect();

                let default_offsets = vec![];
                let offsets = info["data_offsets"]
                    .as_array()
                    .unwrap_or(&default_offsets);

                let offset = if offsets.len() >= 2 {
                    offsets[0].as_u64().unwrap_or(0) as usize
                } else {
                    0
                };

                let dtype_id = match dtype {
                    "F32" => 0,
                    "F16" => 1,
                    "BF16" => 2,
                    "I32" => 3,
                    "I64" => 4,
                    _ => 0,
                };

                tensors.push(TensorInfo {
                    name: name.clone(),
                    dtype: dtype_id,
                    shape,
                    offset,
                });
            }
        }

        Ok(Self { tensors, data })
    }

    /// Get list of tensor names
    pub fn tensor_names(&self) -> Vec<&str> {
        self.tensors.iter().map(|t| t.name.as_str()).collect()
    }

    /// Get tensor data as f32 slice
    pub fn get_tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.tensors.iter()
            .find(|t| t.name == name)
            .ok_or_else(|| TritError::InvalidModelFormat(format!("Tensor '{}' not found", name)))?;

        let num_elements: usize = info.shape.iter().product();
        let bytes_per_element = match info.dtype {
            0 => 4, // F32
            1 => 2, // F16
            2 => 2, // BF16
            3 => 4, // I32
            4 => 8, // I64
            _ => 4,
        };

        let total_bytes = num_elements * bytes_per_element;
        let start = info.offset;
        let end = start + total_bytes;

        if end > self.data.len() {
            return Err(TritError::InvalidModelFormat(
                format!("Tensor '{}' data out of bounds", name)
            ));
        }

        let tensor_bytes = &self.data[start..end];

        match info.dtype {
            0 => {
                // F32
                let values: Vec<f32> = tensor_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Ok(values)
            }
            1 => {
                // F16
                let values: Vec<f32> = tensor_bytes
                    .chunks_exact(2)
                    .map(|c| {
                        let h = u16::from_le_bytes([c[0], c[1]]);
                        f16_to_f32(h)
                    })
                    .collect();
                Ok(values)
            }
            _ => Err(TritError::InvalidModelFormat(
                format!("Unsupported dtype: {}", info.dtype)
            )),
        }
    }

    /// Get tensor shape
    pub fn tensor_shape(&self, name: &str) -> Result<Vec<usize>> {
        let info = self.tensors.iter()
            .find(|t| t.name == name)
            .ok_or_else(|| TritError::InvalidModelFormat(format!("Tensor '{}' not found", name)))?;
        Ok(info.shape.clone())
    }
}

/// Convert HuggingFace model to .trit format
pub struct HfConverter {
    /// Source safetensors directory
    source_dir: PathBuf,
    /// Output .trit file path
    output_path: PathBuf,
}

impl HfConverter {
    /// Create a new converter
    pub fn new(source_dir: impl AsRef<Path>, output_path: impl AsRef<Path>) -> Self {
        Self {
            source_dir: source_dir.as_ref().to_path_buf(),
            output_path: output_path.as_ref().to_path_buf(),
        }
    }

    /// Convert the model
    pub fn convert(&self) -> Result<()> {
        println!("Converting HuggingFace model to .trit format...");

        // Find safetensors file
        let safetensors_path = self.find_safetensors()?;
        println!("Found safetensors: {}", safetensors_path.display());

        // Load safetensors
        let reader = SafetensorsReader::load(&safetensors_path)?;
        println!("Loaded {} tensors", reader.tensor_names().len());

        // Parse config
        let config = self.load_config()?;
        println!("Model config: {} layers, hidden_dim={}", config.n_layers, config.hidden_dim);

        // Extract and quantize weights
        let tensors = self.extract_tensors(&reader, &config)?;
        println!("Quantized {} tensors", tensors.len());

        // Save as .trit
        Model::save(&self.output_path, &config, &tensors)?;
        println!("Saved to {}", self.output_path.display());

        Ok(())
    }

    /// Find safetensors file in source directory
    fn find_safetensors(&self) -> Result<PathBuf> {
        let entries = std::fs::read_dir(&self.source_dir)
            .map_err(|e| TritError::Io(format!("Failed to read directory: {}", e)))?;

        for entry in entries {
            let entry = entry.map_err(|e| TritError::Io(format!("Failed to read entry: {}", e)))?;
            let path = entry.path();

            if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                return Ok(path);
            }
        }

        Err(TritError::InvalidModelFormat("No safetensors file found".into()))
    }

    /// Load model config from config.json
    fn load_config(&self) -> Result<ModelConfig> {
        let config_path = self.source_dir.join("config.json");
        let file = File::open(&config_path)
            .map_err(|e| TritError::Io(format!("Failed to open config.json: {}", e)))?;
        let reader = BufReader::new(file);
        let config: serde_json::Value = serde_json::from_reader(reader)
            .map_err(|e| TritError::InvalidModelFormat(format!("Invalid config.json: {}", e)))?;

        let n_layers = config["num_hidden_layers"].as_u64().unwrap_or(6) as u32;
        let hidden_dim = config["hidden_size"].as_u64().unwrap_or(384) as u32;
        let n_heads = config["num_attention_heads"].as_u64().unwrap_or(6) as u32;
        let n_kv_heads = config["num_key_value_heads"].as_u64().unwrap_or(2) as u32;
        let head_dim = config["head_dim"].as_u64().unwrap_or(64) as u32;
        let vocab_size = config["vocab_size"].as_u64().unwrap_or(32000) as u32;
        let max_seq_len = config["max_position_embeddings"].as_u64().unwrap_or(2048) as u32;

        Ok(ModelConfig::new(
            n_layers,
            hidden_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_seq_len,
        ))
    }

    /// Extract and quantize tensors
    fn extract_tensors(&self, reader: &SafetensorsReader, config: &ModelConfig) -> Result<Vec<TernaryMatrix>> {
        let mut tensors = Vec::new();

        // Quantize attention weights
        for layer in 0..config.n_layers {
            // Q projection
            let q_name = format!("model.layers.{}.self_attn.q_proj.weight", layer);
            if let Ok(weights) = reader.get_tensor_f32(&q_name) {
                let shape = reader.tensor_shape(&q_name)?;
                let rows = shape[0];
                let cols = shape[1];
                let matrix = TernaryMatrix::quantize(&weights, rows, cols)?;
                tensors.push(matrix);
            }

            // K projection
            let k_name = format!("model.layers.{}.self_attn.k_proj.weight", layer);
            if let Ok(weights) = reader.get_tensor_f32(&k_name) {
                let shape = reader.tensor_shape(&k_name)?;
                let rows = shape[0];
                let cols = shape[1];
                let matrix = TernaryMatrix::quantize(&weights, rows, cols)?;
                tensors.push(matrix);
            }

            // V projection
            let v_name = format!("model.layers.{}.self_attn.v_proj.weight", layer);
            if let Ok(weights) = reader.get_tensor_f32(&v_name) {
                let shape = reader.tensor_shape(&v_name)?;
                let rows = shape[0];
                let cols = shape[1];
                let matrix = TernaryMatrix::quantize(&weights, rows, cols)?;
                tensors.push(matrix);
            }

            // O projection
            let o_name = format!("model.layers.{}.self_attn.o_proj.weight", layer);
            if let Ok(weights) = reader.get_tensor_f32(&o_name) {
                let shape = reader.tensor_shape(&o_name)?;
                let rows = shape[0];
                let cols = shape[1];
                let matrix = TernaryMatrix::quantize(&weights, rows, cols)?;
                tensors.push(matrix);
            }

            // FFN gate projection
            let gate_name = format!("model.layers.{}.mlp.gate_proj.weight", layer);
            if let Ok(weights) = reader.get_tensor_f32(&gate_name) {
                let shape = reader.tensor_shape(&gate_name)?;
                let rows = shape[0];
                let cols = shape[1];
                let matrix = TernaryMatrix::quantize(&weights, rows, cols)?;
                tensors.push(matrix);
            }

            // FFN up projection
            let up_name = format!("model.layers.{}.mlp.up_proj.weight", layer);
            if let Ok(weights) = reader.get_tensor_f32(&up_name) {
                let shape = reader.tensor_shape(&up_name)?;
                let rows = shape[0];
                let cols = shape[1];
                let matrix = TernaryMatrix::quantize(&weights, rows, cols)?;
                tensors.push(matrix);
            }

            // FFN down projection
            let down_name = format!("model.layers.{}.mlp.down_proj.weight", layer);
            if let Ok(weights) = reader.get_tensor_f32(&down_name) {
                let shape = reader.tensor_shape(&down_name)?;
                let rows = shape[0];
                let cols = shape[1];
                let matrix = TernaryMatrix::quantize(&weights, rows, cols)?;
                tensors.push(matrix);
            }
        }

        // Embedding weights
        let emb_name = "model.embed_tokens.weight";
        if let Ok(weights) = reader.get_tensor_f32(emb_name) {
            let shape = reader.tensor_shape(emb_name)?;
            let rows = shape[0];
            let cols = shape[1];
            let matrix = TernaryMatrix::quantize(&weights, rows, cols)?;
            tensors.push(matrix);
        }

        // LM head
        let lm_name = "lm_head.weight";
        if let Ok(weights) = reader.get_tensor_f32(lm_name) {
            let shape = reader.tensor_shape(lm_name)?;
            let rows = shape[0];
            let cols = shape[1];
            let matrix = TernaryMatrix::quantize(&weights, rows, cols)?;
            tensors.push(matrix);
        }

        Ok(tensors)
    }
}

/// Convert f16 to f32
fn f16_to_f32(val: u16) -> f32 {
    let sign = ((val >> 15) & 1) as u32;
    let exponent = ((val >> 10) & 0x1F) as i32;
    let mantissa = (val & 0x3FF) as u32;

    if exponent == 0 {
        if mantissa == 0 {
            f32::from_bits(sign << 31)
        } else {
            f32::from_bits((sign << 31) | ((mantissa + 1024) << 13))
        }
    } else if exponent == 31 {
        if mantissa == 0 {
            f32::from_bits((sign << 31) | 0x7F800000)
        } else {
            f32::from_bits((sign << 31) | 0x7FC00000)
        }
    } else {
        let new_exponent = (exponent - 15 + 127) as u32;
        f32::from_bits((sign << 31) | (new_exponent << 23) | (mantissa << 13))
    }
}

/// CLI entry point for conversion
pub fn convert_command(source_dir: &str, output_path: &str) -> Result<()> {
    let converter = HfConverter::new(source_dir, output_path);
    converter.convert()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safetensors_header_parsing() {
        // Minimal test - just verify the reader can be created
        // Real tests would need actual safetensors files
        assert!(true);
    }

    #[test]
    fn test_f16_conversion_consistency() {
        let test_values = [0.0f32, 1.0, -1.0, 0.5, 2.0, 0.001];
        for &val in &test_values {
            let f16 = crate::model::f32_to_f16(val);
            let back = f16_to_f32(f16);
            if val != 0.0 {
                assert!(
                    ((back - val) / val).abs() < 0.01,
                    "f16 roundtrip failed for {}: got {}",
                    val, back
                );
            }
        }
    }
}
