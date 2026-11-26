//! Multi-token prediction heads distributed apart from their model, as the
//! v2 draft head of Ternary-Bonsai-2.5-27B (`mtp-v2-head.safetensors`, read
//! by mlx-vlm): one Qwen3.5 decoder layer with llama.cpp's GGUF tensor names
//! (`nextn.eh_proj`, `attn_q`, ...), MLX affine 4-bit matrices and `f32`
//! norms (already `1 + w`). The embedding table and the output head are the
//! model's. `trit convert --mtp` stores such a head in a `.trit` file, its
//! matrices requantised to 8 bits.

use std::path::{Path, PathBuf};

use serde_json::json;

use super::mlx::{MlxMatrix, MlxQuant};
use super::safetensors::SafeTensors;
use super::TensorSource;
use crate::models::names::MTP;
use crate::nn::names::WEIGHT;
use crate::quant::Q8Matrix;
use crate::tensor::Tensor;
use crate::{bail, Result};

/// GGUF stem of every parameter of the head (trit names without `mtp.` and `.weight`).
const STEMS: [(&str, &str); 15] = [
    ("fc", "nextn.eh_proj"),
    ("pre_fc_norm_embedding", "nextn.enorm"),
    ("pre_fc_norm_hidden", "nextn.hnorm"),
    ("norm", "nextn.shared_head_norm"),
    ("layers.0.input_layernorm", "attn_norm"),
    ("layers.0.post_attention_layernorm", "post_attention_norm"),
    ("layers.0.self_attn.q_proj", "attn_q"),
    ("layers.0.self_attn.k_proj", "attn_k"),
    ("layers.0.self_attn.v_proj", "attn_v"),
    ("layers.0.self_attn.o_proj", "attn_output"),
    ("layers.0.self_attn.q_norm", "attn_q_norm"),
    ("layers.0.self_attn.k_norm", "attn_k_norm"),
    ("layers.0.mlp.gate_proj", "ffn_gate"),
    ("layers.0.mlp.up_proj", "ffn_up"),
    ("layers.0.mlp.down_proj", "ffn_down"),
];

/// A multi-token prediction head in a safetensors file of its own.
pub struct MtpSidecar {
    file: SafeTensors,
    quant: MlxQuant,
    path: PathBuf,
}

impl MtpSidecar {
    /// Decoder layers of a sidecar head.
    pub const LAYERS: usize = 1;

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = SafeTensors::open(&path)?;
        let meta = file.metadata();
        let number = |k: &str| meta.get(k).and_then(|v| v.parse::<u64>().ok());
        let quant = match (meta.get("format").map(String::as_str), number("bits"), number("group_size")) {
            (Some("mlx"), Some(bits), Some(group)) => MlxQuant::parse(&json!({ "bits": bits, "group_size": group }))?,
            _ => None,
        };
        let Some(quant) = quant else {
            bail!(Format, "{}: not an MLX-quantised head (metadata format, bits and group_size expected)", path.display())
        };
        if !file.contains(&format!("{}.weight", STEMS[1].1)) {
            bail!(Format, "{}: no multi-token prediction head (no {}.weight)", path.display(), STEMS[1].1);
        }
        Ok(Self { file, quant, path })
    }

    /// The GGUF stem of the trit parameter `name`, if the head has it.
    fn stem(name: &str) -> Option<&'static str> {
        let module = name.strip_prefix(MTP)?.strip_prefix('.')?.strip_suffix(WEIGHT)?.strip_suffix('.')?;
        STEMS.iter().find(|(trit, _)| *trit == module).map(|(_, stem)| *stem)
    }

    /// The quantised matrix stored for `name`, if it is one.
    fn matrix(&self, name: &str) -> Option<Result<MlxMatrix>> {
        let stem = Self::stem(name)?;
        let raw = self.file.raw(&format!("{stem}.{WEIGHT}"))?;
        Some(MlxMatrix::new(stem, raw, self.quant, |side| self.file.contains(side).then(|| self.file.tensor(side))))
    }
}

impl TensorSource for MtpSidecar {
    fn describe(&self) -> String {
        format!("multi-token prediction head {}", self.path.display())
    }

    fn dense(&self, name: &str) -> Option<Result<Tensor>> {
        if let Some(m) = self.matrix(name) {
            return Some(m.and_then(|m| m.to_tensor()));
        }
        let hf = format!("{}.{WEIGHT}", Self::stem(name)?);
        self.file.contains(&hf).then(|| self.file.tensor(&hf))
    }

    fn q8(&self, name: &str) -> Option<Result<Q8Matrix>> {
        self.matrix(name).map(|m| m.map(|m| m.to_q8()))
    }
}
