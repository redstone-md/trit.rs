//! Helpers shared by unit tests, integration tests and examples.

use std::path::{Path, PathBuf};

use crate::rng;
use crate::stats::all_close;
use crate::tensor::Tensor;

/// A uniquely named temporary directory, removed on drop.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("trit-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }

    /// Path of a file inside the directory.
    pub fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

/// Seeded standard-normal values.
pub fn randn_vec(len: usize, seed: u64) -> Vec<f32> {
    rng::manual_seed(seed);
    rng::normal_vec(len, 0.0, 1.0)
}

/// Seeded standard-normal trainable tensor.
pub fn param(shape: &[usize], seed: u64) -> Tensor {
    rng::manual_seed(seed);
    Tensor::randn(shape).requires_grad_()
}

/// Reference `[m, k] · [k, n]` product.
pub fn naive_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            c[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
        }
    }
    c
}

/// Added tokens of [`qwen_like_tokenizer_json`], with ids from 256 on.
pub const QWEN_SPECIAL_TOKENS: [&str; 6] =
    ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"];

/// Pre-tokenization pattern of Qwen2/Qwen3 tokenizers.
const QWEN_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// A byte-level BPE `tokenizer.json` without merges: the 256 bytes (ids
/// 0..256) and Qwen's chat and vision markers ([`QWEN_SPECIAL_TOKENS`]).
pub fn qwen_like_tokenizer_json() -> String {
    // GPT-2's byte-to-character map: printable bytes stand for themselves.
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    let mut shifted = 0u32;
    let vocab: serde_json::Map<String, serde_json::Value> = (0..=255u8)
        .map(|b| {
            let c = if printable(b) {
                char::from(b)
            } else {
                shifted += 1;
                char::from_u32(255 + shifted).expect("valid char")
            };
            (c.to_string(), serde_json::json!(b))
        })
        .collect();
    let added: Vec<serde_json::Value> = QWEN_SPECIAL_TOKENS
        .iter()
        .enumerate()
        .map(|(i, t)| serde_json::json!({"id": 256 + i, "content": t, "special": true, "normalized": false, "lstrip": false, "rstrip": false, "single_word": false}))
        .collect();
    serde_json::json!({
        "version": "1.0", "added_tokens": added, "normalizer": null,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": QWEN_SPLIT}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
        ]},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "", "end_of_word_suffix": "",
                  "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": vocab, "merges": []}
    })
    .to_string()
}

/// A tiny Qwen3.5-like hybrid: Gated DeltaNet layers around a full-attention layer.
pub fn tiny_hybrid_config(vocab: usize, max_seq_len: usize) -> crate::models::TransformerConfig {
    use crate::models::{LayerAttention, LinearAttentionConfig, TransformerConfig};
    let mut c = TransformerConfig::new(vocab, 32, 4, 4, 2, max_seq_len);
    c.head_dim = 16;
    c.layer_types = vec![LayerAttention::Linear, LayerAttention::Full, LayerAttention::Linear, LayerAttention::Linear];
    c.linear_attention = Some(LinearAttentionConfig {
        key_heads: 2,
        value_heads: 4,
        key_dim: 8,
        value_dim: 6,
        conv_kernel: 4,
        kind: Default::default(),
        gate_lower_bound: None,
        sigmoid_gate: false,
    });
    c
}

/// A tiny Qwen3.5-like vision-language configuration for the vocabulary of
/// [`qwen_like_tokenizer_json`]: gated attention with partial, interleaved
/// M-RoPE (Gated DeltaNet layers too when `hybrid`) and a one-block vision
/// tower over 4×4 patches merged 2×2, for images of 8×8 to 32×32 pixels.
pub fn tiny_vision_config(hybrid: bool) -> crate::models::TransformerConfig {
    use crate::models::{LayerAttention, LinearAttentionConfig, TransformerConfig, VisionConfig};
    let mut c = TransformerConfig::new(256 + QWEN_SPECIAL_TOKENS.len(), 32, 4, 4, 2, 256);
    c.head_dim = 16;
    (c.attn_output_gate, c.qk_norm, c.rotary_fraction) = (true, true, 0.5);
    c.mrope = Some(crate::nn::Mrope { section: [2, 1, 1], interleaved: true });
    if hybrid {
        c.layer_types = vec![LayerAttention::Linear, LayerAttention::Full, LayerAttention::Linear, LayerAttention::Full];
        c.linear_attention = Some(LinearAttentionConfig {
            key_heads: 2,
            value_heads: 4,
            key_dim: 8,
            value_dim: 6,
            conv_kernel: 4,
            kind: Default::default(),
            gate_lower_bound: None,
            sigmoid_gate: false,
        });
    }
    let token = |t: &str| 256 + QWEN_SPECIAL_TOKENS.iter().position(|s| *s == t).expect("special token") as u32;
    c.vision = Some(VisionConfig {
        depth: 1,
        hidden_size: 16,
        intermediate_size: 32,
        num_heads: 2,
        in_channels: 3,
        patch_size: 4,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        out_hidden_size: 32,
        num_position_embeddings: 16,
        hidden_act: Default::default(),
        rope_theta: 10_000.0,
        image_token_id: token("<|image_pad|>"),
        vision_start_token_id: token("<|vision_start|>"),
        vision_end_token_id: token("<|vision_end|>"),
        preprocessing: crate::image::ImageProcessorConfig { min_pixels: 64, max_pixels: 1024, ..Default::default() },
    });
    c
}

/// A PNG file of `width × height` RGB pixels given by `pixel(x, y)`.
pub fn png(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u8; 3]) -> Vec<u8> {
    let data: Vec<u8> = (0..height).flat_map(|y| (0..width).map(move |x| (x, y))).flat_map(|(x, y)| pixel(x, y)).collect();
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, width, height);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().expect("PNG header").write_image_data(&data).expect("PNG data");
    out
}

/// The message of the panic raised by `f`, or `None` if it returns.
pub fn panic_message<R>(f: impl FnOnce() -> R) -> Option<String> {
    let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).err()?;
    let text = payload.downcast_ref::<String>().map(String::as_str).or_else(|| payload.downcast_ref::<&str>().copied());
    Some(text.unwrap_or_default().to_string())
}

/// Assert `|a - b| <= tol · (1 + |b|)` element-wise.
#[track_caller]
pub fn assert_close(a: &[f32], b: &[f32], tol: f32) {
    assert!(all_close(a, b, tol, tol), "slices differ beyond {tol}: {a:?} vs {b:?}");
}
