//! GGUF imports of ternary models and the row orders of llama.cpp's converter.

mod common;

use common::gguf::Crafted;
use common::models::{assert_same_logits, group_ternary, hf_config, tiny_config, write_hf};
use trit::dtype::DType;
use trit::io::{load_model, LoadOptions, TensorSource};
use trit::nn::Module;
use trit::prelude::*;
use trit::testing::TempDir;

/// GGUF bytes of `t` as f32 (type 0) or f16 (type 1).
fn float(t: &[f32], ty: u32) -> Vec<u8> {
    [DType::F32, DType::F16][ty as usize].encode_f32(t).unwrap()
}

/// The rows of `t` as llama.cpp's converter writes q and k of llama models
/// (`w.reshape(heads, 2, width / 2, cols).swapaxes(1, 2)`).
fn permuted(t: &Tensor, heads: usize) -> Tensor {
    let (rows, cols) = (t.size(0), t.size(1));
    t.reshape([heads, 2, rows / heads / 2, cols]).permute(&[0, 2, 1, 3]).reshape([rows, cols])
}

/// Metadata of `cfg` for a dense architecture.
fn dense_arch(arch: &str, cfg: &TransformerConfig) -> Crafted {
    let keys = [
        ("embedding_length", cfg.hidden_size),
        ("block_count", cfg.num_layers),
        ("feed_forward_length", cfg.intermediate_size),
        ("attention.head_count", cfg.num_heads),
        ("attention.head_count_kv", cfg.num_kv_heads),
        ("attention.key_length", cfg.head_dim),
        ("context_length", cfg.max_seq_len),
        ("vocab_size", cfg.vocab_size),
    ];
    Crafted::arch(arch, &keys.map(|(k, v)| (k, v as u32)))
}

/// Name of a trit parameter in llama.cpp's conversions of dense models.
fn dense_name(name: &str) -> String {
    let names = [
        ("embed_tokens", "token_embd"),
        ("lm_head", "output"),
        ("layers.", "blk."),
        ("input_layernorm", "attn_norm"),
        ("post_attention_layernorm", "ffn_norm"),
        ("self_attn.o_proj", "attn_output"),
        ("self_attn.", "attn_"),
        ("mlp.", "ffn_"),
        ("_proj", ""),
    ];
    let name = if name == "norm.weight" { "output_norm.weight" } else { name };
    names.iter().fold(name.to_string(), |n, (from, to)| n.replace(from, to))
}

/// A ternary model stored as a HuggingFace directory and as the GGUF file
/// llama.cpp makes of it (`permute`: with the rows of q and k permuted) gives
/// the same logits.
#[track_caller]
fn assert_same_as_hf(tag: &str, (hf_arch, arch, permute): (&str, &str, bool), cfg: TransformerConfig) {
    let dir = TempDir::new(tag);
    manual_seed(17);
    let source = Transformer::new(cfg.clone()).unwrap();
    let params: Vec<(String, Tensor)> =
        source.named_parameters().into_iter().map(|(n, t)| if t.ndim() == 2 { (n, group_ternary(&t)) } else { (n, t) }).collect();
    let hf = dir.file("hf");
    write_hf(&hf, &hf_config(&cfg, hf_arch), &params, DType::F16);
    for ty in [0, 1] {
        let mut gguf = dense_arch(arch, &cfg);
        for (name, t) in &params {
            let heads = [("q_proj", cfg.num_heads), ("k_proj", cfg.num_kv_heads)].into_iter().find(|(p, _)| name.contains(p));
            let t = match heads {
                Some((_, heads)) if permute => permuted(t, heads),
                _ => t.clone(),
            };
            let dims: Vec<u64> = t.dims().iter().rev().map(|&d| d as u64).collect();
            // Weights rounded to f16 as in the directory.
            let bytes = float(&DType::F16.decode_f32(&float(&t.to_vec(), 1)).unwrap(), ty);
            gguf = gguf.stored(&dense_name(name), &dims, ty, &bytes);
        }
        let path = dir.file("m.gguf");
        gguf.write(&path, 0);
        let [a, b] = [&path, &hf].map(|p| load_model(p, &LoadOptions::default()).unwrap().model);
        assert_same_logits(&a, &b, 0.0);
    }
}

/// llama.cpp permutes the rows of q and k of llama models; with fewer KV
/// heads than heads, by each projection's own head count.
#[test]
fn llama_queries_and_keys_are_unpermuted() {
    let cfg = TransformerConfig { tie_embeddings: false, ..tiny_config(24) };
    assert_same_as_hf("gguf-llama", ("LlamaForCausalLM", "llama", true), cfg);
}

/// Other architectures are converted without the permutation.
#[test]
fn qwen3_queries_and_keys_keep_their_order() {
    let cfg = TransformerConfig { tie_embeddings: false, qk_norm: true, ..tiny_config(24) };
    assert_same_as_hf("gguf-qwen3", ("Qwen3ForCausalLM", "qwen3", false), cfg);
}

/// Biases of permuted projections follow their rows, and 16-bit storage,
/// which cannot be reordered in place, is not handed out for them.
#[test]
fn biases_of_llama_queries_are_unpermuted() {
    let rows: Vec<f32> = (0..64).map(|i| i as f32).collect();
    // Heads of 16: rows 0 and 1 of the file are rows 0 and 8 of the model.
    let gguf = Crafted::llama()
        .stored("blk.0.attn_q.bias", &[64], 0, &float(&rows, 0))
        .stored("blk.0.attn_v.bias", &[64], 0, &float(&rows, 0))
        .stored("blk.0.attn_q.weight", &[2, 64], 1, &float(&[0.5; 128], 1))
        .stored("blk.0.attn_v.weight", &[2, 64], 1, &float(&[0.5; 128], 1))
        .open("llama-bias", 0)
        .unwrap();
    let bias = |p: &str| gguf.dense(&format!("layers.0.self_attn.{p}.bias")).unwrap().unwrap().to_vec();
    let expected: Vec<f32> = (0..64).map(|i| (i / 16 * 16 + if i % 16 < 8 { i % 16 * 2 } else { (i % 16 - 8) * 2 + 1 }) as f32).collect();
    assert_eq!(bias("q_proj"), expected);
    assert_eq!(bias("v_proj"), rows);
    assert!(gguf.half("layers.0.self_attn.q_proj.weight").is_none());
    assert!(gguf.half("layers.0.self_attn.v_proj.weight").is_some());
}
