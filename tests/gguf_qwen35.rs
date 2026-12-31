//! GGUF imports of Qwen3.5-style models: Gated DeltaNet layers between
//! attention layers, with and without folded Hadamard rotations.

mod common;

use common::gguf::{kv_bool, kv_f32, kv_i32s, kv_str, kv_strs, kv_u32, Crafted};
use common::models::{assert_same_logits, group_ternary, hf_config, logits, lossless, write_safetensors, PROBE};
use trit::dtype::DType;
use trit::io::{export_trit, load_model, GgufModel, HfModel, LoadOptions, TensorSource};
use trit::models::{LayerAttention, LinearAttentionConfig};
use trit::nn::Module;
use trit::prelude::*;
use trit::testing::TempDir;

const PREFIX: &str = "prism.hadamard.";
const BLOCK: usize = 32;

/// Four layers, twice as many value heads as key heads, widths of whole
/// 128-value blocks.
fn config(tied: bool) -> TransformerConfig {
    let mut c = TransformerConfig::new(24, 128, 4, 4, 2, 64);
    (c.head_dim, c.intermediate_size, c.tie_embeddings) = (32, 256, tied);
    (c.attn_output_gate, c.qk_norm, c.rotary_fraction) = (true, true, 0.5);
    c.layer_types = (1..=4).map(|i| if i % 2 == 0 { LayerAttention::Full } else { LayerAttention::Linear }).collect();
    c.linear_attention = Some(LinearAttentionConfig {
        key_heads: 2,
        value_heads: 4,
        key_dim: 32,
        value_dim: 32,
        conv_kernel: 4,
        kind: Default::default(),
        gate_lower_bound: None,
        sigmoid_gate: false,
    });
    c
}

/// Random parameters of `cfg`, the projections and token tables ternary.
fn parameters(cfg: &TransformerConfig) -> Vec<(String, Tensor)> {
    manual_seed(23);
    let dense = |n: &str, t: &Tensor| t.ndim() < 2 || ["conv1d", "in_proj_a", "in_proj_b"].iter().any(|p| n.contains(p));
    let params = Transformer::new(cfg.clone()).unwrap().named_parameters();
    params
        .into_iter()
        .map(|(n, t)| match dense(&n, &t) {
            // Values that tell the heads apart.
            true if n.ends_with("A_log") || n.ends_with("dt_bias") => {
                let v = (0..t.numel()).map(|i| 0.3 * i as f32 - 0.4).collect();
                (n, Tensor::from_vec(v, t.shape().clone()))
            }
            true => (n, t),
            false => (n, group_ternary(&t)),
        })
        .collect()
}

/// The signs of the folded weights with `width` inputs.
fn signs(width: usize) -> Vec<i32> {
    (0..width).map(|i| if (i * 7 + width) % 5 < 2 { -1 } else { 1 }).collect()
}

/// A block of ternary values as its scale and codes (0, 1, 2).
fn codes(block: &[f32]) -> (f32, impl Iterator<Item = u32> + '_) {
    (block.iter().fold(0.0, |m, x| x.abs().max(m)), block.iter().map(|x| if *x == 0.0 { 1 } else { u32::from(*x > 0.0) * 2 }))
}

/// An mlx-lm directory of `params`, affine 2-bit where they are ternary, and
/// with the signs of every ternary weight if `folded`.
fn write_mlx(dir: &std::path::Path, cfg: &TransformerConfig, params: &[(String, Tensor)], folded: bool) {
    let l = cfg.linear_attention.unwrap();
    let mut config = hf_config(cfg, "Qwen3_5ForCausalLM");
    let extra = serde_json::json!({
        "model_type": "qwen3_5_text", "attn_output_gate": true, "partial_rotary_factor": 0.5, "quantization": { "bits": 2, "group_size": 128 },
        "layer_types": cfg.layer_types.iter().map(|t| if *t == LayerAttention::Full { "full_attention" } else { "linear_attention" }).collect::<Vec<_>>(),
        "linear_num_key_heads": l.key_heads, "linear_num_value_heads": l.value_heads, "linear_key_head_dim": l.key_dim,
        "linear_value_head_dim": l.value_dim, "linear_conv_kernel_dim": l.conv_kernel,
    });
    config.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    let mut entries = Vec::new();
    let f32s = |v: &[f32]| DType::F32.encode_f32(v).unwrap();
    for (name, t) in params {
        let (hf, values) = (HfModel::hf_name(name), t.to_vec());
        let base = hf.trim_end_matches(".weight");
        if t.ndim() < 2 || !values.chunks(128).all(|b| b.iter().all(|x| [0.0, codes(b).0].contains(&x.abs()))) {
            entries.push((hf, "F32", t.dims().to_vec(), f32s(&values)));
            continue;
        }
        let (rows, cols) = (t.size(0), t.size(1));
        let all: Vec<u32> = values.chunks(128).flat_map(|b| codes(b).1).collect();
        let words = all.chunks(16).flat_map(|c| c.iter().enumerate().map(|(i, x)| x << (2 * i)).sum::<u32>().to_le_bytes());
        let scales: Vec<f32> = values.chunks(128).map(|b| codes(b).0).collect();
        let biases: Vec<f32> = scales.iter().map(|s| -s).collect();
        entries.push((hf.clone(), "U32", vec![rows, cols / 16], words.collect()));
        entries.push((format!("{base}.scales"), "F32", vec![rows, cols / 128], f32s(&scales)));
        entries.push((format!("{base}.biases"), "F32", vec![rows, cols / 128], f32s(&biases)));
        if folded {
            let signs: Vec<f32> = signs(cols).iter().map(|&s| s as f32).collect();
            entries.push((format!("{base}.signs"), "F32", vec![cols], f32s(&signs)));
        }
    }
    std::fs::create_dir_all(dir).unwrap();
    if folded {
        config["hadamard_config"] = "hadamard.json".into();
        let manifest = serde_json::json!({ "prism.hadamard.block_size": BLOCK, "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard", "prism.hadamard.axis": "input-last-dimension" });
        std::fs::write(dir.join("hadamard.json"), manifest.to_string()).unwrap();
    }
    std::fs::write(dir.join(trit::io::hf::CONFIG_FILE), config.to_string()).unwrap();
    write_safetensors(&dir.join("model.safetensors"), &entries, serde_json::json!({ "format": "mlx" }));
}

/// GGUF name of a trit parameter.
fn gguf_name(name: &str) -> String {
    let names = [
        ("embed_tokens", "token_embd"),
        ("lm_head", "output"),
        ("layers.", "blk."),
        ("input_layernorm", "attn_norm"),
        ("post_attention_layernorm", "post_attention_norm"),
        ("self_attn.o_proj", "attn_output"),
        ("self_attn.", "attn_"),
        ("mlp.", "ffn_"),
        ("linear_attn.in_proj_qkv", "attn_qkv"),
        ("linear_attn.in_proj_z", "attn_gate"),
        ("linear_attn.in_proj_a", "ssm_alpha"),
        ("linear_attn.in_proj_b", "ssm_beta"),
        ("linear_attn.A_log", "ssm_a"),
        ("linear_attn.dt_bias", "ssm_dt.bias"),
        ("linear_attn.out_proj", "ssm_out"),
        ("linear_attn.", "ssm_"),
        ("_proj", ""),
    ];
    let name = if name == "norm.weight" { "output_norm.weight" } else { name };
    names.iter().fold(name.to_string(), |n, (from, to)| n.replace(from, to))
}

/// The rows of `t` from `first` on, value heads of `width` rows, as
/// llama.cpp's converter orders them (`_LinearAttentionVReorderBase`): the
/// heads of a key head apart, no longer side by side.
fn tiled(t: &Tensor, l: LinearAttentionConfig, first: usize, width: usize) -> Tensor {
    let cols = t.numel() / t.size(0);
    let (head, values) = (t.to_vec()[..first * cols].to_vec(), t.to_vec()[first * cols..].to_vec());
    let values = Tensor::from_vec(values, [l.key_heads, l.value_heads / l.key_heads, width, cols]).permute(&[1, 0, 2, 3]);
    Tensor::from_vec([head, values.to_vec()].concat(), t.shape().clone())
}

/// How a GGUF file stores the weights.
#[derive(Clone, Copy, PartialEq)]
enum Stored {
    Plain,
    /// As [`Stored::Plain`], with [`MERGED`] matrices in one tensor.
    Merged,
    /// With the `prism.hadamard.*` metadata of every ternary weight.
    Folded,
}

/// Matrices llama.cpp's converter concatenates by rows (`_SHARED_INPUT_MERGES`).
const MERGED: [(&str, &str, &str); 2] = [("attn_qkv.", "attn_gate.", "attn_qkv_gate."), ("ssm_beta.", "ssm_alpha.", "ssm_beta_alpha.")];

/// The GGUF file of `params`: PQ2_0 where they are ternary.
fn gguf(cfg: &TransformerConfig, params: &[(String, Tensor)], stored: Stored) -> Crafted {
    let folded = stored == Stored::Folded;
    let l = cfg.linear_attention.unwrap();
    let keys = [
        ("embedding_length", cfg.hidden_size),
        // One more block for the multi-token prediction head.
        ("block_count", cfg.num_layers + 1),
        ("nextn_predict_layers", 1),
        ("feed_forward_length", cfg.intermediate_size),
        ("attention.head_count", cfg.num_heads),
        ("attention.head_count_kv", cfg.num_kv_heads),
        ("attention.key_length", cfg.head_dim),
        ("rope.dimension_count", cfg.head_dim / 2),
        ("context_length", cfg.max_seq_len),
        ("full_attention_interval", 2),
        ("ssm.conv_kernel", l.conv_kernel),
        ("ssm.state_size", l.key_dim),
        ("ssm.group_count", l.key_heads),
        ("ssm.time_step_rank", l.value_heads),
    ];
    let mut file = Crafted::arch("qwen35", &keys.map(|(k, v)| (k, v as u32)))
        .kv(|b| kv_f32(b, "qwen35.rope.freq_base", cfg.rope_theta))
        .kv(|b| kv_f32(b, "qwen35.attention.layer_norm_rms_epsilon", cfg.norm_eps))
        .stored("blk.4.nextn.enorm.weight", &[1], 0, &[0; 4]);
    let (mut tensors, mut weights) = (Vec::new(), Vec::new());
    for (name, t) in params {
        let first = 2 * l.key_heads * l.key_dim;
        let t = match name.rsplit_once("linear_attn.").map(|(_, leaf)| leaf) {
            Some("in_proj_qkv.weight" | "conv1d.weight") => tiled(t, l, first, l.value_dim),
            Some("in_proj_z.weight") => tiled(t, l, 0, l.value_dim),
            Some("in_proj_a.weight" | "in_proj_b.weight" | "A_log" | "dt_bias") => tiled(t, l, 0, 1),
            Some("out_proj.weight") if !folded => tiled(&t.t(), l, 0, l.value_dim).t(),
            _ => t.clone(),
        };
        let mut values = t.to_vec();
        if name.ends_with("A_log") {
            values.iter_mut().for_each(|a| *a = -a.exp());
        }
        let dims: Vec<u64> = t.dims().iter().rev().map(|&d| d as u64).collect();
        let ternary = t.ndim() == 2 && values.chunks(128).all(|b| b.iter().all(|x| [0.0, codes(b).0].contains(&x.abs())));
        if !ternary {
            tensors.push((gguf_name(name), dims, 0, DType::F32.encode_f32(&values).unwrap()));
            continue;
        }
        let block = |b: &[f32]| {
            let (scale, codes) = codes(b);
            let codes: Vec<u32> = codes.collect();
            let packed = codes.chunks(4).map(|c| c.iter().enumerate().map(|(i, x)| x << (2 * i)).sum::<u32>() as u8);
            DType::F16.encode_f32(&[scale]).unwrap().into_iter().chain(packed).collect::<Vec<u8>>()
        };
        tensors.push((gguf_name(name), dims, 142, values.chunks(128).flat_map(block).collect::<Vec<u8>>()));
        weights.push(gguf_name(name));
    }
    for (a, b, merged) in MERGED.into_iter().filter(|_| stored == Stored::Merged) {
        for layer in (0..cfg.num_layers).filter(|&i| cfg.layer_types[i] == LayerAttention::Linear) {
            let [first, second] = [a, b].map(|part| {
                let at = tensors.iter().position(|t| t.0 == format!("blk.{layer}.{part}weight")).unwrap();
                tensors.remove(at)
            });
            assert_eq!(first.2, second.2);
            let dims = vec![first.1[0], first.1[1] + second.1[1]];
            tensors.push((format!("blk.{layer}.{merged}weight"), dims, first.2, [first.3, second.3].concat()));
        }
    }
    for (name, dims, ty, bytes) in &tensors {
        file = file.stored(name, dims, *ty, bytes);
    }
    if folded {
        file = hadamard(file, &weights, &Metadata { version: if cfg.tie_embeddings { 2 } else { 1 }, ..Default::default() });
    }
    file
}

/// `prism.hadamard.*` settings a test varies.
struct Metadata {
    version: u32,
    transform: &'static str,
    grouped: bool,
    values: Vec<i32>,
}

impl Default for Metadata {
    fn default() -> Self {
        let values = [signs(128), signs(256)].concat();
        Self { version: 1, transform: "normalized-sylvester-walsh-hadamard", grouped: true, values }
    }
}

fn hadamard(file: Crafted, weights: &[String], m: &Metadata) -> Crafted {
    let key = |k: &str| format!("{PREFIX}{k}");
    let weights: Vec<&str> = weights.iter().map(String::as_str).filter(|n| *n != "token_embd.weight").collect();
    file.kv(|b| kv_u32(b, &key("version"), m.version))
        .kv(|b| kv_bool(b, &key("tied_output"), m.version == 2))
        .kv(|b| kv_u32(b, &key("block_size"), BLOCK as u32))
        .kv(|b| kv_str(b, &key("transform"), m.transform))
        .kv(|b| kv_str(b, &key("axis"), "input-last-dimension"))
        .kv(|b| kv_str(b, &key("sign_mode"), "explicit"))
        .kv(|b| kv_strs(b, &key("weight_names"), &weights))
        .kv(|b| kv_strs(b, &key("inverse_weight_names"), &["token_embd.weight"]))
        .kv(|b| kv_i32s(b, &key("sign_widths"), &[128, 256]))
        .kv(|b| kv_i32s(b, &key("sign_values"), &m.values))
        .kv(|b| kv_bool(b, &key("gdn_v_grouped"), m.grouped))
}

/// The same parameters as an MLX directory and as a GGUF file give the same
/// logits, and so does a `.trit` file converted from the latter.
#[track_caller]
fn assert_same_as_mlx(tag: &str, tied: bool, stored: Stored) -> Transformer {
    let folded = stored == Stored::Folded;
    let dir = TempDir::new(tag);
    let cfg = config(tied);
    let params = parameters(&cfg);
    let (mlx, path) = (dir.file("mlx"), dir.file("m.gguf"));
    write_mlx(&mlx, &cfg, &params, folded);
    gguf(&cfg, &params, stored).write(&path, 0);
    let read = GgufModel::open(&path).unwrap();
    assert_eq!((read.config().num_layers, &read.config().layer_types), (4, &cfg.layer_types));
    assert_eq!(read.config().hadamard_block, folded.then_some(BLOCK));

    let [from_gguf, from_mlx] = [&path, &mlx].map(|p| load_model(p, &LoadOptions::default()).unwrap().model);
    let weights = from_mlx.state_dict();
    for (name, t) in from_gguf.state_dict() {
        assert!(t.allclose(&weights[&name], 1e-6, 1e-6), "{name}");
    }
    assert_same_logits(&from_gguf, &from_mlx, 1e-5);
    let trit = dir.file("m.trit");
    export_trit(&trit, &from_gguf, None, &lossless()).unwrap();
    assert_same_logits(&load_model(&trit, &LoadOptions::default()).unwrap().model, &from_gguf, 1e-5);
    from_gguf
}

/// Folded weights, with an output head (version 1 of the metadata) and tied
/// to the rotated token table (version 2). Without the signs the logits differ.
#[test]
fn parameters_are_counted() {
    let config = config(false);
    assert_eq!(config.num_params(), Transformer::new(config).unwrap().num_parameters());
}

#[test]
fn folded_models_match_their_mlx_conversion() {
    for (tag, tied) in [("qwen35-v1", false), ("qwen35-v2", true)] {
        let model = assert_same_as_mlx(tag, tied, Stored::Folded);
        let cfg = config(tied);
        let path = TempDir::new("qwen35-unfolded");
        write_mlx(path.path(), &cfg, &parameters(&cfg), false);
        let plain = load_model(path.path(), &LoadOptions::default()).unwrap().model;
        assert!(!logits(&model, &PROBE).allclose(&logits(&plain, &PROBE), 1e-2, 1e-2));
    }
}

/// Without rotations, the inputs of `ssm_out` are reordered like the value
/// heads that they come from.
#[test]
fn unfolded_models_match_their_mlx_conversion() {
    assert_same_as_mlx("qwen35-plain", false, Stored::Plain);
}

/// Current versions of llama.cpp's converter store two pairs of matrices as
/// one tensor each.
#[test]
fn merged_matrices_are_split() {
    assert_same_as_mlx("qwen35-merged", false, Stored::Merged);
}

/// A merged tensor with too few rows for its parts, or in an encoding that
/// has no scale per row, does not load.
#[test]
fn merged_matrices_that_do_not_split_are_errors() {
    let (name, param) = ("blk.0.attn_qkv_gate.weight", "layers.0.linear_attn.in_proj_z.weight");
    let cfg = config(false);
    let l = cfg.linear_attention.unwrap();
    let split = 2 * l.key_size() + l.value_size();
    for (tag, rows, ty, row_bytes, loads) in
        [("fits", split + 1, 142, 34, true), ("few", split, 142, 34, false), ("i2s", split + 1, 36, 32, false)]
    {
        let bytes = vec![0; rows * row_bytes + 32];
        let file = gguf(&cfg, &[], Stored::Plain)
            .kv(|b| kv_u32(b, "qwen35.vocab_size", 24))
            .stored(name, &[128, rows as u64], ty, &bytes)
            .open(&format!("merged-{tag}"), 0)
            .unwrap();
        assert_eq!(file.dense(param).is_some(), loads, "{tag}");
    }
}

/// Hadamard metadata that would be misread is an error: silently wrong
/// logits otherwise.
#[test]
fn unsupported_hadamard_metadata_is_refused() {
    let cfg = config(false);
    let params = parameters(&cfg);
    let folded: Vec<String> = vec!["blk.0.ssm_out.weight".into(), "blk.0.ffn_down.weight".into(), "output.weight".into()];
    let zero = |i: usize| {
        let mut values = Metadata::default().values;
        values[i] = 0;
        values
    };
    let extra = |name: &str| [&folded[..], &[name.to_string()]].concat();
    let cases: [(&str, Vec<String>, Metadata, &str); 8] = [
        ("version", folded.clone(), Metadata { version: 3, ..Default::default() }, "version 3 with tied_output false is not supported"),
        ("tied", folded.clone(), Metadata { version: 2, ..Default::default() }, "version 2 does not match the output head"),
        ("transform", folded.clone(), Metadata { transform: "dct", ..Default::default() }, "transform 'dct' is not supported"),
        ("grouped", folded.clone(), Metadata { grouped: false, ..Default::default() }, "gdn_v_grouped must be set"),
        ("zero", folded.clone(), Metadata { values: zero(5), ..Default::default() }, "sign_values must be 1 or -1"),
        ("short", folded.clone(), Metadata { values: signs(130), ..Default::default() }, "sign_values is too short"),
        ("kind", extra("blk.0.ssm_alpha.weight"), Metadata::default(), "rotation of 'blk.0.ssm_alpha.weight' is not supported"),
        ("missing", extra("blk.9.ffn_up.weight"), Metadata::default(), "tensor 'blk.9.ffn_up.weight' is missing"),
    ];
    for (tag, weights, metadata, msg) in cases {
        let err = hadamard(gguf(&cfg, &params, Stored::Plain), &weights, &metadata).open_error(&format!("hadamard-{tag}"), 0);
        assert!(err.contains("crafted.gguf: ") && err.contains(msg), "{tag}: {err}");
    }
}
