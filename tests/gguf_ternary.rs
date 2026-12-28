//! GGUF imports of ternary models and the row orders of llama.cpp's converter.

mod common;

use common::gguf::Crafted;
use common::models::{
    assert_same_logits, bitnet_codes, group_ternary, hf_config, packed_bitnet_config, tiny_config, write_hf, write_packed_bitnet,
};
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

/// The parameter `name` of a model of `cfg` as files of `llama` models store it.
fn as_llama(name: &str, t: &Tensor, cfg: &TransformerConfig) -> Tensor {
    let heads = [("q_proj", cfg.num_heads), ("k_proj", cfg.num_kv_heads)].into_iter().find(|(p, _)| name.contains(p));
    heads.map_or_else(|| t.clone(), |(_, heads)| permuted(t, heads))
}

/// GGUF dimensions of `t`, innermost first.
fn gguf_dims(t: &Tensor) -> Vec<u64> {
    t.dims().iter().rev().map(|&d| d as u64).collect()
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
            let t = if permute { as_llama(name, t, &cfg) } else { t.clone() };
            let dims = gguf_dims(&t);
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

/// `[rows, 128]` ternary values, and their codes as blocks of `group` values
/// of `Q2_0` (64) or `PQ2_0` (128) with the scale `0.5`.
fn q2_blocks(rows: usize, group: usize) -> (Vec<f32>, Vec<u8>) {
    let codes: Vec<u8> = (0..rows * 128).map(|i| (i * 5 + i / 7) as u8 % 3).collect();
    let block = |codes: &[u8]| {
        let packed = codes.chunks(4).map(|c| c.iter().enumerate().map(|(i, x)| x << (2 * i)).sum());
        float(&[0.5], 1).into_iter().chain(packed).collect::<Vec<u8>>()
    };
    (codes.iter().map(|&c| (f32::from(c) - 1.0) * 0.5).collect(), codes.chunks(group).flat_map(block).collect())
}

const Q: &str = "blk.0.attn_output.weight";
const V: &str = "blk.0.attn_v.weight";

/// Type 42 stands for blocks of 64 values (ggml) and of 128 (older PrismML
/// files): the space of the tensors tells which, up to the next tensor or,
/// for a file's only one, up to its end.
#[test]
fn the_block_size_of_q2_0_files_is_settled_by_their_layout() {
    for (rows, group, ty) in [(64, 64, "q2_0"), (64, 128, "pq2_0")] {
        let (values, bytes) = q2_blocks(rows, group);
        let one = Crafted::llama().stored(Q, &[128, rows as u64], 42, &bytes);
        let two = Crafted::llama().stored(Q, &[128, rows as u64], 42, &bytes).stored(V, &[128, rows as u64], 42, &bytes);
        for (tag, gguf) in [("one", one), ("two", two)] {
            let gguf = gguf.open(&format!("q2-{group}-{tag}"), 0).unwrap();
            assert!(gguf.tensor_entries().iter().all(|e| e.dtype == ty), "{:?}", gguf.tensor_entries());
            let name = "layers.0.self_attn.o_proj.weight";
            assert_eq!(gguf.dense(name).unwrap().unwrap().to_vec(), values);
            // Packed without loss.
            assert_eq!(gguf.packed(name).unwrap().unwrap().to_f32(), values);
        }
    }
    // Room for neither.
    let (_, bytes) = q2_blocks(64, 128);
    let odd = |len: usize| Crafted::llama().stored(Q, &[128, 64], 42, &vec![0; len]).stored(V, &[128, 64], 142, &bytes);
    let err = odd(3 * bytes.len()).open_error("q2-odd", 0);
    assert!(err.contains("crafted.gguf: ") && err.contains("neither blocks of 64 values nor of 128"), "{err}");
}

/// A row has one scale per 128 weights: two `Q2_0` blocks of 64 keep their
/// values if one is all zeros, but not with two different scales.
#[test]
fn q2_0_blocks_with_different_scales_are_ternarised_again() {
    let name = "layers.0.self_attn.o_proj.weight";
    for (second, lossless) in [(0u8, false), (0b01_01_01_01, true)] {
        let block = |scale: f32, codes: u8| [float(&[scale], 1), vec![codes; 16]].concat();
        // Weights of -0.5, then of -0.25 or 0.
        let bytes = [block(0.5, 0), block(0.25, second)].concat().repeat(4);
        let gguf = Crafted::llama().stored(Q, &[128, 4], 42, &bytes).open(&format!("q2-scales-{lossless}"), 0).unwrap();
        let dense = gguf.dense(name).unwrap().unwrap().to_vec();
        assert_eq!((dense[0], dense[64]), (-0.5, if lossless { 0.0 } else { -0.25 }));
        let packed = gguf.packed(name).unwrap().unwrap().to_f32();
        assert_eq!(packed == dense, lossless);
        if !lossless {
            assert!(packed.iter().all(|&x| x == -0.375), "{packed:?}");
        }
    }
}

/// Files cut short, whichever type their last tensor has.
#[test]
fn truncated_ternary_tensors_are_out_of_bounds() {
    let (_, bytes) = q2_blocks(64, 128);
    for ty in [42, 142, 143, 41] {
        let gguf = Crafted::llama().stored(Q, &[128, 64], 42, &bytes).stored(V, &[128, 64], ty, &[0; 64]);
        let err = gguf.open_error(&format!("cut-{ty}"), 0);
        assert!(err.contains(&format!("'{V}' is out of bounds")), "{err}");
    }
}

/// A block scale that is not finite cannot be packed.
#[test]
fn non_finite_block_scales_are_errors() {
    for ty in [142, 143] {
        let (_, mut bytes) = q2_blocks(4, 128);
        bytes.resize(4 * if ty == 142 { 34 } else { 28 }, 0);
        let at = if ty == 142 { 34 } else { 28 + 26 };
        bytes[at..at + 2].copy_from_slice(&float(&[f32::NAN], 1));
        let gguf = Crafted::llama().stored(Q, &[128, 4], ty, &bytes).open(&format!("nan-{ty}"), 0).unwrap();
        assert!(gguf.packed("layers.0.self_attn.o_proj.weight").unwrap().is_err(), "type {ty}");
    }
}

/// An unknown type is refused with the list of those supported.
#[test]
fn unsupported_types_list_the_supported_ones() {
    let err = Crafted::llama().stored(Q, &[128, 4], 99, &[0; 512]).open_error("type", 0);
    for ty in ["unsupported type 99", "q8_1", "iq4_nl", "pq2_0", "ptq1_0"] {
        assert!(err.contains(ty), "{err}");
    }
}

/// Codes of an `I2_S` matrix (`[rows, 128]`), whose scale follows them.
fn i2_s(codes: &[u8], scale: f32) -> Vec<u8> {
    let block = |c: &[u8]| (0..32).map(|j| c[j] << 6 | c[j + 32] << 4 | c[j + 64] << 2 | c[j + 96]).collect::<Vec<u8>>();
    let mut bytes: Vec<u8> = codes.chunks(128).flat_map(block).collect();
    bytes.extend(scale.to_le_bytes());
    bytes.extend([0xAB; 28]);
    bytes
}

/// bitnet.cpp's `I2_S` files, with one scale per matrix; the q rows of llama
/// models are permuted in them too.
#[test]
fn i2_s_matrices_take_the_scale_behind_their_codes() {
    let codes: Vec<u8> = (0..64 * 128).map(|i| (i * 5 + i / 7) as u8 % 3).collect();
    let values: Vec<f32> = codes.iter().map(|&c| (f32::from(c) - 1.0) * 0.3).collect();
    let q = permuted(&Tensor::from_vec(codes.iter().map(|&c| f32::from(c)).collect(), [64, 128]), 4);
    let q: Vec<u8> = q.to_vec().iter().map(|&c| c as u8).collect();
    let gguf = Crafted::llama()
        .stored(Q, &[128, 64], 36, &i2_s(&codes, 0.3))
        .stored("blk.0.attn_q.weight", &[128, 64], 36, &i2_s(&q, 0.3))
        .open("i2s", 0)
        .unwrap();
    let entry = &gguf.tensor_entries()[0];
    assert_eq!((entry.dtype.as_str(), entry.nbytes), ("i2_s", Some(64 * 32 + 32)));
    for name in ["layers.0.self_attn.o_proj.weight", "layers.0.self_attn.q_proj.weight"] {
        assert_eq!(gguf.dense(name).unwrap().unwrap().to_vec(), values, "{name}");
        let packed = gguf.packed(name).unwrap().unwrap().to_f32();
        assert!(packed.iter().zip(&values).all(|(p, v)| (p - v).abs() < 1e-4), "{name}");
    }
}

/// bitnet.cpp's converter writes Falcon-E and its like as `llama`. Their
/// activations have one scale per token, as in the HuggingFace checkpoint, not
/// one per 128 inputs as in other ternary files of that architecture.
#[test]
fn an_i2_s_llama_file_matches_the_packed_checkpoint() {
    let dir = TempDir::new("i2s-llama");
    manual_seed(5);
    let mut cfg = TransformerConfig::new(24, 256, 2, 4, 2, 64);
    cfg.intermediate_size = 384;
    let mut params = Transformer::new(cfg.clone()).unwrap().named_parameters();
    // Scales that f16 holds: the GGUF import rounds them to it.
    for (_, t) in params.iter_mut().filter(|(name, _)| name.contains("_proj")) {
        *t = t.mul_scalar(0.03125 / bitnet_codes(t).1);
    }
    let (hf, path) = (dir.file("hf"), dir.file("m.gguf"));
    write_packed_bitnet(&hf, &packed_bitnet_config(&cfg), &params);
    let mut gguf = dense_arch("llama", &cfg);
    for (name, t) in &params {
        let stored = as_llama(name, t, &cfg);
        let (ty, bytes) = if name.contains("_proj") {
            let (codes, scale) = bitnet_codes(&stored);
            (36, i2_s(&codes, scale))
        } else {
            (0, float(&stored.to_vec(), 0))
        };
        gguf = gguf.stored(&dense_name(name), &gguf_dims(&stored), ty, &bytes);
    }
    gguf.write(&path, 0);
    let [a, b] = [&path, &hf].map(|p| load_model(p, &LoadOptions::default()).unwrap().model);
    assert_eq!(a.config(), b.config());
    assert_same_logits(&a, &b, 1e-4);
}

/// `I2_S` matrices that cannot be read: a scale that is not finite, the
/// unused code 3, a width that is not whole blocks, a file cut short in the
/// scale, a fused expert tensor. A row alone has no scale.
#[test]
fn unreadable_i2_s_matrices_are_errors() {
    let codes = [1u8; 4 * 128];
    let load = |tag: &str, bytes: &[u8]| {
        let gguf = Crafted::llama().stored(Q, &[128, 4], 36, bytes).open(tag, 0).unwrap();
        gguf.packed("layers.0.self_attn.o_proj.weight").unwrap().expect_err(tag).to_string()
    };
    assert!(load("i2s-nan", &i2_s(&codes, f32::NAN)).contains("scale NaN is not finite"));
    let mut three = codes;
    three[200] = 3;
    assert!(load("i2s-code", &i2_s(&three, 0.5)).contains("codes must be 0, 1 or 2"));
    let bytes = i2_s(&codes, 0.5);
    for (tag, dims, len, msg) in [
        ("i2s-width", &[64, 8][..], bytes.len(), "not a multiple of block size 128"),
        ("i2s-cut", &[128, 4], bytes.len() - 1, "is out of bounds"),
        ("i2s-experts", &[128, 2, 2], bytes.len(), "must be a matrix"),
    ] {
        let err = Crafted::llama().stored(Q, dims, 36, &bytes[..len]).open_error(tag, 0);
        assert!(err.contains(msg), "{err}");
    }
    let err = trit::io::gguf::dequantize_row(36, &bytes[..32], &mut [0.0; 128]).unwrap_err().to_string();
    assert!(err.contains("no scale of its own"), "{err}");
}
