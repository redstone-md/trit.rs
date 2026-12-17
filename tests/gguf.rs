use std::io::Write;

use trit::io::{GgufModel, ModelFormat, TensorSource};

fn s(out: &mut Vec<u8>, v: &str) {
    out.extend_from_slice(&(v.len() as u64).to_le_bytes());
    out.extend_from_slice(v.as_bytes());
}
fn kv_u32(out: &mut Vec<u8>, k: &str, v: u32) {
    s(out, k);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}
fn kv_str(out: &mut Vec<u8>, k: &str, v: &str) {
    s(out, k);
    out.extend_from_slice(&8u32.to_le_bytes());
    s(out, v);
}

/// A crafted GGUF file: metadata entries and tensor headers are counted as
/// they are added, then written with zeroed, aligned tensor data.
#[derive(Default)]
struct Crafted {
    kvs: Vec<u8>,
    kv_count: u64,
    infos: Vec<u8>,
    tensor_count: u64,
}

impl Crafted {
    /// `general.architecture` plus `<arch>.<key>` u32 entries.
    fn arch(arch: &str, keys: &[(&str, u32)]) -> Self {
        let mut g = Self::default().kv(|b| kv_str(b, "general.architecture", arch));
        for &(k, v) in keys {
            g = g.kv(|b| kv_u32(b, &format!("{arch}.{k}"), v));
        }
        g
    }

    /// Metadata of a two-layer llama (hidden 64, 4 heads, 2 KV heads, vocabulary 100).
    fn llama() -> Self {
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
    fn kv(mut self, write: impl FnOnce(&mut Vec<u8>)) -> Self {
        write(&mut self.kvs);
        self.kv_count += 1;
        self
    }

    fn tensor(mut self, name: &str, dims: &[u64], ty: u32, offset: u64) -> Self {
        tensor_header(&mut self.infos, name, dims, ty, offset);
        self.tensor_count += 1;
        self
    }

    /// Write the file with `data_len` zero bytes of tensor data.
    fn write(&self, path: &std::path::Path, data_len: usize) {
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&self.tensor_count.to_le_bytes());
        b.extend_from_slice(&self.kv_count.to_le_bytes());
        b.extend_from_slice(&self.kvs);
        b.extend_from_slice(&self.infos);
        b.resize(b.len().div_ceil(32) * 32 + data_len, 0);
        std::fs::write(path, b).unwrap();
    }

    /// What `GgufModel::open` makes of the file (`tag` names its directory).
    fn open(&self, tag: &str, data_len: usize) -> trit::Result<GgufModel> {
        let dir = temp_dir(tag);
        let path = dir.join("crafted.gguf");
        self.write(&path, data_len);
        let model = GgufModel::open(&path);
        std::fs::remove_dir_all(dir).ok();
        model
    }

    /// The error `GgufModel::open` reports for the file.
    fn open_error(&self, tag: &str, data_len: usize) -> String {
        self.open(tag, data_len).err().expect("crafted GGUF must be rejected").to_string()
    }
}

/// A two-layer llama GGUF with an f16 embedding table and, optionally, an f32
/// `blk.0.attn_q.weight` — no bias tensors.
fn write_minimal_llama(path: &std::path::Path, with_q: bool) {
    let embd_len = 64 * 100 * 2;
    let mut g = Crafted::llama().tensor("token_embd.weight", &[64, 100], 1, 0);
    if with_q {
        g = g.tensor("blk.0.attn_q.weight", &[64, 64], 0, embd_len);
    }
    g.write(path, embd_len as usize + if with_q { 64 * 64 * 4 } else { 0 });
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("trit-gguf-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn parses_minimal_llama_gguf() {
    let dir = temp_dir("minimal");
    let path = dir.join("tiny.gguf");
    write_minimal_llama(&path, false);

    assert_eq!(ModelFormat::detect(&path).unwrap(), ModelFormat::Gguf);
    let gguf = GgufModel::open(&path).unwrap();
    let c = gguf.config();
    assert_eq!((c.hidden_size, c.num_layers, c.num_heads, c.num_kv_heads, c.vocab_size), (64, 2, 4, 2, 100));
    assert!(c.tie_embeddings);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn missing_bias_does_not_resolve_to_the_weight_matrix() {
    let dir = temp_dir("bias");
    let path = dir.join("tiny-q.gguf");
    write_minimal_llama(&path, true);

    let gguf = GgufModel::open(&path).unwrap();
    let q = gguf.dense("layers.0.self_attn.q_proj.weight").expect("q_proj present").unwrap();
    assert_eq!(q.shape().dims(), &[64, 64]);
    assert!(gguf.dense("layers.0.self_attn.q_proj.bias").is_none());
    std::fs::remove_dir_all(dir).ok();
}

fn kv_f32(out: &mut Vec<u8>, k: &str, v: f32) {
    s(out, k);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}

fn tensor_header(out: &mut Vec<u8>, name: &str, dims: &[u64], ty: u32, offset: u64) {
    s(out, name);
    out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for d in dims {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&ty.to_le_bytes());
    out.extend_from_slice(&offset.to_le_bytes());
}

#[test]
fn deepseek2_mla_moe_mapping_and_expert_slicing() {
    let dir = std::env::temp_dir().join(format!("trit-gguf-moe-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny-moe.gguf");
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());

    // tensors: token_embd f32 [hidden=32, vocab=50] + kv_a_mqa [hidden, kv_lora+rope=20]
    //          + fused gate exps f32 [cols=32, rows=8, experts=4]
    let kv_lora = 16u64;
    let rope_dim = 4u64;
    let hidden = 32u64;
    let embd_len = (32 * 50 * 4) as u64;
    let kva_len = hidden * (kv_lora + rope_dim) * 4;
    let exps_len = (32 * 8 * 4 * 4) as u64;
    b.extend_from_slice(&3u64.to_le_bytes()); // tensor count
    let nkvs = 18u64;
    b.extend_from_slice(&nkvs.to_le_bytes());
    kv_str(&mut b, "general.architecture", "deepseek2");
    for (k, v) in [
        ("deepseek2.embedding_length", hidden),
        ("deepseek2.block_count", 2),
        ("deepseek2.feed_forward_length", 64),
        ("deepseek2.attention.head_count", 4),
        ("deepseek2.context_length", 2048),
        ("deepseek2.vocab_size", 50),
        ("deepseek2.attention.key_length", 12), // nope 8 + rope 4
        ("deepseek2.attention.value_length", 16),
        ("deepseek2.attention.kv_lora_rank", kv_lora),
        ("deepseek2.attention.q_lora_rank", 8),
        ("deepseek2.expert_count", 4),
        ("deepseek2.expert_used_count", 2),
        ("deepseek2.expert_feed_forward_length", 8),
        ("deepseek2.expert_gating_func", 2), // sigmoid
        ("deepseek2.leading_dense_block_count", 1),
    ] {
        kv_u32(&mut b, k, v as u32);
    }
    kv_f32(&mut b, "deepseek2.expert_weights_scale", 1.8);
    kv_u32(&mut b, "deepseek2.expert_weights_norm", 1);

    tensor_header(&mut b, "token_embd.weight", &[hidden, 50], 0, 0);
    tensor_header(&mut b, "blk.0.attn_kv_a_mqa.weight", &[hidden, kv_lora + rope_dim], 0, embd_len);
    tensor_header(&mut b, "blk.1.ffn_gate_exps.weight", &[hidden, 8, 4], 0, embd_len + kva_len);
    b.resize(b.len().div_ceil(32) * 32, 0);

    // data: embeddings zeros; kv_a zeros; fused experts: expert e filled with value e+1
    let mut data = vec![0u8; (embd_len + kva_len) as usize];
    let mut exps = Vec::new();
    for e in 0..4usize {
        for _ in 0..(8 * 32) {
            exps.extend_from_slice(&((e + 1) as f32).to_le_bytes());
        }
    }
    data.extend_from_slice(&exps);
    assert_eq!(data.len() as u64, embd_len + kva_len + exps_len);
    b.write_all(&data).unwrap();
    std::fs::write(&path, b).unwrap();

    use trit::io::TensorSource;
    let gguf = GgufModel::open(&path).unwrap();
    let c = gguf.config();
    let mla = c.mla.expect("MLA config parsed");
    assert_eq!((mla.kv_lora_rank, mla.q_lora_rank, mla.qk_nope_head_dim, mla.qk_rope_head_dim, mla.v_head_dim), (16, 8, 8, 4, 16));
    let moe = c.moe.expect("MoE config parsed");
    assert_eq!((moe.num_experts, moe.experts_per_token, moe.expert_intermediate_size, moe.dense_layers), (4, 2, 8, 1));
    assert_eq!(moe.routing, trit::models::Routing::Sigmoid);
    assert!((moe.routed_scaling_factor - 1.8).abs() < 1e-6);
    assert!(moe.normalize_weights);

    // expert slicing: expert 2 of the fused tensor must read as rows of twos+1=3.0
    let t = gguf.dense("layers.1.mlp.experts.2.gate_proj.weight").expect("expert resolves").expect("expert loads");
    assert_eq!(t.shape().dims(), &[8, 32]);
    assert!(t.to_vec().iter().all(|&v| v == 3.0), "expert 2 slice");
    let t0 = gguf.dense("layers.1.mlp.experts.0.gate_proj.weight").expect("expert 0 resolves").expect("expert 0 loads");
    assert!(t0.to_vec().iter().all(|&v| v == 1.0), "expert 0 slice");
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn truncated_files_are_named() {
    let dir = temp_dir("truncated");
    let path = dir.join("tiny.gguf");
    write_minimal_llama(&path, true);
    let truncated = dir.join("truncated.gguf");
    std::fs::write(&truncated, &std::fs::read(&path).unwrap()[..40]).unwrap();
    let e = GgufModel::open(&truncated).err().expect("truncated").to_string();
    assert!(e.contains("truncated.gguf") && e.contains("truncated GGUF file"), "{e}");
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn tensors_are_listed() {
    let dir = temp_dir("listing");
    let path = dir.join("tiny-q.gguf");
    write_minimal_llama(&path, true);
    let entries: Vec<_> =
        GgufModel::open(&path).unwrap().tensor_entries().into_iter().map(|e| (e.name, e.dtype, e.shape, e.nbytes)).collect();
    assert_eq!(
        entries,
        [
            ("blk.0.attn_q.weight".to_string(), "f32".to_string(), vec![64, 64], Some(64 * 64 * 4)),
            ("token_embd.weight".to_string(), "f16".to_string(), vec![100, 64], Some(100 * 64 * 2)),
        ]
    );
    std::fs::remove_dir_all(dir).ok();
}

fn kv_strs(out: &mut Vec<u8>, k: &str, items: &[&str]) {
    s(out, k);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
    items.iter().for_each(|v| s(out, v));
}

#[test]
fn the_tokenizer_keeps_the_chat_template() {
    use trit::inference::Thinking;
    use trit::tokenizer::Tokenizer;
    let template = r"{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n\n</think>\n\n' }}{%- endif %}";
    let dir = temp_dir("template");
    let path = dir.join("tok.gguf");
    let token_types = |b: &mut Vec<u8>| {
        s(b, "tokenizer.ggml.token_type");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&4u64.to_le_bytes());
        [1u32, 1, 4, 4].iter().for_each(|t| b.extend_from_slice(&t.to_le_bytes()));
    };
    Crafted::llama()
        .kv(|b| kv_strs(b, "tokenizer.ggml.tokens", &["a", "b", "<think>", "</think>"]))
        .kv(token_types)
        .kv(|b| kv_str(b, "tokenizer.chat_template", template))
        .tensor("token_embd.weight", &[64, 100], 1, 0)
        .write(&path, 64 * 100 * 2);
    let tok = GgufModel::open(&path).unwrap().tokenizer().unwrap().expect("embedded tokenizer");
    assert_eq!(tok.chat_template(), Some(template));
    // The template pre-fills an empty reasoning block, so chats skip reasoning.
    assert_eq!(Thinking::detect(&tok, true), Thinking::Skip);
    std::fs::remove_dir_all(dir).ok();
}

/// An array of arrays nested a million levels deep (12 bytes per level) is a
/// format error, not a stack overflow; shallow nesting still parses.
#[test]
fn deeply_nested_metadata_arrays_are_rejected() {
    let nested = |levels: usize| {
        move |b: &mut Vec<u8>| {
            s(b, "x.nested");
            b.extend_from_slice(&9u32.to_le_bytes());
            for _ in 0..levels {
                b.extend_from_slice(&9u32.to_le_bytes());
                b.extend_from_slice(&1u64.to_le_bytes());
            }
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
        }
    };
    let err = Crafted::llama().kv(nested(1_000_000)).open_error("nested-deep", 0);
    assert!(err.contains("nested deeper"), "{err}");
    assert!(Crafted::llama().kv(nested(3)).open("nested-shallow", 0).is_ok());
}

/// Fused expert tensors (3-D) are bounds-checked like matrices: an offset
/// past the end of the file, or a download truncated inside the experts, is a
/// format error at open instead of a slicing panic when an expert loads.
#[test]
fn out_of_bounds_expert_tensors_are_rejected() {
    let exps = |ty: u32, offset: u64| Crafted::llama().tensor("blk.0.ffn_gate_exps.weight", &[64, 8, 2], ty, offset);
    let len = 64 * 8 * 2 * 4;
    assert!(exps(0, 0).open("exps-ok", len).is_ok());
    for (tag, offset, data) in [("exps-far", 1 << 30, len), ("exps-truncated", 0, len - 1)] {
        let err = exps(0, offset).open_error(tag, data);
        assert!(err.contains("'blk.0.ffn_gate_exps.weight' is out of bounds"), "{err}");
    }
    let err = exps(99, 0).open_error("exps-type", len);
    assert!(err.contains("unsupported type 99"), "{err}");
}

/// A width whose byte size overflows (2^62 f32 columns are 2^64 bytes) is out
/// of bounds, for a vector and a fused expert tensor alike, instead of wrapping
/// to an empty tensor that passed the check and failed to allocate later.
#[test]
fn tensor_sizes_that_overflow_are_rejected() {
    for (name, dims) in [("output_norm.weight", &[1 << 62][..]), ("blk.0.ffn_gate_exps.weight", &[1 << 62, 8, 2][..])] {
        let err = Crafted::llama().tensor(name, dims, 0, 0).open_error("overflow", 64);
        assert!(err.contains(&format!("'{name}' is out of bounds")), "{err}");
    }
}

/// A tensor with an empty dimension has no rows to slice: rejected at open
/// rather than panicking when it is dequantised.
#[test]
fn empty_tensor_dimensions_are_rejected() {
    for (tag, dims) in [("zero-width", &[0][..]), ("zero-experts", &[64, 8, 0][..])] {
        let err = Crafted::llama().tensor("output_norm.weight", dims, 0, 0).open_error(tag, 64);
        assert!(err.contains("empty dimension"), "{err}");
    }
}

/// An indexer top-k without its head count or key length names the missing
/// key instead of panicking on it.
#[test]
fn incomplete_indexer_metadata_names_the_missing_key() {
    let top_k = |b: &mut Vec<u8>| kv_u32(b, "llama.attention.indexer.top_k", 2048);
    let err = Crafted::llama().kv(top_k).open_error("indexer-heads", 0);
    assert!(err.contains("missing metadata llama.attention.indexer.head_count"), "{err}");
    let heads = |b: &mut Vec<u8>| kv_u32(b, "llama.attention.indexer.head_count", 4);
    let err = Crafted::llama().kv(top_k).kv(heads).open_error("indexer-dim", 0);
    assert!(err.contains("missing metadata llama.attention.indexer.key_length"), "{err}");
}

/// MLA widths derived from an attn_kv_a_mqa tensor narrower than the latent,
/// or from a key length below the rotary width, are errors instead of
/// wrapping into absurd widths that overflowed the rotary-table allocation.
#[test]
fn inconsistent_mla_widths_are_rejected() {
    let mla = |rows: u64, key_length: u32| {
        let keys = [
            ("embedding_length", 64),
            ("block_count", 1),
            ("feed_forward_length", 128),
            ("attention.head_count", 4),
            ("context_length", 2048),
            ("vocab_size", 100),
            ("attention.key_length", key_length),
            ("attention.kv_lora_rank", 512),
        ];
        Crafted::arch("deepseek2", &keys).tensor("blk.0.attn_kv_a_mqa.weight", &[64, rows], 0, 0)
    };
    let data = |rows: u64| (64 * rows * 4) as usize;
    let cfg = mla(576, 192).open("mla-ok", data(576)).expect("consistent MLA").config().mla.expect("MLA config");
    assert_eq!((cfg.qk_rope_head_dim, cfg.qk_nope_head_dim, cfg.v_head_dim), (64, 128, 128));
    for (tag, rows, key_length, msg) in [
        ("mla-rows", 64, 192, "64 rows, fewer than kv_lora_rank 512"),
        ("mla-key", 576, 32, "key_length 32 is smaller than the rotary width 64"),
        ("mla-odd", 515, 192, "even qk_rope_head_dim"),
    ] {
        let err = mla(rows, key_length).open_error(tag, data(rows));
        assert!(err.contains(msg), "{err}");
    }
}

/// Metadata that trit does not support, as an architecture or a RoPE
/// scaling, is refused naming the file once, as invalid settings are.
#[test]
fn unsupported_and_invalid_settings_name_the_file_once() {
    let rope = |b: &mut Vec<u8>| kv_str(b, "llama.rope.scaling.type", "linear");
    let kv_heads = |b: &mut Vec<u8>| kv_u32(b, "llama.attention.head_count_kv", 3);
    for (tag, gguf, expected) in [
        ("unsupported-arch", Crafted::arch("gemma3", &[]), "GGUF architecture 'gemma3' is not supported yet"),
        ("unsupported-rope", Crafted::llama().kv(rope), "GGUF RoPE scaling 'linear' is not supported"),
        ("invalid-heads", Crafted::llama().kv(kv_heads), "num_heads (4) must be a positive multiple of num_kv_heads (3)"),
    ] {
        let err = gguf.open_error(tag, 0);
        assert!(err.contains(&format!("crafted.gguf: {expected}")) && err.matches("crafted.gguf").count() == 1, "{err}");
    }
}
