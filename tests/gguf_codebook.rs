//! GGUF matrices in ggml's codebook encodings are used as they are stored.

mod common;

use common::gguf::*;
use trit::data::Tokens;
use trit::io::{export_trit, load_model, ExportOptions, GgufModel, LoadOptions, TensorSource};
use trit::models::Transformer;
use trit::quant::Codebook;

const WIDTH: usize = 256;
const EXPERTS: usize = 3;
/// GGML type numbers of [`Codebook::ALL`].
const TYPES: [u32; 4] = [16, 22, 18, 23];

/// `rows` rows of `WIDTH` weights of arbitrary bits, with scales near `1/64`.
fn arbitrary(codebook: Codebook, rows: usize, seed: u32) -> Vec<u8> {
    let mut x = seed;
    let mut next = || {
        x = x.wrapping_mul(1_103_515_245).wrapping_add(12345) & 0x7fff_ffff;
        (x >> 16) as u8
    };
    let mut bytes: Vec<u8> = (0..rows * codebook.block_bytes()).map(|_| next()).collect();
    bytes.chunks_exact_mut(codebook.block_bytes()).for_each(|b| b[1] = 0x10);
    bytes
}

fn floats(len: usize, seed: u64) -> Vec<u8> {
    trit::rng::manual_seed(seed);
    trit::Tensor::randn([len]).to_vec().iter().flat_map(|v| (v * 0.05).to_le_bytes()).collect()
}

/// A one-layer DeepSeek-V2 whose experts have every projection in an encoding
/// of its own.
fn moe() -> Crafted {
    let keys = [
        ("embedding_length", WIDTH as u32),
        ("block_count", 1),
        ("feed_forward_length", WIDTH as u32),
        ("attention.head_count", 4),
        ("attention.key_length", 12),
        ("attention.value_length", 16),
        ("attention.kv_lora_rank", 16),
        ("attention.q_lora_rank", 16),
        ("rope.dimension_count", 4),
        ("context_length", 128),
        ("vocab_size", 40),
        ("expert_count", EXPERTS as u32),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", WIDTH as u32),
        ("expert_gating_func", 2),
    ];
    let w = WIDTH as u64;
    let mut g = Crafted::arch("deepseek2", &keys);
    let norms =
        [("output_norm", w), ("blk.0.attn_norm", w), ("blk.0.ffn_norm", w), ("blk.0.attn_q_a_norm", 16), ("blk.0.attn_kv_a_norm", 16)];
    for (name, len) in norms {
        let ones: Vec<u8> = (0..len).flat_map(|_| 1f32.to_le_bytes()).collect();
        g = g.stored(&format!("{name}.weight"), &[len], 0, &ones);
    }
    let dense = [
        ("token_embd", [w, 40]),
        ("blk.0.ffn_gate_inp", [w, EXPERTS as u64]),
        ("blk.0.attn_q_b", [16, 48]),
        ("blk.0.attn_kv_a_mqa", [w, 20]),
        ("blk.0.attn_kv_b", [16, 96]),
        ("blk.0.attn_output", [64, w]),
    ];
    for (i, (name, dims)) in dense.into_iter().enumerate() {
        g = g.stored(&format!("{name}.weight"), &dims, 0, &floats((dims[0] * dims[1]) as usize, i as u64));
    }
    g = g.stored("blk.0.exp_probs_b.bias", &[EXPERTS as u64], 0, &floats(EXPERTS, 7));
    g = g.stored("blk.0.attn_q_a.weight", &[w, 16], TYPES[3], &arbitrary(Codebook::Iq4Xs, 16, 8));
    for (i, name) in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].into_iter().enumerate() {
        let bytes = arbitrary(Codebook::ALL[i], EXPERTS * WIDTH, 9 + i as u32);
        g = g.stored(&format!("blk.0.{name}.weight"), &[w, w, EXPERTS as u64], TYPES[i], &bytes);
    }
    g
}

fn assert_stored_as_dense(gguf: &GgufModel, name: &str, codebook: Codebook) {
    let stored = gguf.codebook(name).unwrap_or_else(|| panic!("{name} is not in a codebook encoding")).unwrap();
    assert_eq!((stored.shape(), stored.codebook()), ((WIDTH, WIDTH), codebook), "{name}");
    let mut row = vec![0.0; WIDTH];
    for (r, want) in gguf.dense(name).unwrap().unwrap().to_vec().chunks(WIDTH).enumerate() {
        stored.row_f32(r, &mut row);
        assert_eq!(row, want, "{name}, row {r}");
    }
}

fn logits(model: &Transformer, tokens: &[u32]) -> Vec<f32> {
    model.forward(&Tokens::single(tokens), None).to_vec()
}

#[test]
fn experts_run_from_the_file() {
    let dir = temp_dir("codebook-moe");
    let path = dir.join("moe.gguf");
    moe().write(&path, 0);
    let gguf = GgufModel::open(&path).unwrap();
    for e in 0..EXPERTS {
        for (i, name) in ["gate_proj", "up_proj", "down_proj"].into_iter().enumerate() {
            assert_stored_as_dense(&gguf, &format!("layers.0.mlp.experts.{e}.{name}.weight"), Codebook::ALL[i]);
        }
    }
    assert!(gguf.codebook("embed_tokens.weight").is_none());

    let loaded = load_model(&path, &LoadOptions::default()).unwrap();
    // A token's logits do not depend on those after it, nor on the experts
    // they share: its products are the same in any batch.
    let (all, first) = (logits(&loaded.model, &[3, 1, 4, 1, 5, 9]), logits(&loaded.model, &[3, 1]));
    assert!(all.iter().all(|v| v.is_finite()) && all[..40] != all[40..80]);
    all.iter().zip(&first).for_each(|(a, b)| assert!((a - b).abs() < 1e-3 * (1.0 + b.abs()), "{a} vs {b}"));

    let error = export_trit(dir.join("moe.trit"), &loaded.model, None, &ExportOptions::default()).unwrap_err().to_string();
    assert!(error.contains("run the GGUF itself"), "{error}");
    std::fs::remove_dir_all(dir).ok();
}

/// ggml permutes the query rows of `llama` models: they are put back.
#[test]
fn reordered_rows_are_restored() {
    let dir = temp_dir("codebook-order");
    let path = dir.join("llama.gguf");
    let keys = [
        ("embedding_length", WIDTH as u32),
        ("block_count", 1),
        ("feed_forward_length", 256),
        ("attention.head_count", 4),
        ("context_length", 128),
        ("vocab_size", 40),
    ];
    let q = arbitrary(Codebook::Iq3Xxs, WIDTH, 5);
    let g = Crafted::arch("llama", &keys).stored("token_embd.weight", &[256, 40], 0, &floats(40 * WIDTH, 1));
    g.stored("blk.0.attn_q.weight", &[256, 256], TYPES[2], &q).write(&path, 0);
    assert_stored_as_dense(&GgufModel::open(&path).unwrap(), "layers.0.self_attn.q_proj.weight", Codebook::Iq3Xxs);
    std::fs::remove_dir_all(dir).ok();
}
