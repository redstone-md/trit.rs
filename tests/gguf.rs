use std::io::Write;

use trit::io::{GgufModel, ModelFormat};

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

#[test]
fn parses_minimal_llama_gguf() {
    let dir = std::env::temp_dir().join(format!("trit-gguf-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&8u64.to_le_bytes());
    kv_str(&mut b, "general.architecture", "llama");
    for (k, v) in [
        ("llama.embedding_length", 64),
        ("llama.block_count", 2),
        ("llama.feed_forward_length", 192),
        ("llama.attention.head_count", 4),
        ("llama.context_length", 2048),
        ("llama.vocab_size", 100),
        ("llama.attention.head_count_kv", 2),
    ] {
        kv_u32(&mut b, k, v);
    }
    s(&mut b, "token_embd.weight");
    b.extend_from_slice(&2u32.to_le_bytes());
    b.extend_from_slice(&64u64.to_le_bytes());
    b.extend_from_slice(&100u64.to_le_bytes());
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.resize((b.len() + 31) / 32 * 32, 0);
    b.write_all(&vec![0u8; 64 * 100 * 2]).unwrap();
    std::fs::write(&path, b).unwrap();

    assert_eq!(ModelFormat::detect(&path).unwrap(), ModelFormat::Gguf);
    let gguf = GgufModel::open(&path).unwrap();
    let c = gguf.config();
    assert_eq!((c.hidden_size, c.num_layers, c.num_heads, c.num_kv_heads, c.vocab_size), (64, 2, 4, 2, 100));
    assert!(c.tie_embeddings);
    std::fs::remove_dir_all(dir).ok();
}
