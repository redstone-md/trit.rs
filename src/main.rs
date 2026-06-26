//! Trit - Ternary LLM inference and training engine

use trit::model::ModelConfig;
use trit::quant::TernaryMatrix;
use trit::memory::MemoryBudget;

fn main() {
    println!("Trit v{}", env!("CARGO_PKG_VERSION"));
    println!("Ternary (1-bit) LLM inference engine");
    println!();

    // Show memory budget
    let budget = MemoryBudget::from_gb(8);
    println!("{}", budget.summary());

    // Show model config
    let config = ModelConfig::default();
    println!();
    println!("Default model config:");
    println!("  Layers: {}", config.n_layers);
    println!("  Hidden dim: {}", config.hidden_dim);
    println!("  Attention heads: {}", config.n_heads);
    println!("  KV heads: {}", config.n_kv_heads);
    println!("  Head dim: {}", config.head_dim);
    println!("  Vocab size: {}", config.vocab_size);
    println!("  Max seq len: {}", config.max_seq_len);
    println!("  KV cache per token: {} bytes", config.kv_cache_per_token());

    // Demo quantization
    println!();
    println!("Demo: Quantizing random weights...");
    let weights: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) / 512.0).collect();
    let matrix = TernaryMatrix::quantize(&weights, 32, 32).unwrap();
    println!("  Input: {} f32 values", weights.len());
    println!("  Output: {}", matrix);
    println!("  Packed size: {} bytes", matrix.packed_data().len());
    println!("  Compression ratio: {:.1}x", weights.len() as f32 * 4.0 / matrix.packed_data().len() as f32);
}
