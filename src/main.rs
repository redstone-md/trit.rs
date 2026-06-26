//! Trit - Ternary LLM inference and training engine

use std::env;
use trit::model::ModelConfig;
use trit::quant::TernaryMatrix;
use trit::memory::MemoryBudget;
use trit::converter;

fn main() {
    let args: Vec<String> = env::args().collect();

    match args.get(1).map(|s| s.as_str()) {
        Some("convert") => {
            // trit convert <source_dir> <output.trit>
            if args.len() < 4 {
                eprintln!("Usage: trit convert <source_dir> <output.trit>");
                std::process::exit(1);
            }
            let source_dir = &args[2];
            let output_path = &args[3];

            if let Err(e) = converter::convert_command(source_dir, output_path) {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
        Some("info") => {
            // Show model info
            let budget = MemoryBudget::from_gb(8);
            println!("{}", budget.summary());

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
        }
        Some("demo") => {
            // Demo quantization
            println!("Demo: Quantizing random weights...");
            let weights: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) / 512.0).collect();
            let matrix = TernaryMatrix::quantize(&weights, 32, 32).unwrap();
            println!("  Input: {} f32 values", weights.len());
            println!("  Output: {}", matrix);
            println!("  Packed size: {} bytes", matrix.packed_data().len());
            println!("  Compression ratio: {:.1}x", weights.len() as f32 * 4.0 / matrix.packed_data().len() as f32);
        }
        _ => {
            println!("Trit v{}", env!("CARGO_PKG_VERSION"));
            println!("Ternary (1-bit) LLM inference engine");
            println!();
            println!("Usage:");
            println!("  trit convert <source_dir> <output.trit>  Convert HuggingFace model");
            println!("  trit info                                Show model info");
            println!("  trit demo                                Run quantization demo");
        }
    }
}
