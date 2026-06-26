//! Trit - Ternary LLM inference and training engine

use std::env;
use std::path::Path;
use trit::model::ModelConfig;
use trit::quant::TernaryMatrix;
use trit::memory::MemoryBudget;
use trit::converter;
use trit::training::{TernaryModel, TrainConfig, Trainer, TokenDataset};
use trit::data::{DatasetConverter, SimpleTokenizer};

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
        Some("tokenize") => {
            // trit tokenize <source_dir> <output_dir>
            if args.len() < 4 {
                eprintln!("Usage: trit tokenize <source_dir> <output_dir>");
                std::process::exit(1);
            }
            let source_dir = &args[2];
            let output_dir = &args[3];

            // Create simple tokenizer
            let tokenizer = SimpleTokenizer::from_text("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?;:'\"-");

            // Create converter
            let converter = DatasetConverter::new(source_dir, output_dir, tokenizer);

            if let Err(e) = converter.convert() {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
        Some("train") => {
            // trit train <data.bin> [--steps N] [--batch N] [--lr F]
            if args.len() < 3 {
                eprintln!("Usage: trit train <data.bin> [--steps N] [--batch N] [--lr F]");
                std::process::exit(1);
            }

            let data_path = &args[2];
            let mut config = TrainConfig::default();

            // Parse optional arguments
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--steps" => {
                        i += 1;
                        config.warmup_steps = args[i].parse().unwrap_or(100);
                    }
                    "--batch" => {
                        i += 1;
                        config.batch_size = args[i].parse().unwrap_or(4);
                    }
                    "--lr" => {
                        i += 1;
                        config.learning_rate = args[i].parse().unwrap_or(3e-4);
                    }
                    _ => {}
                }
                i += 1;
            }

            // Load dataset
            let dataset = match TokenDataset::from_file(data_path, config.seq_len) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("Failed to load dataset: {}", e);
                    std::process::exit(1);
                }
            };

            if dataset.is_empty() {
                eprintln!("Dataset is empty");
                std::process::exit(1);
            }

            // Create model
            let model_config = ModelConfig::new(6, 384, 6, 2, 64, 32000, 2048);
            let model = TernaryModel::new(&model_config);

            // Create trainer
            let mut trainer = Trainer::new(model, config);

            // Try to resume from checkpoint
            trainer.load_checkpoint("best").ok();

            println!("Starting training...");
            println!("  Dataset: {} samples", dataset.len());
            println!("  Model: {} parameters", trainer.model.num_params());
            println!();

            // Training loop
            for step in trainer.step..10000 {
                let batch_idx = (step as usize) % dataset.len();
                let (input_ids, targets) = dataset.get_batch(batch_idx);

                match trainer.train_step(&input_ids, &targets) {
                    Ok(result) => {
                        if result.step % 10 == 0 {
                            println!(
                                "Step {:>6} | Loss: {:.4} | LR: {:.6}",
                                result.step, result.loss, result.lr
                            );
                        }

                        if result.step % 1000 == 0 && result.step > 0 {
                            trainer.save_checkpoint(&format!("step_{}", result.step)).ok();
                        }
                    }
                    Err(e) => {
                        eprintln!("Training error: {}", e);
                        break;
                    }
                }
            }

            trainer.save_checkpoint("final").ok();
            println!("Training complete!");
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
            println!("  trit tokenize <source_dir> <output_dir>  Tokenize dataset to binary");
            println!("  trit train <data.bin> [options]          Train model from scratch");
            println!("  trit info                                Show model info");
            println!("  trit demo                                Run quantization demo");
            println!();
            println!("Training options:");
            println!("  --steps N    Number of warmup steps (default: 100)");
            println!("  --batch N    Batch size (default: 4)");
            println!("  --lr F       Learning rate (default: 0.0003)");
        }
    }
}
