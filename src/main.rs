//! Trit - Ternary LLM inference and training engine

use std::env;
use std::path::Path;
use trit::model::ModelConfig;
use trit::quant::TernaryMatrix;
use trit::memory::MemoryBudget;
use trit::converter;
use trit::training::{TernaryModel, TrainConfig, Trainer, TokenDataset};
use trit::training::forward;
use trit::data::{DatasetConverter, SimpleTokenizer};

/// Character set for our tokenizer (printable ASCII + newline)
const CHARSET: &str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?;:'\"-\n\r\t";

/// Create the standard char-level tokenizer
fn make_tokenizer() -> SimpleTokenizer {
    SimpleTokenizer::from_text(CHARSET)
}

fn main() {
    let args: Vec<String> = env::args().collect();

    match args.get(1).map(|s| s.as_str()) {
        Some("convert") => {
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

        Some("tokenize-file") => {
            // trit tokenize-file <input.txt> <output.bin>
            if args.len() < 4 {
                eprintln!("Usage: trit tokenize-file <input.txt> <output.bin>");
                std::process::exit(1);
            }
            let input_path = &args[2];
            let output_path = &args[3];

            let tokenizer = make_tokenizer();
            let text = std::fs::read_to_string(input_path)
                .expect("Failed to read input file");
            let tokens = tokenizer.tokenize(&text);

            // Save as u32 LE binary
            let mut buf = Vec::with_capacity(tokens.len() * 4);
            for &t in &tokens {
                buf.extend_from_slice(&t.to_le_bytes());
            }
            std::fs::write(output_path, &buf).expect("Failed to write output");
            println!("Tokenized {} chars → {} tokens → {}", text.len(), tokens.len(), output_path);

            // Save tokenizer for inference
            let tok_path = Path::new(output_path).parent().unwrap().join("tokenizer.json");
            tokenizer.save(&tok_path).expect("Failed to save tokenizer");
            println!("Tokenizer saved to {}", tok_path.display());
        }

        Some("tokenize") => {
            if args.len() < 4 {
                eprintln!("Usage: trit tokenize <source_dir> <output_dir>");
                std::process::exit(1);
            }
            let source_dir = &args[2];
            let output_dir = &args[3];
            let tokenizer = make_tokenizer();
            let converter = DatasetConverter::new(source_dir, output_dir, tokenizer);
            if let Err(e) = converter.convert() {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }

        Some("train") => {
            // trit train <data.bin> [--steps N] [--batch N] [--lr F] [--seq-len N]
            if args.len() < 3 {
                eprintln!("Usage: trit train <data.bin> [--steps N] [--batch N] [--lr F] [--seq-len N]");
                std::process::exit(1);
            }

            let data_path = &args[2];
            let mut config = TrainConfig::default();
            let mut n_steps: usize = 1000;
            let mut small_model = false;

            // Parse optional arguments
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--steps" => { i += 1; n_steps = args[i].parse().unwrap_or(1000); }
                    "--batch" => { i += 1; config.batch_size = args[i].parse().unwrap_or(4); }
                    "--lr" => { i += 1; config.learning_rate = args[i].parse().unwrap_or(3e-4); }
                    "--seq-len" => { i += 1; config.seq_len = args[i].parse().unwrap_or(128); }
                    "--small" => { small_model = true; }
                    _ => {}
                }
                i += 1;
            }

            // Load dataset
            let dataset = match TokenDataset::from_file(data_path, config.seq_len) {
                Ok(d) => d,
                Err(e) => { eprintln!("Failed to load dataset: {}", e); std::process::exit(1); }
            };
            if dataset.is_empty() { eprintln!("Dataset is empty"); std::process::exit(1); }

            // Create model — small or default
            let model_config = if small_model {
                ModelConfig::new(3, 128, 4, 2, 32, 256, 512)
            } else {
                ModelConfig::new(6, 384, 6, 2, 64, 32000, 2048)
            };
            let model = TernaryModel::new(&model_config);

            let mut trainer = Trainer::new(model, config.clone());
            trainer.load_checkpoint("best").ok();

            println!("Starting training...");
            println!("  Dataset: {} samples", dataset.len());
            println!("  Model: {} ternary + {} norm params",
                     trainer.model.num_params(),
                     trainer.model.norm_weights.iter().map(|w| w.len()).sum::<usize>());
            println!("  Steps: {}", n_steps);
            println!("  Small model: {}", small_model);
            println!();

            let mut loss_sum = 0.0f32;
            let mut loss_count = 0usize;

            for step in trainer.step..trainer.step + n_steps as u64 {
                let batch_idx = (step as usize) % dataset.len();
                let (input_ids, targets) = dataset.get_batch(batch_idx);

                match trainer.train_step(&input_ids, &targets) {
                    Ok(result) => {
                        loss_sum += result.loss;
                        loss_count += 1;

                        if result.step % 10 == 0 {
                            let avg_loss = if loss_count > 0 { loss_sum / loss_count as f32 } else { result.loss };
                            println!(
                                "Step {:>6} | Loss: {:.4} (avg: {:.4}) | LR: {:.6}",
                                result.step, result.loss, avg_loss, result.lr
                            );
                        }

                        if result.step % 500 == 0 && result.step > 0 {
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
            trainer.save_checkpoint("best").ok();
            println!("Training complete! Saved best + final checkpoints.");
        }

        Some("generate") => {
            // trit generate <checkpoint.ckpt> [--prompt "text"] [--max-tokens N] [--temperature F]
            if args.len() < 3 {
                eprintln!("Usage: trit generate <checkpoint.ckpt> [--prompt \"text\"] [--max-tokens N] [--temp F]");
                std::process::exit(1);
            }

            let ckpt_path = &args[2];
            let mut prompt = String::from("The ");
            let mut max_tokens: usize = 200;
            let mut temperature: f32 = 0.8;

            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--prompt" => { i += 1; prompt = args[i].clone(); }
                    "--max-tokens" => { i += 1; max_tokens = args[i].parse().unwrap_or(200); }
                    "--temp" => { i += 1; temperature = args[i].parse().unwrap_or(0.8); }
                    _ => {}
                }
                i += 1;
            }

            // Load checkpoint
            let (model, step) = match TernaryModel::load_checkpoint(ckpt_path) {
                Ok(v) => v,
                Err(e) => { eprintln!("Failed to load checkpoint: {:?}", e); std::process::exit(1); }
            };
            println!("Loaded checkpoint from step {} ({})", step, ckpt_path);
            println!("  Config: {} layers, {} hidden, {} heads, vocab {}",
                     model.config.n_layers, model.config.hidden_dim,
                     model.config.n_heads, model.config.vocab_size);

            let tokenizer = make_tokenizer();

            // Check vocab sizes match
            let tok_vocab_size = tokenizer.vocab_size();
            let model_vocab_size = model.config.vocab_size as usize;
            if tok_vocab_size > model_vocab_size {
                eprintln!("ERROR: Tokenizer vocab ({}) > model vocab ({}). Retrain with larger vocab.",
                         tok_vocab_size, model_vocab_size);
                std::process::exit(1);
            }

            // Tokenize prompt
            let mut tokens: Vec<u32> = tokenizer.tokenize(&prompt);
            println!("Prompt: {:?}", prompt);
            println!("Tokens: {:?}", tokens);
            println!();

            // Generate
            print!("{}", prompt);
            use std::io::Write;
            std::io::stdout().flush().ok();

            let vocab = model.config.vocab_size as usize;

            for _gen_step in 0..max_tokens {
                // Forward pass on full sequence
                let seq_len = tokens.len();
                let state = forward::forward(
                    &model.config,
                    &model.latent_weights,
                    &model.norm_weights,
                    &tokens,
                    &tokens, // targets don't matter for generation
                );

                // Get logits for last position
                let last_logits = &state.logits[(seq_len - 1) * vocab..seq_len * vocab];

                // Apply temperature and sample
                let next_token = if temperature < 0.01 {
                    // Greedy
                    last_logits.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                        .map(|(i, _)| i as u32)
                        .unwrap_or(0)
                } else {
                    // Temperature sampling
                    let max_logit = last_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let probs: Vec<f32> = last_logits.iter()
                        .map(|l| ((l - max_logit) / temperature).exp())
                        .collect();
                    let sum: f32 = probs.iter().sum();
                    let r: f32 = rand::random::<f32>() * sum;
                    let mut cumulative = 0.0f32;
                    let mut chosen = 0u32;
                    for (i, p) in probs.iter().enumerate() {
                        cumulative += p;
                        if cumulative >= r {
                            chosen = i as u32;
                            break;
                        }
                    }
                    chosen
                };

                // Decode and print
                if let Some(ch) = tokenizer.get_char(next_token) {
                    print!("{}", ch);
                    std::io::stdout().flush().ok();
                }

                tokens.push(next_token);

                // Stop on newline (optional)
                // if next_token == '\n' as u32 { break; }
            }

            println!();
            println!("\n--- Generation complete ---");
        }

        Some("info") => {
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
            println!("  trit convert <source_dir> <output.trit>      Convert HuggingFace model");
            println!("  trit tokenize-file <input.txt> <output.bin>  Tokenize text to binary");
            println!("  trit tokenize <source_dir> <output_dir>      Tokenize directory");
            println!("  trit train <data.bin> [options]              Train model from scratch");
            println!("  trit generate <checkpoint> [options]         Generate text");
            println!("  trit info                                    Show model info");
            println!("  trit demo                                    Run quantization demo");
            println!();
            println!("Training options:");
            println!("  --steps N     Number of training steps (default: 1000)");
            println!("  --batch N     Batch size (default: 4)");
            println!("  --seq-len N   Sequence length (default: 128)");
            println!("  --lr F        Learning rate (default: 0.0003)");
            println!("  --small       Use small model (3 layers, 128 hidden)");
            println!();
            println!("Generation options:");
            println!("  --prompt \"T\"  Input prompt (default: \"The \")");
            println!("  --max-tokens N  Max tokens to generate (default: 200)");
            println!("  --temp F      Temperature (default: 0.8, 0 = greedy)");
        }
    }
}
