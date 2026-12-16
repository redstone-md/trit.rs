//! Command-line interface.

mod bench;
mod chat;
mod common;
mod images;
mod model;
mod parse;
mod plan;
mod run;
mod serve;
mod tokens;
mod train;

use clap::{Parser, Subcommand};

use trit::Result;

/// Ternary LLM engine: train, convert, run and serve BitNet-style models on CPU.
#[derive(Parser)]
#[command(name = "trit", version, about, long_about = None)]
pub struct Cli {
    /// Worker threads (default: all cores).
    #[arg(short = 't', long, global = true)]
    pub threads: Option<usize>,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Train a tokenizer (byte-level BPE or character-level) on text files.
    Tokenizer(tokens::TokenizerArgs),
    /// Encode text files into a binary token stream for training.
    Tokenize(tokens::TokenizeArgs),
    /// Train a ternary transformer from scratch (or resume a checkpoint).
    Train(train::TrainArgs),
    /// Fine-tune any model with LoRA adapters on frozen ternary weights.
    Finetune(train::FinetuneArgs),
    /// Convert between formats: GGUF / HuggingFace dir / checkpoint → .trit or
    /// checkpoint, .trit → .trit.
    Convert(model::ConvertArgs),
    /// Generate text from a prompt (and images: `--image`).
    #[command(visible_alias = "run")]
    Generate(run::GenerateArgs),
    /// Interactive chat with a persistent context.
    Chat(chat::ChatArgs),
    /// Serve completions over HTTP (OpenAI-compatible subset).
    Serve(serve::ServeArgs),
    /// Measure perplexity on a token file or text file.
    Perplexity(run::PerplexityArgs),
    /// Find the largest model that can be trained in a memory budget.
    Plan(plan::PlanArgs),
    /// Inspect a model file.
    Info(model::InfoArgs),
    /// Benchmark kernels and (optionally) generation speed.
    Bench(bench::BenchArgs),
}

pub fn run(cli: Cli) -> Result<()> {
    if let Some(n) = cli.threads {
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global().map_err(|e| trit::TritError::config(e.to_string()))?;
    }
    match cli.command {
        Command::Tokenizer(a) => tokens::train_tokenizer(a),
        Command::Tokenize(a) => tokens::tokenize(a),
        Command::Train(a) => train::train(a),
        Command::Finetune(a) => train::finetune(a),
        Command::Convert(a) => model::convert(a),
        Command::Generate(a) => run::generate(a),
        Command::Chat(a) => chat::chat(a),
        Command::Serve(a) => serve::serve(a),
        Command::Perplexity(a) => run::perplexity(a),
        Command::Plan(a) => plan::plan(a),
        Command::Info(a) => model::info(a),
        Command::Bench(a) => bench::bench(a),
    }
}

#[cfg(test)]
mod tests;
