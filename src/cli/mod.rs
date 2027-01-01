//! Command-line interface.

mod agent;
mod bench;
mod chat;
mod common;
mod eval_tasks;
mod images;
mod improve;
mod improve_args;
mod input;
mod loaders;
mod make_tasks;
mod model;
mod parse;
mod plan;
mod resume;
mod run;
mod serve;
pub mod signals;
mod template;
mod tokens;
mod train;

use clap::{Parser, Subcommand};

use trit::Result;

/// Ternary LLM engine: train, convert, run and serve BitNet-style models on CPU.
#[derive(Parser)]
#[command(name = "trit", version, about, long_about = None)]
pub struct Cli {
    /// Worker threads (default: all cores; at most 4 per core).
    #[arg(short = 't', long, global = true, value_parser = threads)]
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
    /// Let a model work on a project: it reads and edits files and runs
    /// commands in containers, step by step, until the task is done.
    Agent(agent::AgentArgs),
    /// Serve completions over HTTP (OpenAI-compatible subset).
    Serve(serve::ServeArgs),
    /// Measure perplexity on a token file or text file.
    Perplexity(run::PerplexityArgs),
    /// Measure accuracy on machine-checked tasks: pass@1, pass@k, maj@k, format.
    EvalTasks(eval_tasks::EvalTasksArgs),
    /// Write machine-checked tasks with right replies, to fine-tune on.
    MakeTasks(make_tasks::MakeTasksArgs),
    /// Improve a model on task families by verified self-training: sample,
    /// verify, train a LoRA adapter, keep it only if a paired test says it is better.
    Improve(improve_args::ImproveArgs),
    /// Find the largest model that can be trained in a memory budget.
    Plan(plan::PlanArgs),
    /// Inspect a model file.
    Info(model::InfoArgs),
    /// Benchmark kernels and (optionally) generation speed.
    Bench(bench::BenchArgs),
}

/// Most `--threads` per available core: more only add switching, and
/// absurd counts exhaust the system's threads.
const MAX_THREADS_PER_CORE: usize = 4;

/// Parse `--threads`: at least 1, at most [`MAX_THREADS_PER_CORE`] per core.
fn threads(text: &str) -> std::result::Result<usize, String> {
    let max = MAX_THREADS_PER_CORE * std::thread::available_parallelism().map_or(1, |n| n.get());
    match parse::positive(text)? {
        n if n > max => Err(format!("must be at most {max} ({MAX_THREADS_PER_CORE} per available core)")),
        n => Ok(n),
    }
}

pub fn run(cli: Cli) -> Result<()> {
    if let Some(n) = cli.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
            .map_err(|e| trit::TritError::config(format!("cannot start {n} threads for --threads: {e}")))?;
    }
    match cli.command {
        Command::Tokenizer(a) => tokens::train_tokenizer(a),
        Command::Tokenize(a) => tokens::tokenize(a),
        Command::Train(a) => train::train(a),
        Command::Finetune(a) => train::finetune(a),
        Command::Convert(a) => model::convert(a),
        Command::Generate(a) => run::generate(a),
        Command::Chat(a) => chat::chat(a),
        Command::Agent(a) => agent::agent(a),
        Command::Serve(a) => serve::serve(a),
        Command::Perplexity(a) => run::perplexity(a),
        Command::EvalTasks(a) => eval_tasks::eval_tasks(a),
        Command::MakeTasks(a) => make_tasks::make_tasks(a),
        Command::Improve(a) => improve::improve(a),
        Command::Plan(a) => plan::plan(a),
        Command::Info(a) => model::info(a),
        Command::Bench(a) => bench::bench(a),
    }
}

#[cfg(test)]
mod tests;
