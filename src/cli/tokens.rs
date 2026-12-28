//! `trit tokenizer` and `trit tokenize`.

use std::path::PathBuf;
use std::time::Instant;

use clap::{Args, ValueEnum};

use super::common::read_corpus;
use super::parse::vocab_size;
use trit::data::write_token_file;
use trit::io::load_tokenizer;
use trit::tokenizer::{AnyTokenizer, BpeTokenizer, CharTokenizer, Tokenizer};
use trit::Result;

#[derive(Clone, Copy, ValueEnum)]
pub enum TokenizerKind {
    Bpe,
    Char,
}

#[derive(Args)]
pub struct TokenizerArgs {
    /// Text files, or directories searched for .txt, .md, .text, .csv, .json
    /// and .jsonl files.
    #[arg(short, long, num_args = 1.., required = true)]
    pub input: Vec<PathBuf>,
    /// Output tokenizer JSON.
    #[arg(short, long)]
    pub output: PathBuf,
    #[arg(long, value_enum, default_value = "bpe")]
    pub kind: TokenizerKind,
    /// Target vocabulary size (BPE), at most 2^24.
    #[arg(long, default_value_t = 4096, value_parser = vocab_size)]
    pub vocab_size: usize,
    /// Minimum pair frequency for a merge (BPE).
    #[arg(long, default_value_t = 2)]
    pub min_frequency: u64,
}

pub fn train_tokenizer(a: TokenizerArgs) -> Result<()> {
    let corpus = read_corpus(&a.input)?;
    let bytes: usize = corpus.iter().map(|(_, t)| t.len()).sum();
    println!(
        "training {} tokenizer on {} files ({} bytes)",
        if matches!(a.kind, TokenizerKind::Bpe) { "BPE" } else { "char" },
        corpus.len(),
        bytes
    );
    let t0 = Instant::now();
    let tok: AnyTokenizer = match a.kind {
        TokenizerKind::Bpe => BpeTokenizer::train(corpus.iter().map(|(_, t)| t.as_str()), a.vocab_size, a.min_frequency).into(),
        TokenizerKind::Char => {
            let all: String = corpus.iter().map(|(_, t)| t.as_str()).collect();
            CharTokenizer::from_text(&all).into()
        }
    };
    tok.save(&a.output)?;
    println!(
        "vocabulary: {} tokens, {:.2} bytes/token, {:.1}s → {}",
        tok.vocab_size(),
        bytes_per_token(&tok, &corpus[0].1),
        t0.elapsed().as_secs_f64(),
        a.output.display()
    );
    Ok(())
}

/// Most bytes of text [`bytes_per_token`] encodes.
const SAMPLE_BYTES: usize = 100_000;

/// Bytes per token of `tok` on the start of `text` (at most [`SAMPLE_BYTES`],
/// cut at a character boundary).
fn bytes_per_token(tok: &AnyTokenizer, text: &str) -> f64 {
    let sample = &text[..text.floor_char_boundary(SAMPLE_BYTES)];
    sample.len() as f64 / tok.encode(sample).len().max(1) as f64
}

#[derive(Args)]
pub struct TokenizeArgs {
    /// Text files, or directories searched for .txt, .md, .text, .csv, .json
    /// and .jsonl files.
    #[arg(short, long, num_args = 1.., required = true)]
    pub input: Vec<PathBuf>,
    /// Output token stream (u32 little-endian).
    #[arg(short, long)]
    pub output: PathBuf,
    /// Tokenizer JSON, or a model (`.trit`, GGUF, checkpoint, HuggingFace
    /// directory) whose tokenizer to use.
    #[arg(long)]
    pub tokenizer: PathBuf,
    /// Insert the end-of-text token after every file.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub eos: bool,
}

pub fn tokenize(a: TokenizeArgs) -> Result<()> {
    let tok = load_tokenizer(&a.tokenizer)?;
    let corpus = read_corpus(&a.input)?;
    let t0 = Instant::now();
    let mut ids = Vec::new();
    for (path, text) in &corpus {
        let before = ids.len();
        ids.extend(tok.encode(text));
        if a.eos {
            ids.extend(tok.eos_id());
        }
        println!("  {} → {} tokens", path.display(), ids.len() - before);
    }
    write_token_file(&a.output, &ids)?;
    println!("{} tokens written to {} in {:.1}s", ids.len(), a.output.display(), t0.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_per_token_cuts_the_sample_at_a_character_boundary() {
        // Byte SAMPLE_BYTES falls inside a two-byte 'я'.
        let text = format!("a{}", "я".repeat(SAMPLE_BYTES / 2 + 1));
        let tok: AnyTokenizer = CharTokenizer::from_text(&text).into();
        let chars = SAMPLE_BYTES / 2;
        assert_eq!(bytes_per_token(&tok, &text), (2 * chars - 1) as f64 / chars as f64);
        assert_eq!(bytes_per_token(&tok, "ab"), 1.0);
    }
}
