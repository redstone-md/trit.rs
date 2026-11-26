//! Measure how well a draft model predicts a target model's greedy output,
//! the acceptance rate of greedy speculative decoding.
//!
//! ```text
//! cargo run --release --example agreement -- generate TARGET.trit PROMPT.txt MAX_NEW OUT.json
//! cargo run --release --example agreement -- force DRAFT.trit SEQ.json OUT.json
//! cargo run --release --example agreement -- tokens TOKENIZER_A TOKENIZER_B [TEXT_FILE...]
//! ```
//!
//! * `generate` renders the prompt file as one ChatML user turn without
//!   reasoning (`<think>\n\n</think>\n\n` pre-filled), decodes greedily up
//!   to `MAX_NEW` tokens or the end of the turn and writes the token ids.
//! * `force` teacher-forces such a sequence through another model and writes,
//!   for every generated position, the model's argmax, whether it equals the
//!   recorded token, its top-1 probability and the probability and rank of
//!   the recorded token.
//! * `tokens` checks that two tokenizers (`tokenizer.json` or `.trit` files)
//!   spell every id the same and encode the text files identically.

use std::path::Path;
use std::time::Instant;

use serde_json::{json, Value};
use trit::data::Tokens;
use trit::inference::{argmax, ChatTemplate, Generator, Thinking};
use trit::io::{load_model, LoadOptions};
use trit::kernels::softmax::log_sum_exp;
use trit::models::{KvCache, Transformer};
use trit::nn::Module;
use trit::tensor::no_grad;
use trit::tokenizer::{AnyTokenizer, Tokenizer};
use trit::{bail, Result, TritError};

/// Positions scored per forward pass while teacher-forcing (bounds the logits buffer).
const FORCE_CHUNK: usize = 64;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["generate", model, prompt, max_new, out] => generate(
            Path::new(model),
            Path::new(prompt),
            max_new.parse().map_err(|e| TritError::config(format!("MAX_NEW: {e}")))?,
            Path::new(out),
        ),
        ["force", model, seq, out] => force(Path::new(model), Path::new(seq), Path::new(out)),
        ["tokens", a, b, texts @ ..] => compare_tokenizers(Path::new(a), Path::new(b), texts),
        _ => bail!(Config, "usage: agreement generate|force|tokens … (see the example's doc comment)"),
    }
}

/// Load a packed model and its embedded tokenizer.
fn load(path: &Path) -> Result<(Transformer, AnyTokenizer)> {
    let loaded = load_model(path, &LoadOptions::default())?;
    let tokenizer = loaded.tokenizer.ok_or_else(|| TritError::config(format!("{} has no tokenizer", path.display())))?;
    loaded.model.eval();
    Ok((loaded.model, tokenizer))
}

/// A tokenizer from a `tokenizer.json`, or the one embedded in a `.trit`.
fn load_tokenizer(path: &Path) -> Result<AnyTokenizer> {
    if path.extension().is_some_and(|e| e == "trit") {
        return Ok(load(path)?.1);
    }
    AnyTokenizer::load(path)
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    std::fs::write(path, serde_json::to_string(value)?)?;
    Ok(())
}

fn ids(value: &Value, key: &str) -> Result<Vec<u32>> {
    let list = value[key].as_array().ok_or_else(|| TritError::config(format!("missing `{key}`")))?;
    Ok(list.iter().filter_map(Value::as_u64).map(|v| v as u32).collect())
}

/// Greedy decoding of one no-think ChatML turn.
fn generate(model_path: &Path, prompt_path: &Path, max_new: usize, out: &Path) -> Result<()> {
    let (model, tok) = load(model_path)?;
    let template = ChatTemplate::ChatMl { think: Thinking::Skip };
    let prompt = tok.encode(&template.turn("", true, false, &std::fs::read_to_string(prompt_path)?));
    let stops: Vec<u32> = template.stop_tokens(&tok).into_iter().chain(tok.eos_id()).collect();
    let mut gen = Generator::new(&model, prompt.len() + max_new)?;
    let t0 = Instant::now();
    let mut logits = gen.feed(&prompt)?;
    let prefill_secs = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let mut output = Vec::new();
    while output.len() < max_new {
        let token = argmax(&logits);
        output.push(token);
        if stops.contains(&token) {
            break;
        }
        eprint!("{}", tok.decode(&[token]));
        logits = gen.feed(&[token])?;
    }
    let decode_secs = t1.elapsed().as_secs_f64();
    eprintln!("\n{} prompt tokens in {prefill_secs:.1} s, {} new tokens in {decode_secs:.1} s", prompt.len(), output.len());
    let value = json!({
        "model": model_path.display().to_string(),
        "prompt_ids": prompt,
        "output_ids": output,
        "output_text": tok.decode(&output),
        "prefill_secs": prefill_secs,
        "decode_secs": decode_secs,
    });
    write_json(out, &value)
}

/// Draft predictions at every generated position of a recorded sequence.
fn force(model_path: &Path, seq_path: &Path, out: &Path) -> Result<()> {
    let seq: Value = serde_json::from_str(&std::fs::read_to_string(seq_path)?)?;
    let (prompt, output) = (ids(&seq, "prompt_ids")?, ids(&seq, "output_ids")?);
    if prompt.is_empty() || output.is_empty() {
        bail!(Config, "{} needs a prompt and an output", seq_path.display());
    }
    let (model, _) = load(model_path)?;
    check_vocab(&prompt, &output, model.config().vocab_size)?;
    let mut cache = model.new_cache(1, prompt.len() + output.len(), KvCache::default_dtype())?;
    let t0 = Instant::now();
    // The logits after `inputs[i]` predict `output[i]`.
    let inputs: Vec<u32> = prompt[prompt.len() - 1..].iter().chain(&output[..output.len() - 1]).copied().collect();
    let mut rows = Vec::with_capacity(output.len());
    no_grad(|| {
        for chunk in prompt[..prompt.len() - 1].chunks(256) {
            model.forward_hidden(&Tokens::single(chunk), Some(&mut cache));
        }
        for (c, chunk) in inputs.chunks(FORCE_CHUNK).enumerate() {
            let logits = model.forward(&Tokens::single(chunk), Some(&mut cache)).to_vec();
            let vocab = logits.len() / chunk.len();
            for (i, row) in logits.chunks(vocab).enumerate() {
                rows.push(Prediction::of(row, output[c * FORCE_CHUNK + i]));
            }
        }
    });
    let agree = rows.iter().filter(|r| r.argmax == r.target).count();
    eprintln!(
        "{}: {agree}/{} positions agree (alpha {:.3}) in {:.1} s",
        seq_path.display(),
        rows.len(),
        agree as f64 / rows.len() as f64,
        t0.elapsed().as_secs_f64()
    );
    let column = |f: &dyn Fn(&Prediction) -> Value| Value::Array(rows.iter().map(f).collect());
    let value = json!({
        "model": model_path.display().to_string(),
        "sequence": seq_path.display().to_string(),
        "argmax": column(&|r| json!(r.argmax)),
        "agree": column(&|r| json!(r.argmax == r.target)),
        "top1_prob": column(&|r| json!(r.top1_prob)),
        "target_prob": column(&|r| json!(r.target_prob)),
        "target_rank": column(&|r| json!(r.target_rank)),
    });
    write_json(out, &value)
}

/// Reject a recorded sequence whose ids the model cannot embed or score, e.g.
/// one from a target with a larger vocabulary or another tokenizer family.
fn check_vocab(prompt: &[u32], output: &[u32], vocab: usize) -> Result<()> {
    if let Some(&id) = prompt.iter().chain(output).find(|&&id| id as usize >= vocab) {
        bail!(Config, "token id {id} is out of range for the draft's vocabulary of {vocab}: the tokenizers differ");
    }
    Ok(())
}

/// What a model predicts at one position, relative to the recorded token.
struct Prediction {
    argmax: u32,
    target: u32,
    top1_prob: f32,
    target_prob: f32,
    /// Tokens with a strictly higher logit than the target (0 = the argmax).
    target_rank: usize,
}

impl Prediction {
    fn of(logits: &[f32], target: u32) -> Self {
        let argmax = argmax(logits);
        let lse = log_sum_exp(logits);
        let target_logit = logits[target as usize];
        Self {
            argmax,
            target,
            top1_prob: (logits[argmax as usize] - lse).exp(),
            target_prob: (target_logit - lse).exp(),
            target_rank: logits.iter().filter(|&&l| l > target_logit).count(),
        }
    }
}

/// Compare the id → bytes tables and the encodings of `texts`.
fn compare_tokenizers(a: &Path, b: &Path, texts: &[&str]) -> Result<()> {
    let (ta, tb) = (load_tokenizer(a)?, load_tokenizer(b)?);
    let (va, vb) = (ta.vocab_size(), tb.vocab_size());
    let differing: Vec<u32> = (0..va.min(vb) as u32).filter(|&id| ta.decode_bytes(&[id]) != tb.decode_bytes(&[id])).collect();
    println!("vocab sizes {va} / {vb}; ids spelled differently among the first {}: {}", va.min(vb), differing.len());
    for &id in differing.iter().take(10) {
        println!("  id {id}: {:?} vs {:?}", ta.decode(&[id]), tb.decode(&[id]));
    }
    for name in ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"] {
        println!("  {name}: {:?} / {:?}", ta.token_id(name), tb.token_id(name));
    }
    let mut identical = 0;
    for path in texts {
        let text = std::fs::read_to_string(path)?;
        let (ea, eb) = (ta.encode(&text), tb.encode(&text));
        let same = ea == eb;
        identical += usize::from(same);
        let first = ea.iter().zip(&eb).position(|(x, y)| x != y);
        println!("  {path}: {} bytes, {} / {} tokens, {}", text.len(), ea.len(), eb.len(), if same { "identical" } else { "DIFFERENT" });
        if let Some(i) = first.filter(|_| !same) {
            println!("    first difference at token {i}: {} vs {}", ea[i], eb[i]);
        }
    }
    println!("{identical}/{} texts encode identically", texts.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_vocab_rejects_ids_beyond_the_draft_vocabulary() {
        assert!(check_vocab(&[0, 151_668], &[42], 151_669).is_ok());
        let err = check_vocab(&[1, 2], &[248_045], 151_669).unwrap_err().to_string();
        assert!(err.contains("248045"), "{err}");
        assert!(check_vocab(&[151_669], &[0], 151_669).is_err());
    }
}
