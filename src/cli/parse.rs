//! Value parsers of flags that refuse values with no meaning.

use trit::dtype::DType;
use trit::improve::AdapterTraining;
use trit::models::TransformerConfig;
use trit::Result;

/// Parse a number flag that `valid` accepts, else fail with `rule`.
fn number<T: std::str::FromStr<Err: std::fmt::Display>>(
    text: &str,
    valid: impl Fn(&T) -> bool,
    rule: &str,
) -> std::result::Result<T, String> {
    let value = text.parse::<T>().map_err(|e| e.to_string())?;
    if valid(&value) {
        Ok(value)
    } else {
        Err(rule.into())
    }
}

/// Parse a strictly positive integer flag.
pub fn positive(text: &str) -> std::result::Result<usize, String> {
    number(text, |&v| v > 0, "must be at least 1")
}

/// Parse the context length of a new model, or another count of tokens of
/// one sequence: at least 1, at most [`TransformerConfig::MAX_SEQ_LEN`].
pub fn context_length(text: &str) -> std::result::Result<usize, String> {
    let max = TransformerConfig::MAX_SEQ_LEN;
    number(text, |v| (1..=max).contains(v), &format!("must be at least 1 and at most {max}"))
}

/// Largest vocabulary of a new tokenizer: 16M tokens, far above any real
/// one (a few hundred thousand), and small enough to be allocated.
pub const MAX_VOCAB: usize = 1 << 24;

/// Parse a vocabulary size: at least 1, at most [`MAX_VOCAB`].
pub fn vocab_size(text: &str) -> std::result::Result<usize, String> {
    number(text, |v| (1..=MAX_VOCAB).contains(v), &format!("must be at least 1 and at most {MAX_VOCAB}"))
}

/// Parse the micro-batches per optimiser step: at least 1, at most
/// [`AdapterTraining::MAX_GRAD_ACCUM`] (as `trit improve` allows).
pub fn grad_accum(text: &str) -> std::result::Result<usize, String> {
    let max = AdapterTraining::MAX_GRAD_ACCUM;
    number(text, |v| (1..=max).contains(v), &format!("must be at least 1 and at most {max}"))
}

/// Parse a fraction flag: at least 0, below 1.
pub fn fraction(text: &str) -> std::result::Result<f32, String> {
    number(text, |v| (0.0..1.0).contains(v), "must be at least 0 and below 1")
}

/// Parse a finite number flag.
pub fn finite(text: &str) -> std::result::Result<f32, String> {
    number(text, |v: &f32| v.is_finite(), "must be a finite number")
}

/// Parse a finite, non-negative number flag.
pub fn non_negative(text: &str) -> std::result::Result<f32, String> {
    number(text, |v: &f32| v.is_finite() && *v >= 0.0, "must be a finite number of at least 0")
}

/// Parse a dtype flag whose value `check` accepts.
pub fn dtype_with(text: &str, check: impl FnOnce(DType) -> Result<()>) -> Result<DType> {
    let dtype: DType = text.parse()?;
    check(dtype)?;
    Ok(dtype)
}
