//! Autoregressive text generation with a persistent KV cache.

mod chat;
mod sampler;

use std::time::Instant;

pub use chat::ChatTemplate;
pub use sampler::{argmax, Sampler, SamplingConfig};

use crate::data::Tokens;
use crate::dtype::DType;
use crate::memory::MemoryBudget;
use crate::models::{KvCache, Transformer};
use crate::nn::Module;
use crate::stats::per_second;
use crate::tensor::NoGradGuard;
use crate::tokenizer::{StopText, Tokenizer};
use crate::{bail, Result, TritError};

/// Prompt tokens processed per forward pass during prefill.
const PREFILL_CHUNK: usize = 256;

/// Options of one generation call.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub sampling: SamplingConfig,
    /// Stop when the tokenizer's end-of-text id is produced.
    pub eos_id: Option<u32>,
    /// Additional token ids that end generation.
    pub stop_tokens: Vec<u32>,
}

impl GenerationConfig {
    /// Context needed to generate after a `prompt_len`-token prompt, capped at
    /// `limit`; fails when the prompt leaves no room for new tokens.
    pub fn context_for(&self, prompt_len: usize, limit: usize) -> Result<usize> {
        if self.max_new_tokens > 0 && prompt_len >= limit {
            bail!(Config, "prompt of {prompt_len} tokens exceeds the context of {limit}");
        }
        Ok((prompt_len + self.max_new_tokens).min(limit))
    }

    /// Configuration that stops at `tokenizer`'s end-of-text token unless `ignore_eos`.
    pub fn for_tokenizer(max_new_tokens: usize, sampling: SamplingConfig, tokenizer: &dyn Tokenizer, ignore_eos: bool) -> Self {
        Self { max_new_tokens, sampling, eos_id: if ignore_eos { None } else { tokenizer.eos_id() }, stop_tokens: Vec::new() }
    }
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self { max_new_tokens: 256, sampling: SamplingConfig::default(), eos_id: None, stop_tokens: Vec::new() }
    }
}

/// Why generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    MaxTokens,
    StopToken,
    ContextFull,
    Callback,
}

/// Timing statistics (llama.cpp style).
#[derive(Debug, Clone, Default)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
}

impl GenerationStats {
    pub fn prefill_tokens_per_sec(&self) -> f64 {
        per_second(self.prompt_tokens, self.prefill_secs)
    }

    pub fn decode_tokens_per_sec(&self) -> f64 {
        per_second(self.generated_tokens, self.decode_secs)
    }
}

/// Result of [`Generator::generate`].
#[derive(Debug, Clone)]
pub struct Generation {
    pub tokens: Vec<u32>,
    pub stop: StopReason,
    pub stats: GenerationStats,
}

/// Result of [`Generator::generate_text`].
#[derive(Debug, Clone)]
pub struct TextGeneration {
    /// Generated text, truncated before the first stop string.
    pub text: String,
    pub generation: Generation,
}

/// Stateful generator: the KV cache survives between calls, so a chat can
/// keep appending turns without re-processing the conversation.
pub struct Generator<'m> {
    model: &'m Transformer,
    cache: KvCache,
    history: Vec<u32>,
    last_logits: Option<Vec<f32>>,
}

impl<'m> Generator<'m> {
    /// Allocate a cache of the default type for up to `context` tokens
    /// (bounded by the model and by available memory).
    pub fn new(model: &'m Transformer, context: usize) -> Result<Self> {
        Self::with_cache(model, context, KvCache::default_dtype())
    }

    /// [`Generator::new`] with keys and values stored as `dtype` (`f32`, `f16` or `bf16`).
    pub fn with_cache(model: &'m Transformer, context: usize, dtype: DType) -> Result<Self> {
        KvCache::check_dtype(dtype)?;
        let context = context.min(model.config().max_seq_len).max(1);
        MemoryBudget::detect().check(model.config().kv_cache_bytes(1, context, dtype), "KV cache")?;
        model.eval();
        Ok(Self { model, cache: model.new_cache(1, context, dtype)?, history: Vec::new(), last_logits: None })
    }

    pub fn model(&self) -> &Transformer {
        self.model
    }

    /// Tokens currently in the context.
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    pub fn context_capacity(&self) -> usize {
        self.cache.capacity()
    }

    pub fn cache_bytes(&self) -> usize {
        self.cache.memory_bytes()
    }

    /// Forget the conversation.
    pub fn reset(&mut self) {
        self.cache.clear();
        self.history.clear();
        self.last_logits = None;
    }

    /// Run `tokens` through the model, returning the logits after the last one.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return self.last_logits.clone().ok_or_else(|| TritError::config("nothing to condition on: empty prompt"));
        }
        if tokens.len() > self.cache.remaining() {
            bail!(Config, "context overflow: {} cached + {} new > {} capacity", self.cache.len(), tokens.len(), self.cache.capacity());
        }
        let _no_grad = NoGradGuard::new();
        let mut hidden = None;
        for chunk in tokens.chunks(PREFILL_CHUNK) {
            hidden = Some(self.model.forward_hidden(&Tokens::single(chunk), Some(&mut self.cache)));
        }
        let hidden = hidden.expect("at least one chunk");
        let last = hidden.narrow(1, hidden.size(1) - 1, 1);
        let logits = self.model.logits(&last).to_vec();
        self.history.extend_from_slice(tokens);
        self.last_logits = Some(logits.clone());
        Ok(logits)
    }

    /// Text-level generation: stream decoded text to `on_text` and stop at
    /// any of `stops` (which are never emitted).
    pub fn generate_text(
        &mut self,
        tokenizer: &dyn Tokenizer,
        prompt: &[u32],
        cfg: &GenerationConfig,
        stops: &[String],
        mut on_text: impl FnMut(&str),
    ) -> Result<TextGeneration> {
        let mut text = StopText::new(stops.to_vec());
        let mut emitted = 0;
        let mut emit = |text: &StopText, emitted: &mut usize| {
            let end = text.printable();
            if end > *emitted {
                on_text(&text.text()[*emitted..end]);
                *emitted = end;
            }
        };
        let generation = self.generate(prompt, cfg, |t| {
            let stopped = text.push(&tokenizer.decode_bytes(&[t]));
            emit(&text, &mut emitted);
            !stopped
        })?;
        text.finish();
        emit(&text, &mut emitted);
        Ok(TextGeneration { text: text.text().to_string(), generation })
    }

    /// Append `prompt` and sample up to `max_new_tokens`. `on_token` receives
    /// every new token and may return `false` to stop early.
    pub fn generate(&mut self, prompt: &[u32], cfg: &GenerationConfig, mut on_token: impl FnMut(u32) -> bool) -> Result<Generation> {
        let mut sampler = Sampler::new(cfg.sampling.clone());
        let t0 = Instant::now();
        let mut logits = self.feed(prompt)?;
        let mut stats = GenerationStats { prompt_tokens: prompt.len(), prefill_secs: t0.elapsed().as_secs_f64(), ..Default::default() };

        let t1 = Instant::now();
        let mut out = Vec::new();
        let stop = loop {
            if out.len() >= cfg.max_new_tokens {
                break StopReason::MaxTokens;
            }
            if self.cache.remaining() == 0 {
                break StopReason::ContextFull;
            }
            let token = sampler.sample(&logits, &self.history);
            out.push(token);
            if Some(token) == cfg.eos_id || cfg.stop_tokens.contains(&token) {
                break StopReason::StopToken;
            }
            let keep_going = on_token(token);
            // Every emitted token is fed back, so the next call continues from it.
            logits = self.feed(&[token])?;
            if !keep_going {
                break StopReason::Callback;
            }
        };
        stats.generated_tokens = out.len();
        stats.decode_secs = t1.elapsed().as_secs_f64();
        Ok(Generation { tokens: out, stop, stats })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::TransformerConfig;
    use crate::nn::Module;

    fn model() -> Transformer {
        crate::rng::manual_seed(5);
        Transformer::new(TransformerConfig::new(20, 16, 1, 2, 1, 64)).unwrap()
    }

    #[test]
    fn greedy_generation_matches_full_forward() {
        let m = model();
        let prompt = [3u32, 1, 4, 1, 5];
        let cfg = GenerationConfig { max_new_tokens: 6, sampling: SamplingConfig::greedy(), ..Default::default() };
        let mut g = Generator::with_cache(&m, 64, DType::F32).unwrap();
        let gen = g.generate(&prompt, &cfg, |_| true).unwrap();
        assert_eq!(gen.tokens.len(), 6);

        let mut seq = prompt.to_vec();
        crate::tensor::no_grad(|| {
            for &t in &gen.tokens {
                let logits = m.forward(&Tokens::single(&seq), None);
                let v = m.config().vocab_size;
                let last = &logits.data()[(seq.len() - 1) * v..];
                assert_eq!(argmax(last), t);
                seq.push(t);
            }
        });
        assert!(m.parameters().iter().all(|p| p.grad().is_none()));
    }

    #[test]
    fn chat_continuation_reuses_cache() {
        let m = model();
        let cfg = GenerationConfig { max_new_tokens: 3, sampling: SamplingConfig::greedy(), ..Default::default() };
        let mut a = Generator::new(&m, 64).unwrap();
        let first = a.generate(&[1, 2, 3], &cfg, |_| true).unwrap();
        let second = a.generate(&[7], &cfg, |_| true).unwrap();

        let mut b = Generator::new(&m, 64).unwrap();
        let mut replay = vec![1, 2, 3];
        replay.extend(&first.tokens);
        replay.push(7);
        let again = b.generate(&replay, &cfg, |_| true).unwrap();
        assert_eq!(second.tokens, again.tokens);
        assert_eq!(a.history().len(), replay.len() + 3);
    }

    #[test]
    fn context_sizing() {
        let cfg = GenerationConfig { max_new_tokens: 10, ..Default::default() };
        assert_eq!(cfg.context_for(5, 64).unwrap(), 15);
        assert_eq!(cfg.context_for(60, 64).unwrap(), 64);
        assert!(cfg.context_for(64, 64).is_err());
    }

    #[test]
    fn context_overflow_is_reported() {
        let m = model();
        let mut g = Generator::new(&m, 4).unwrap();
        assert!(g.feed(&[1, 2, 3, 4, 5]).is_err());
    }
}
