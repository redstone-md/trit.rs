//! Autoregressive text generation with a persistent KV cache.

mod chat;
pub mod grammar;
pub mod json;
mod mtp;
mod multimodal;
pub mod prompt_cache;
mod sampler;
pub mod server;
pub mod speculative;
pub mod tools;

use std::collections::VecDeque;
use std::time::Instant;

pub use chat::{ChatMessage, ChatTemplate, ReasoningSplitter, ReplyParts, Role, Thinking, ToolCall};
pub use grammar::{Constraint, JsonMachine, Schema};
pub use mtp::MtpDrafter;
pub use multimodal::{no_vision, rope_positions, ImageSpan, MultimodalPrompt, IMAGE_PLACEHOLDER};
pub use prompt_cache::{CacheHit, DiskConfig, PromptCache, PromptCacheConfig, SavedContext};
pub use sampler::{argmax, Distribution, Sampler, SamplingConfig};
pub use speculative::{check_same_vocabulary, Drafter, SpeculationConfig, Speculator};

use speculative::Draft;

use crate::data::Tokens;
use crate::dtype::DType;
use crate::memory::MemoryBudget;
use crate::models::{KvCache, Transformer};
use crate::nn::Module;
use crate::stats::per_second;
use crate::tensor::{NoGradGuard, Tensor};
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
    /// Token opening a conversation turn. Recurrent layers save their state
    /// before its last occurrence in the prompt rather than at the end, so a
    /// resent conversation whose reply header is rendered differently (e.g.
    /// without an empty think block) still resumes from the checkpoint.
    pub checkpoint_before: Option<u32>,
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
        Self {
            max_new_tokens,
            sampling,
            eos_id: if ignore_eos { None } else { tokenizer.eos_id() },
            stop_tokens: Vec::new(),
            checkpoint_before: None,
        }
    }
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self { max_new_tokens: 256, sampling: SamplingConfig::default(), eos_id: None, stop_tokens: Vec::new(), checkpoint_before: None }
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
    /// Part of `prefill_secs` spent in the vision tower.
    pub vision_secs: f64,
    /// Forward passes of the model while decoding.
    pub decode_passes: usize,
    /// Tokens guessed by speculative decoding.
    pub draft_tokens: usize,
    /// Guessed tokens the model agreed with.
    pub accepted_tokens: usize,
    /// Part of `decode_secs` spent guessing.
    pub draft_secs: f64,
}

impl GenerationStats {
    pub fn prefill_tokens_per_sec(&self) -> f64 {
        per_second(self.prompt_tokens, self.prefill_secs)
    }

    pub fn decode_tokens_per_sec(&self) -> f64 {
        per_second(self.generated_tokens, self.decode_secs)
    }

    /// Share of guessed tokens that were accepted (0 without guesses).
    pub fn acceptance_rate(&self) -> f64 {
        if self.draft_tokens == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.draft_tokens as f64
        }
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
///
/// With a [`Speculator`] every forward pass while decoding also checks a few
/// guessed tokens (see [`speculative`]); the output is that of plain decoding.
pub struct Generator<'m> {
    model: &'m Transformer,
    /// May run ahead of `history` by guessed tokens while decoding.
    cache: KvCache,
    history: Vec<u32>,
    last_logits: Option<Vec<f32>>,
    /// Images in the history and of the tokens fed next.
    vision: multimodal::VisionState,
    speculator: Option<Box<Speculator<'m>>>,
}

/// Logits of a position after the history, and the guessed token fed after
/// it with the distribution it was drawn from (`None`: chosen deterministically).
struct Position {
    logits: Vec<f32>,
    guess: Option<(u32, Option<Distribution>)>,
}

impl<'m> Generator<'m> {
    /// Allocate a cache of the default type for up to `context` tokens
    /// (bounded by the model and by available memory).
    pub fn new(model: &'m Transformer, context: usize) -> Result<Self> {
        Self::with_cache(model, context, KvCache::default_dtype())
    }

    /// [`Generator::new`] with keys and values stored as `dtype` (`f32`, `f16` or `bf16`).
    pub fn with_cache(model: &'m Transformer, context: usize, dtype: DType) -> Result<Self> {
        Self::with_checkpoints(model, context, dtype, KvCache::DEFAULT_CHECKPOINTS)
    }

    /// [`Generator::with_cache`] keeping at most `checkpoints` (at least 1)
    /// checkpoints of recurrent layers, whose copies the memory check counts
    /// (see [`KvCache::checkpoint`]).
    pub fn with_checkpoints(model: &'m Transformer, context: usize, dtype: DType, checkpoints: usize) -> Result<Self> {
        KvCache::check_dtype(dtype)?;
        let (context, checkpoints) = (context.min(model.config().max_seq_len).max(1), checkpoints.max(1));
        MemoryBudget::detect().check(model.config().kv_cache_bytes(1, context, dtype, checkpoints), "KV cache")?;
        model.eval();
        let mut cache = model.new_cache(1, context, dtype)?;
        cache.set_max_checkpoints(checkpoints);
        Ok(Self { model, cache, history: Vec::new(), last_logits: None, vision: Default::default(), speculator: None })
    }

    pub fn model(&self) -> &'m Transformer {
        self.model
    }

    /// Decode speculatively with `speculator` (`None`: plain decoding). Its
    /// draft model must have the vocabulary size of this model, a
    /// prediction head must be this model's.
    pub fn set_speculator(&mut self, speculator: Option<Speculator<'m>>) -> Result<()> {
        match speculator.as_ref().and_then(Speculator::drafter) {
            Some(Drafter::Model(draft)) => {
                let (v, d) = (self.model.config().vocab_size, draft.model().config().vocab_size);
                if v != d {
                    bail!(Config, "the draft model's vocabulary has {d} entries, the model's {v}");
                }
            }
            Some(Drafter::Mtp(head)) if !std::ptr::eq(head.model(), self.model) => {
                bail!(Config, "the prediction head guesses for another model")
            }
            _ => {}
        }
        self.speculator = speculator.map(Box::new);
        Ok(())
    }

    pub fn speculator(&self) -> Option<&Speculator<'m>> {
        self.speculator.as_deref()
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
        self.vision.clear();
        if let Some(s) = &mut self.speculator {
            s.reset();
        }
    }

    /// Prepare to process `prompt` from scratch while keeping as much of the
    /// cached context as possible: the cache and history are truncated to
    /// their longest common prefix with `prompt` (with recurrent layers, to
    /// the latest checkpoint within it), and the length of that prefix is
    /// returned. Feeding `prompt[n..]` next then gives the same result as
    /// feeding all of `prompt` to a fresh generator.
    ///
    /// At least one prompt token is always left to feed, so that logits for
    /// the next token exist.
    pub fn resume_from(&mut self, prompt: &[u32]) -> usize {
        // Image tokens of the history are not part of a prompt without images.
        self.resume_with_images(prompt, &[])
    }

    /// Tell the speculator the model's hidden states from position `len` on
    /// may change (see [`Speculator::forget_from`]).
    fn forget_from(&mut self, len: usize) {
        if let Some(s) = &mut self.speculator {
            s.forget_from(len);
        }
    }

    /// Truncate to `keep` tokens, a length the cache can return to.
    fn keep_prefix(&mut self, keep: usize) {
        let kept = self.cache.truncate(keep);
        debug_assert_eq!(kept, keep.min(self.history.len()), "truncating to a length the cache cannot return to");
        self.history.truncate(keep);
        self.vision.truncate(keep);
        self.last_logits = None;
    }

    /// Most checkpoints of recurrent layers kept ([`Generator::with_checkpoints`]).
    pub fn max_checkpoints(&self) -> usize {
        self.cache.max_checkpoints()
    }

    /// Run `tokens` through the model, returning the logits after the last one.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return self.last_logits.clone().ok_or_else(|| TritError::config("nothing to condition on: empty prompt"));
        }
        self.cache.commit();
        Ok(self.extend(tokens, 1)?.pop().expect("logits of the last position"))
    }

    /// Append `tokens` (not empty) to the context, returning the logits after
    /// each of the last `positions`.
    fn extend(&mut self, tokens: &[u32], positions: usize) -> Result<Vec<Vec<f32>>> {
        let rows = self.run(tokens, positions)?;
        self.history.extend_from_slice(tokens);
        self.last_logits = rows.last().cloned();
        Ok(rows)
    }

    /// Run `tokens` (not empty) through the model and the cache, returning the
    /// logits after each of the last `positions` (all within the last
    /// [`PREFILL_CHUNK`]-token chunk); the history is left alone.
    fn run(&mut self, tokens: &[u32], positions: usize) -> Result<Vec<Vec<f32>>> {
        if tokens.len() > self.cache.remaining() {
            bail!(Config, "context overflow: {} cached + {} new > {} capacity", self.cache.len(), tokens.len(), self.cache.capacity());
        }
        if self.vision.has_pending() {
            debug_assert_eq!(positions, 1, "images are only fed with the prompt");
            return self.feed_multimodal(tokens);
        }
        let _no_grad = NoGradGuard::new();
        let mut hidden = None;
        for (c, chunk) in tokens.chunks(PREFILL_CHUNK).enumerate() {
            let h = self.model.forward_hidden(&Tokens::single(chunk), Some(&mut self.cache));
            self.observe(&tokens[..c * PREFILL_CHUNK + chunk.len()], &h)?;
            hidden = Some(h);
        }
        let logits = self.model.last_logits(&hidden.expect("tokens to run"), positions).to_vec();
        Ok(logits.chunks(self.model.config().vocab_size).map(<[f32]>::to_vec).collect())
    }

    /// Hand the final hidden states `hidden` of the last tokens of `fed`
    /// (tokens being fed after the history) to the speculator.
    fn observe(&mut self, fed: &[u32], hidden: &Tensor) -> Result<()> {
        match &mut self.speculator {
            Some(s) => s.observe(&self.history, fed, hidden),
            None => Ok(()),
        }
    }

    /// Feed `prompt` and checkpoint the cache at message boundaries (see
    /// [`Generator::checkpoint_cuts`]), so that a later request resending a
    /// part of it can resume through recurrent layers, and so that the
    /// prefix up to the last boundary can be saved ([`KvCache::save`]).
    fn feed_prompt(&mut self, prompt: &[u32], marker: Option<u32>) -> Result<Vec<f32>> {
        if prompt.is_empty() {
            return self.feed(prompt);
        }
        let mut start = 0;
        for at in self.checkpoint_cuts(prompt, marker) {
            if at > start {
                self.feed(&prompt[start..at])?;
            }
            self.cache.checkpoint();
            start = at;
        }
        self.feed(&prompt[start..])
    }

    /// Indices of `prompt` (fed after the history) to checkpoint before:
    /// with `marker` (the token opening a turn), before the first turn after
    /// the first one of the context (the end of the system prompt and tools,
    /// shared by every conversation that has them) and before the last
    /// [`KvCache::max_checkpoints`]` - 1` turns (the last one is the reply
    /// header, rendered differently once the reply is part of the history);
    /// without one in the prompt, before its last token (resuming always
    /// leaves one prompt token to feed).
    fn checkpoint_cuts(&self, prompt: &[u32], marker: Option<u32>) -> Vec<usize> {
        let base = self.history.len();
        let marks: Vec<usize> = match marker {
            Some(m) => (0..prompt.len()).filter(|&i| prompt[i] == m && base + i > 0).collect(),
            None => Vec::new(),
        };
        if marks.is_empty() {
            return vec![prompt.len() - 1];
        }
        let max = self.cache.max_checkpoints();
        let mut cuts = marks[marks.len().saturating_sub((max - 1).max(1))..].to_vec();
        let first_turn_seen = marker.is_some_and(|m| self.history.iter().skip(1).any(|&t| t == m));
        if max > 1 && !first_turn_seen && marks[0] < cuts[0] {
            cuts.insert(0, marks[0]);
        }
        cuts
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
        self.generate_text_while(tokenizer, prompt, cfg, stops, |piece| {
            on_text(piece);
            true
        })
    }

    /// [`Generator::generate_text`] whose `on_text` may return `false` to
    /// stop early (e.g. when a streaming client disconnected). Pieces never
    /// split a UTF-8 character and never contain any part of a stop string.
    pub fn generate_text_while(
        &mut self,
        tokenizer: &dyn Tokenizer,
        prompt: &[u32],
        cfg: &GenerationConfig,
        stops: &[String],
        on_text: impl FnMut(&str) -> bool,
    ) -> Result<TextGeneration> {
        self.generate_text_guided(tokenizer, prompt, cfg, stops, None, on_text)
    }

    /// [`Generator::generate_text_while`] whose tokens must satisfy
    /// `constraint` (see [`Guide`]).
    pub fn generate_text_guided(
        &mut self,
        tokenizer: &dyn Tokenizer,
        prompt: &[u32],
        cfg: &GenerationConfig,
        stops: &[String],
        constraint: Option<&mut dyn Constraint>,
        mut on_text: impl FnMut(&str) -> bool,
    ) -> Result<TextGeneration> {
        let mut text = StopText::new(stops.to_vec());
        let (mut emitted, mut declined) = (0, false);
        // Pass on the text up to `end` that was not passed on yet.
        let mut emit = |text: &StopText, end: usize, emitted: &mut usize, declined: &mut bool| {
            if end > *emitted && !*declined {
                *declined = !on_text(&text.text()[*emitted..end]);
                *emitted = end;
            }
            !*declined
        };
        let mut guide = constraint.map(|constraint| Guide { constraint, tokenizer });
        let generation = self.generate_guided(prompt, cfg, guide.as_mut(), |t| {
            let stopped = text.push(&tokenizer.decode_bytes(&[t]));
            emit(&text, text.printable(), &mut emitted, &mut declined) && !stopped
        })?;
        // Text held back as a possible stop-string prefix is final now.
        let end = text.finish().len();
        emit(&text, end, &mut emitted, &mut declined);
        Ok(TextGeneration { text: text.text().to_string(), generation })
    }

    /// Append `prompt` and sample up to `max_new_tokens`. `on_token` receives
    /// every new token and may return `false` to stop early.
    pub fn generate(&mut self, prompt: &[u32], cfg: &GenerationConfig, on_token: impl FnMut(u32) -> bool) -> Result<Generation> {
        self.generate_guided(prompt, cfg, None, on_token)
    }

    /// [`Generator::generate`] with the tokens chosen by `guide`, if any.
    /// Generation also ends when the guide finds no acceptable token.
    ///
    /// With a [`Speculator`], each emitted token is fed together with guesses
    /// of the next ones; a guess is kept where the token chosen at its
    /// position (exactly as without guesses) is the guess itself.
    pub fn generate_guided(
        &mut self,
        prompt: &[u32],
        cfg: &GenerationConfig,
        mut guide: Option<&mut Guide<'_>>,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<Generation> {
        let mut sampler = Sampler::new(cfg.sampling.clone());
        let t0 = Instant::now();
        let logits = self.feed_prompt(prompt, cfg.checkpoint_before)?;
        if let Some(s) = &mut self.speculator {
            s.prefill(&self.history, cfg.checkpoint_before, &cfg.sampling)?;
        }
        let mut stats = GenerationStats { prompt_tokens: prompt.len(), prefill_secs: t0.elapsed().as_secs_f64(), ..Default::default() };
        stats.vision_secs = self.vision.take_encode_secs();

        let t1 = Instant::now();
        let is_stop = |t: u32| Some(t) == cfg.eos_id || cfg.stop_tokens.contains(&t);
        let mut out = Vec::new();
        // Positions after the history whose logits are known; the cache holds
        // their guesses too (all but the last position have one).
        let mut ahead = VecDeque::from([Position { logits, guess: None }]);
        let mut accepted = 0;
        let stop = loop {
            if out.len() >= cfg.max_new_tokens {
                break StopReason::MaxTokens;
            }
            let room = self.cache.capacity() - self.history.len();
            if room == 0 {
                break StopReason::ContextFull;
            }
            let budget = (cfg.max_new_tokens - out.len()).min(room);
            let next = ahead.front().expect("logits of the next position");
            let token = match (guide.as_deref_mut(), &next.guess) {
                (None, Some((guess, Some(q)))) => sampler.verify(&next.logits, &self.history, *guess, q),
                (None, _) => sampler.sample(&next.logits, &self.history),
                (Some(g), _) => match g.choose(&mut sampler, &next.logits, &self.history, budget, is_stop) {
                    Some(t) => t,
                    None => break StopReason::StopToken,
                },
            };
            let kept = next.guess.as_ref().is_some_and(|(guess, _)| *guess == token);
            out.push(token);
            stats.accepted_tokens += kept as usize;
            if is_stop(token) {
                break StopReason::StopToken;
            }
            let keep_going = on_token(token);
            if kept {
                // Already in the cache, and so are the logits after it.
                self.history.push(token);
                ahead.pop_front();
                accepted += 1;
            } else {
                // Every emitted token is fed back, so the next call continues from it.
                let guesses = if keep_going { budget - 1 } else { 0 };
                ahead = self.advance(token, guesses, accepted, guide.as_deref(), is_stop, &mut stats)?;
                accepted = 0;
            }
            if !keep_going {
                break StopReason::Callback;
            }
        };
        // Guesses past the end leave the cache.
        self.cache.truncate(self.history.len());
        self.cache.commit();
        self.last_logits = ahead.pop_front().map(|p| p.logits);
        stats.generated_tokens = out.len();
        stats.decode_secs = t1.elapsed().as_secs_f64();
        Ok(Generation { tokens: out, stop, stats })
    }

    /// Feed `token` with up to `max_guesses` guesses of the following tokens
    /// in one pass (after dropping the rejected guesses of the previous one,
    /// of which `accepted` were kept), returning the positions after it.
    fn advance(
        &mut self,
        token: u32,
        max_guesses: usize,
        accepted: usize,
        guide: Option<&Guide<'_>>,
        is_stop: impl Fn(u32) -> bool,
        stats: &mut GenerationStats,
    ) -> Result<VecDeque<Position>> {
        self.cache.truncate(self.history.len());
        stats.decode_passes += 1;
        let draft = match &mut self.speculator {
            Some(s) if max_guesses > 0 => {
                let mut context = self.history.clone();
                context.push(token);
                let t0 = Instant::now();
                let mut draft = s.propose(&context, max_guesses, accepted, guide, max_guesses, &is_stop)?;
                stats.draft_secs += t0.elapsed().as_secs_f64();
                // Guesses must be tokens of this model.
                let vocab = self.model.config().vocab_size as u32;
                draft.tokens.truncate(draft.tokens.iter().position(|&t| t >= vocab).unwrap_or(draft.tokens.len()));
                draft
            }
            _ => Draft::default(),
        };
        if draft.tokens.is_empty() {
            return Ok(VecDeque::from([Position { logits: self.feed(&[token])?, guess: None }]));
        }
        stats.draft_tokens += draft.tokens.len();
        let tokens: Vec<u32> = std::iter::once(token).chain(draft.tokens.iter().copied()).collect();
        self.cache.speculate();
        let rows = self.run(&tokens, tokens.len())?;
        self.history.push(token);
        let mut dists = draft.dists.map(Vec::into_iter);
        let guesses = draft.tokens.into_iter().map(|t| Some((t, dists.as_mut().and_then(Iterator::next))));
        Ok(rows.into_iter().zip(guesses.chain([None])).map(|(logits, guess)| Position { logits, guess }).collect())
    }
}

/// Constrained sampling: every token must satisfy `constraint`, which
/// reads the tokens' bytes as spelled by `tokenizer`.
///
/// End-of-turn tokens are allowed only where the constraint may end, tokens
/// without text never. Near the end of the token budget (`max_new_tokens`
/// or the context) only tokens after which the constraint's
/// [`Constraint::completion`] still fits are allowed, and once it barely
/// fits it is written out, so that e.g. JSON output is always closed.
pub struct Guide<'a> {
    pub constraint: &'a mut dyn Constraint,
    pub tokenizer: &'a dyn Tokenizer,
}

/// Remaining-token budget below which a [`Guide`] checks whether it must close the output.
const CLOSE_CHECK_BUDGET: usize = 256;

impl Guide<'_> {
    /// Choose the next token (and advance the constraint past it).
    fn choose(
        &mut self,
        sampler: &mut Sampler,
        logits: &[f32],
        history: &[u32],
        budget: usize,
        is_stop: impl Fn(u32) -> bool,
    ) -> Option<u32> {
        // Near the end, every token must leave room to complete the output
        // (counting a byte per token, which is never too few).
        let tight = budget <= CLOSE_CHECK_BUDGET;
        let token = match self.closing_token(budget) {
            Some(t) => t,
            None => {
                let (constraint, tokenizer) = (&*self.constraint, self.tokenizer);
                sampler.sample_where(logits, history, |t| {
                    if is_stop(t) {
                        return constraint.can_end();
                    }
                    let bytes = tokenizer.decode_bytes(&[t]);
                    !bytes.is_empty()
                        && constraint.allows(&bytes)
                        && (!tight || constraint.completion_after(&bytes).is_some_and(|c| c.len() + 2 <= budget))
                })?
            }
        };
        if !is_stop(token) {
            self.constraint.advance(&self.tokenizer.decode_bytes(&[token]));
        }
        Some(token)
    }

    /// The first token of the completion when only it (and an end-of-turn
    /// token) still fit in `budget`.
    fn closing_token(&self, budget: usize) -> Option<u32> {
        if budget > CLOSE_CHECK_BUDGET {
            return None;
        }
        let completion = self.constraint.completion().filter(|c| !c.is_empty() && budget <= c.len() + 1)?;
        let first = *self.tokenizer.encode(std::str::from_utf8(&completion).ok()?).first()?;
        self.constraint.allows(&self.tokenizer.decode_bytes(&[first])).then_some(first)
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
    fn prefix_reuse_matches_fresh_generation() {
        let m = model();
        let cfg = GenerationConfig { max_new_tokens: 4, sampling: SamplingConfig::greedy(), ..Default::default() };
        let fresh = |prompt: &[u32]| Generator::with_cache(&m, 64, DType::F32).unwrap().generate(prompt, &cfg, |_| true).unwrap().tokens;
        let mut g = Generator::with_cache(&m, 64, DType::F32).unwrap();
        let first = g.generate(&[3, 1, 4, 1, 5], &cfg, |_| true).unwrap();

        // The next request resends the conversation plus a new turn,
        // a diverging edit, and a prompt fully contained in the history.
        let mut resent = vec![3, 1, 4, 1, 5];
        resent.extend(&first.tokens);
        resent.extend([9, 2, 6]);
        let cases: [(&[u32], usize); 3] = [(&resent, 9), (&[3, 1, 7, 7], 2), (&[3, 1], 1)];
        for (prompt, reused) in cases {
            let n = g.resume_from(prompt);
            assert_eq!(n, reused, "prompt {prompt:?}");
            assert_eq!(g.history(), &prompt[..n]);
            let tokens = g.generate(&prompt[n..], &cfg, |_| true).unwrap().tokens;
            assert_eq!(tokens, fresh(prompt), "prompt {prompt:?}");
        }
        assert_eq!(g.resume_from(&[]), 0);
        assert!(g.history().is_empty());
    }

    #[test]
    fn hybrid_models_resume_before_the_last_turn_marker() {
        crate::rng::manual_seed(9);
        let m = Transformer::new(crate::testing::tiny_hybrid_config(20, 64)).unwrap();
        let marker = 19;
        let greedy = GenerationConfig { max_new_tokens: 3, sampling: SamplingConfig::greedy(), ..Default::default() };
        let marked = GenerationConfig { checkpoint_before: Some(marker), ..greedy.clone() };
        let fresh = |prompt: &[u32]| Generator::with_cache(&m, 64, DType::F32).unwrap().generate(prompt, &greedy, |_| true).unwrap().tokens;
        // The first request ends with the reply header `marker, 4, 8`; the
        // resent conversation renders that header differently. Without the
        // marker the checkpoint sits before the last prompt token.
        let first = [3, 1, marker, 2, 6, marker, 4, 8];
        let resent = [3, 1, marker, 2, 6, marker, 4, 5, 7, marker, 4, 8];
        for (cfg, reused) in [(&marked, 5), (&greedy, 7)] {
            let mut g = Generator::with_cache(&m, 64, DType::F32).unwrap();
            g.generate(&first, cfg, |_| true).unwrap();
            assert_eq!(g.resume_from(&first), if cfg.checkpoint_before.is_some() { 5 } else { first.len() - 1 }, "identical resend");
            let mut g = Generator::with_cache(&m, 64, DType::F32).unwrap();
            g.generate(&first, cfg, |_| true).unwrap();
            assert_eq!(g.resume_from(&resent), reused);
            assert_eq!(g.generate(&resent[reused..], cfg, |_| true).unwrap().tokens, fresh(&resent));
        }
    }

    #[test]
    fn hybrid_models_resume_from_every_kept_turn_boundary() {
        crate::rng::manual_seed(10);
        let m = Transformer::new(crate::testing::tiny_hybrid_config(20, 128)).unwrap();
        let marker = 19;
        let cfg = GenerationConfig {
            max_new_tokens: 3,
            sampling: SamplingConfig::greedy(),
            checkpoint_before: Some(marker),
            ..Default::default()
        };
        let fresh = |prompt: &[u32]| Generator::with_cache(&m, 128, DType::F32).unwrap().generate(prompt, &cfg, |_| true).unwrap().tokens;
        // A system turn and six more, the last the reply header.
        let turn = |t: u32| [marker, t, t + 1, t + 2, t + 3];
        let prompt: Vec<u32> = (0..7).flat_map(|t| turn(1 + 2 * t)).collect();
        let boundary = |t: usize| 5 * t;
        let mut g = Generator::with_cache(&m, 128, DType::F32).unwrap();
        g.generate(&prompt, &cfg, |_| true).unwrap();
        // The first turn boundary (the end of the system turn) and the last three.
        assert_eq!(g.cache.checkpoints().collect::<Vec<_>>(), [boundary(1), boundary(4), boundary(5), boundary(6)]);
        // An edit inside a turn resumes from the latest kept boundary before it.
        for (edit, reused) in [(boundary(5) + 2, boundary(5)), (boundary(4) + 1, boundary(4)), (boundary(3) + 3, boundary(1)), (2, 0)] {
            let mut edited = prompt.clone();
            edited[edit] = 0;
            let mut g = Generator::with_cache(&m, 128, DType::F32).unwrap();
            g.generate(&prompt, &cfg, |_| true).unwrap();
            assert_eq!(g.resume_from(&edited), reused, "edit at {edit}");
            assert_eq!(g.generate(&edited[reused..], &cfg, |_| true).unwrap().tokens, fresh(&edited), "edit at {edit}");
        }
        // A cap of one keeps the latest boundary only.
        let mut g = Generator::with_checkpoints(&m, 128, DType::F32, 1).unwrap();
        g.generate(&prompt, &cfg, |_| true).unwrap();
        assert_eq!(g.cache.checkpoints().collect::<Vec<_>>(), [boundary(6)]);
    }

    #[test]
    fn the_memory_check_counts_the_checkpoints_kept() {
        let m = Transformer::new(crate::testing::tiny_hybrid_config(20, 64)).unwrap();
        for n in [1, 4, 16] {
            let g = Generator::with_checkpoints(&m, 64, DType::F32, n).unwrap();
            assert_eq!((g.max_checkpoints(), g.cache_bytes() as u64), (n, m.config().kv_cache_bytes(1, 64, DType::F32, n)));
        }
    }

    #[test]
    fn saved_contexts_restore_the_same_state() {
        for hybrid in [false, true] {
            crate::rng::manual_seed(11);
            let config = if hybrid { crate::testing::tiny_hybrid_config(20, 64) } else { TransformerConfig::new(20, 16, 2, 2, 1, 64) };
            let m = Transformer::new(config).unwrap();
            let cfg = GenerationConfig {
                max_new_tokens: 4,
                sampling: SamplingConfig::greedy(),
                checkpoint_before: Some(19),
                ..Default::default()
            };
            let first = [19, 3, 1, 4, 19, 1, 5, 9, 19, 2];
            let mut a = Generator::with_cache(&m, 64, DType::F32).unwrap();
            a.generate(&first, &cfg, |_| true).unwrap();
            let saved = a.save_context();
            // Up to the reply header, where the checkpoints end.
            assert_eq!(saved.tokens(), &first[..8]);
            // The resent conversation renders the reply turn differently.
            let mut next = first[..8].to_vec();
            next.extend([7, 19, 6, 19, 2]);
            let mut b = Generator::with_cache(&m, 64, DType::F32).unwrap();
            assert_eq!(b.load_context(&saved, &next, &[]).unwrap(), 8);
            assert_eq!((a.resume_from(&next), b.resume_from(&next)), (8, 8));
            let logits = a.feed(&next[8..]).unwrap();
            assert_eq!(logits, b.feed(&next[8..]).unwrap(), "hybrid {hybrid}");
            // As into a cache keeping a single checkpoint, the one resumed from.
            let mut c = Generator::with_checkpoints(&m, 64, DType::F32, 1).unwrap();
            assert_eq!(c.load_context(&saved, &next, &[]).unwrap(), 8);
            assert_eq!(c.cache.checkpoints().collect::<Vec<_>>(), [8]);
            assert_eq!(c.feed(&next[8..]).unwrap(), logits, "hybrid {hybrid}");
            // A cache of another shape refuses the context and keeps its own.
            let mut other = Generator::with_cache(&m, 64, DType::F16).unwrap();
            other.feed(&[1, 2, 3]).unwrap();
            assert!(other.load_context(&saved, &next, &[]).is_err());
            assert_eq!(other.history(), [1, 2, 3]);
        }
    }

    #[test]
    fn text_generation_stops_when_callback_declines() {
        let m = model();
        let tok = crate::tokenizer::CharTokenizer::from_text("abcdefghijklmnopqr");
        let cfg = GenerationConfig { max_new_tokens: 10, sampling: SamplingConfig::greedy(), ..Default::default() };
        let mut g = Generator::new(&m, 64).unwrap();
        let mut calls = 0;
        let out = g
            .generate_text_while(&tok, &[3, 4], &cfg, &[], |_| {
                calls += 1;
                false
            })
            .unwrap();
        assert_eq!((calls, out.generation.stop, out.generation.tokens.len()), (1, StopReason::Callback, 1));

        // Text held back for a stop string that never completed is streamed at the end.
        g.reset();
        let mut streamed = String::new();
        let stops = ["never seen in the output".to_string()];
        let out = g.generate_text(&tok, &[3, 4], &cfg, &stops, |piece| streamed.push_str(piece)).unwrap();
        assert_eq!(out.generation.stop, StopReason::MaxTokens);
        assert_eq!(streamed, out.text);
        assert_eq!(streamed.chars().count(), 10);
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
