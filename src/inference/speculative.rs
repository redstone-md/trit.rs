//! Speculative decoding: cheap guesses of the next tokens, checked by one
//! forward pass of the model over all of them.
//!
//! Decoding one token at a time reads every weight of the model per token,
//! so a large model on a small board is bound by memory bandwidth. A pass
//! over a few tokens reads the weights once, so every guess the model agrees
//! with is a token for little more than the price of one. Guesses come from
//! * prompt lookup: the continuation of the latest earlier occurrence of the
//!   context's last n-gram (no model; code editing, quoting and structured
//!   replies re-emit long spans of the prompt);
//! * a draft model: a small model with the same tokenizer decoding ahead of
//!   the target, greedily (or sampling, when the target samples freely);
//! * or instead the target's own multi-token prediction head
//!   ([`MtpDrafter`]), which guesses from the target's hidden states.
//!
//! Lookup is tried first; the draft model or head guesses where it finds
//! nothing (next to a draft model, lookup matches long n-grams only by
//! default, see [`SpeculationConfig::default_lookup_ngram`]).
//!
//! Verification ([`super::Generator`]) keeps the output distribution of
//! plain decoding: at each guessed position the target's token is chosen as
//! without speculation (sampler, repetition penalty over the history up to
//! that position, [`super::Guide`] constraint) and the guess is kept if it
//! is that token. This is speculative sampling for deterministic guesses
//! (`q` one-hot: keep `x` with probability `p(x)`, else draw from `p`
//! without `x`); guesses sampled from a draft distribution `q` are checked
//! with [`Sampler::verify`] (keep with probability `min(1, p(x)/q(x))`,
//! else draw from `normalize(max(0, p − q))`). Greedy output is the
//! plain greedy output, token for token.
//!
//! Rejected guesses are cut from the caches; recurrent (Gated DeltaNet)
//! layers return exactly through [`crate::models::KvCache::speculate`].

use super::mtp::MtpDrafter;
use super::{Generator, Guide, PREFILL_CHUNK};
use crate::inference::sampler::{Distribution, Sampler, SamplingConfig};
use crate::tensor::Tensor;
use crate::tokenizer::Tokenizer;
use crate::{bail, Result};

/// Longest n-gram prompt lookup tries to match.
const LOOKUP_MAX_NGRAM: usize = 8;

/// Speculative decoding settings.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeculationConfig {
    /// Most tokens guessed per verification pass.
    pub max_draft: usize,
    /// Prompt lookup over n-grams of at least this many tokens (`None`: off).
    pub lookup: Option<usize>,
    /// Guess fewer tokens after rejections and more after full acceptance
    /// (else always up to `max_draft`).
    pub adaptive: bool,
}

impl SpeculationConfig {
    /// Default number of guessed tokens per pass.
    pub const DEFAULT_MAX_DRAFT: usize = 5;
    /// Default shortest n-gram of prompt lookup.
    pub const DEFAULT_LOOKUP_NGRAM: usize = 2;
    /// Default shortest n-gram of prompt lookup next to a draft model: a
    /// short match (`of the`, code punctuation) guesses worse than the
    /// draft model would in its place, a long one (a span of the prompt
    /// being rewritten) as well and for free.
    pub const DEFAULT_LOOKUP_NGRAM_WITH_DRAFT: usize = LOOKUP_MAX_NGRAM;

    /// Default shortest n-gram of prompt lookup next to `drafter`. The
    /// target's prediction head gains from short matches too (Bonsai-2.5-27B:
    /// more guesses accepted with 2-grams than with 8-grams, on code edits
    /// and on new code), so only a draft model raises it.
    pub fn default_lookup_ngram(drafter: Option<&Drafter<'_>>) -> usize {
        match drafter {
            Some(Drafter::Model(_)) => Self::DEFAULT_LOOKUP_NGRAM_WITH_DRAFT,
            _ => Self::DEFAULT_LOOKUP_NGRAM,
        }
    }
}

impl Default for SpeculationConfig {
    fn default() -> Self {
        Self { max_draft: Self::DEFAULT_MAX_DRAFT, lookup: None, adaptive: true }
    }
}

/// Fail unless `draft` spells every token like `target` (a draft model must
/// share the target's tokenizer). Tokens added past the end of one of them
/// (e.g. the audio tokens of Bonsai 2.5, absent from Bonsai 2) are allowed:
/// a guess is only ever kept where it is the target's own token.
pub fn check_same_vocabulary(target: &dyn Tokenizer, draft: &dyn Tokenizer) -> Result<()> {
    let n = target.vocab_size().min(draft.vocab_size());
    if let Some(id) = (0..n as u32).find(|&id| target.decode_bytes(&[id]) != draft.decode_bytes(&[id])) {
        bail!(Config, "the draft tokenizer spells token {id} differently");
    }
    if draft.eos_id() != target.eos_id() {
        bail!(Config, "the draft tokenizer has another end-of-text token");
    }
    Ok(())
}

/// Where guesses came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    Lookup,
    /// The [`Drafter`].
    Model,
}

/// Model guessing tokens for a [`Speculator`].
pub enum Drafter<'m> {
    /// A generator over a small model with the target's tokenizer (see
    /// [`check_same_vocabulary`]) and room for the target's context, decoding ahead.
    Model(Generator<'m>),
    /// The target's multi-token prediction head.
    Mtp(MtpDrafter<'m>),
}

impl Drafter<'_> {
    fn cache_bytes(&self) -> usize {
        match self {
            Self::Model(d) => d.cache_bytes(),
            Self::Mtp(m) => m.cache_bytes(),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Model(d) => d.reset(),
            Self::Mtp(m) => m.reset(),
        }
    }

    /// Process the prompt `history` as far as it can ahead of guessing.
    fn prefill(&mut self, history: &[u32], marker: Option<u32>) -> Result<()> {
        match self {
            // A draft model whose context is shorter than the target's
            // guesses only while the context fits it.
            Self::Model(d) if history.len() <= d.context_capacity() => {
                let keep = d.resume_from(history);
                d.feed_prompt(&history[keep..], marker).map(drop)
            }
            Self::Model(_) => Ok(()),
            Self::Mtp(m) => m.prefill(history),
        }
    }

    /// Logits for the token after `context` and how many of `n` guesses
    /// fit, or `None` where this drafter cannot guess.
    fn start(&mut self, context: &[u32], n: usize) -> Result<Option<(Vec<f32>, usize)>> {
        match self {
            Self::Model(d) => {
                // The context and all guesses but the last go through the draft's cache.
                let n = n.min((d.context_capacity() + 1).saturating_sub(context.len()));
                if n == 0 {
                    return Ok(None);
                }
                let keep = d.resume_from(context);
                let logits = d.feed(&context[keep..])?;
                // The guesses leave the draft's cache again where the target rejects them.
                d.cache.speculate();
                Ok(Some((logits, n)))
            }
            Self::Mtp(m) => Ok(m.start(context)?.map(|logits| (logits, n))),
        }
    }

    /// Logits for the token after the guess `token`.
    fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        match self {
            Self::Model(d) => Ok(d.extend(&[token], 1)?.pop().expect("logits of the last position")),
            Self::Mtp(m) => m.step(token),
        }
    }
}

/// Guessed tokens of one round.
#[derive(Debug, Default)]
pub(super) struct Draft {
    pub tokens: Vec<u32>,
    /// Distribution each token was drawn from; `None` when chosen deterministically.
    pub dists: Option<Vec<Distribution>>,
    source: Option<Source>,
}

/// Number of tokens to guess, following the acceptance of earlier rounds:
/// one more after a fully accepted round, one past the accepted tokens after
/// a rejection.
#[derive(Debug, Clone, Copy)]
struct DraftLength {
    current: usize,
    max: usize,
}

impl DraftLength {
    fn new(max: usize) -> Self {
        Self { current: max, max }
    }

    fn update(&mut self, proposed: usize, accepted: usize) {
        self.current = if accepted >= proposed { self.current + 1 } else { accepted + 1 }.clamp(1, self.max);
    }
}

/// Source of guesses of a [`Generator`] (see the module documentation).
pub struct Speculator<'m> {
    cfg: SpeculationConfig,
    /// Kept in step with the target's context.
    drafter: Option<Drafter<'m>>,
    /// Picks the drafter's guesses (see [`Speculator::prefill`]).
    sampler: Sampler,
    lookup_len: DraftLength,
    model_len: DraftLength,
    /// Source and length of the guesses being verified.
    pending: Option<(Source, usize)>,
}

impl<'m> Speculator<'m> {
    /// Guess with prompt lookup (if `cfg.lookup`) and with `drafter`.
    pub fn new(cfg: SpeculationConfig, drafter: Option<Drafter<'m>>) -> Result<Self> {
        if cfg.max_draft == 0 {
            bail!(Config, "speculative decoding needs at least one draft token per pass");
        }
        // A pass returns the logits of its last chunk only.
        if cfg.max_draft >= PREFILL_CHUNK {
            bail!(Config, "at most {} draft tokens per pass, not {}", PREFILL_CHUNK - 1, cfg.max_draft);
        }
        if cfg.lookup == Some(0) {
            bail!(Config, "prompt lookup needs n-grams of at least one token");
        }
        if cfg.lookup.is_none() && drafter.is_none() {
            bail!(Config, "speculative decoding needs a draft model, a prediction head or prompt lookup");
        }
        let len = DraftLength::new(cfg.max_draft);
        Ok(Self { cfg, drafter, sampler: Sampler::new(SamplingConfig::greedy()), lookup_len: len, model_len: len, pending: None })
    }

    pub fn config(&self) -> &SpeculationConfig {
        &self.cfg
    }

    pub fn drafter(&self) -> Option<&Drafter<'m>> {
        self.drafter.as_ref()
    }

    /// The generator over the draft model, if any.
    pub(super) fn draft(&self) -> Option<&Generator<'m>> {
        match &self.drafter {
            Some(Drafter::Model(d)) => Some(d),
            _ => None,
        }
    }

    pub(super) fn draft_mut(&mut self) -> Option<&mut Generator<'m>> {
        match &mut self.drafter {
            Some(Drafter::Model(d)) => Some(d),
            _ => None,
        }
    }

    /// Bytes of the drafter's cache.
    pub fn cache_bytes(&self) -> usize {
        self.drafter.as_ref().map_or(0, Drafter::cache_bytes)
    }

    pub(super) fn reset(&mut self) {
        if let Some(d) = &mut self.drafter {
            d.reset();
        }
        self.pending = None;
    }

    /// Take the target's final hidden states `hidden` (`[1, T, H]`) of the
    /// last `T` tokens of `prefix` followed by `fed` (no-op unless guessing
    /// with the target's prediction head).
    pub(super) fn observe(&mut self, prefix: &[u32], fed: &[u32], hidden: &Tensor) -> Result<()> {
        match &mut self.drafter {
            Some(Drafter::Mtp(m)) => m.observe(prefix, fed, hidden),
            _ => Ok(()),
        }
    }

    /// The target's context is cut back to `len` tokens, after which its
    /// hidden states may change although the tokens do not (no-op unless
    /// guessing with the target's prediction head).
    pub(super) fn forget_from(&mut self, len: usize) {
        if let Some(Drafter::Mtp(m)) = &mut self.drafter {
            m.forget_from(len);
        }
    }

    /// Start a generation over `history` (the prompt processed by the
    /// target): the drafter processes what it has not seen, a draft model
    /// keeping a checkpoint like the target's (`marker`, see
    /// [`super::GenerationConfig::checkpoint_before`]). Unguided guesses are
    /// drawn with the target's `sampling` (greedy when it is greedy).
    pub(super) fn prefill(&mut self, history: &[u32], marker: Option<u32>, sampling: &SamplingConfig) -> Result<()> {
        // A different stream than the target's, reproducible with its seed.
        self.sampler = Sampler::new(SamplingConfig { seed: sampling.seed.map(|s| s ^ 0x9e37_79b9_7f4a_7c15), ..sampling.clone() });
        self.pending = None;
        match &mut self.drafter {
            Some(d) => d.prefill(history, marker),
            None => Ok(()),
        }
    }

    /// Up to `n` guesses of the tokens after `context`. Under `guide`, only
    /// tokens its constraint accepts in turn (`budget`: the target's token
    /// budget at the first guess). `accepted`: how many guesses of the
    /// previous round the target kept.
    pub(super) fn propose(
        &mut self,
        context: &[u32],
        n: usize,
        accepted: usize,
        guide: Option<&Guide<'_>>,
        budget: usize,
        is_stop: impl Fn(u32) -> bool,
    ) -> Result<Draft> {
        if let Some((source, proposed)) = self.pending.take().filter(|_| self.cfg.adaptive) {
            match source {
                Source::Lookup => self.lookup_len.update(proposed, accepted),
                Source::Model => self.model_len.update(proposed, accepted),
            }
        }
        let mut draft = Draft::default();
        if let Some(min) = self.cfg.lookup {
            let found = lookup(context, min, n.min(self.lookup_len.current));
            let take = admissible(found, guide, &is_stop);
            draft = Draft { tokens: found[..take].to_vec(), dists: None, source: Some(Source::Lookup) };
        }
        if draft.tokens.is_empty() {
            draft = self.decode_draft(context, n.min(self.model_len.current), guide, budget, &is_stop)?;
        }
        self.pending = draft.source.filter(|_| !draft.tokens.is_empty()).map(|s| (s, draft.tokens.len()));
        Ok(draft)
    }

    /// Up to `n` guesses of the drafter after `context`.
    fn decode_draft(
        &mut self,
        context: &[u32],
        n: usize,
        guide: Option<&Guide<'_>>,
        budget: usize,
        is_stop: &impl Fn(u32) -> bool,
    ) -> Result<Draft> {
        let Some(d) = self.drafter.as_mut() else { return Ok(Draft::default()) };
        let Some((mut logits, n)) = d.start(context, n)? else { return Ok(Draft::default()) };
        let mut fork = guide.and_then(|g| Some((g.constraint.fork()?, g.tokenizer)));
        let stochastic = fork.is_none() && self.sampler.config().temperature > 0.0;
        let mut greedy = Sampler::new(SamplingConfig { temperature: 0.0, ..self.sampler.config().clone() });
        // The context at each guess, for the repetition penalty.
        let mut seen = context.to_vec();
        let (mut tokens, mut dists) = (Vec::new(), Vec::new());
        for i in 0..n {
            let token = match &mut fork {
                Some((constraint, tokenizer)) => {
                    let mut g = Guide { constraint: constraint.as_mut(), tokenizer: *tokenizer };
                    match g.choose(&mut greedy, &logits, &seen, budget.saturating_sub(i).max(1), is_stop) {
                        Some(t) => t,
                        None => break,
                    }
                }
                None if stochastic => {
                    let (t, q) = self.sampler.sample_draft(&logits, &seen);
                    dists.push(q);
                    t
                }
                None => greedy.sample(&logits, &seen),
            };
            tokens.push(token);
            seen.push(token);
            if is_stop(token) || i + 1 == n {
                break;
            }
            logits = d.step(token)?;
        }
        Ok(Draft { tokens, dists: stochastic.then_some(dists), source: Some(Source::Model) })
    }
}

/// The continuation (at most `n` tokens) of the latest earlier occurrence of
/// the longest suffix of `context` that has one, trying suffixes of
/// [`LOOKUP_MAX_NGRAM`] (or `min`, if longer) down to `min` tokens.
fn lookup(context: &[u32], min: usize, n: usize) -> &[u32] {
    let len = context.len();
    for size in (min..=LOOKUP_MAX_NGRAM.max(min).min(len.saturating_sub(1))).rev() {
        let suffix = &context[len - size..];
        // Every earlier occurrence is followed by at least one token.
        if let Some(start) = (0..len - size).rev().find(|&i| &context[i..i + size] == suffix) {
            return &context[start + size..(start + size + n).min(len)];
        }
    }
    &[]
}

/// How many leading `tokens` can be guessed: up to the first end-of-turn
/// token (included where the constraint of `guide` may end), and under
/// `guide` only tokens its constraint accepts in turn.
fn admissible(tokens: &[u32], guide: Option<&Guide<'_>>, is_stop: &impl Fn(u32) -> bool) -> usize {
    let mut constraint = guide.and_then(|g| Some((g.constraint.fork()?, g.tokenizer)));
    for (i, &t) in tokens.iter().enumerate() {
        if is_stop(t) {
            return i + constraint.as_ref().is_none_or(|(c, _)| c.can_end()) as usize;
        }
        if let Some((c, tokenizer)) = &mut constraint {
            let bytes = tokenizer.decode_bytes(&[t]);
            if bytes.is_empty() || !c.allows(&bytes) {
                return i;
            }
            c.advance(&bytes);
        }
    }
    tokens.len()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::data::Tokens;
    use crate::dtype::DType;
    use crate::inference::{GenerationConfig, JsonMachine, Schema, StopReason};
    use crate::models::{LayerAttention, LinearAttentionConfig, Transformer, TransformerConfig};
    use crate::tokenizer::CharTokenizer;

    const CONTEXT: usize = 96;

    /// Every test model has a multi-token prediction head.
    fn attention_config(vocab: usize) -> TransformerConfig {
        TransformerConfig { mtp_layers: 1, ..TransformerConfig::new(vocab, 16, 2, 2, 1, 128) }
    }

    /// Qwen3.5-like: Gated DeltaNet layers around a gated full-attention layer.
    fn hybrid_config(vocab: usize) -> TransformerConfig {
        let mut c = TransformerConfig::new(vocab, 32, 3, 4, 2, 128);
        c.head_dim = 8;
        c.layer_types = vec![LayerAttention::Linear, LayerAttention::Full, LayerAttention::Linear];
        c.linear_attention = Some(LinearAttentionConfig { key_heads: 2, value_heads: 4, key_dim: 8, value_dim: 6, conv_kernel: 4 });
        (c.attn_output_gate, c.qk_norm, c.mtp_layers) = (true, true, 1);
        c
    }

    fn model(cfg: TransformerConfig, seed: u64) -> Transformer {
        crate::rng::manual_seed(seed);
        Transformer::new(cfg).unwrap()
    }

    fn plain(m: &Transformer) -> Generator<'_> {
        Generator::with_cache(m, CONTEXT, DType::F32).unwrap()
    }

    /// Model guessing for a test generator over `target`.
    #[derive(Clone, Copy)]
    enum Guesser<'m> {
        Draft(&'m Transformer),
        /// The target's prediction head.
        Mtp,
    }

    impl<'m> Guesser<'m> {
        fn drafter(self, target: &'m Transformer, context: usize) -> Drafter<'m> {
            match self {
                Self::Draft(m) => Drafter::Model(Generator::with_cache(m, context, DType::F32).unwrap()),
                Self::Mtp => Drafter::Mtp(MtpDrafter::new(target, context, DType::F32).unwrap()),
            }
        }
    }

    /// Generator over `m` with a context of `context` guessing with `guesser` and/or prompt lookup.
    fn speculative_with<'m>(m: &'m Transformer, context: usize, guesser: Option<Guesser<'m>>, spec: SpeculationConfig) -> Generator<'m> {
        let mut g = Generator::with_cache(m, context, DType::F32).unwrap();
        g.set_speculator(Some(Speculator::new(spec, guesser.map(|d| d.drafter(m, context))).unwrap())).unwrap();
        g
    }

    /// Generator over `m` guessing up to 4 tokens with `guesser` and/or prompt lookup.
    fn speculative<'m>(m: &'m Transformer, guesser: Option<Guesser<'m>>, lookup: Option<usize>, adaptive: bool) -> Generator<'m> {
        speculative_with(m, CONTEXT, guesser, SpeculationConfig { max_draft: 4, lookup, adaptive })
    }

    #[test]
    fn only_a_draft_model_lengthens_lookup_ngrams() {
        let (target, draft) = (model(attention_config(13), 1), model(attention_config(13), 2));
        let ngram = |g: Option<Guesser>| SpeculationConfig::default_lookup_ngram(g.map(|g| g.drafter(&target, CONTEXT)).as_ref());
        assert_eq!(ngram(Some(Guesser::Draft(&draft))), SpeculationConfig::DEFAULT_LOOKUP_NGRAM_WITH_DRAFT);
        assert_eq!(ngram(Some(Guesser::Mtp)), SpeculationConfig::DEFAULT_LOOKUP_NGRAM);
        assert_eq!(ngram(None), SpeculationConfig::DEFAULT_LOOKUP_NGRAM);
    }

    fn prompt(seed: u32, vocab: u32) -> Vec<u32> {
        // Repeated pieces give prompt lookup something to find.
        let piece: Vec<u32> = (0..3 + seed % 4).map(|i| (seed * 7 + i * 5) % vocab).collect();
        piece.iter().chain(&[seed % vocab]).chain(&piece).copied().collect()
    }

    fn greedy(max_new_tokens: usize) -> GenerationConfig {
        // The penalty depends on the history at every guessed position.
        let sampling = SamplingConfig { repetition_penalty: 1.3, ..SamplingConfig::greedy() };
        GenerationConfig { max_new_tokens, sampling, ..Default::default() }
    }

    #[test]
    fn speculative_greedy_matches_plain_greedy() {
        for (kind, cfg) in [("attention", attention_config as fn(usize) -> TransformerConfig), ("hybrid", hybrid_config)] {
            let target = model(cfg(13), 1);
            let other = model(cfg(13), 2);
            for seed in 0..6 {
                let (first, second) = (prompt(seed, 13), prompt(seed + 3, 13));
                let mut reference = plain(&target);
                let expected = [
                    reference.generate(&first, &greedy(20), |_| true).unwrap(),
                    reference.generate(&second, &greedy(12), |_| true).unwrap(),
                ];
                for (name, guesser, lookup) in [
                    ("same draft", Some(Guesser::Draft(&target)), None),
                    ("other draft", Some(Guesser::Draft(&other)), None),
                    ("lookup", None, Some(1)),
                    ("both", Some(Guesser::Draft(&other)), Some(2)),
                    ("head", Some(Guesser::Mtp), None),
                    ("head and lookup", Some(Guesser::Mtp), Some(2)),
                ] {
                    for adaptive in [true, false] {
                        let mut g = speculative(&target, guesser, lookup, adaptive);
                        // A second turn continues the context (and the drafter's).
                        let got = [g.generate(&first, &greedy(20), |_| true).unwrap(), g.generate(&second, &greedy(12), |_| true).unwrap()];
                        for (got, want) in got.iter().zip(&expected) {
                            assert_eq!((&got.tokens, got.stop), (&want.tokens, want.stop), "{kind}, {name}, prompt {seed}");
                            assert!(got.stats.decode_passes <= want.stats.decode_passes);
                        }
                        assert_eq!(g.history(), reference.history(), "{kind}, {name}, prompt {seed}");
                        let stats = &got[0].stats;
                        assert!(stats.draft_tokens > 0, "{kind}, {name}: no guesses");
                        if name == "same draft" {
                            assert_eq!(stats.accepted_tokens, stats.draft_tokens, "{kind}: a model rejected its own guesses");
                            assert!(stats.decode_passes < got[0].tokens.len(), "{kind}: no pass saved");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn resumed_prompts_match_plain_generation() {
        let target = model(hybrid_config(13), 3);
        let draft = model(hybrid_config(13), 4);
        let cfg = GenerationConfig { checkpoint_before: Some(12), ..greedy(8) };
        for guesser in [Guesser::Draft(&draft), Guesser::Mtp] {
            let mut reference = plain(&target);
            let mut g = speculative(&target, Some(guesser), Some(2), true);
            // Server pattern: each request resends the conversation, partly
            // cached; the last one repeats the one before.
            let mut conversation = prompt(1, 12);
            conversation.push(12);
            for turn in 0..5 {
                let n = reference.resume_from(&conversation);
                let want = reference.generate(&conversation[n..], &cfg, |_| true).unwrap();
                let m = g.resume_from(&conversation);
                assert_eq!(m, n, "turn {turn}");
                let got = g.generate(&conversation[m..], &cfg, |_| true).unwrap();
                assert_eq!(got.tokens, want.tokens, "turn {turn}");
                if turn < 3 {
                    conversation.extend(&want.tokens);
                    conversation.extend([12, turn % 12, 12]);
                }
            }
        }
    }

    #[test]
    fn stops_inside_accepted_runs_cut_like_plain_decoding() {
        let configs = [attention_config as fn(usize) -> TransformerConfig, hybrid_config];
        for (cfg, head) in configs.into_iter().flat_map(|c| [(c, false), (c, true)]) {
            let target = model(cfg(11), 5);
            // The target as its own draft model always guesses right.
            let guesser = if head { Guesser::Mtp } else { Guesser::Draft(&target) };
            let p = prompt(2, 11);
            let free = plain(&target).generate(&p, &greedy(16), |_| true).unwrap().tokens;
            let check = |cfg: &GenerationConfig, context: usize, stop_after: Option<usize>| {
                let run = |g: &mut Generator<'_>| {
                    let mut seen = Vec::new();
                    let out = g
                        .generate(&p, cfg, |t| {
                            seen.push(t);
                            stop_after.is_none_or(|n| seen.len() < n)
                        })
                        .unwrap();
                    // Streamed tokens are the output in order, without a final stop token.
                    assert_eq!(&seen[..], &out.tokens[..seen.len()]);
                    // A full context refuses the next turn either way.
                    let next = g.generate(&[3], &greedy(3), |_| true).map(|n| n.tokens).ok();
                    (out.tokens, out.stop, g.history().to_vec(), next)
                };
                let mut reference = Generator::with_cache(&target, context, DType::F32).unwrap();
                let want = run(&mut reference);
                let spec = SpeculationConfig { max_draft: 6, lookup: Some(1), adaptive: false };
                let mut g = speculative_with(&target, context, Some(guesser), spec);
                assert_eq!(run(&mut g), want, "{cfg:?}, context {context}, stop after {stop_after:?}");
                want.1
            };
            let mut seen = Vec::new();
            for n in [1, 2, 3, 5, 8] {
                seen.push(check(&greedy(n), CONTEXT, None));
                seen.push(check(&GenerationConfig { eos_id: Some(free[n]), ..greedy(16) }, CONTEXT, None));
                seen.push(check(&GenerationConfig { stop_tokens: vec![free[n], free[n + 1]], ..greedy(16) }, CONTEXT, None));
                seen.push(check(&greedy(16), p.len() + n, None));
                seen.push(check(&greedy(16), CONTEXT, Some(n)));
            }
            let all = [StopReason::MaxTokens, StopReason::StopToken, StopReason::ContextFull, StopReason::Callback];
            assert!(all.iter().all(|r| seen.contains(r)), "{seen:?}");
        }
    }

    #[test]
    fn constrained_speculation_matches_plain_constrained_decoding() {
        let tok = CharTokenizer::from_text("{}[]\":,. 0123456789abcdetrufnls");
        let schema = Arc::new(Schema::compile(&serde_json::json!({ "type": "object" })).unwrap());
        for cfg in [attention_config as fn(usize) -> TransformerConfig, hybrid_config] {
            let target = model(cfg(tok.vocab_size()), 7);
            let draft = model(cfg(tok.vocab_size()), 8);
            for seed in 0..4u32 {
                let p = tok.encode(&format!("{{\"a\": {seed}, \"b\": [1, 2]}} {{\"a\": "));
                let gen = GenerationConfig { eos_id: Some(0), ..greedy(30) };
                let run = |g: &mut Generator<'_>| {
                    let mut machine = JsonMachine::new(schema.clone());
                    let out = g.generate_text_guided(&tok, &p, &gen, &[], Some(&mut machine), |_| true).unwrap();
                    (out.text, out.generation.tokens)
                };
                let want = run(&mut plain(&target));
                for (guesser, lookup) in [
                    (Some(Guesser::Draft(&draft)), None),
                    (None, Some(1)),
                    (Some(Guesser::Draft(&target)), Some(3)),
                    (Some(Guesser::Mtp), None),
                ] {
                    let mut g = speculative(&target, guesser, lookup, true);
                    assert_eq!(run(&mut g), want, "prompt {seed}");
                }
            }
        }
    }

    /// Empirical distribution of the second sampled token over `runs` seeds.
    fn second_token_frequencies(
        make: impl Fn() -> Generator<'static>,
        prompt: &[u32],
        sampling: &SamplingConfig,
        runs: u64,
    ) -> (Vec<f64>, f64) {
        let mut counts = vec![0.0; 6];
        let mut accepted = 0;
        let mut drafted = 0;
        for seed in 0..runs {
            let cfg = GenerationConfig {
                max_new_tokens: 2,
                sampling: SamplingConfig { seed: Some(seed), ..sampling.clone() },
                ..Default::default()
            };
            let out = make().generate(prompt, &cfg, |_| true).unwrap();
            counts[out.tokens[1] as usize] += 1.0 / runs as f64;
            (accepted, drafted) = (accepted + out.stats.accepted_tokens, drafted + out.stats.draft_tokens);
        }
        (counts, accepted as f64 / drafted.max(1) as f64)
    }

    #[test]
    fn speculative_sampling_keeps_the_target_distribution() {
        let target: &'static Transformer = Box::leak(Box::new(model(attention_config(6), 9)));
        let draft: &'static Transformer = Box::leak(Box::new(model(attention_config(6), 10)));
        let prompt = [1u32, 4, 1];
        let sampling = SamplingConfig { temperature: 1.5, top_k: 5, repetition_penalty: 1.5, ..SamplingConfig::UNFILTERED };
        // Exact distribution of the second token: Σ p(t1) · p(t2 | t1).
        let sampler = Sampler::new(sampling.clone());
        let next = |seq: &[u32]| {
            let logits = crate::tensor::no_grad(|| target.forward(&Tokens::single(seq), None).to_vec());
            sampler.distribution(&logits[(seq.len() - 1) * 6..], seq)
        };
        let first = next(&prompt);
        let exact: Vec<f64> = (0..6)
            .map(|t2| (0..6u32).map(|t1| first.prob(t1) as f64 * next(&[&prompt[..], &[t1]].concat()).prob(t2) as f64).sum())
            .collect();
        let runs = 3000;
        for (name, lookup, guesser) in
            [("draft model", None, Some(Guesser::Draft(draft))), ("lookup", Some(1), None), ("head", None, Some(Guesser::Mtp))]
        {
            let make = || speculative_with(target, 16, guesser, SpeculationConfig { max_draft: 1, lookup, adaptive: false });
            let (freq, acceptance) = second_token_frequencies(make, &prompt, &sampling, runs);
            let distance: f64 = freq.iter().zip(&exact).map(|(f, e)| (f - e).abs()).sum::<f64>() / 2.0;
            assert!(distance < 0.04, "{name}: total variation {distance}: {freq:?} vs {exact:?}");
            assert!(acceptance > 0.05 && acceptance < 0.95, "{name}: acceptance {acceptance}");
        }
    }

    #[test]
    fn passes_of_up_to_a_chunk_of_guesses() {
        let mut cfg = attention_config(13);
        cfg.max_seq_len = 1024;
        let target = model(cfg, 11);
        let make = |max_draft| {
            let spec = SpeculationConfig { max_draft, lookup: None, adaptive: true };
            Speculator::new(spec, Some(Guesser::Draft(&target).drafter(&target, 1024)))
        };
        assert!(make(PREFILL_CHUNK).is_err());
        let p = prompt(1, 13);
        let want = Generator::with_cache(&target, 1024, DType::F32).unwrap().generate(&p, &greedy(300), |_| true).unwrap();
        let mut g = Generator::with_cache(&target, 1024, DType::F32).unwrap();
        g.set_speculator(Some(make(PREFILL_CHUNK - 1).unwrap())).unwrap();
        let got = g.generate(&p, &greedy(300), |_| true).unwrap();
        assert_eq!(got.tokens, want.tokens);
        // The first round guesses a whole chunk's worth.
        assert!(got.stats.decode_passes <= 3, "{:?}", got.stats);
    }

    #[test]
    fn a_draft_with_a_shorter_context_guesses_while_the_context_fits() {
        for cfg in [attention_config as fn(usize) -> TransformerConfig, hybrid_config] {
            let target = model(cfg(13), 12);
            let mut short = cfg(13);
            short.max_seq_len = 32;
            let draft = model(short, 12);
            let p = prompt(2, 13);
            let want = plain(&target).generate(&p, &greedy(60), |_| true).unwrap();
            for lookup in [None, Some(2)] {
                let spec = SpeculationConfig { max_draft: 4, lookup, adaptive: true };
                let mut g = speculative_with(&target, CONTEXT, Some(Guesser::Draft(&draft)), spec);
                let got = g.generate(&p, &greedy(60), |_| true).unwrap();
                assert_eq!(got.tokens, want.tokens, "{lookup:?}");
                assert!(got.stats.draft_tokens > 0);
                // A later turn starts past the draft's context.
                let next = g.generate(&[3, 4], &greedy(4), |_| true).unwrap();
                assert_eq!(next.tokens.len(), 4);
            }
        }
    }

    #[test]
    fn lookup_continues_the_latest_longest_match() {
        let ctx = [1, 2, 3, 9, 1, 2, 3, 7, 5, 4, 2, 3];
        // `2 3` occurs twice before the end; the latest is followed by `7 5 4`.
        assert_eq!(lookup(&ctx, 2, 3), &[7, 5, 4]);
        assert_eq!(lookup(&ctx, 2, 10), &[7, 5, 4, 2, 3]);
        // `4 2 3` (longer) has no earlier occurrence; a single token does.
        assert_eq!(lookup(&[5, 6, 5], 1, 4), &[6, 5]);
        assert_eq!(lookup(&[5, 6, 5], 2, 4), &[] as &[u32]);
        assert_eq!(lookup(&[5], 1, 4), &[] as &[u32]);
        // The longer n-gram wins over a later shorter match.
        assert_eq!(lookup(&[1, 2, 8, 3, 2, 9, 1, 2], 1, 1), &[8]);
        // N-grams longer than LOOKUP_MAX_NGRAM can be asked for.
        let piece: Vec<u32> = (10..30).collect();
        let ctx: Vec<u32> = [&piece[..], &[1], &piece[..12]].concat();
        assert_eq!(lookup(&ctx, LOOKUP_MAX_NGRAM, 4), &[22, 23, 24, 25]);
        assert_eq!(lookup(&ctx, 12, 4), &[22, 23, 24, 25]);
        assert_eq!(lookup(&ctx, 13, 4), &[] as &[u32]);
    }

    #[test]
    fn draft_length_follows_acceptance() {
        let mut len = DraftLength::new(6);
        len.update(6, 2);
        assert_eq!(len.current, 3);
        len.update(3, 3);
        assert_eq!(len.current, 4);
        len.update(4, 0);
        assert_eq!(len.current, 1);
        (0..10).for_each(|_| len.update(len.current, len.current));
        assert_eq!(len.current, 6);
    }

    #[test]
    fn vocabularies_must_match() {
        let a = CharTokenizer::from_text("abc");
        let b = CharTokenizer::from_text("abd");
        assert!(check_same_vocabulary(&a, &a).is_ok());
        assert!(check_same_vocabulary(&a, &b).is_err());
        // Tokens past the end of either tokenizer are not compared.
        let short = CharTokenizer::from_text("ab");
        assert!(check_same_vocabulary(&a, &short).is_ok());
        assert!(check_same_vocabulary(&short, &a).is_ok());
    }
}
