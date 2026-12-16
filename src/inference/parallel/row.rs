//! One sample of a lockstep batch: its sampler, constraint, context and
//! outcome so far.

use super::super::{Constraint, Generation, GenerationConfig, GenerationStats, Guide, Sampler, SamplingConfig, StopReason, TokenLogprob};
use crate::tokenizer::Tokenizer;
use crate::{Result, TritError};

/// What every sample's tokens must satisfy: `constraint`, of which each
/// sample gets a copy ([`Constraint::fork`]), reading tokens as spelled by
/// `tokenizer`.
#[derive(Clone, Copy)]
pub(super) struct GuideTemplate<'g> {
    pub constraint: &'g dyn Constraint,
    pub tokenizer: &'g dyn Tokenizer,
}

impl<'g> GuideTemplate<'g> {
    /// A copy for one sample, starting from the template's state.
    pub fn copy(&self) -> Result<OwnedGuide<'g>> {
        let constraint = self.constraint.fork().ok_or_else(|| TritError::config("the constraint cannot be copied for several samples"))?;
        Ok(OwnedGuide { constraint, tokenizer: self.tokenizer })
    }
}

/// The constraint of one sample.
pub(super) struct OwnedGuide<'g> {
    constraint: Box<dyn Constraint>,
    tokenizer: &'g dyn Tokenizer,
}

impl OwnedGuide<'_> {
    /// The guide to pass to a decoding step.
    pub fn guide(&mut self) -> Guide<'_> {
        Guide { constraint: self.constraint.as_mut(), tokenizer: self.tokenizer }
    }
}

/// One sample being decoded: it draws its tokens exactly as
/// [`Generator::generate_guided`](super::super::Generator::generate_guided)
/// does from the same logits.
pub(super) struct Row<'g> {
    index: usize,
    sampler: Sampler,
    guide: Option<OwnedGuide<'g>>,
    /// The context: history and prompt, then the tokens fed after them.
    history: Vec<u32>,
    /// Logits of the next position.
    logits: Vec<f32>,
    tokens: Vec<u32>,
    logprobs: Vec<TokenLogprob>,
    stop: Option<StopReason>,
    /// Forward passes the row took part in, and its share of the decoding time.
    passes: usize,
    decode_secs: f64,
}

impl<'g> Row<'g> {
    /// Sample `index`, drawn with `sampling`, continuing `history` whose next-position logits are `logits`.
    pub fn new(index: usize, sampling: SamplingConfig, history: Vec<u32>, logits: Vec<f32>, guide: Option<OwnedGuide<'g>>) -> Self {
        let sampler = Sampler::new(sampling);
        Self { index, sampler, guide, history, logits, tokens: Vec::new(), logprobs: Vec::new(), stop: None, passes: 0, decode_secs: 0.0 }
    }

    /// Choose the next token, passing it to `on_token` unless it ends the
    /// sample. Returns it when it must be fed (the sample goes on), `None`
    /// once the sample ended. `capacity` is the context the sample may fill.
    pub fn step(&mut self, cfg: &GenerationConfig, capacity: usize, on_token: &mut impl FnMut(usize, u32) -> bool) -> Option<u32> {
        if let Some(stop) = self.limit(cfg, capacity) {
            return self.end(stop);
        }
        let is_stop = |t: u32| cfg.is_stop(t);
        let budget = (cfg.max_new_tokens - self.tokens.len()).min(capacity - self.history.len());
        let token = match &mut self.guide {
            None => self.sampler.sample(&self.logits, &self.history),
            Some(g) => match g.guide().choose(&mut self.sampler, &self.logits, &self.history, budget, is_stop) {
                Some(t) => t,
                None => return self.end(StopReason::StopToken),
            },
        };
        if let Some(top) = cfg.logprobs {
            self.logprobs.push(TokenLogprob::of(&self.logits, token, top));
        }
        self.tokens.push(token);
        if is_stop(token) {
            return self.end(StopReason::StopToken);
        }
        if !on_token(self.index, token) {
            return self.end(StopReason::Callback);
        }
        self.history.push(token);
        // Decoding would end before the next token: its logits are not needed.
        match self.limit(cfg, capacity) {
            Some(stop) => self.end(stop),
            None => Some(token),
        }
    }

    /// Why decoding ends before the next token, if it does.
    fn limit(&self, cfg: &GenerationConfig, capacity: usize) -> Option<StopReason> {
        if self.tokens.len() >= cfg.max_new_tokens {
            Some(StopReason::MaxTokens)
        } else if self.history.len() >= capacity {
            Some(StopReason::ContextFull)
        } else {
            None
        }
    }

    fn end(&mut self, stop: StopReason) -> Option<u32> {
        self.stop = Some(stop);
        None
    }

    /// Take the logits after the token fed last.
    pub fn fed(&mut self, logits: &[f32]) {
        self.logits.copy_from_slice(logits);
        self.passes += 1;
    }

    /// Add the row's share of an iteration's time.
    pub fn spent(&mut self, secs: f64) {
        self.decode_secs += secs;
    }

    /// The outcome, with the statistics of the prompt's processing (`prefill`).
    pub fn finish(self, prefill: GenerationStats) -> Generation {
        let stats =
            GenerationStats { generated_tokens: self.tokens.len(), decode_secs: self.decode_secs, decode_passes: self.passes, ..prefill };
        Generation { tokens: self.tokens, stop: self.stop.expect("rows are finished once they end"), stats, logprobs: self.logprobs }
    }
}
