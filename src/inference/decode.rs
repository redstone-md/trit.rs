//! Token-by-token decoding of a [`Generator`], plain, constrained or speculative.

use std::collections::VecDeque;
use std::time::Instant;

use super::speculative::Draft;
use super::{
    Constraint, Distribution, Generation, GenerationConfig, GenerationStats, Generator, Guide, Sampler, StopReason, TextGeneration,
    TokenLogprob,
};
use crate::tokenizer::{StopText, Tokenizer};
use crate::Result;

/// Logits of a position after the history, and the guessed token fed after
/// it with the distribution it was drawn from (`None`: chosen deterministically).
struct Position {
    logits: Vec<f32>,
    guess: Option<(u32, Option<Distribution>)>,
}

impl Generator<'_> {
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
    /// With a [`Speculator`](super::Speculator), each emitted token is fed together with guesses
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
        let is_stop = |t: u32| cfg.is_stop(t);
        let (mut out, mut logprobs) = (Vec::new(), Vec::new());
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
            if let Some(top) = cfg.logprobs {
                logprobs.push(TokenLogprob::of(&next.logits, token, top));
            }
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
        Ok(Generation { tokens: out, stop, stats, logprobs })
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
