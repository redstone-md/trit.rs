//! Token-by-token decoding of a [`Generator`], plain, constrained or speculative.

use std::collections::VecDeque;
use std::time::Instant;

use super::guide::Closing;
use super::speculative::Draft;
use super::{
    Constraint, Distribution, Generation, GenerationConfig, GenerationStats, Generator, Guide, Sampler, SamplingConfig, StopReason,
    TextGeneration, TokenLogprob,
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
        let mut sink = TextSink::new(stops);
        let mut guide = constraint.map(|constraint| Guide { constraint, tokenizer });
        let generation = self.generate_guided(prompt, cfg, guide.as_mut(), |t| sink.push(&tokenizer.decode_bytes(&[t]), &mut on_text))?;
        Ok(TextGeneration { text: sink.finish(&mut on_text), generation })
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
        guide: Option<&mut Guide<'_>>,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<Generation> {
        self.generate_logged(prompt, cfg, guide, |t, _| on_token(t))
    }

    /// [`Generator::generate_guided`] passing `on_token` the log-probabilities
    /// recorded so far with every token (those of the tokens drawn, the new
    /// one included, when asked for; else none).
    pub(super) fn generate_logged(
        &mut self,
        prompt: &[u32],
        cfg: &GenerationConfig,
        mut guide: Option<&mut Guide<'_>>,
        mut on_token: impl FnMut(u32, &[TokenLogprob]) -> bool,
    ) -> Result<Generation> {
        let t0 = Instant::now();
        let logits = self.feed_prompt(prompt, cfg.checkpoint_before)?;
        self.prefill_speculator(cfg)?;
        let mut stats = GenerationStats { prompt_tokens: prompt.len(), prefill_secs: t0.elapsed().as_secs_f64(), ..Default::default() };
        stats.vision_secs = self.vision.take_encode_secs();

        let t1 = Instant::now();
        let is_stop = |t: u32| cfg.is_stop(t);
        let mut decoding = Decoding::new(cfg, cfg.sampling.clone(), self.cache.capacity());
        // Positions after the history whose logits are known; the cache holds
        // their guesses too (all but the last position have one).
        let mut ahead = VecDeque::from([Position { logits, guess: None }]);
        let mut accepted = 0;
        let stop = loop {
            let next = ahead.front().expect("logits of the next position");
            let step = decoding.step(&next.logits, &self.history, guide.as_deref_mut(), next.guess.as_ref(), &mut on_token);
            let kept = step.token().is_some_and(|t| next.guess.as_ref().is_some_and(|(guess, _)| *guess == t));
            stats.accepted_tokens += kept as usize;
            let (token, budget, more) = match step {
                Step::Ended(stop) => break stop,
                Step::Stopped(_) => break StopReason::StopToken,
                Step::Drawn { token, budget, more } => (token, budget, more),
            };
            if kept {
                // Already in the cache, and so are the logits after it.
                self.history.push(token);
                ahead.pop_front();
                accepted += 1;
            } else {
                // Every emitted token is fed back, so the next call continues from it.
                let guesses = if more { budget - 1 } else { 0 };
                ahead = self.advance(token, guesses, accepted, guide.as_deref(), is_stop, &mut stats)?;
                accepted = 0;
            }
            if !more {
                break StopReason::Callback;
            }
        };
        // Guesses past the end leave the cache.
        self.cache.truncate(self.history.len());
        self.cache.commit();
        self.last_logits = ahead.pop_front().map(|p| p.logits);
        stats.decode_secs = t1.elapsed().as_secs_f64();
        Ok(decoding.finish(stop, stats))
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

/// One sequence being decoded, by the rules every decoding loop shares
/// ([`Generator::generate_guided`] and the rows of
/// [`Generator::sample_n`]): it ends at its token limit or once it fills
/// the context; its guide, if any, or else its sampler chooses every token,
/// whose log-probability is recorded when asked for; a stop token ends it,
/// and so does the receiver of its tokens when it wants no more.
pub(super) struct Decoding<'c> {
    cfg: &'c GenerationConfig,
    /// The context the sequence may fill.
    capacity: usize,
    sampler: Sampler,
    tokens: Vec<u32>,
    logprobs: Vec<TokenLogprob>,
    closing: Closing,
    /// The limit that made the guide end the sequence earlier than its
    /// tokens would have, if one did.
    cut: Option<StopReason>,
}

/// What a [`Decoding::step`] did.
pub(super) enum Step {
    /// The sequence ended before drawing a token.
    Ended(StopReason),
    /// It drew a stop token, which ends it without being passed on or fed.
    Stopped(u32),
    /// It drew `token` and passed it on, to be fed: at most `budget`
    /// tokens, this one included, could still be drawn, and `more` tells
    /// whether the receiver wants them (if not, the sequence ended with
    /// [`StopReason::Callback`]).
    Drawn { token: u32, budget: usize, more: bool },
}

/// What a [`Decoding::draw`] did, before its token is passed on.
pub(super) enum Draw {
    /// The sequence ended before drawing a token.
    Ended(StopReason),
    /// It drew a stop token, which ends it without being passed on or fed.
    Stopped(u32),
    /// It drew `token`, to be passed on: at most `budget` tokens, this one
    /// included, could still be drawn.
    Token { token: u32, budget: usize },
}

impl Step {
    /// The token drawn, if any.
    pub(super) fn token(&self) -> Option<u32> {
        match *self {
            Self::Ended(_) => None,
            Self::Stopped(token) | Self::Drawn { token, .. } => Some(token),
        }
    }
}

impl<'c> Decoding<'c> {
    /// A sequence generated as `cfg` says, its tokens drawn with `sampling`,
    /// in a context of `capacity` tokens.
    pub(super) fn new(cfg: &'c GenerationConfig, sampling: SamplingConfig, capacity: usize) -> Self {
        let closing = Closing::new(&sampling);
        Self { cfg, capacity, sampler: Sampler::new(sampling), tokens: Vec::new(), logprobs: Vec::new(), closing, cut: None }
    }

    /// Why the sequence ends before its next token, after a context of
    /// `context` tokens, if it does.
    pub(super) fn limit(&self, context: usize) -> Option<StopReason> {
        if self.tokens.len() >= self.cfg.max_new_tokens {
            Some(StopReason::MaxTokens)
        } else if context >= self.capacity {
            Some(StopReason::ContextFull)
        } else {
            None
        }
    }

    /// Draw the next token from `logits`, those of the position after
    /// `history`: chosen by `guide` if any, else sampled, as the check of
    /// `guess` when the guessed token comes with the distribution it was
    /// drawn from. A token that does not end the sequence goes to `on_token`,
    /// with the log-probabilities recorded so far.
    pub(super) fn step(
        &mut self,
        logits: &[f32],
        history: &[u32],
        guide: Option<&mut Guide<'_>>,
        guess: Option<&(u32, Option<Distribution>)>,
        on_token: &mut impl FnMut(u32, &[TokenLogprob]) -> bool,
    ) -> Step {
        let draw = self.draw(logits, history, guide, guess);
        self.pass_on(draw, on_token)
    }

    /// [`Decoding::step`] up to passing the token on: the limit check, the
    /// choice (guide, guess or sampler), its log-probability and the push.
    /// It reads and changes only this sequence, so that several sequences
    /// may draw at once.
    pub(super) fn draw(
        &mut self,
        logits: &[f32],
        history: &[u32],
        guide: Option<&mut Guide<'_>>,
        guess: Option<&(u32, Option<Distribution>)>,
    ) -> Draw {
        if let Some(stop) = self.limit(history.len()) {
            return Draw::Ended(stop);
        }
        let is_stop = |t: u32| self.cfg.is_stop(t);
        let (allowed, room) = (self.cfg.max_new_tokens - self.tokens.len(), self.capacity - history.len());
        let budget = allowed.min(room);
        let token = match (guide, guess) {
            (Some(g), _) => {
                let chosen = g.choose(&mut self.sampler, logits, history, budget, &mut self.closing, is_stop);
                if self.closing.cut {
                    let limit = if allowed <= room { StopReason::MaxTokens } else { StopReason::ContextFull };
                    self.cut.get_or_insert(limit);
                }
                match chosen {
                    Some(t) => t,
                    None if g.constraint.can_end() => return Draw::Ended(StopReason::StopToken),
                    None => return Draw::Ended(StopReason::Unfinished),
                }
            }
            (None, Some((guess, Some(q)))) => self.sampler.verify(logits, history, *guess, q),
            (None, _) => self.sampler.sample(logits, history),
        };
        if let Some(top) = self.cfg.logprobs {
            self.logprobs.push(TokenLogprob::of(logits, token, top));
        }
        self.tokens.push(token);
        if is_stop(token) {
            return Draw::Stopped(token);
        }
        Draw::Token { token, budget }
    }

    /// Pass the token of `draw`, if any, on to `on_token` with the
    /// log-probabilities recorded so far.
    pub(super) fn pass_on(&self, draw: Draw, on_token: &mut impl FnMut(u32, &[TokenLogprob]) -> bool) -> Step {
        match draw {
            Draw::Ended(stop) => Step::Ended(stop),
            Draw::Stopped(token) => Step::Stopped(token),
            Draw::Token { token, budget } => Step::Drawn { token, budget, more: on_token(token, &self.logprobs) },
        }
    }

    /// The outcome: the tokens drawn, ended by `stop` (or by the limit its
    /// guide closed it early for, whatever came last), with `stats`, whose
    /// count of generated tokens is set.
    pub(super) fn finish(self, stop: StopReason, stats: GenerationStats) -> Generation {
        let stats = GenerationStats { generated_tokens: self.tokens.len(), ..stats };
        Generation { tokens: self.tokens, stop: self.cut.unwrap_or(stop), stats, logprobs: self.logprobs }
    }
}

/// The text of generated tokens, passed on in pieces as it becomes final:
/// pieces never split a UTF-8 character and never contain any part of a
/// stop string, at which the text ends.
pub(super) struct TextSink {
    text: StopText,
    /// End of the text passed on.
    emitted: usize,
    /// The receiver asked to stop.
    declined: bool,
}

impl TextSink {
    pub(super) fn new(stops: &[String]) -> Self {
        Self { text: StopText::new(stops.to_vec()), emitted: 0, declined: false }
    }

    /// Add the bytes of a token, passing new final text to `on_text`;
    /// `false` once a stop string was found or `on_text` declined.
    pub(super) fn push(&mut self, bytes: &[u8], on_text: &mut impl FnMut(&str) -> bool) -> bool {
        let stopped = self.text.push(bytes);
        self.emit(self.text.printable(), on_text) && !stopped
    }

    /// Pass on the text held back as a possible start of a stop string, and
    /// return the whole text.
    pub(super) fn finish(mut self, on_text: &mut impl FnMut(&str) -> bool) -> String {
        let end = self.text.finish().len();
        self.emit(end, on_text);
        self.text.text().to_string()
    }

    /// Pass on the text up to `end` that was not passed on yet, unless the receiver declined before.
    fn emit(&mut self, end: usize, on_text: &mut impl FnMut(&str) -> bool) -> bool {
        if end > self.emitted && !self.declined {
            self.declined = !on_text(&self.text.text()[self.emitted..end]);
            self.emitted = end;
        }
        !self.declined
    }
}
