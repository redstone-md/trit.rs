//! Running a request: its `n` choices sampled from one processing of the
//! prompt ([`Generator::sample_n_text`](crate::inference::Generator::sample_n_text)),
//! answered as one JSON body or one event stream.

use std::net::TcpStream;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::time::Instant;

use serde_json::Value;

use super::api::{self, Dialect, Finished, SpelledToken};
use super::front::{self, Peer};
use super::http::{ChunkedResponse, EventStream};
use super::{Answer, Failure, Job, Server, PEER_CHECK_INTERVAL};
use crate::inference::{CacheHit, Constraint, Generation, GenerationConfig, StopReason, TextGeneration, TokenLogprob};
use crate::memory::{format_bytes, MemoryBudget};
use crate::tokenizer::Tokenizer;
use crate::{Result, TritError};

/// The response formats of the choices of one request, which share its
/// response: one body, or one stream whose chunks name their choice.
pub(super) struct Choices {
    dialects: Vec<Box<dyn Dialect>>,
}

impl Choices {
    /// `dialects[i]` formats choice `i` (at least one).
    pub fn new(dialects: Vec<Box<dyn Dialect>>) -> Self {
        assert!(!dialects.is_empty(), "a request has at least one choice");
        Self { dialects }
    }

    fn head(&mut self) -> Vec<Value> {
        self.dialects.iter_mut().flat_map(|d| d.head()).collect()
    }

    fn delta(&mut self, choice: usize, piece: &str, tokens: Option<&[SpelledToken]>) -> Vec<Value> {
        self.dialects[choice].delta(piece, tokens)
    }

    /// Every choice's last events, then the usage of the request.
    fn tail(&mut self, done: &[Finished]) -> Vec<Value> {
        let mut events: Vec<Value> = self.dialects.iter_mut().zip(done).flat_map(|(d, f)| d.finish(f)).collect();
        events.extend(self.dialects[0].usage(&Finished::total(done)));
        events
    }

    fn body(&mut self, done: &[Finished]) -> Value {
        let choices = self.dialects.iter_mut().zip(done).map(|(d, f)| d.choice(f)).collect();
        self.dialects[0].respond(choices, &Finished::total(done))
    }

    fn done_marker(&self) -> bool {
        self.dialects[0].done_marker()
    }
}

/// Add to `spelled`, the tokens of a choice spelled by `tokenizer` so far,
/// those of `logprobs` (the choice's log-probabilities) past them.
fn spell(tokenizer: &dyn Tokenizer, spelled: &mut Vec<SpelledToken>, logprobs: &[TokenLogprob]) {
    let token =
        |t: u32, logprob: f32| SpelledToken { text: tokenizer.decode(&[t]), bytes: tokenizer.decode_bytes(&[t]), logprob, top: Vec::new() };
    let more = logprobs.iter().skip(spelled.len());
    spelled.extend(more.map(|l| SpelledToken { top: l.top.iter().map(|&(t, p)| token(t, p)).collect(), ..token(l.token, l.logprob) }));
}

/// The log-probabilities of the tokens of `g` (asked for) without a final
/// stop token (no text of the reply).
fn reply_logprobs<'g>(cfg: &GenerationConfig, g: &'g Generation) -> &'g [TokenLogprob] {
    let stopped = g.stop == StopReason::StopToken && g.tokens.last().is_some_and(|&t| cfg.is_stop(t));
    &g.logprobs[..g.logprobs.len() - usize::from(stopped)]
}

/// The failure of a request whose choices need more memory for their caches
/// than there is: an invalid request, which may ask for fewer choices or
/// tokens (each choice has room for `max_tokens`, or the rest of the context).
fn too_large(e: TritError) -> TritError {
    match e {
        TritError::OutOfMemory { .. } => TritError::config(format!("{e}; ask for fewer choices ('n') or a lower 'max_tokens'")),
        e => e,
    }
}

/// A job ready to generate: its prompt resumed from the longest cached
/// prefix, and its choices known to fit in memory.
pub(super) struct Prepared {
    /// Prompt tokens reused, from where.
    cached: usize,
    hit: CacheHit,
    resume_secs: f64,
    /// The memory the caches of several choices may take, which they were
    /// checked against: generation checks against it again, not against
    /// the memory available by then.
    budget: Option<MemoryBudget>,
}

impl Server<'_> {
    /// Resume the prompt of `job` from the longest cached prefix (which may
    /// save the live context in memory), then refuse its choices if their
    /// caches need more memory than they may take: once, before a response
    /// starts, which could only report it as an event.
    pub(super) fn prepare(&mut self, job: &Job) -> Result<Prepared> {
        let t0 = Instant::now();
        let resumed = self.cache.resume(&mut self.generator, &job.ids, &job.images);
        let resume_secs = t0.elapsed().as_secs_f64();
        let budget = (job.n > 1).then(|| {
            let configured = self.config.choices_ram.map(|bytes| MemoryBudget { total: bytes, available: bytes });
            configured.unwrap_or_else(MemoryBudget::detect)
        });
        if let Some(budget) = &budget {
            // The context the choices continue: the cached prefix, then the rest of the prompt.
            let context = self.generator.history().len() + job.ids.len() - resumed.tokens;
            self.generator.check_samples(context, &job.cfg, job.n, budget).map_err(too_large)?;
        }
        Ok(Prepared { cached: resumed.tokens, hit: resumed.hit, resume_secs, budget })
    }

    /// Generate the choices of the `prepared` `job`, calling
    /// `on_text(choice, piece, tokens)` with new text and, when their
    /// log-probabilities are asked for, the choice's tokens so far (those
    /// of the text given so far, and maybe some more).
    pub(super) fn generate(
        &mut self,
        job: &Job,
        prepared: &Prepared,
        mut on_text: impl FnMut(usize, &str, Option<&[SpelledToken]>) -> bool,
    ) -> Result<Vec<Finished>> {
        let Prepared { cached, hit, resume_secs, ref budget } = *prepared;
        let constraint = job.constraint.as_ref().map(|c| c as &dyn Constraint);
        let (prompt, tok) = (&job.ids[cached..], self.tokenizer);
        let asked = job.cfg.logprobs.is_some();
        // Every choice's tokens spelled so far (none unless asked for).
        let mut spelled = vec![Vec::new(); job.n];
        let outs = self
            .generator
            .sample_n_text(tok, prompt, &job.cfg, job.n, &job.stops, constraint, budget.as_ref(), |i, piece, logprobs| {
                spell(tok, &mut spelled[i], logprobs);
                on_text(i, piece, asked.then_some(spelled[i].as_slice()))
            })
            .map_err(too_large)?;
        let stats = crate::inference::GenerationStats::total(outs.iter().map(|o| &o.generation.stats));
        self.log(format_args!(
            "prompt {} tokens, {cached} cached ({:?}, restored in {resume_secs:.2}s), {:.2}s prefill; {} generated{}; {} contexts saved in memory ({})",
            job.ids.len(),
            hit,
            stats.prefill_secs,
            stats.generated_tokens,
            if job.n > 1 { format!(" in {} choices", job.n) } else { String::new() },
            self.cache.len(),
            format_bytes(self.cache.ram_bytes()),
        ));
        self.cache.finish(&self.generator);
        let finished = |(out, mut tokens): (TextGeneration, Vec<SpelledToken>)| {
            let logprobs = asked.then(|| {
                spell(tok, &mut tokens, reply_logprobs(&job.cfg, &out.generation));
                tokens
            });
            Finished {
                finish: api::finish_reason(out.generation.stop),
                prompt_tokens: job.ids.len(),
                cached_tokens: cached,
                completion_tokens: out.generation.tokens.len(),
                logprobs,
                generated_from: job.prefill.len(),
                text: format!("{}{}", job.prefill, out.text),
                stats: out.generation.stats,
            }
        };
        Ok(outs.into_iter().zip(spelled).map(finished).collect())
    }

    /// Run `job` and answer in `choices`: a JSON body, or an event stream
    /// written to `out` (then `Ok(None)`).
    pub(super) fn execute(&mut self, job: &Job, mut choices: Choices, out: &TcpStream) -> Answer {
        let prepared = self.prepare(job)?;
        if !job.stream {
            return self.execute_whole(job, &prepared, choices, out);
        }
        let Ok(mut events) = EventStream::start(out) else { return Ok(None) };
        self.streaming = true;
        let send_all = |events: &mut EventStream<&TcpStream>, values: Vec<Value>| values.iter().all(|v| events.send(&v.to_string()));
        let prefill: Vec<Value> = (0..job.n).flat_map(|i| choices.delta(i, &job.prefill, None)).collect();
        if send_all(&mut events, choices.head()) && send_all(&mut events, prefill) {
            // Stop generating as soon as the client is gone.
            match self.generate(job, &prepared, |i, piece, tokens| send_all(&mut events, choices.delta(i, piece, tokens))) {
                Ok(done) => {
                    send_all(&mut events, choices.tail(&done));
                }
                Err(e) => {
                    let f = Failure::from(e);
                    events.send(&f.body().to_string());
                }
            }
        }
        if choices.done_marker() {
            events.send("[DONE]");
        }
        events.finish();
        Ok(None)
    }

    /// Run `job` for a client that waits for the whole reply, and stop every
    /// choice once it is gone (the request is fully read, so nobody waits any
    /// more). A client that only shut down its sending side may still be
    /// reading: the response is then started at once, in chunked encoding,
    /// and a closed socket answers that with a reset, which the next check sees.
    fn execute_whole(&mut self, job: &Job, prepared: &Prepared, mut choices: Choices, out: &TcpStream) -> Answer {
        let (mut pieces, mut started, mut gone) = (0usize, None, false);
        let result = catch_unwind(AssertUnwindSafe(|| {
            self.generate(job, prepared, |_, _, _| {
                pieces += 1;
                if !gone && pieces.is_multiple_of(PEER_CHECK_INTERVAL) {
                    gone = match front::peer(out) {
                        Peer::Open => false,
                        Peer::HalfClosed => {
                            let response = started.get_or_insert_with(|| ChunkedResponse::start(out, "application/json"));
                            !response.as_ref().is_ok_and(ChunkedResponse::is_open)
                        }
                        Peer::Gone => true,
                    };
                }
                !gone
            })
        }));
        // Known before a panic is passed on: a started response gets no second one.
        self.streaming = started.is_some();
        let body = choices.body(&result.unwrap_or_else(|panic| resume_unwind(panic))?);
        let Some(started) = started else { return Ok(Some(body)) };
        if let Ok(mut response) = started {
            response.send(body.to_string().as_bytes());
            response.finish();
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choices_too_large_for_memory_are_invalid_requests() {
        let e = too_large(TritError::OutOfMemory { requested: 2 << 30, available: 1 << 30, what: "KV cache of the samples".into() });
        let failure = Failure::from(e);
        assert_eq!((failure.status, &failure.body()["error"]["type"]), (400, &Value::from("invalid_request_error")));
        let message = failure.message;
        assert!(message.contains("KV cache of the samples") && message.contains("'n'") && message.contains("'max_tokens'"), "{message}");
        // Other failures keep their status.
        assert_eq!(Failure::from(too_large(TritError::format("bad file"))).status, 500);
    }
}
