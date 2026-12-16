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
use crate::inference::{Constraint, GenerationConfig, StopReason, TextGeneration};
use crate::memory::format_bytes;
use crate::tokenizer::Tokenizer;
use crate::Result;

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

    fn delta(&mut self, choice: usize, piece: &str) -> Vec<Value> {
        self.dialects[choice].delta(piece)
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

/// The log-probabilities of `out`'s tokens spelled by `tokenizer`, without
/// a final stop token (no text of the reply).
fn spell(tokenizer: &dyn Tokenizer, cfg: &GenerationConfig, out: &TextGeneration) -> Vec<SpelledToken> {
    let g = &out.generation;
    let stopped = g.stop == StopReason::StopToken && g.tokens.last().is_some_and(|&t| cfg.is_stop(t));
    let token =
        |t: u32, logprob: f32| SpelledToken { text: tokenizer.decode(&[t]), bytes: tokenizer.decode_bytes(&[t]), logprob, top: Vec::new() };
    let logprobs = &g.logprobs[..g.logprobs.len() - usize::from(stopped)];
    logprobs.iter().map(|l| SpelledToken { top: l.top.iter().map(|&(t, p)| token(t, p)).collect(), ..token(l.token, l.logprob) }).collect()
}

impl Server<'_> {
    /// Generate the choices of `job` from the longest cached prefix of its
    /// prompt, calling `on_text(choice, piece)` with new text.
    pub(super) fn generate(&mut self, job: &Job, on_text: impl FnMut(usize, &str) -> bool) -> Result<Vec<Finished>> {
        let t0 = Instant::now();
        let resumed = self.cache.resume(&mut self.generator, &job.ids, &job.images);
        let (cached, resume_secs) = (resumed.tokens, t0.elapsed().as_secs_f64());
        let constraint = job.constraint.as_ref().map(|c| c as &dyn Constraint);
        let (prompt, tok) = (&job.ids[cached..], self.tokenizer);
        let outs = self.generator.sample_n_text(tok, prompt, &job.cfg, job.n, &job.stops, constraint, on_text)?;
        let stats = crate::inference::GenerationStats::total(outs.iter().map(|o| &o.generation.stats));
        self.log(format_args!(
            "prompt {} tokens, {cached} cached ({:?}, restored in {resume_secs:.2}s), {:.2}s prefill; {} generated{}; {} contexts saved in memory ({})",
            job.ids.len(),
            resumed.hit,
            stats.prefill_secs,
            stats.generated_tokens,
            if job.n > 1 { format!(" in {} choices", job.n) } else { String::new() },
            self.cache.len(),
            format_bytes(self.cache.ram_bytes()),
        ));
        self.cache.finish(&self.generator);
        let finished = |out: TextGeneration| Finished {
            finish: api::finish_reason(out.generation.stop),
            prompt_tokens: job.ids.len(),
            cached_tokens: cached,
            completion_tokens: out.generation.tokens.len(),
            logprobs: job.cfg.logprobs.map(|_| spell(tok, &job.cfg, &out)),
            generated_from: job.prefill.len(),
            text: format!("{}{}", job.prefill, out.text),
            stats: out.generation.stats,
        };
        Ok(outs.into_iter().map(finished).collect())
    }

    /// Run `job` and answer in `choices`: a JSON body, or an event stream
    /// written to `out` (then `Ok(None)`).
    pub(super) fn execute(&mut self, job: &Job, mut choices: Choices, out: &TcpStream) -> Answer {
        if !job.stream {
            return self.execute_whole(job, choices, out);
        }
        let Ok(mut events) = EventStream::start(out) else { return Ok(None) };
        self.streaming = true;
        let send_all = |events: &mut EventStream<&TcpStream>, values: Vec<Value>| values.iter().all(|v| events.send(&v.to_string()));
        let prefill: Vec<Value> = (0..job.n).flat_map(|i| choices.delta(i, &job.prefill)).collect();
        if send_all(&mut events, choices.head()) && send_all(&mut events, prefill) {
            // Stop generating as soon as the client is gone.
            match self.generate(job, |i, piece| send_all(&mut events, choices.delta(i, piece))) {
                Ok(done) => {
                    send_all(&mut events, choices.tail(&done));
                }
                Err(e) => {
                    let f = Failure::from(e);
                    events.send(&api::error_body(&f.2, f.1).to_string());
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
    fn execute_whole(&mut self, job: &Job, mut choices: Choices, out: &TcpStream) -> Answer {
        let (mut pieces, mut started, mut gone) = (0usize, None, false);
        let result = catch_unwind(AssertUnwindSafe(|| {
            self.generate(job, |_, _| {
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
