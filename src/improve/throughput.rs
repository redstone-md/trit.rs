//! Tokens processed while answering tasks and the time it took.

use serde::{Deserialize, Serialize};

use crate::inference::GenerationStats;
use crate::stats::per_second;

/// Tokens processed and the time it took.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Throughput {
    /// Prompt tokens prefilled: a task's prompt once per
    /// [`RolloutSampler::rollouts`](super::RolloutSampler::rollouts), a bare
    /// prompt once per [`RolloutSampler::reply`](super::RolloutSampler::reply).
    pub prefill_tokens: usize,
    /// Time spent prefilling prompts.
    pub prefill_secs: f64,
    /// Last prompt tokens fed again to resume a task's later replies (one
    /// per reply after the first, or per group of replies decoded together
    /// after the first group, at the cost of a decoded token; not part of
    /// the prefill).
    #[serde(default)]
    pub resumed_tokens: usize,
    /// Time spent feeding them.
    #[serde(default)]
    pub resumed_secs: f64,
    /// Tokens generated.
    pub generated_tokens: usize,
    /// Time spent generating.
    pub decode_secs: f64,
    /// Forward passes of the model while generating: a pass decoding several
    /// replies together counts once (a group counts the passes of its
    /// longest reply), and so does the pass over the prompt, whole or
    /// resumed, that gave every reply of a group its first token.
    #[serde(default)]
    pub decode_passes: usize,
    /// Most replies decoded together (1: one after another). A maximum, not
    /// a count: [`Throughput::since`] keeps it.
    #[serde(default)]
    pub most_rows: usize,
}

impl Throughput {
    /// Count replies decoded together (one: alone): the prompt fed once for
    /// all of them, whole or `resumed` (only its last token fed), their
    /// tokens and time ([`GenerationStats::total`]), and their passes, which
    /// they shared (the most of any, not the total), with the prompt's pass
    /// that gave their first tokens. A reply cut at its budget is not fed
    /// its last token, so without that pass a group of replies cut at `n`
    /// tokens would read `n - 1` passes, and replies of one token none.
    pub(super) fn add(&mut self, replies: &[&GenerationStats], resumed: bool) {
        let s = GenerationStats::total(replies.iter().copied());
        if resumed {
            self.resumed_tokens += s.prompt_tokens;
            self.resumed_secs += s.prefill_secs;
        } else {
            self.prefill_tokens += s.prompt_tokens;
            self.prefill_secs += s.prefill_secs;
        }
        self.generated_tokens += s.generated_tokens;
        self.decode_secs += s.decode_secs;
        let prompt_pass = usize::from(s.generated_tokens > 0);
        self.decode_passes += replies.iter().map(|r| r.decode_passes).max().unwrap_or(0) + prompt_pass;
        self.most_rows = self.most_rows.max(replies.len());
    }

    /// What was processed since `earlier` (a copy of these totals).
    pub fn since(&self, earlier: &Self) -> Self {
        Self {
            prefill_tokens: self.prefill_tokens - earlier.prefill_tokens,
            prefill_secs: self.prefill_secs - earlier.prefill_secs,
            resumed_tokens: self.resumed_tokens - earlier.resumed_tokens,
            resumed_secs: self.resumed_secs - earlier.resumed_secs,
            generated_tokens: self.generated_tokens - earlier.generated_tokens,
            decode_secs: self.decode_secs - earlier.decode_secs,
            decode_passes: self.decode_passes - earlier.decode_passes,
            most_rows: self.most_rows,
        }
    }

    /// Prompt tokens fed per second.
    pub fn prefill_tokens_per_sec(&self) -> f64 {
        per_second(self.prefill_tokens, self.prefill_secs)
    }

    /// Tokens generated per second.
    pub fn decode_tokens_per_sec(&self) -> f64 {
        per_second(self.generated_tokens, self.decode_secs)
    }

    /// Tokens generated per forward pass, counting the prompt's pass that
    /// gave the first tokens: just under 1 decoding replies one after
    /// another, up to [`Throughput::most_rows`] together (0 before any pass).
    pub fn tokens_per_pass(&self) -> f64 {
        if self.decode_passes == 0 {
            return 0.0;
        }
        self.generated_tokens as f64 / self.decode_passes as f64
    }

    /// How replies were decoded: `3.1 tokens per pass, up to 5 replies
    /// together`, or `one reply at a time`.
    pub fn batching(&self) -> String {
        if self.most_rows > 1 {
            format!("{:.1} tokens per pass, up to {} replies together", self.tokens_per_pass(), self.most_rows)
        } else {
            "one reply at a time".into()
        }
    }

    /// The decoding speed for progress lines: `78.4 tok/s, 3.1 tokens per
    /// pass, up to 5 replies together`, or `41.9 tok/s, one reply at a time`.
    pub fn speed(&self) -> String {
        format!("{:.1} tok/s, {}", self.decode_tokens_per_sec(), self.batching())
    }
}

/// `  {what}: {done}/{total} {unit} ({speed})` after every `every` items and
/// after the last, else `None`: the progress of a phase answering tasks
/// with `throughput` so far.
pub(super) fn progress_line(what: &str, unit: &str, done: usize, total: usize, every: usize, throughput: &Throughput) -> Option<String> {
    (done.is_multiple_of(every) || done == total).then(|| format!("  {what}: {done}/{total} {unit} ({})", throughput.speed()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(prompt_tokens: usize, prefill_secs: f64, generated_tokens: usize, decode_secs: f64, decode_passes: usize) -> GenerationStats {
        GenerationStats { prompt_tokens, prefill_secs, generated_tokens, decode_secs, decode_passes, ..GenerationStats::default() }
    }

    #[test]
    fn replies_decoded_together_count_the_prompt_and_each_pass_once() {
        let mut t = Throughput::default();
        t.add(&[&stats(10, 0.1, 5, 0.3, 5), &stats(0, 0.0, 3, 0.2, 3)], false);
        assert_eq!((t.prefill_tokens, t.prefill_secs, t.resumed_tokens), (10, 0.1, 0));
        // The longest reply's 5 passes and the prompt's.
        assert_eq!((t.generated_tokens, t.decode_secs, t.decode_passes, t.most_rows), (8, 0.5, 6, 2));
        assert_eq!(t.tokens_per_pass(), 8.0 / 6.0);
        // One reply after another adds its passes and its prompt's; the most rows stay.
        t.add(&[&stats(1, 0.01, 4, 0.2, 4)], true);
        assert_eq!((t.generated_tokens, t.decode_passes, t.most_rows), (12, 11, 2));
    }

    #[test]
    fn a_resumed_group_counts_its_prompt_token_as_resumed() {
        let mut t = Throughput::default();
        t.add(&[&stats(12, 0.2, 6, 0.4, 6)], false);
        let earlier = t.clone();
        t.add(&[&stats(1, 0.01, 2, 0.1, 2), &stats(0, 0.0, 4, 0.1, 4), &stats(0, 0.0, 1, 0.1, 1)], true);
        assert_eq!((t.prefill_tokens, t.resumed_tokens, t.resumed_secs), (12, 1, 0.01));
        let since = t.since(&earlier);
        assert_eq!((since.prefill_tokens, since.resumed_tokens, since.generated_tokens, since.decode_passes), (0, 1, 7, 5));
        assert_eq!(since.most_rows, 3, "a maximum, kept");
    }

    /// Replies cut at their budget are not fed their last token, and the
    /// prompt's pass gave their first: a group never reads more tokens per
    /// pass than its rows, nor none when its replies are a token long.
    #[test]
    fn a_group_reads_at_most_its_rows_per_pass() {
        let cut = |tokens: usize| stats(0, 0.0, tokens, 0.1, tokens - 1);
        let mut t = Throughput::default();
        t.add(&[&cut(8); 5], false);
        assert_eq!((t.decode_passes, t.tokens_per_pass()), (8, 5.0));
        let mut t = Throughput::default();
        t.add(&[&cut(1); 5], false);
        assert_eq!((t.decode_passes, t.tokens_per_pass()), (1, 5.0));
    }

    #[test]
    fn throughput_without_passes_reads_old_reports() {
        let old = r#"{"prefill_tokens": 5, "prefill_secs": 0.5, "generated_tokens": 7, "decode_secs": 1.0}"#;
        let t: Throughput = serde_json::from_str(old).unwrap();
        assert_eq!((t.decode_passes, t.most_rows, t.tokens_per_pass()), (0, 0, 0.0));
        assert_eq!(t.batching(), "one reply at a time");
    }

    #[test]
    fn speed_reads_one_reply_at_a_time_or_the_rows() {
        let mut t = Throughput::default();
        t.add(&[&stats(4, 0.1, 10, 0.5, 10)], false);
        assert_eq!(t.speed(), "20.0 tok/s, one reply at a time");
        // 41 tokens in 11 passes and 20 (the first row cut at its budget).
        t.add(&[&stats(4, 0.1, 20, 0.5, 19), &stats(0, 0.0, 11, 0.0, 11), &stats(0, 0.0, 0, 0.0, 0)], false);
        assert_eq!(t.speed(), "41.0 tok/s, 1.3 tokens per pass, up to 3 replies together");
    }

    #[test]
    fn progress_lines_come_every_n_and_at_the_end() {
        let mut t = Throughput::default();
        t.add(&[&stats(4, 0.1, 10, 0.5, 10)], false);
        let lines: Vec<usize> = (1..=60).filter(|&done| progress_line("base", "tasks", done, 60, 25, &t).is_some()).collect();
        assert_eq!(lines, [25, 50, 60]);
        let line = progress_line("samples", "tasks", 25, 32, 25, &t);
        assert_eq!(line.as_deref(), Some("  samples: 25/32 tasks (20.0 tok/s, one reply at a time)"));
    }
}
