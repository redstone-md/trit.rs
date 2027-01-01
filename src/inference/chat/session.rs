//! A conversation fed to a [`Generator`] one turn at a time (`trit chat`).

use super::{ChatMessage, ChatTemplate, ReplyStart, Role};
use crate::inference::{Constraint, GenerationConfig, Generator, StopReason, TextGeneration};
use crate::tokenizer::Tokenizer;
use crate::Result;

/// A conversation whose turns are appended to a [`Generator`]'s context.
///
/// The context holds the text [`ChatTemplate::render`] gives for the
/// conversation: every reply as it was shown, without the stop string that
/// ended it, and closed as the template closes replies.
#[derive(Debug, Clone)]
pub struct ChatSession {
    template: ChatTemplate,
    system: String,
    /// Definitions of the tools, as [`ChatTemplate::render_from`] takes them.
    tools: Vec<String>,
    /// How replies start.
    start: ReplyStart,
    /// The context holds no turn yet.
    first: bool,
    /// The last reply still needs closing (it was not cut by a full context).
    after_reply: bool,
    /// End of the last reply that the context does not hold yet.
    carry: String,
}

impl ChatSession {
    /// A conversation laid out by `template`, starting with `system` (if not empty).
    pub fn new(template: ChatTemplate, system: impl Into<String>) -> Self {
        let start = template.default_start();
        Self { template, system: system.into(), tools: Vec::new(), start, first: true, after_reply: false, carry: String::new() }
    }

    /// This conversation with `tools` for the model to call, its replies
    /// starting as `start` says.
    pub fn with_tools(self, tools: Vec<String>, start: ReplyStart) -> Self {
        Self { tools, start, ..self }
    }

    pub fn template(&self) -> &ChatTemplate {
        &self.template
    }

    /// Start over, for a cleared context.
    pub fn reset(&mut self) {
        (self.first, self.after_reply) = (true, false);
        self.carry.clear();
    }

    /// Text that appends the user `message` and the start of the reply to the context.
    pub fn turn(&self, message: &str) -> String {
        let user = ChatMessage::new(Role::User, message);
        if !self.first {
            return self.go_on(&[user]);
        }
        let system = (!self.system.is_empty()).then(|| ChatMessage::new(Role::System, self.system.as_str()));
        self.template.render_from(&system.into_iter().chain([user]).collect::<Vec<_>>(), &self.tools, self.start)
    }

    /// Text that appends the `results` of the last reply's tool calls, in
    /// their order, and the start of the next reply to the context.
    pub fn results(&self, results: impl IntoIterator<Item = String>) -> String {
        self.go_on(&results.into_iter().map(|r| ChatMessage::new(Role::Tool, r)).collect::<Vec<_>>())
    }

    fn go_on(&self, messages: &[ChatMessage]) -> String {
        format!("{}{}", self.carry, self.template.continuation(self.after_reply, messages, self.start))
    }

    /// Generate the reply after `prompt` (the tokens of a [`Self::turn`]
    /// text), streaming its text to `on_text`, up to the template's stop
    /// strings. Generated text past the reply (a stop string) leaves the
    /// context again.
    pub fn reply(
        &mut self,
        gen: &mut Generator<'_>,
        tokenizer: &dyn Tokenizer,
        prompt: &[u32],
        cfg: &GenerationConfig,
        mut on_text: impl FnMut(&str),
    ) -> Result<TextGeneration> {
        self.reply_while(gen, tokenizer, prompt, cfg, |piece| {
            on_text(piece);
            true
        })
    }

    /// [`Self::reply`] whose `on_text` may return `false` to end the reply
    /// after the piece it was given; the conversation keeps what it was
    /// given and goes on from there.
    pub fn reply_while(
        &mut self,
        gen: &mut Generator<'_>,
        tokenizer: &dyn Tokenizer,
        prompt: &[u32],
        cfg: &GenerationConfig,
        on_text: impl FnMut(&str) -> bool,
    ) -> Result<TextGeneration> {
        self.reply_guided(gen, tokenizer, prompt, cfg, None, on_text)
    }

    /// [`Self::reply_while`] whose tokens must satisfy `constraint`.
    pub fn reply_guided(
        &mut self,
        gen: &mut Generator<'_>,
        tokenizer: &dyn Tokenizer,
        prompt: &[u32],
        cfg: &GenerationConfig,
        constraint: Option<&mut dyn Constraint>,
        mut on_text: impl FnMut(&str) -> bool,
    ) -> Result<TextGeneration> {
        let start = gen.history().len() + prompt.len();
        let mut shown = 0;
        let mut out = gen.generate_text_guided(tokenizer, prompt, cfg, &self.template.stop_strings(), constraint, |piece| {
            shown += piece.len();
            on_text(piece)
        })?;
        // Ended early, the text may go on with some that was held back.
        out.text.truncate(shown);
        self.first = false;
        // A full context is cleared before the next turn.
        self.after_reply = out.generation.stop != StopReason::ContextFull;
        self.carry.clear();
        if self.after_reply {
            // The context keeps the reply as shown; text of a token that only
            // partly belongs to it is fed again with the next turn.
            let (tokens, bytes) = spelled_prefix(tokenizer, &gen.history()[start..], &out.text);
            gen.rewind(start + tokens)?;
            self.carry = out.text[bytes..].to_string();
        }
        Ok(out)
    }
}

/// How many leading `tokens` spell a prefix of `text` that ends at a
/// character boundary, and the length of that prefix.
fn spelled_prefix(tokenizer: &dyn Tokenizer, tokens: &[u32], text: &str) -> (usize, usize) {
    let (mut len, mut prefix) = (0, (0, 0));
    for (i, &t) in tokens.iter().enumerate() {
        let bytes = tokenizer.decode_bytes(&[t]);
        if !text.as_bytes()[len..].starts_with(&bytes) {
            break;
        }
        len += bytes.len();
        if text.is_char_boundary(len) {
            prefix = (i + 1, len);
        }
    }
    prefix
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::inference::{SamplingConfig, Thinking};
    use crate::models::{Transformer, TransformerConfig};

    /// Tokens of several bytes (longest match first), so that a stop string
    /// can start or end inside a token.
    struct Pieces(&'static [&'static [u8]]);

    impl Tokenizer for Pieces {
        fn encode(&self, text: &str) -> Vec<u32> {
            let mut rest = text.as_bytes();
            let mut ids = Vec::new();
            while !rest.is_empty() {
                let (id, piece) =
                    self.0.iter().enumerate().filter(|(_, p)| rest.starts_with(p)).max_by_key(|(_, p)| p.len()).expect("a piece");
                ids.push(id as u32);
                rest = &rest[piece.len()..];
            }
            ids
        }

        fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
            ids.iter().flat_map(|&i| self.0[i as usize].iter().copied()).collect()
        }

        fn vocab_size(&self) -> usize {
            self.0.len()
        }

        fn eos_id(&self) -> Option<u32> {
            None
        }
    }

    const PIECES: &[&[u8]] = &[
        b"x",
        b"y",
        b"S",
        b"U",
        b"A",
        b":",
        b" ",
        b"\n",
        b"x\n",
        b"\nU:",
        b"U:x",
        "é".as_bytes(),
        b"<|im_start|>",
        b"<|im_end|>",
        b"user",
        b"assistant",
        b"system",
    ];

    #[test]
    fn spelled_prefixes_end_at_characters() {
        let tok = Pieces(&[b"ab", b"\xC3", b"\xA9\n", b"\n", b"U"]);
        assert_eq!(spelled_prefix(&tok, &[0, 3, 4], "ab"), (1, 2));
        assert_eq!(spelled_prefix(&tok, &[0, 1, 2, 4], "abé"), (1, 2), "é ends inside a token");
        assert_eq!(spelled_prefix(&tok, &[0, 0], "abab"), (2, 4));
        assert_eq!(spelled_prefix(&tok, &[1], "\u{FFFD}"), (0, 0));
    }

    #[test]
    fn a_reply_ended_early_stays_in_the_conversation() {
        let tok = Pieces(PIECES);
        crate::rng::manual_seed(21);
        let m = Transformer::new(TransformerConfig::new(PIECES.len(), 16, 2, 2, 1, 512)).unwrap();
        let template = ChatTemplate::Plain { user: "U ".into(), assistant: "A:".into() };
        let mut early = 0;
        for (seed, pieces) in (0..8).flat_map(|s| (1..6).map(move |p| (s, p))) {
            let sampling = SamplingConfig { seed: Some(seed), ..SamplingConfig::UNFILTERED };
            let cfg = GenerationConfig { max_new_tokens: 12, sampling, ..Default::default() };
            let mut gen = Generator::with_cache(&m, 512, DType::F32).unwrap();
            let mut session = ChatSession::new(template.clone(), "S");
            let mut messages = vec![ChatMessage::new(Role::System, "S")];
            for message in ["x", "yx"] {
                messages.push(ChatMessage::new(Role::User, message));
                let text = session.turn(message);
                assert_eq!(tok.decode(gen.history()) + &text, template.render(&messages));
                let mut shown = Vec::new();
                let more = |piece: &str| {
                    shown.push(piece.to_string());
                    shown.len() < pieces
                };
                let out = session.reply_while(&mut gen, &tok, &tok.encode(&text), &cfg, more).unwrap();
                assert!(shown.len() <= pieces);
                assert_eq!(out.text, shown.concat(), "the reply is what was shown");
                early += usize::from(shown.len() == pieces && out.generation.tokens.len() < 12);
                messages.push(ChatMessage::new(Role::Assistant, out.text));
            }
        }
        assert!(early > 20, "only {early} replies ended early");
    }

    #[test]
    fn the_context_holds_the_rendered_conversation() {
        let tok = Pieces(PIECES);
        let templates =
            [ChatTemplate::Plain { user: "U ".into(), assistant: "A:".into() }, ChatTemplate::ChatMl { think: Thinking::Unsupported }];
        // Replies ended by the length limit, and by a stop string starting or ending inside a token.
        let mut seen = [false; 3];
        for hybrid in [false, true] {
            crate::rng::manual_seed(21);
            let n = PIECES.len();
            let config = if hybrid { crate::testing::tiny_hybrid_config(n, 512) } else { TransformerConfig::new(n, 16, 2, 2, 1, 512) };
            let m = Transformer::new(config).unwrap();
            let fresh = || Generator::with_cache(&m, 512, DType::F32).unwrap();
            for (template, seed) in templates.iter().flat_map(|t| (0..4).map(move |s| (t, s))) {
                let sampling = SamplingConfig { seed: Some(seed), ..SamplingConfig::UNFILTERED };
                let cfg = GenerationConfig { max_new_tokens: 10, sampling, ..Default::default() };
                let stops = template.stop_strings();
                let (mut gen, mut session) = (fresh(), ChatSession::new(template.clone(), "S"));
                let mut messages = vec![ChatMessage::new(Role::System, "S")];
                for message in ["x", "yx", "é", "xy"] {
                    messages.push(ChatMessage::new(Role::User, message));
                    let text = session.turn(message);
                    assert_eq!(tok.decode(gen.history()) + &text, template.render(&messages), "{template:?}");
                    let prompt = tok.encode(&text);
                    let want = fresh().generate_text(&tok, &[gen.history(), &prompt].concat(), &cfg, &stops, |_| {}).unwrap();
                    let out = session.reply(&mut gen, &tok, &prompt, &cfg, |_| {}).unwrap();
                    assert_eq!(out.text, want.text, "the context is that of a fresh generator");
                    // Where the generated tokens end in the text.
                    let mut end = 0;
                    let ends: Vec<usize> = out.generation.tokens.iter().map(|&t| (end += tok.decode_bytes(&[t]).len(), end).1).collect();
                    let stopped = ends.last().is_some_and(|&e| e > out.text.len());
                    seen[0] |= out.generation.stop == StopReason::MaxTokens;
                    seen[1] |= stopped && !ends.contains(&out.text.len());
                    seen[2] |= stopped && !ends.contains(&(out.text.len() + stops[0].len()));
                    messages.push(ChatMessage::new(Role::Assistant, out.text));
                }
            }
        }
        assert_eq!(seen, [true; 3]);
    }
}
