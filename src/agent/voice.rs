//! What an agent thinks with: a model that goes on with a conversation.

use crate::inference::tools::{ParsedReply, ReplyConstraint, ReplyParser, ReplySpec, ResponseFormat, Tool, ToolChoice};
use crate::inference::{ChatSession, ChatTemplate, GenerationConfig, GenerationStats, Generator, ReplyStart, StopReason};
use crate::tokenizer::Tokenizer;
use crate::{Result, TritError};

pub use crate::inference::tools::ReplyEvent;

/// Tokens of the context that a reply needs at least.
const ROOM: usize = 256;

/// What the conversation goes on with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    User(String),
    /// The results of the last reply's calls, in their order.
    Results(Vec<String>),
}

/// A reply of the model.
#[derive(Debug, Clone, Default)]
pub struct Reply {
    pub parsed: ParsedReply,
    /// A limit ended it.
    pub cut_short: bool,
    pub stats: GenerationStats,
}

/// A conversation with a model that calls tools.
pub trait Voice {
    /// The reply to `input`, its parts passed to `on_event` as they come
    /// (which may return `false` to end it); `None` if the conversation has
    /// no room for it.
    fn reply(&mut self, input: &Input, on_event: &mut dyn FnMut(&ReplyEvent) -> bool) -> Result<Option<Reply>>;
}

/// A [`Generator`] whose context holds the conversation: every step only
/// reads what is new. Calls are held to the tools' parameters.
pub struct ModelVoice<'a, 'm> {
    generator: Generator<'m>,
    tokenizer: &'a dyn Tokenizer,
    session: ChatSession,
    cfg: GenerationConfig,
    spec: ReplySpec,
    start: ReplyStart,
}

impl<'a, 'm> ModelVoice<'a, 'm> {
    /// A conversation laid out by `template` that starts with `system` and
    /// `tools`, its replies starting as `start` says.
    pub fn new(
        generator: Generator<'m>,
        tokenizer: &'a dyn Tokenizer,
        template: ChatTemplate,
        start: ReplyStart,
        system: &str,
        tools: &[Tool],
        mut cfg: GenerationConfig,
    ) -> Result<Self> {
        let (stops, format) = (template.stop_strings(), template.call_format());
        let spec = ReplySpec::new(tools, &ToolChoice::Auto, true, &ResponseFormat::Text, format, start.reasoning(), stops)?;
        let spec = spec.ok_or_else(|| TritError::config("an agent needs tools"))?;
        cfg.stop_tokens = template.stop_tokens(tokenizer);
        let session = ChatSession::new(template, system).with_tools(tools.iter().map(|t| t.rendered.clone()).collect(), start);
        Ok(Self { generator, tokenizer, session, cfg, spec, start })
    }
}

impl Voice for ModelVoice<'_, '_> {
    fn reply(&mut self, input: &Input, on_event: &mut dyn FnMut(&ReplyEvent) -> bool) -> Result<Option<Reply>> {
        let text = match input {
            Input::User(message) => self.session.turn(message),
            Input::Results(results) => self.session.results(results.iter().cloned()),
        };
        let prompt = self.tokenizer.encode(&text);
        if self.generator.history().len() + prompt.len() + ROOM > self.generator.context_capacity() {
            return Ok(None);
        }
        let mut constraint = ReplyConstraint::new(self.spec.clone());
        let mut parser = ReplyParser::new(self.start.splitter(), true).reading(self.spec.calls.as_ref());
        let mut parsed = ParsedReply::default();
        let mut take = |events: Vec<ReplyEvent>| {
            events.into_iter().fold(true, |more, event| {
                let more = on_event(&event) && more;
                parsed.add(event);
                more
            })
        };
        let out = self.session.reply_guided(&mut self.generator, self.tokenizer, &prompt, &self.cfg, Some(&mut constraint), |piece| {
            take(parser.push(piece))
        })?;
        take(parser.finish());
        // (A stopped call would be half a call.)
        if out.generation.stop == StopReason::Callback {
            parsed.calls.clear();
        }
        Ok(Some(Reply { parsed, cut_short: out.generation.stop.is_cut_short(), stats: out.generation.stats }))
    }
}
