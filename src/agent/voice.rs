//! What an agent thinks with: a model that goes on with a conversation.

use super::memory::Memory;
use crate::inference::tools::{ParsedReply, ReplyConstraint, ReplyParser, ReplySpec, ResponseFormat, Tool, ToolChoice};
use crate::inference::{
    ChatMessage, ChatSession, ChatTemplate, GenerationConfig, GenerationStats, Generator, ReplyStart, Role, StopReason,
};
use crate::tokenizer::Tokenizer;
use crate::{Result, TritError};

pub use crate::inference::tools::ReplyEvent;

/// The part of the context that a reply may need, unless it is limited to less.
const ROOM: usize = 4;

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
    /// The context was full: what is old was cut before this reply.
    pub shortened: bool,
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
/// reads what is new, until the context is full: then the conversation is
/// read again with its old parts cut. Calls are held to the tools' parameters.
pub struct ModelVoice<'a, 'm> {
    generator: Generator<'m>,
    tokenizer: &'a dyn Tokenizer,
    session: ChatSession,
    cfg: GenerationConfig,
    spec: ReplySpec,
    start: ReplyStart,
    tools: Vec<String>,
    memory: Memory,
    /// The last reply filled the context.
    full: bool,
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
        let tools: Vec<String> = tools.iter().map(|t| t.rendered.clone()).collect();
        let mut memory = Memory::default();
        memory.add((!system.is_empty()).then(|| ChatMessage::new(Role::System, system)));
        let session = ChatSession::new(template, system).with_tools(tools.clone(), start);
        Ok(Self { generator, tokenizer, session, cfg, spec, start, tools, memory, full: false })
    }

    /// The tokens of the conversation with its old parts cut, which take the
    /// place of the context: to half of it if they can be. `None` if they
    /// leave no `room` for a reply.
    fn shorten(&mut self, room: usize) -> Option<Vec<u32>> {
        let capacity = self.generator.context_capacity();
        let mut shortest = Vec::new();
        for messages in self.memory.shortened() {
            shortest = self.tokenizer.encode(&self.session.template().render_from(&messages, &self.tools, self.start));
            if shortest.len() <= capacity / 2 {
                break;
            }
        }
        if shortest.len() + room > capacity {
            return None;
        }
        let kept = self.generator.resume_from(&shortest);
        Some(shortest.split_off(kept))
    }
}

impl Voice for ModelVoice<'_, '_> {
    fn reply(&mut self, input: &Input, on_event: &mut dyn FnMut(&ReplyEvent) -> bool) -> Result<Option<Reply>> {
        let text = match input {
            Input::User(message) => self.session.turn(message),
            Input::Results(results) => self.session.results(results.iter().cloned()),
        };
        self.memory.add(match input {
            Input::User(message) => vec![ChatMessage::new(Role::User, message.as_str())],
            Input::Results(results) => results.iter().map(|r| ChatMessage::new(Role::Tool, r.as_str())).collect(),
        });
        let mut prompt = self.tokenizer.encode(&text);
        let capacity = self.generator.context_capacity();
        let room = self.cfg.max_new_tokens.min(capacity / ROOM);
        let shortened = self.full || self.generator.history().len() + prompt.len() + room > capacity;
        if shortened {
            let Some(shorter) = self.shorten(room) else { return Ok(None) };
            prompt = shorter;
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
        self.memory.add_reply(&parsed);
        self.full = out.generation.stop == StopReason::ContextFull;
        Ok(Some(Reply { parsed, cut_short: out.generation.stop.is_cut_short(), shortened, stats: out.generation.stats }))
    }
}
