//! [`XmlMachine`]: the validator of one call.

use std::sync::Arc;

use super::super::super::grammar::{is_ws, NodeId};
use super::super::MAX_GAP;
use super::function::{in_name, Function, Member};
use super::shortest::KindSet;
use super::value::{Nesting, Reading};
use super::{XmlCalls, FUNCTION_END, PARAM_START, VALUE_END};

/// Where in a call the text is.
#[derive(Debug, Clone)]
pub(super) enum Phase {
    /// In the tag that names the function, of which `read` was read.
    Name {
        read: Vec<u8>,
    },
    /// After that tag.
    Tag(Tag),
    /// In the value of a parameter, or after it.
    Value(Value),
    Done,
    /// A byte did not fit.
    Failed,
}

/// The way to the next parameter or the end of the call.
#[derive(Debug, Clone)]
pub(super) struct Tag {
    /// Bytes of whitespace read...
    gap: u8,
    /// ...and of the tag after it.
    pub(super) read: Vec<u8>,
    /// The kinds of arguments that those given fit.
    pub(super) kinds: Vec<Live>,
    /// It may name a parameter that the function does not declare.
    pub(super) others: bool,
}

/// What a tag leads to.
#[derive(Debug, Clone, Copy)]
enum Next {
    End,
    Param(usize),
    /// A parameter that the function does not declare.
    Other,
}

/// The value of a parameter being read.
#[derive(Debug, Clone)]
pub(super) struct Value {
    /// How each alternative of a schema that a kind of arguments has for it reads it, the
    /// bytes of `ending` and `after` included, and those kinds with what
    /// they need after it.
    pub(super) readings: Vec<(Reading, Kinds)>,
    /// The line break after the tag was read.
    pub(super) begun: bool,
    /// Bytes read that may be the start of [`VALUE_END`]...
    pub(super) ending: usize,
    /// ...and what the value before them is, if it is one ([`Value::whole`]).
    pub(super) ended: Vec<Ended>,
    /// What was read after a whole [`VALUE_END`], for each thing the value
    /// before it is, while the call may go on so.
    pub(super) after: Vec<After>,
    nesting: Nesting,
}

/// The text after what may be the end of a value.
#[derive(Debug, Clone)]
pub(super) struct After {
    /// The value is JSON, not a string.
    json: bool,
    /// The value opened what [`VALUE_END`] closed.
    pub(super) nested: bool,
    pub(super) tag: Tag,
}

/// A whole value: JSON, or the string its text spells, and the kinds of
/// arguments that admit it so.
#[derive(Debug, Clone)]
pub(super) struct Ended {
    json: bool,
    pub(super) kinds: Vec<Kinds>,
}

/// Kinds of arguments that a schema stands for.
pub(super) type Kinds = Arc<[Live]>;

/// A kind of arguments (an index) that those given fit.
#[derive(Debug, Clone, Copy)]
pub(super) struct Live {
    pub(super) kind: usize,
    /// Bytes of what it still needs ([`Function::owed`]).
    pub(super) owed: usize,
}

/// The end of a value, known by the tag after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::inference::tools) struct End {
    /// The value is JSON, not a string.
    pub(in crate::inference::tools) json: bool,
    /// Bytes read since the value ended.
    pub(in crate::inference::tools) since: usize,
}

/// What a byte did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::inference::tools) enum Step {
    /// No tag ended with it.
    Inside,
    /// The tag that names the function.
    Named,
    /// The tag of a parameter (an index), after the end of a value if there was one.
    Tagged(usize, Option<End>),
    /// The end of the call, after the end of a value if there was one.
    Done(Option<End>),
}

/// Incremental validator of the text of a call between `<tool_call>` and
/// `</tool_call>`: it takes no byte that cannot lead to a call with
/// arguments valid against the schema.
#[derive(Debug, Clone)]
pub(in crate::inference::tools) struct XmlMachine {
    pub(super) calls: Arc<XmlCalls>,
    /// The function named (0 before it is).
    function: usize,
    /// Which parameters were given, the one being read included: those of the
    /// function, then `others`.
    pub(super) given: Vec<bool>,
    /// Names of the parameters given that the function does not declare.
    others: Vec<String>,
    pub(super) phase: Phase,
}

impl Ended {
    /// The kinds of arguments that admit the value.
    pub(super) fn live(&self) -> impl Iterator<Item = Live> + '_ {
        distinct(self.kinds.iter().flat_map(|kinds| kinds.iter().copied()))
    }
}

/// Every kind once: many alternatives of its schema may read a value.
pub(super) fn distinct(kinds: impl Iterator<Item = Live>) -> impl Iterator<Item = Live> {
    let mut seen: KindSet = 0;
    kinds.filter(move |live| {
        let new = seen >> live.kind & 1 == 0;
        seen |= 1 << live.kind;
        new
    })
}

impl Tag {
    fn new(kinds: Vec<Live>, others: bool) -> Self {
        Self { gap: 0, read: Vec::new(), kinds, others }
    }

    /// Bytes read.
    pub(super) fn len(&self) -> usize {
        usize::from(self.gap) + self.read.len()
    }
}

impl After {
    fn end(&self) -> End {
        End { json: self.json, since: VALUE_END.len() + self.tag.len() }
    }

    /// Whether the value may go on although no call goes on so. With a
    /// closing tag that nothing in it opened, the model means to end it: a
    /// tag that may not come next is then a mistake, not text.
    fn is_text(&self) -> bool {
        self.nested || self.tag.read.first() != Some(&b'<')
    }
}

impl Value {
    /// What the value is, if it may end here: JSON, which goes first if the
    /// call can go on with it, and a string.
    pub(super) fn whole(&self) -> Vec<Ended> {
        let kinds = |fits: fn(&Reading) -> bool| self.readings.iter().filter(|(r, _)| fits(r)).map(|(_, k)| k.clone()).collect::<Vec<_>>();
        let ended = [(true, kinds(Reading::is_json)), (false, kinds(Reading::is_text))].map(|(json, kinds)| Ended { json, kinds });
        ended.into_iter().filter(|e| !e.kinds.is_empty()).collect()
    }

    /// Read a byte that is not the end of a tag `after` the value; whether
    /// it may come next.
    fn step(&mut self, b: u8) -> bool {
        let end = VALUE_END.as_bytes();
        if !self.begun {
            // This line break may be the one of the end already.
            (self.begun, self.ending, self.ended) = (true, 1, self.whole());
            return b == b'\n';
        }
        // `VALUE_END` has a line break only at its start.
        if b == b'\n' {
            (self.ending, self.ended) = (1, self.whole());
        } else if self.ending > 0 && end[self.ending] == b {
            self.ending += 1;
        } else {
            (self.ending, self.ended) = (0, Vec::new());
        }
        let nested = self.nesting.feed(b);
        self.readings.retain_mut(|(r, _)| r.feed(b));
        if self.ending == end.len() {
            self.ending = 0;
            if self.ended.is_empty() && !nested {
                // The value is too short: the model takes it to end here all
                // the same, and would go on with the next parameter.
                self.readings.retain_mut(|(r, _)| r.end_text());
            }
            let after = |e: Ended| After { json: e.json, nested, tag: Tag::new(e.live().collect(), e.json || !nested) };
            self.after = std::mem::take(&mut self.ended).into_iter().map(after).collect();
        }
        !(self.ended.is_empty() && self.after.is_empty() && self.readings.is_empty())
    }

    /// Whether the value is JSON or a string, if that is certain.
    fn is_json(&self) -> Option<bool> {
        let ends = self.ended.iter().map(|e| e.json).chain(self.after.iter().map(|a| a.json));
        let goes_on = self.readings.iter().flat_map(|(r, _)| [r.json.as_ref().map(|_| true), r.text.as_ref().map(|_| false)]);
        let mut all = ends.chain(goes_on.flatten());
        let first = all.next()?;
        all.all(|json| json == first).then_some(first)
    }
}

impl Function {
    /// Nothing given, and every kind of arguments.
    pub(super) fn start(&self) -> (Vec<bool>, Vec<Live>) {
        let given = vec![false; self.params.len()];
        let kinds = (0..self.kinds.len()).map(|kind| Live { kind, owed: self.owed(kind, &given) }).collect();
        (given, kinds)
    }
}

impl XmlMachine {
    pub(in crate::inference::tools) fn new(calls: Arc<XmlCalls>) -> Self {
        Self { calls, function: 0, given: Vec::new(), others: Vec::new(), phase: Phase::Name { read: Vec::new() } }
    }

    /// Have completions fill strings as `calls` says, which is what this
    /// machine follows but for that.
    pub(in crate::inference::tools) fn fill_from(&mut self, calls: &Arc<XmlCalls>) {
        self.calls = calls.clone();
        if let Phase::Value(value) = &mut self.phase {
            value.readings.iter_mut().for_each(|(r, _)| r.fill_from(&calls.schema));
        }
    }

    pub(super) fn called(&self) -> &Function {
        &self.calls.functions[self.function]
    }

    pub(in crate::inference::tools) fn function_name(&self) -> &str {
        &self.called().name
    }

    pub(in crate::inference::tools) fn param_name(&self, param: usize) -> &str {
        let params = &self.called().params;
        params.get(param).map_or_else(|| &self.others[param - params.len()], |p| &p.name)
    }

    /// Whether the value being read is JSON or a string, if that is certain,
    /// and how many of the last bytes may come after it.
    pub(in crate::inference::tools) fn value_so_far(&self) -> Option<End> {
        let Phase::Value(value) = &self.phase else { return None };
        let since = value.after.first().map_or(value.ending, |after| after.end().since);
        value.is_json().map(|json| End { json, since })
    }

    pub(in crate::inference::tools) fn is_complete(&self) -> bool {
        matches!(self.phase, Phase::Done)
    }

    /// Take [`XmlMachine::completion`] as read.
    pub(in crate::inference::tools) fn finish(&mut self) {
        self.phase = Phase::Done;
    }

    /// What the kind says of the parameter `param`, if it may have that next.
    pub(super) fn open(&self, live: &Live, param: usize) -> Option<&Member> {
        self.called().kinds[live.kind].member(param).filter(|_| !self.given[param])
    }

    /// Whether a name is one the function declares or was given.
    pub(super) fn is_known(&self, name: &str) -> bool {
        self.called().params.iter().map(|p| &p.name).chain(&self.others).any(|known| known == name)
    }

    /// Whether `tag` may name a parameter that the function does not declare.
    fn names_other(&self, tag: &Tag) -> bool {
        if !tag.others || !tag.kinds.iter().any(|live| self.called().kinds[live.kind].other.is_some()) {
            return false;
        }
        let Some(name) = tag.read.strip_prefix(PARAM_START.as_bytes()) else {
            return PARAM_START.as_bytes().starts_with(&tag.read);
        };
        let (name, ended) = name.strip_suffix(b">").map_or((name, false), |name| (name, true));
        let fits = match std::str::from_utf8(name) {
            Ok(name) => !ended || !(name.is_empty() || self.is_known(name)),
            // It may end inside a character.
            Err(e) => !ended && e.error_len().is_none(),
        };
        fits && name.iter().all(|&b| in_name(b))
    }

    /// Read a byte of `tag`: `None` if it may not come next, else what the
    /// tag leads to if it ended.
    fn read_tag(&self, tag: &mut Tag, b: u8) -> Option<Option<Next>> {
        if tag.read.is_empty() && is_ws(b) {
            tag.gap += 1;
            return (tag.gap <= MAX_GAP).then_some(None);
        }
        tag.read.push(b);
        let end = tag.kinds.iter().any(|live| live.owed == 0).then_some((Next::End, FUNCTION_END));
        let params = self.called().params.iter().enumerate().map(|(i, p)| (Next::Param(i), p.tag.as_str()));
        let mut open = end.into_iter().chain(params).filter(|(next, text)| {
            text.as_bytes().starts_with(&tag.read)
                && match next {
                    Next::Param(i) => tag.kinds.iter().any(|live| self.open(live, *i).is_some()),
                    _ => true,
                }
        });
        // None of the tags starts another.
        if let Some((next, text)) = open.next() {
            return Some((text.len() == tag.read.len()).then_some(next));
        }
        drop(open);
        self.names_other(tag).then(|| (b == b'>').then_some(Next::Other))
    }

    /// Whether the start of a tag was read that only [`FUNCTION_END`] completes.
    pub(in crate::inference::tools) fn must_close(&self) -> bool {
        let is_end = |tag: &Tag| tag.read == b"<" && self.read_tag(&mut tag.clone(), PARAM_START.as_bytes()[1]).is_none();
        match &self.phase {
            Phase::Tag(tag) => is_end(tag),
            Phase::Value(value) => {
                value.after.first().is_some_and(|after| !after.nested) && value.after.iter().all(|after| is_end(&after.tag))
            }
            _ => false,
        }
    }

    /// Go where `tag` leads, from the end of a value if there was one.
    fn follow(&mut self, next: Next, tag: &Tag, end: Option<End>) -> Step {
        let param = match next {
            Next::End => {
                self.phase = Phase::Done;
                return Step::Done(end);
            }
            Next::Param(param) => param,
            Next::Other => {
                let name = &tag.read[PARAM_START.len()..tag.read.len() - 1];
                self.others.push(String::from_utf8_lossy(name).into_owned());
                self.given.push(false);
                self.given.len() - 1
            }
        };
        self.phase = Phase::Value(self.value(param, &tag.kinds));
        self.given[param] = true;
        Step::Tagged(param, end)
    }

    /// Read a byte. `None` if it may not come next: the call is then left
    /// as it was if it is complete, else in no useful state.
    pub(in crate::inference::tools) fn step(&mut self, b: u8) -> Option<Step> {
        match std::mem::replace(&mut self.phase, Phase::Failed) {
            Phase::Done => {
                self.phase = Phase::Done;
                return None;
            }
            Phase::Failed => return None,
            Phase::Name { mut read } => {
                read.push(b);
                let calls = self.calls.clone();
                let function = calls.functions.iter().position(|f| f.tag.as_bytes().starts_with(&read))?;
                if calls.functions[function].tag.len() == read.len() {
                    self.function = function;
                    let (given, kinds) = calls.functions[function].start();
                    self.given = given;
                    self.phase = Phase::Tag(Tag::new(kinds, true));
                    return Some(Step::Named);
                }
                self.phase = Phase::Name { read };
            }
            Phase::Tag(mut tag) => {
                if let Some(next) = self.read_tag(&mut tag, b)? {
                    return Some(self.follow(next, &tag, None));
                }
                self.phase = Phase::Tag(tag);
            }
            Phase::Value(mut value) => {
                let mut goes_on = value.after.is_empty();
                for mut after in std::mem::take(&mut value.after) {
                    match self.read_tag(&mut after.tag, b) {
                        Some(Some(next)) => return Some(self.follow(next, &after.tag, Some(after.end()))),
                        Some(None) => value.after.push(after),
                        None => goes_on |= after.is_text(),
                    }
                }
                goes_on |= !value.after.is_empty();
                if !goes_on || !value.step(b) {
                    return None;
                }
                self.phase = Phase::Value(value);
            }
        }
        Some(Step::Inside)
    }

    /// The value of the parameter `param`, before its first byte, given to
    /// arguments of any of `kinds`.
    fn value(&self, param: usize, kinds: &[Live]) -> Value {
        let mut nodes: Vec<(NodeId, Vec<Live>)> = Vec::new();
        for live in kinds {
            let Some(member) = self.open(live, param) else { continue };
            let size = if member.required { self.called().size(param, member) } else { 0 };
            let after = Live { owed: live.owed - size, ..*live };
            match nodes.iter_mut().find(|(node, _)| *node == member.node) {
                Some((_, kinds)) => kinds.push(after),
                None => nodes.push((member.node, vec![after])),
            }
        }
        let schema = &self.calls.schema;
        let nodes = nodes.iter().map(|(node, kinds)| (schema.leaves(node), Kinds::from(kinds.as_slice())));
        let readings = nodes.flat_map(|(leaves, kinds)| leaves.iter().map(move |&leaf| (Reading::new(schema, leaf), kinds.clone())));
        Value { readings: readings.collect(), begun: false, ending: 0, ended: Vec::new(), after: Vec::new(), nesting: Nesting::default() }
    }
}
