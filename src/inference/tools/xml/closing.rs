//! The completion of a call. The size of what each kind of arguments needs
//! is known, so that only the text chosen is ever written: this is asked for
//! at every token, of schemas with many kinds and parameters.

use super::super::super::grammar::{is_ws, Work, ANY};
use super::function::{Function, Member};
use super::machine::{distinct, After, Ended, Kinds, Live, Phase, Tag, Value, XmlMachine};
use super::value::Reading;
use super::{FUNCTION_END, PARAM_START, VALUE_END};

/// The shortest way on from the start of a tag.
struct Way<'m> {
    /// Bytes it takes up to the end of the call, but for that and for what
    /// was read of the tag.
    size: usize,
    /// The kind of arguments it follows.
    live: Live,
    to: To<'m>,
}

/// What a tag leads to.
enum To<'m> {
    End,
    Param(usize, &'m Member),
    /// A parameter that the function does not declare, by the rest of its tag.
    Other(&'m Member, Vec<u8>),
}

/// Steps of reading the rest of a value again, by the schemas of other kinds
/// of arguments, that finding a completion may take.
const MOST_READ: usize = 1 << 16;

/// The shortest rest of a value.
struct Rest<'v> {
    /// Bytes that it takes up to the end of the call, but for that.
    size: usize,
    /// The text before [`VALUE_END`], who has it and whether that is JSON or a
    /// string; nothing if the end has begun.
    read: Option<(&'v (Reading, Kinds), Vec<u8>, bool)>,
}

/// The end of a call being written.
struct Closing<'c> {
    function: &'c Function,
    /// The kinds of arguments possible...
    kinds: Vec<Live>,
    /// ...and the one that is followed.
    kind: usize,
    given: Vec<bool>,
    out: Vec<u8>,
}

impl XmlMachine {
    /// Short bytes that complete the call.
    pub(in crate::inference::tools) fn completion(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match &self.phase {
            Phase::Done | Phase::Failed => {}
            Phase::Name { read } => {
                let open = self.calls.functions.iter().filter(|f| f.tag.as_bytes().starts_with(read)).map(|f| (f, f.start()));
                let size = |f: &Function, kinds: &[Live]| f.tag.len() + shortest(kinds).owed;
                let (f, (given, kinds)) = open.min_by_key(|(f, (_, kinds))| size(f, kinds)).expect("a tag read so far names something");
                out.extend(&f.tag.as_bytes()[read.len()..]);
                return Closing::new(f, kinds, given, out).finish();
            }
            Phase::Tag(tag) => return self.finish_tag(tag, self.way(tag)),
            Phase::Value(value) => {
                let rest = value.rest();
                if let Some(After { nested, tag, .. }) = value.after.first() {
                    let way = self.way(tag);
                    // (See `After::is_text`.)
                    let goes_on = |rest: &&Rest<'_>| *nested || tag.read.is_empty() && rest.is_text();
                    if rest.as_ref().filter(goes_on).is_none_or(|rest| way.size <= rest.size + tag.len()) {
                        return self.finish_tag(tag, way);
                    }
                }
                let kinds = value.finish(rest.expect("a value can end"), self.called(), &self.given, &mut out);
                return Closing::new(self.called(), kinds, self.given.clone(), out).finish();
            }
        }
        out
    }

    /// The shortest way on from `tag`.
    fn way(&self, tag: &Tag) -> Way<'_> {
        let (f, read) = (self.called(), tag.read.as_slice());
        let tags = f.params.iter().enumerate().filter(|(i, p)| !self.given[*i] && p.tag.as_bytes().starts_with(read));
        let named: Vec<usize> = tags.map(|(i, _)| i).collect();
        let other = self.other_name(read).filter(|_| tag.others);
        let ways = tag.kinds.iter().filter_map(|&live| {
            if live.owed == 0 && FUNCTION_END.as_bytes().starts_with(read) {
                return Some(Way { size: 0, live, to: To::End });
            }
            let open = || named.iter().filter_map(|&i| Some((i, self.open(&live, i)?)));
            // What is required is due anyway: all of it is as good.
            if let Some((i, m)) = open().find(|(_, m)| m.required) {
                return Some(Way { size: live.owed, live, to: To::Param(i, m) });
            }
            let declared = open().map(|(i, m)| Way { size: live.owed + f.size(i, m), live, to: To::Param(i, m) });
            let free = other.as_ref().zip(f.kinds[live.kind].other.as_ref());
            let free = free.map(|(rest, m)| Way {
                size: live.owed + 1 + read.len() + rest.len() + m.written(),
                live,
                to: To::Other(m, rest.clone()),
            });
            declared.chain(free).min_by_key(|way| way.size)
        });
        ways.min_by_key(|way| way.size).expect("a tag read so far leads on")
    }

    /// What follows `tag` on this way.
    fn finish_tag(&self, tag: &Tag, way: Way<'_>) -> Vec<u8> {
        let f = self.called();
        let mut out = if tag.len() == 0 { b"\n".to_vec() } else { Vec::new() };
        let from = tag.read.len();
        let (param, member) = match way.to {
            To::End => {
                out.extend(&FUNCTION_END.as_bytes()[from..]);
                return out;
            }
            To::Param(i, member) => {
                out.extend(&f.params[i].tag.as_bytes()[from..]);
                (i, member)
            }
            To::Other(member, rest) => {
                out.extend(rest);
                (self.given.len(), member)
            }
        };
        let mut given = self.given.clone();
        given.resize(given.len().max(param + 1), false);
        let mut closing = Closing::new(f, tag.kinds.clone(), given, out);
        closing.kind = way.live.kind;
        closing.write(param, member);
        closing.finish()
    }

    /// What completes `read` to a tag that names a parameter which the
    /// function does not declare and that was not given.
    fn other_name(&self, read: &[u8]) -> Option<Vec<u8>> {
        let mut tag = read.to_vec();
        match PARAM_START.as_bytes().strip_prefix(read) {
            Some(rest) => tag.extend(rest),
            None if read.starts_with(PARAM_START.as_bytes()) => {}
            None => return None,
        }
        let inside = std::str::from_utf8(&tag).err().map(|e| e.valid_up_to());
        if let Some(from) = inside {
            // The rest of a character, as any text would end with it.
            let mut text = Reading::new(&self.calls.schema, ANY);
            tag[from..].iter().for_each(|&b| _ = text.feed(b));
            tag.extend(text.shortest()?.0);
        }
        while tag.len() == PARAM_START.len() || self.is_known(std::str::from_utf8(&tag[PARAM_START.len()..]).ok()?) {
            tag.push(self.calls.schema.filler());
        }
        tag.push(b'>');
        Some(tag.split_off(read.len()))
    }
}

impl Rest<'_> {
    /// Whether it goes on with text, not with what may be a tag of the call.
    fn is_text(&self) -> bool {
        self.text().iter().find(|&&b| !is_ws(b)).is_some_and(|&b| b != b'<')
    }

    fn text(&self) -> &[u8] {
        self.read.as_ref().map_or(&[], |(_, text, _)| text)
    }
}

impl Value {
    /// The shortest rest of the value; none if the value has ended.
    fn rest(&self) -> Option<Rest<'_>> {
        let ended = self
            .ended
            .first()
            .map(|e| Rest { size: VALUE_END.len() - self.ending + e.live().map(|live| live.owed).min().unwrap_or(0), read: None });
        let shortest = |json: bool| {
            let start = usize::from(!self.begun) + VALUE_END.len();
            let sizes = self.readings.iter().filter_map(|read| Some((start + read.0.size(json)? + shortest(&read.1).owed, read)));
            let (size, read) = sizes.min_by_key(|(size, _)| *size)?;
            Some(Rest { size, read: Some((read, read.0.rest(json), json)) })
        };
        let json = shortest(true);
        // A string that is JSON by another schema is taken for that, and then
        // the shortest JSON leads to the end as soon.
        let is_string = |rest: &Rest<'_>| json.as_ref().is_none_or(|json| rest.size < json.size && !self.may_be_json(rest));
        let string = shortest(false).filter(is_string);
        ended.into_iter().chain(json).chain(string).min_by_key(|rest| rest.size)
    }

    /// Whether any schema reads the value with this rest as JSON, or that
    /// takes too long to find out.
    fn may_be_json(&self, rest: &Rest<'_>) -> bool {
        let (text, mut work) = (rest.text(), Work::at_most(MOST_READ));
        let mut json = self.readings.iter().filter(|(r, _)| r.json.is_some()).map(|(r, _)| r.json_only());
        json.any(|r| r.whole_within(&mut work, text).map_or(true, |read| read.is_some()))
    }

    /// Write `rest` and the end of the value; returns the kinds of arguments
    /// that it leaves, but for those that make no difference to what the one
    /// that needs the least writes next.
    fn finish(&self, rest: Rest<'_>, function: &Function, given: &[bool], out: &mut Vec<u8>) -> Vec<Live> {
        let end = VALUE_END.as_bytes();
        let Some((own, text, json)) = rest.read else {
            out.extend(&end[self.ending..]);
            return self.ended.first().into_iter().flat_map(Ended::live).collect();
        };
        let start: &[u8] = if self.begun { b"" } else { b"\n" };
        out.extend([start, &text, end].concat());
        let rivals = function.rivals(shortest(&own.1).kind, given);
        // Cut short, this may miss some, and what they need: it is found out
        // when less of the value is left to read.
        let mut work = Work::at_most(MOST_READ);
        let mut admits = |read: &&(Reading, Kinds)| {
            let rival = || read.1.iter().any(|live| rivals >> live.kind & 1 == 1);
            std::ptr::eq(*read, own) || rival() && read.0.whole_within(&mut work, &text).is_ok_and(|read| read == Some(json))
        };
        distinct(self.readings.iter().filter(&mut admits).flat_map(|(_, kinds)| kinds.iter().copied())).collect()
    }
}

impl<'c> Closing<'c> {
    fn new(function: &'c Function, kinds: Vec<Live>, given: Vec<bool>, out: Vec<u8>) -> Self {
        Self { function, kind: shortest(&kinds).kind, kinds, given, out }
    }

    /// Write what arguments of the kind followed still need, and the end of the call.
    fn finish(mut self) -> Vec<u8> {
        let function = self.function;
        'kinds: loop {
            for (i, member) in function.kinds[self.kind].params.iter().enumerate() {
                let Some(member) = member.as_ref().filter(|m| m.required && !self.given[i]) else { continue };
                self.out.extend(b"\n".iter().chain(function.params[i].tag.as_bytes()));
                if !self.write(i, member) {
                    continue 'kinds;
                }
            }
            self.out.extend(b"\n".iter().chain(FUNCTION_END.as_bytes()));
            return self.out;
        }
    }

    /// Write the shortest value of `member`, what the kind followed says of
    /// `param`; `false` if that rules the kind out, and another one is followed.
    fn write(&mut self, param: usize, member: &Member) -> bool {
        self.out.extend(b"\n".iter().chain(member.shortest.text.iter()).chain(VALUE_END.as_bytes()));
        self.given[param] = true;
        member.shortest.keep(&mut self.kinds);
        for live in &mut self.kinds {
            let member = self.function.kinds[live.kind].member(param).filter(|m| m.required);
            live.owed -= member.map_or(0, |m| self.function.size(param, m));
        }
        if self.kinds.iter().any(|live| live.kind == self.kind) {
            return true;
        }
        self.kind = shortest(&self.kinds).kind;
        false
    }
}

/// The kind that needs the least.
fn shortest(kinds: &[Live]) -> Live {
    *kinds.iter().min_by_key(|live| live.owed).expect("some kind of arguments is possible")
}
