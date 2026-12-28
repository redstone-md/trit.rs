//! [`Function`]: what a call may give the parameters of a function.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::super::super::chat::{TOOL_CALL_CLOSE, TOOL_CALL_OPEN};
use super::super::super::grammar::{is_ws, NodeId, Parameters, Schema, Work, ANY};
use super::super::MAX_GAP;
use super::shortest::{KindSet, Nodes, Shortest};
use super::texts::Texts;
use super::value::Nesting;
use super::{FUNCTION_END, PARAM_START, VALUE_END};
use crate::{bail, Result};

#[derive(Debug, Clone)]
pub(super) struct Function {
    pub(super) name: String,
    /// `\n<function=NAME>`
    pub(super) tag: String,
    /// Those that any kind of arguments declares.
    pub(super) params: Vec<Param>,
    /// The kinds of object the arguments may be, any of which will do.
    pub(super) kinds: Vec<Kind>,
}

#[derive(Debug, Clone)]
pub(super) struct Param {
    pub(super) name: String,
    /// `<parameter=NAME>`
    pub(super) tag: String,
}

/// One kind of arguments.
#[derive(Debug, Clone)]
pub(super) struct Kind {
    /// What it says of every parameter of the function, `None` for those it
    /// does not take.
    pub(super) params: Vec<Option<Member>>,
    /// What it says of parameters with any other name, if it takes them.
    pub(super) other: Option<Member>,
}

#[derive(Debug, Clone)]
pub(super) struct Member {
    pub(super) node: NodeId,
    pub(super) required: bool,
    pub(super) shortest: Arc<Shortest>,
}

impl Member {
    /// Without its shortest value ([`Function::write_shortest`]).
    fn new(node: NodeId, required: bool) -> Self {
        Self { node, required, shortest: Shortest::unknown() }
    }

    /// Bytes of the shortest value as it stands after the tag.
    pub(super) fn written(&self) -> usize {
        1 + self.shortest.text.len() + VALUE_END.len()
    }
}

impl Kind {
    pub(super) fn member(&self, param: usize) -> Option<&Member> {
        self.params.get(param).map_or(self.other.as_ref(), Option::as_ref)
    }

    /// What it says of every parameter, then of those not declared.
    pub(super) fn members(&self) -> impl Iterator<Item = &Option<Member>> {
        self.params.iter().chain([&self.other])
    }

    pub(super) fn members_mut(&mut self) -> impl Iterator<Item = &mut Option<Member>> {
        self.params.iter_mut().chain([&mut self.other])
    }
}

impl Function {
    pub(super) fn new(schema: &Arc<Schema>, name: &str, root: NodeId, work: &mut Work) -> Result<Self> {
        check_name(name)?;
        let objects = schema.parameters(root)?;
        if objects.is_empty() {
            bail!(Config, "the parameters of the function '{name}' must be an object with any of its properties");
        }
        let mut params: Vec<Param> = Vec::new();
        // The parameters by name, and the first schema that a kind has for
        // each. Without any, no value satisfies it: it is still declared.
        let mut known: HashMap<&str, (usize, Option<NodeId>)> = HashMap::new();
        for p in objects.iter().flat_map(|o| &o.declared) {
            match known.entry(&p.name) {
                Entry::Occupied(mut known) => {
                    let node = &mut known.get_mut().1;
                    *node = node.or(p.node);
                }
                // (No call can spell this name anyway.)
                Entry::Vacant(_) if p.node.is_none() && !p.name.bytes().all(in_name) => {}
                Entry::Vacant(new) => {
                    check_name(&p.name)?;
                    new.insert((params.len(), p.node));
                    params.push(Param { tag: format!("{PARAM_START}{}>", p.name), name: p.name.clone() });
                }
            }
        }
        // Finding a completion takes a look at all of them.
        work.spend(params.len() * objects.len())?;
        let kinds = objects.iter().map(|object| Kind::new(object, &params, &known)).collect();
        let mut function = Self { name: name.into(), tag: format!("\n<function={name}>"), params, kinds };
        let nodes = function.nodes();
        function.write_shortest(&nodes, schema, work)?;
        function.check_strings(&nodes, schema, work)?;
        Ok(function)
    }

    /// Fail if a string that the schema names for a parameter would not be
    /// read back whole.
    fn check_strings(&self, params: &[Nodes], schema: &Arc<Schema>, work: &mut Work) -> Result<()> {
        // Few schemas name a string with such a tag, and many parameters may share one.
        let tagged = |value: &Vec<u8>| std::str::from_utf8(value).is_ok_and(|v| v.contains(VALUE_END.trim_start()));
        let mut names_tag: HashMap<NodeId, bool> = HashMap::new();
        for (param, nodes) in params.iter().enumerate() {
            let mut leaves = nodes.keys().flat_map(|node| schema.leaves(node));
            let named = |leaf: &NodeId| schema.named(*leaf).is_some_and(|values| values.iter().any(tagged));
            if !leaves.any(|leaf| *names_tag.entry(*leaf).or_insert_with(|| named(leaf))) {
                continue;
            }
            let values = Texts::new(schema, nodes, work)?;
            for text in values.strings.keys().filter(|s| s.contains(VALUE_END.trim_start())) {
                if self.ends_inside(text, param, &values, work)? {
                    let (name, param) = (&self.name, self.params.get(param).map_or("*", |p| &p.name));
                    bail!(Config, "a value of the parameter '{param}' of '{name}' holds '</parameter>' and then another tag of a call");
                }
            }
        }
        Ok(())
    }

    /// Whether `text`, given to `param`, may be taken to end before its end,
    /// or not be written on from there: it is one of `values` up to a closing
    /// tag that ends them.
    fn ends_inside(&self, text: &str, param: usize, values: &Texts, work: &mut Work) -> Result<bool> {
        // The end of the value may come too soon after such a tag as well.
        let text = format!("\n{text}{VALUE_END}");
        let (mut nesting, mut free) = (Nesting::default(), values.free.iter().map(|leaf| leaf.reading.clone()).collect::<Vec<_>>());
        for (at, b) in text.bytes().enumerate().take(text.len() - VALUE_END.len()) {
            work.spend(free.iter().map(|reading| reading.cost(at)).sum())?;
            if text.as_bytes()[at..].starts_with(VALUE_END.as_bytes()) {
                work.spend_text(at + self.params.len())?;
                let json = values.reads(text[..at].get(1..).unwrap_or_default(), &free);
                if json.is_some_and(|json| self.goes_on(&text[at + VALUE_END.len()..], param, nesting.is_open(), json)) {
                    return Ok(true);
                }
            }
            nesting.feed(b);
            // The first line break is not part of the value.
            free.retain_mut(|reading| at == 0 || reading.feed(b));
        }
        Ok(false)
    }

    /// Whether `rest`, after the end of a value of `param` or what looks like
    /// it, is not read as the rest of the value; it is JSON or a string that
    /// opened the closing tag or not (`nested`).
    fn goes_on(&self, rest: &str, param: usize, nested: bool, json: bool) -> bool {
        let gap = rest.bytes().take(usize::from(MAX_GAP) + 1).take_while(|&b| is_ws(b)).count();
        let tag = &rest[gap..];
        if gap > usize::from(MAX_GAP) || !nested {
            return gap <= usize::from(MAX_GAP) && tag.starts_with('<');
        }
        let name = tag.strip_prefix(PARAM_START).and_then(|tag| tag.split_once('>')).map(|(name, _)| name);
        let named = name.is_some_and(|name| match self.params.iter().position(|p| p.name == name) {
            Some(declared) => declared != param,
            None => json,
        });
        named || tag.starts_with(FUNCTION_END)
    }

    /// Fail if a call cannot be written, or not with every parameter,
    /// because its text holds one of `stops`. One within the tag before it
    /// ends the reply there, and one after `</function>` when it is whole.
    pub(super) fn check_stops(&self, stops: &[String]) -> Result<()> {
        let (start, end) = (format!("{TOOL_CALL_OPEN}{}", self.tag), format!("{FUNCTION_END}\n{TOOL_CALL_CLOSE}"));
        let befores = [(start.as_str(), TOOL_CALL_OPEN.len()), (VALUE_END, 0)];
        let given = self.params.iter().enumerate().filter(|(i, _)| self.kinds.iter().any(|kind| kind.params[*i].is_some()));
        let values = given.map(|(_, p)| (format!("{}\n", p.tag), 0));
        for (rest, after) in values.chain([(end, "\n".len() + TOOL_CALL_CLOSE.len())]) {
            for (before, open) in befores {
                let text = format!("{before}\n{rest}");
                // It holds one that ends after `open` and starts before the last bytes.
                let holds = |stop: &&String| {
                    let (from, to) = ((open + 1).saturating_sub(stop.len()), text.len() - after + stop.len() - 1);
                    !stop.is_empty() && text[from..to.min(text.len())].contains(stop.as_str())
                };
                if let Some(stop) = stops.iter().find(holds) {
                    let name = &self.name;
                    bail!(
                        Config,
                        "the stop string {stop:?} is part of how this model writes calls of '{name}': leave out the one or the other"
                    );
                }
            }
        }
        Ok(())
    }

    /// Bytes of the parameter `param` with the shortest value of `member`.
    pub(super) fn size(&self, param: usize, member: &Member) -> usize {
        1 + self.params[param].tag.len() + member.written()
    }

    /// The kinds that read a shortest value which arguments of `kind` still
    /// need as JSON although it is a string for this one: they would go before it.
    pub(super) fn rivals(&self, kind: usize, given: &[bool]) -> KindSet {
        let members = self.kinds[kind].params.iter().zip(given).filter_map(|(m, given)| m.as_ref().filter(|m| m.required && !given));
        members.fold(0, |rivals, m| rivals | m.shortest.rivals(kind))
    }

    /// Bytes of the parameters that arguments of `kind` still need, each
    /// with its shortest value (0: they need none).
    pub(super) fn owed(&self, kind: usize, given: &[bool]) -> usize {
        let members = self.kinds[kind].params.iter().zip(given).enumerate();
        members.filter_map(|(i, (m, given))| m.as_ref().filter(|m| m.required && !given).map(|m| self.size(i, m))).sum()
    }
}

impl Kind {
    fn new(object: &Parameters, params: &[Param], known: &HashMap<&str, (usize, Option<NodeId>)>) -> Self {
        let mut members: Vec<Option<Member>> = vec![None; params.len()];
        if let Some(node) = object.additional {
            // What only other kinds declare is as they say, unless this one
            // says something of it: read as anything, a string of theirs
            // could turn out to be a number of this kind.
            let (open, declared) = (node == ANY, object.declared.iter().map(|p| p.name.as_str()).collect::<HashSet<_>>());
            for (_, &(i, theirs)) in known.iter().filter(|(name, _)| !declared.contains(*name)) {
                members[i] = Some(Member::new(theirs.filter(|_| open).unwrap_or(node), false));
            }
        }
        for p in &object.declared {
            if let (Some(node), Some((i, _))) = (p.node, known.get(p.name.as_str())) {
                members[*i] = Some(Member::new(node, p.required));
            }
        }
        // JSON Schema leaves every object open that does not say otherwise.
        let other = object.additional.map(|node| Member::new(node, false));
        Self { params: members, other }
    }
}

/// Whether a name may hold `b`: it stands between `=` and `>` on one line.
pub(super) fn in_name(b: u8) -> bool {
    !matches!(b, b'<' | b'>' | b'\n')
}

fn check_name(name: &str) -> Result<()> {
    if !name.bytes().all(in_name) {
        bail!(Config, "the name '{name}' cannot be written in this model's tool calls: it holds '<', '>' or a line break");
    }
    Ok(())
}
