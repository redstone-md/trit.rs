//! The shortest values of the parameters of a function, and how each kind of
//! arguments reads them.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use serde::de::IgnoredAny;

use super::super::super::grammar::{NodeId, Schema, Work};
use super::function::Function;
use super::machine::Live;
use super::texts::Texts;
use super::value::Reading;
use crate::Result;

/// Kinds of arguments, a bit each (a schema has at most 128 alternatives).
pub(super) type KindSet = u128;

/// The schemas of a parameter, and the kinds that have each.
pub(super) type Nodes = BTreeMap<NodeId, KindSet>;

/// The shortest value of a parameter for one kind of arguments.
#[derive(Debug)]
pub(super) struct Shortest {
    pub(super) text: Arc<[u8]>,
    /// The kinds that read this text as JSON...
    json: KindSet,
    /// ...and as a string.
    string: KindSet,
}

impl Shortest {
    /// Before it is worked out ([`Function::write_shortest`]).
    pub(super) fn unknown() -> Arc<Self> {
        Arc::new(Self { text: Arc::from([]), json: 0, string: 0 })
    }

    /// The kinds that would rule out `kind`, if it is not one of them.
    pub(super) fn rivals(&self, kind: usize) -> KindSet {
        if self.json >> kind & 1 == 1 {
            0
        } else {
            self.json
        }
    }

    /// Keep the kinds that admit the value: those that read it as JSON, or
    /// else those that read it as a string.
    pub(super) fn keep(&self, kinds: &mut Vec<Live>) {
        let reads = |set: KindSet| move |live: &Live| set >> live.kind & 1 == 1;
        let set = if kinds.iter().any(reads(self.json)) { self.json } else { self.string };
        kinds.retain(reads(set));
    }
}

/// The shortest text of the values of a schema.
struct Text {
    text: Arc<[u8]>,
    /// The schema reads it as JSON, not as a string.
    json: bool,
    /// It is a string, but another schema may read it as JSON.
    unsure: bool,
    /// The schema takes some JSON that is not a string.
    takes_json: bool,
}

impl Text {
    fn of(node: NodeId, schema: &Arc<Schema>, work: &mut Work) -> Result<Self> {
        let reading = Reading::new(schema, node);
        let (text, json) = reading.shortest().unwrap_or_default();
        work.spend_text(text.len())?;
        // (Parsing gives up on deeply nested values.)
        let nests = matches!(text.trim_ascii_start().first(), Some(b'[' | b'{'));
        let unsure = !json && (nests || serde_json::from_slice::<IgnoredAny>(&text).is_ok());
        Ok(Self { text: text.into(), json, unsure, takes_json: reading.json.is_some() })
    }
}

impl Function {
    /// What the kinds of arguments say of every parameter, then of those not
    /// declared.
    pub(super) fn nodes(&self) -> Vec<Nodes> {
        let mut params = vec![Nodes::new(); self.params.len() + 1];
        for (k, kind) in self.kinds.iter().enumerate() {
            for (nodes, member) in params.iter_mut().zip(kind.members()) {
                if let Some(member) = member {
                    *nodes.entry(member.node).or_default() |= 1 << k;
                }
            }
        }
        params
    }

    /// Work out the shortest values for `params` ([`Function::nodes`]), which
    /// `schema` says how to fill. If that takes too much `work`, it fails and
    /// nothing changes.
    pub(super) fn write_shortest(&mut self, params: &[Nodes], schema: &Arc<Schema>, work: &mut Work) -> Result<()> {
        // Many kinds and parameters share a node.
        let mut texts: HashMap<NodeId, Text> = HashMap::new();
        for &node in params.iter().flat_map(Nodes::keys) {
            if let Entry::Vacant(new) = texts.entry(node) {
                new.insert(Text::of(node, schema, work)?);
            }
        }
        // Without a contest, how the others read it is no matter: it would
        // take long to find out for many kinds and long texts.
        let any = |nodes: &Nodes, is: fn(&Text) -> bool| nodes.keys().any(|node| is(&texts[node]));
        let contested = params.iter().any(|nodes| any(nodes, |t| t.unsure) && any(nodes, |t| t.takes_json));
        let mut found = Vec::with_capacity(params.len());
        for nodes in params {
            let values = if contested { Some(Texts::new(schema, nodes, work)?) } else { None };
            let mut read: HashMap<&[u8], (KindSet, KindSet)> = HashMap::new();
            let mut shortest: HashMap<NodeId, Arc<Shortest>> = HashMap::new();
            for node in nodes.keys() {
                let text = &texts[node].text;
                let (json, string) = match (&values, read.get(&**text)) {
                    (None, _) => (0, KindSet::MAX),
                    (_, Some(&sets)) => sets,
                    (Some(values), None) => {
                        let own = nodes.iter().filter(|(node, _)| texts[node].json && texts[node].text == *text);
                        let own = own.fold(0, |own, (_, kinds)| own | kinds);
                        let sets = values.kinds(&String::from_utf8_lossy(text), own, schema, work)?;
                        read.insert(text, sets);
                        sets
                    }
                };
                shortest.insert(*node, Arc::new(Shortest { text: text.clone(), json, string }));
            }
            found.push(shortest);
        }
        for kind in &mut self.kinds {
            for (member, shortest) in kind.members_mut().zip(&found) {
                if let Some(member) = member {
                    member.shortest = shortest[&member.node].clone();
                }
            }
        }
        Ok(())
    }
}
