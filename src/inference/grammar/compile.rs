//! Compilation of JSON Schemas into the node arena the validator walks.
//!
//! A node stands for a set of subschemas a value must satisfy all at once:
//! `$ref`, `allOf` and the keywords beside them add to the set, `anyOf` and
//! `oneOf` give it alternatives, and the members and items of the value get
//! a set of their own. Every set is compiled once, so that recursive schemas
//! end; the work is bounded, as sets can combine in exponentially many ways.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::LazyLock;

use super::keywords::{Keywords, Members};
use super::limits::Limits;
use super::literal::Checks;
use super::schema::{types, Node, Prop, Schema, Spec};
use super::{NodeId, ANY};
use crate::inference::json::Json;
use crate::{bail, Result, TritError};

/// Most nodes one schema document may compile to.
pub(super) const MAX_NODES: usize = 1 << 14;
/// Most steps (subschemas looked at, or a little text) of compiling the
/// schemas of one [`Schema`].
const MAX_WORK: usize = 1 << 20;

/// Steps taken so far, of which there may be [`MAX_WORK`].
#[derive(Debug, Clone, Default)]
pub(in crate::inference) struct Work(usize);

impl Work {
    /// Of which there may be only `n` steps.
    pub(in crate::inference) fn at_most(n: usize) -> Self {
        Self(MAX_WORK.saturating_sub(n))
    }

    /// Count `n` steps; fails once there were too many.
    pub(in crate::inference) fn spend(&mut self, n: usize) -> Result<()> {
        self.0 = self.0.saturating_add(n);
        if self.0 > MAX_WORK {
            bail!(Config, "the JSON schema is too complex: its parts are used or combined in too many ways");
        }
        Ok(())
    }

    /// [`Work::spend`] for reading or copying `bytes` bytes.
    pub(in crate::inference) fn spend_text(&mut self, bytes: usize) -> Result<()> {
        self.spend(bytes / 16)
    }
}

/// What `nullable` adds as an alternative.
static NULL: LazyLock<Json> = LazyLock::new(|| Json::Object(vec![("type".into(), Json::String("null".into()))]));

/// Translation of one JSON Schema document into nodes.
pub(super) struct Compiler<'a> {
    schema: &'a mut Schema,
    root: &'a Json,
    /// Closed objects have their keys in order.
    ordered: bool,
    /// The objects and schemas looked at so far, by address.
    members: HashMap<usize, Rc<Members<'a>>>,
    keywords: HashMap<usize, Rc<Keywords<'a>>>,
    /// The node of every set of subschemas (their addresses, sorted).
    nodes: HashMap<Vec<usize>, NodeId>,
    /// Nodes reserved but not compiled yet.
    queue: Vec<(NodeId, Vec<&'a Json>)>,
    /// First node of the document.
    first: NodeId,
    /// The keyword by which a schema without values comes back to itself.
    endless: Option<&'static str>,
    pub(super) checks: Checks,
}

/// A part of a set of subschemas still to take apart.
#[derive(Clone, Copy)]
enum Part<'a> {
    Schema(&'a Json),
    /// Any one of these.
    Any(&'a [Json]),
}

impl Part<'_> {
    fn address(&self) -> usize {
        match self {
            Self::Schema(s) => address(s),
            Self::Any(schemas) => schemas.as_ptr() as usize + 1,
        }
    }
}

/// One way to satisfy a set of subschemas, partly taken apart.
#[derive(Clone, Default)]
struct Reading<'a> {
    /// Schemas whose own keywords (not `$ref` and combinations) must hold.
    flat: Vec<Rc<Keywords<'a>>>,
    /// Parts to take apart, the next one last.
    todo: Vec<Part<'a>>,
}

impl Reading<'_> {
    /// What tells readings apart: the order of their parts does not.
    fn key(&self) -> (Vec<usize>, Vec<usize>) {
        (sorted(self.flat.iter().map(|s| Rc::as_ptr(s) as usize)), sorted(self.todo.iter().map(Part::address)))
    }
}

pub(super) fn address(schema: &Json) -> usize {
    std::ptr::from_ref(schema) as usize
}

fn sorted(addresses: impl Iterator<Item = usize>) -> Vec<usize> {
    let mut all: Vec<usize> = addresses.collect();
    all.sort_unstable();
    all.dedup();
    all
}

impl<'a> Compiler<'a> {
    pub(super) fn new(schema: &'a mut Schema, root: &'a Json, ordered: bool) -> Self {
        let first = schema.nodes.len();
        let (members, keywords, nodes, checks) = Default::default();
        Self { schema, root, ordered, members, keywords, nodes, queue: Vec::new(), first, endless: None, checks }
    }

    /// Compile the whole document; returns the node of its root and, if a
    /// schema leads back to itself for ever, by which keyword.
    pub(super) fn run(mut self) -> Result<(NodeId, Option<&'static str>)> {
        let root = self.node(vec![self.root])?;
        while let Some((id, all)) = self.queue.pop() {
            let (mut literals, mut leaves) = (Vec::new(), Vec::new());
            for flat in self.readings(&all)? {
                match self.literals(&flat)? {
                    Some(values) => literals.extend(values),
                    None => leaves.extend(self.spec(&flat)?.map(Node::Spec)),
                }
            }
            if !literals.is_empty() {
                let mut seen = HashSet::new();
                literals.retain(|l| seen.insert(l.clone()));
                leaves.push(Node::Literal(literals));
            }
            self.schema.nodes[id] = match leaves.len() {
                1 => leaves.remove(0),
                _ => Node::AnyOf(leaves.into_iter().map(|leaf| self.push(leaf)).collect::<Result<_>>()?),
            };
        }
        Ok((root, self.endless))
    }

    pub(super) fn spend(&mut self, n: usize) -> Result<()> {
        self.schema.work.spend(n)
    }

    pub(super) fn spend_text(&mut self, bytes: usize) -> Result<()> {
        self.schema.work.spend_text(bytes)
    }

    fn push(&mut self, node: Node) -> Result<NodeId> {
        if self.schema.nodes.len() - self.first >= MAX_NODES {
            bail!(Config, "the JSON schema is too large: it compiles to more than {MAX_NODES} nodes");
        }
        Ok(self.schema.push(node))
    }

    /// The node of the values that satisfy all of `schemas`.
    fn node(&mut self, mut schemas: Vec<&'a Json>) -> Result<NodeId> {
        self.spend(schemas.len() + 1)?;
        schemas.retain(|s| !matches!(s, Json::Bool(true)));
        if schemas.is_empty() {
            return Ok(ANY);
        }
        let key = sorted(schemas.iter().map(|s| address(s)));
        if let Some(&id) = self.nodes.get(&key) {
            return Ok(id);
        }
        let id = self.push(Node::AnyOf(Vec::new()))?;
        self.nodes.insert(key, id);
        self.queue.push((id, schemas));
        Ok(id)
    }

    /// The members of `object`.
    pub(super) fn members(&mut self, object: &'a Json) -> Rc<Members<'a>> {
        self.members.entry(address(object)).or_insert_with(|| Rc::new(Members::of(object))).clone()
    }

    /// The keywords of the object `schema`.
    pub(super) fn keywords(&mut self, schema: &'a Json) -> Result<Rc<Keywords<'a>>> {
        if let Some(known) = self.keywords.get(&address(schema)) {
            return Ok(known.clone());
        }
        let members = self.members(schema);
        let target = members.get("$ref").map(|reference| self.target(reference)).transpose()?;
        let keywords = Rc::new(Keywords::read(&members, target)?);
        self.keywords.insert(address(schema), keywords.clone());
        Ok(keywords)
    }

    /// The schema a `$ref` names.
    fn target(&mut self, reference: &'a Json) -> Result<&'a Json> {
        let r = reference.as_str().ok_or_else(|| TritError::config("'$ref' must be a string"))?;
        let root = self.root;
        let target = r.strip_prefix('#').and_then(|pointer| root.pointer(pointer, |object, key| self.members(object).get(key)));
        target.ok_or_else(|| TritError::config(format!("unsupported or unresolvable '$ref': {r}")))
    }

    /// Every way to satisfy all of `schemas`, each as schemas whose own
    /// keywords must hold. A reading met before is not followed again: what
    /// it leads to is found from its first occurrence, and a schema that
    /// needs itself for the same value never adds one (it has no reading
    /// then, and is left out where the value is optional).
    fn readings(&mut self, schemas: &[&'a Json]) -> Result<Vec<Vec<Rc<Keywords<'a>>>>> {
        let todo = schemas.iter().rev().map(|&s| Part::Schema(s)).collect();
        let mut open = vec![Reading { flat: Vec::new(), todo }];
        let mut seen = HashSet::new();
        let mut found = Vec::new();
        // Until a reading is split, one met again came back to itself.
        let (mut again, mut all_of, mut split) = (false, false, false);
        while let Some(mut reading) = open.pop() {
            self.spend(reading.flat.len() + reading.todo.len() + 1)?;
            if !seen.insert(reading.key()) {
                again |= !split;
                continue;
            }
            let schema = match reading.todo.pop() {
                None => {
                    found.push(reading.flat);
                    continue;
                }
                Some(Part::Any(alternatives)) => {
                    split |= alternatives.len() > 1;
                    self.spend(alternatives.len() * (reading.flat.len() + reading.todo.len() + 1))?;
                    open.extend(alternatives.iter().rev().map(|a| {
                        let mut next = reading.clone();
                        next.todo.push(Part::Schema(a));
                        next
                    }));
                    continue;
                }
                Some(Part::Schema(Json::Bool(true))) => {
                    open.push(reading);
                    continue;
                }
                Some(Part::Schema(Json::Bool(false))) => continue,
                Some(Part::Schema(schema @ Json::Object(_))) => schema,
                Some(Part::Schema(_)) => bail!(Config, "a JSON schema must be an object or a boolean"),
            };
            let schema = self.keywords(schema)?;
            if schema.nullable {
                split = true;
                let mut null = reading.clone();
                null.flat.push(self.keywords(&NULL)?);
                open.push(null);
            }
            reading.todo.extend(schema.any.iter().map(|alternatives| Part::Any(alternatives)));
            if let Some(members) = schema.all_of {
                all_of = true;
                reading.todo.extend(members.iter().rev().map(Part::Schema));
            }
            reading.todo.extend(schema.target.map(Part::Schema));
            if schema.own && !reading.flat.iter().any(|s| Rc::ptr_eq(s, &schema)) {
                reading.flat.push(schema);
            }
            open.push(reading);
        }
        if found.is_empty() && again {
            self.endless.get_or_insert(if all_of { "allOf" } else { "$ref" });
        }
        Ok(found)
    }

    /// Values that satisfy the own keywords of all of `flat`, `None` if there are none.
    fn spec(&mut self, flat: &[Rc<Keywords<'a>>]) -> Result<Option<Spec>> {
        let named = flat.iter().filter_map(|s| s.types).reduce(|a, b| a & b);
        // No (known) type: infer it from the structure keywords, else anything.
        let types = named.unwrap_or_else(|| match (flat.iter().any(|s| s.object), flat.iter().any(|s| s.array)) {
            (true, _) => types::OBJECT,
            (false, true) => types::ARRAY,
            _ => types::ALL,
        });
        let limits = flat.iter().map(|s| s.limits).fold(Limits::NONE, Limits::and);
        let types = limits.possible(types);
        if types == 0 {
            return Ok(None);
        }
        let mut spec = Spec { limits, ..Spec::of_types(types) };
        self.object(flat, &mut spec)?;
        spec.items = self.node(flat.iter().filter_map(|s| s.items).collect())?;
        Ok(Some(spec))
    }

    /// Set the members `spec` may have by the keywords of all of `flat`.
    fn object(&mut self, flat: &[Rc<Keywords<'a>>], spec: &mut Spec) -> Result<()> {
        let is_closed = |s: &Keywords| matches!(s.additional, Some(Json::Bool(false)));
        let needed: HashSet<&str> = flat.iter().flat_map(|s| &s.required).copied().collect();
        let declared = flat.iter().flat_map(|s| &s.properties.list).map(|(key, _)| *key);
        let keys = declared.chain(flat.iter().flat_map(|s| &s.required).copied());
        let mut seen = HashSet::new();
        for key in keys.filter(|key| seen.insert(*key)) {
            self.spend(flat.len())?;
            self.spend_text(key.len())?;
            let required = needed.contains(key);
            // A closed schema forbids what only another one declares. If that
            // is also required, no object is valid as written: the property
            // is taken to be meant.
            let forbidden = flat.iter().any(|s| is_closed(s) && s.properties.get(key).is_none());
            if forbidden && !required {
                continue;
            }
            let all = flat.iter().filter_map(|s| s.properties.get(key).or(s.additional.filter(|_| !is_closed(s))));
            let node = self.node(all.collect())?;
            spec.props.push(Prop { key: json_key(key)?, node, required });
        }
        if flat.iter().any(|s| is_closed(s)) {
            (spec.additional, spec.ordered) = (None, self.ordered);
        } else {
            spec.additional = Some(self.node(flat.iter().filter_map(|s| s.additional).collect())?);
        }
        Ok(())
    }
}

/// `name` as it appears between the quotes of a JSON key.
fn json_key(name: &str) -> Result<Vec<u8>> {
    let quoted = serde_json::to_vec(name)?;
    Ok(quoted[1..quoted.len() - 1].to_vec())
}
