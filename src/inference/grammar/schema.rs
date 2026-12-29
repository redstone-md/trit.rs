//! The compiled form of JSON Schemas: the node arena the validator walks.

use std::sync::Arc;

use serde_json::Value;

use super::closing::ENDLESS;
use super::compile::Compiler;
use super::limits::Limits;
use super::{NodeId, ANY, FILLER, MAX_COMPLETION, MAX_STATES};
use crate::inference::json::Json;
use crate::{bail, Result};

pub(super) mod types {
    pub const OBJECT: u8 = 1;
    pub const ARRAY: u8 = 2;
    pub const STRING: u8 = 4;
    pub const NUMBER: u8 = 8;
    pub const INTEGER: u8 = 16;
    pub const BOOLEAN: u8 = 32;
    pub const NULL: u8 = 64;
    pub const ALL: u8 = 127;

    /// Bits of a JSON Schema type name (a number may be an integer; unknown names give none).
    pub fn parse(name: &str) -> u8 {
        match name {
            "object" => OBJECT,
            "array" => ARRAY,
            "string" => STRING,
            "number" => NUMBER | INTEGER,
            "integer" => INTEGER,
            "boolean" => BOOLEAN,
            "null" => NULL,
            _ => 0,
        }
    }
}

/// A property of an object schema.
#[derive(Debug, Clone)]
pub(super) struct Prop {
    /// The name as it appears between the quotes of a JSON key.
    pub(super) key: Vec<u8>,
    pub(super) node: NodeId,
    pub(super) required: bool,
}

/// Values of given types, with their structure.
#[derive(Debug, Clone)]
pub(super) struct Spec {
    pub(super) types: u8,
    pub(super) props: Vec<Prop>,
    /// Schema of other keys; `None` forbids them.
    pub(super) additional: Option<NodeId>,
    /// Properties must appear in their order (and none may be skipped if required).
    pub(super) ordered: bool,
    pub(super) items: NodeId,
    pub(super) limits: Limits,
    /// Bytes of the required members, each with its shortest value and a comma.
    pub(super) owed: usize,
}

impl Spec {
    pub(super) fn of_types(types: u8) -> Self {
        Self { types, props: Vec::new(), additional: Some(ANY), ordered: false, items: ANY, limits: Limits::NONE, owed: 0 }
    }
}

#[derive(Debug, Clone)]
pub(super) enum Node {
    Spec(Spec),
    /// One of these exact serialisations (`enum` / `const`).
    Literal(Vec<Vec<u8>>),
    /// The name of a tool call, and the object that each one makes of the
    /// call after it. All tools are read as one value, however many there are.
    Names {
        names: Vec<Vec<u8>>,
        calls: Vec<NodeId>,
    },
    /// Any of these nodes, none of which is an `AnyOf` itself (once settled,
    /// those with the shortest values come first).
    AnyOf(Vec<NodeId>),
}

/// A compiled JSON Schema (or several, for the alternatives of tool calls).
#[derive(Debug, Clone)]
pub struct Schema {
    pub(super) nodes: Vec<Node>,
    /// Bytes of the shortest value of every node ([`ENDLESS`]: it has none).
    pub(super) costs: Vec<usize>,
    pub(super) root: NodeId,
    /// Steps compiling it took so far.
    pub(super) work: usize,
    /// What completions fill strings with that must be longer.
    pub(super) filler: u8,
}

/// Bytes of a tool call besides the name and what follows it.
const CALL: usize = r#"{"name":}"#.len();

impl Schema {
    fn base() -> Self {
        let nodes = vec![Node::Spec(Spec::of_types(types::ALL)), Node::AnyOf(Vec::new())];
        let mut s = Self { nodes, costs: Vec::new(), root: ANY, work: 0, filler: FILLER };
        s.settle(0);
        s
    }

    /// Any JSON value.
    pub fn any() -> Self {
        Self::base()
    }

    /// Any JSON object (`response_format: json_object`).
    pub fn any_object() -> Self {
        let mut s = Self::base();
        s.root = s.push(Node::Spec(Spec::of_types(types::OBJECT)));
        s.settle(s.root);
        s
    }

    /// Compile a JSON Schema whose objects may have their keys in any order.
    /// Fails for an invalid schema, one that no value of reasonable size
    /// satisfies, and one whose combinations of subschemas are too many.
    pub fn compile(schema: &Value) -> Result<Self> {
        let mut s = Self::base();
        s.root = s.add(&Json::from_value(schema), false)?;
        Ok(s)
    }

    /// [`Schema::compile`] whose closed objects (`additionalProperties:
    /// false`) must have their keys in the order `schema` lists them.
    pub fn compile_ordered(schema: &Json) -> Result<Self> {
        let mut s = Self::base();
        s.root = s.add(schema, true)?;
        Ok(s)
    }

    /// Objects `{"name": <one of the names>, "arguments": <its schema>}` in
    /// that key order: the JSON of a Hermes-style tool call. No two tools
    /// may have the same name.
    pub fn tool_calls<'a>(tools: impl IntoIterator<Item = (&'a str, &'a Value)>) -> Result<Self> {
        let mut s = Self::base();
        let object = |key: &str, node: NodeId| {
            let props = vec![Prop { key: key.into(), node, required: true }];
            Node::Spec(Spec { props, additional: None, ordered: true, ..Spec::of_types(types::OBJECT) })
        };
        let (mut names, mut calls) = (Vec::new(), Vec::new());
        for (name, parameters) in tools {
            let arguments = s.add(&Json::from_value(parameters), false)?;
            let call = s.push(object("arguments", arguments));
            s.settle(call);
            names.push(serde_json::to_vec(name)?);
            if CALL + names[calls.len()].len() + s.spec(call).owed > MAX_COMPLETION {
                bail!(Config, "no call of '{name}' has at most {MAX_COMPLETION} bytes");
            }
            calls.push(call);
        }
        let names = s.push(Node::Names { names, calls });
        s.root = s.push(object("name", names));
        s.settle(names);
        Ok(s)
    }

    /// Have completions fill strings with `filler`.
    pub(in crate::inference) fn fill_with(schema: &mut Arc<Self>, filler: u8) {
        if schema.filler != filler {
            Arc::make_mut(schema).filler = filler;
        }
    }

    pub(super) fn push(&mut self, node: Node) -> NodeId {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// Compile `schema` into this arena, all schemas of which share one
    /// limit of work; its `$ref`s resolve against itself.
    pub(in crate::inference) fn add(&mut self, schema: &Json, ordered: bool) -> Result<NodeId> {
        let from = self.nodes.len();
        let (root, endless) = Compiler::new(self, schema, ordered).run()?;
        self.settle(from);
        if self.costs[root] == ENDLESS {
            let why = endless.map_or_else(String::new, |k| format!(": '{k}' leads a schema back to itself without an end"));
            bail!(Config, "no value of at most {MAX_COMPLETION} bytes satisfies the JSON schema{why}");
        }
        // More alternatives than parse states could not all be followed.
        if self.nodes[from..].iter().any(|n| matches!(n, Node::AnyOf(alts) if alts.len() > MAX_STATES)) {
            bail!(Config, "'anyOf' and 'oneOf' give a value more than {MAX_STATES} alternatives");
        }
        Ok(root)
    }

    /// The nodes a value of `node` may follow: its alternatives, or itself.
    pub(super) fn leaves<'s>(&'s self, node: &'s NodeId) -> &'s [NodeId] {
        match &self.nodes[*node] {
            Node::AnyOf(alternatives) => alternatives,
            _ => std::slice::from_ref(node),
        }
    }

    pub(super) fn spec(&self, node: NodeId) -> &Spec {
        match &self.nodes[node] {
            Node::Spec(s) => s,
            _ => unreachable!("object and array frames come from specs"),
        }
    }

    /// Whether the bytes `literals[pick][..pos]` of a literal frame are a whole literal.
    pub(super) fn literal_done(&self, node: NodeId, pick: usize, pos: usize) -> bool {
        let cands = self.literals(node);
        cands.iter().any(|c| c.as_slice() == &cands[pick][..pos])
    }

    pub(super) fn literals(&self, node: NodeId) -> &[Vec<u8>] {
        match &self.nodes[node] {
            Node::Literal(c) | Node::Names { names: c, .. } => c,
            _ => unreachable!("literal frames come from literal nodes"),
        }
    }
}
