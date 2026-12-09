//! Compilation of JSON Schemas into the node arena the validator walks.

use std::collections::HashMap;

use serde_json::Value;

use super::{NodeId, ANY, MAX_SCHEMA_DEPTH, NEVER};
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

    /// Bit of a JSON Schema type name (unknown names give none).
    pub fn parse(name: &str) -> u8 {
        match name {
            "object" => OBJECT,
            "array" => ARRAY,
            "string" => STRING,
            "number" => NUMBER,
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
}

impl Spec {
    fn of_types(types: u8) -> Self {
        Self { types, props: Vec::new(), additional: Some(ANY), ordered: false, items: ANY }
    }
}

#[derive(Debug, Clone)]
pub(super) enum Node {
    Spec(Spec),
    /// One of these exact serialisations (`enum` / `const`).
    Literal(Vec<Vec<u8>>),
    /// Any of these schemas.
    AnyOf(Vec<NodeId>),
}

/// A compiled JSON Schema (or several, for the alternatives of tool calls).
#[derive(Debug, Clone)]
pub struct Schema {
    pub(super) nodes: Vec<Node>,
    pub(super) root: NodeId,
}

impl Schema {
    fn base() -> Self {
        Self { nodes: vec![Node::Spec(Spec::of_types(types::ALL)), Node::AnyOf(Vec::new())], root: ANY }
    }

    /// Any JSON value.
    pub fn any() -> Self {
        Self::base()
    }

    /// Any JSON object (`response_format: json_object`).
    pub fn any_object() -> Self {
        let mut s = Self::base();
        s.root = s.push(Node::Spec(Spec::of_types(types::OBJECT)));
        s
    }

    /// Compile a JSON Schema.
    pub fn compile(schema: &Value) -> Result<Self> {
        let mut s = Self::base();
        s.root = s.add(schema)?;
        Ok(s)
    }

    /// Objects `{"name": <one of the names>, "arguments": <its schema>}` in
    /// that key order: the JSON of a Hermes-style tool call.
    pub fn tool_calls<'a>(tools: impl IntoIterator<Item = (&'a str, &'a Value)>) -> Result<Self> {
        let mut s = Self::base();
        let mut alternatives = Vec::new();
        for (name, parameters) in tools {
            let arguments = s.add(parameters)?;
            let name = s.push(Node::Literal(vec![serde_json::to_vec(name)?]));
            let props = [("name", name), ("arguments", arguments)]
                .iter()
                .map(|(key, node)| Prop { key: key.as_bytes().to_vec(), node: *node, required: true })
                .collect();
            let call = Spec { types: types::OBJECT, props, additional: None, ordered: true, items: ANY };
            alternatives.push(s.push(Node::Spec(call)));
        }
        s.root = s.push(Node::AnyOf(alternatives));
        Ok(s)
    }

    fn push(&mut self, node: Node) -> NodeId {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// Compile `schema` into this arena; its `$ref`s resolve against itself.
    fn add(&mut self, schema: &Value) -> Result<NodeId> {
        Compiler { schema: self, root: schema, refs: HashMap::new() }.node(schema, 0)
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
            Node::Literal(c) => c,
            _ => unreachable!("literal frames come from literal nodes"),
        }
    }
}

/// Translation of one JSON Schema document into nodes.
struct Compiler<'a> {
    schema: &'a mut Schema,
    root: &'a Value,
    /// Nodes of the `$ref`s seen so far (also while they are compiled, for recursion).
    refs: HashMap<String, NodeId>,
}

impl Compiler<'_> {
    fn node(&mut self, s: &Value, depth: usize) -> Result<NodeId> {
        if depth > MAX_SCHEMA_DEPTH {
            bail!(Config, "the JSON schema is nested too deeply");
        }
        let m = match s {
            Value::Bool(true) => return Ok(ANY),
            Value::Bool(false) => return Ok(NEVER),
            Value::Object(m) => m,
            _ => bail!(Config, "a JSON schema must be an object or a boolean"),
        };
        if let Some(r) = m.get("$ref") {
            let r = r.as_str().ok_or_else(|| crate::TritError::config("'$ref' must be a string"))?;
            return self.reference(r, depth);
        }
        let nullable = m.get("nullable").and_then(Value::as_bool).unwrap_or(false);
        let with_null = |mut c: Vec<Vec<u8>>| {
            if nullable && !c.iter().any(|v| v == b"null") {
                c.push(b"null".to_vec());
            }
            c
        };
        if let Some(c) = m.get("const") {
            return Ok(self.schema.push(Node::Literal(with_null(vec![serde_json::to_vec(c)?]))));
        }
        if let Some(e) = m.get("enum") {
            let items = e.as_array().ok_or_else(|| crate::TritError::config("'enum' must be an array"))?;
            let c = items.iter().map(serde_json::to_vec).collect::<std::result::Result<Vec<_>, _>>()?;
            return Ok(self.schema.push(Node::Literal(with_null(c))));
        }
        for key in ["anyOf", "oneOf", "allOf"] {
            let Some(alts) = m.get(key) else { continue };
            let alts = alts.as_array().ok_or_else(|| crate::TritError::config(format!("'{key}' must be an array")))?;
            // allOf is only understood with one member (the usual `$ref` wrapper).
            if key == "allOf" && alts.len() != 1 {
                continue;
            }
            let mut ids = alts.iter().map(|a| self.node(a, depth + 1)).collect::<Result<Vec<_>>>()?;
            if nullable {
                ids.push(self.schema.push(Node::Literal(vec![b"null".to_vec()])));
            }
            return Ok(self.schema.push(Node::AnyOf(ids)));
        }
        self.spec(m, nullable, depth).map(|spec| self.schema.push(Node::Spec(spec)))
    }

    fn spec(&mut self, m: &serde_json::Map<String, Value>, nullable: bool, depth: usize) -> Result<Spec> {
        let mut t = match m.get("type") {
            Some(Value::String(name)) => types::parse(name),
            Some(Value::Array(names)) => names.iter().filter_map(Value::as_str).map(types::parse).fold(0, |a, b| a | b),
            _ => 0,
        };
        if t == 0 {
            // No (known) type: infer it from the structure keywords, else anything.
            let object = ["properties", "required", "additionalProperties"].iter().any(|k| m.contains_key(*k));
            t = match (object, m.contains_key("items")) {
                (true, _) => types::OBJECT,
                (false, true) => types::ARRAY,
                _ => types::ALL,
            };
        }
        if nullable {
            t |= types::NULL;
        }
        let mut spec = Spec::of_types(t);
        if let Some(Value::Object(props)) = m.get("properties") {
            for (name, schema) in props {
                let node = self.node(schema, depth + 1)?;
                spec.props.push(Prop { key: json_key(name)?, node, required: false });
            }
        }
        spec.additional = match m.get("additionalProperties") {
            None | Some(Value::Bool(true)) => Some(ANY),
            Some(Value::Bool(false)) => None,
            Some(s) => Some(self.node(s, depth + 1)?),
        };
        if let Some(Value::Array(required)) = m.get("required") {
            for name in required.iter().filter_map(Value::as_str) {
                let key = json_key(name)?;
                match spec.props.iter_mut().find(|p| p.key == key) {
                    Some(p) => p.required = true,
                    None => spec.props.push(Prop { key, node: spec.additional.unwrap_or(ANY), required: true }),
                }
            }
        }
        if let Some(items) = m.get("items").filter(|i| i.is_object() || i.is_boolean()) {
            spec.items = self.node(items, depth + 1)?;
        }
        Ok(spec)
    }

    fn reference(&mut self, r: &str, depth: usize) -> Result<NodeId> {
        if let Some(&id) = self.refs.get(r) {
            return Ok(id);
        }
        let target = r
            .strip_prefix('#')
            .and_then(|pointer| self.root.pointer(pointer))
            .ok_or_else(|| crate::TritError::config(format!("unsupported or unresolvable '$ref': {r}")))?;
        // Reserve the node first, so that recursive references find it.
        let id = self.schema.push(Node::AnyOf(Vec::new()));
        self.refs.insert(r.to_string(), id);
        let body = self.node(target, depth + 1)?;
        self.schema.nodes[id] = Node::AnyOf(vec![body]);
        Ok(id)
    }
}

/// `name` as it appears between the quotes of a JSON key.
fn json_key(name: &str) -> Result<Vec<u8>> {
    let quoted = serde_json::to_vec(name)?;
    Ok(quoted[1..quoted.len() - 1].to_vec())
}
