//! The keywords of a schema object, looked up once: a schema may be used in
//! many places, however many members it has.

use std::collections::{HashMap, HashSet};

use super::limits::Limits;
use super::schema::types;
use crate::inference::json::Json;
use crate::{Result, TritError};

/// The members of an object, found by name.
pub(super) struct Members<'a> {
    /// In their order, each name once.
    pub(super) list: Vec<(&'a str, &'a Json)>,
    named: HashMap<&'a str, &'a Json>,
}

impl<'a> Members<'a> {
    /// The members of `object` (none of another value).
    pub(super) fn of(object: &'a Json) -> Self {
        let list = object.members();
        Self { named: list.iter().copied().collect(), list }
    }

    pub(super) fn get(&self, name: &str) -> Option<&'a Json> {
        self.named.get(name).copied()
    }

    /// The array `keyword` holds, if given.
    fn array(&self, keyword: &str) -> Result<Option<&'a [Json]>> {
        let Some(value) = self.get(keyword) else { return Ok(None) };
        value.as_array().map(Some).ok_or_else(|| TritError::config(format!("'{keyword}' must be an array")))
    }
}

/// What the keywords of one schema object say.
pub(super) struct Keywords<'a> {
    /// The schema `$ref` names.
    pub(super) target: Option<&'a Json>,
    pub(super) all_of: Option<&'a [Json]>,
    /// The alternatives of `oneOf` and `anyOf`.
    pub(super) any: Vec<&'a [Json]>,
    pub(super) nullable: bool,
    /// Whether any of the keywords below is given: those that say something
    /// of a value by themselves.
    pub(super) own: bool,
    /// The types `type` allows, `None` if it names no known one.
    pub(super) types: Option<u8>,
    /// What `enum` or `const` allow.
    pub(super) values: Option<&'a [Json]>,
    /// Whether keywords of objects are given, and of arrays.
    pub(super) object: bool,
    pub(super) array: bool,
    pub(super) properties: Members<'a>,
    /// Each name once.
    pub(super) required: Vec<&'a str>,
    pub(super) additional: Option<&'a Json>,
    /// (Lists of schemas, one per item, are not enforced.)
    pub(super) items: Option<&'a Json>,
    pub(super) limits: Limits,
}

impl<'a> Keywords<'a> {
    /// Read `schema`, whose `$ref` leads to `target`.
    pub(super) fn read(schema: &Members<'a>, target: Option<&'a Json>) -> Result<Self> {
        let has = |keywords: &[&str]| keywords.iter().any(|k| schema.get(k).is_some());
        let named = schema.get("type").map_or(0, |t| match t {
            Json::String(name) => types::parse(name),
            Json::Array(names) => names.iter().filter_map(Json::as_str).map(types::parse).fold(0, |a, b| a | b),
            _ => 0,
        });
        let required = schema.get("required").and_then(Json::as_array).unwrap_or_default();
        let mut seen = HashSet::new();
        let (object, array) = (has(&["properties", "required", "additionalProperties"]), has(&["items"]));
        Ok(Self {
            target,
            all_of: schema.array("allOf")?,
            any: ["oneOf", "anyOf"].into_iter().filter_map(|k| schema.array(k).transpose()).collect::<Result<_>>()?,
            nullable: schema.get("nullable") == Some(&Json::Bool(true)),
            own: object || array || has(&["type", "enum", "const"]) || has(&Limits::KEYWORDS),
            types: (named != 0).then_some(named),
            values: match schema.get("const") {
                Some(value) => Some(std::slice::from_ref(value)),
                None => schema.array("enum")?,
            },
            object,
            array,
            properties: schema.get("properties").map_or_else(|| Members::of(&Json::Null), Members::of),
            required: required.iter().filter_map(Json::as_str).filter(|name| seen.insert(*name)).collect(),
            additional: schema.get("additionalProperties"),
            items: schema.get("items").filter(|i| matches!(i, Json::Object(_) | Json::Bool(_))),
            limits: Limits::of(schema),
        })
    }
}
