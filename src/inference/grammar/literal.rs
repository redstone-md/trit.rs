//! `enum` and `const` beside other keywords: which of their values satisfy
//! all of them.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use super::compile::{address, Compiler};
use super::keywords::Keywords;
use super::schema::types;
use crate::inference::json::Json;
use crate::{bail, Result, TritError};

/// Deepest nesting of schemas followed to check a value.
const MAX_CHECK_DEPTH: usize = 256;

/// The type bits of a value: any of them allows it.
fn type_of(value: &Json) -> u8 {
    match value {
        Json::Null => types::NULL,
        Json::Bool(_) => types::BOOLEAN,
        Json::String(_) => types::STRING,
        Json::Array(_) => types::ARRAY,
        Json::Object(_) => types::OBJECT,
        Json::Number(n) if n.parse::<f64>().is_ok_and(|x| x.fract() == 0.0) => types::INTEGER,
        Json::Number(_) => types::NUMBER,
    }
}

/// Whether a value satisfies a schema.
enum Check {
    Known(bool),
    /// Being found out, at this depth.
    Open(usize),
}

/// The checks of values against schemas, by their addresses.
pub(super) struct Checks {
    found: HashMap<(usize, usize), Check>,
    /// Depth of the outermost open check that was met again: what failed
    /// for that reason may yet hold elsewhere.
    met: usize,
}

impl Default for Checks {
    fn default() -> Self {
        Self { found: HashMap::new(), met: usize::MAX }
    }
}

impl<'a> Compiler<'a> {
    /// How the validator reads a literal value (and how it must be written).
    fn bytes(&mut self, value: &Json) -> Result<Vec<u8>> {
        let bytes = serde_json::to_vec(&value.to_value())?;
        self.spend_text(bytes.len())?;
        Ok(bytes)
    }

    /// The serialised values that satisfy the own keywords of all of `flat`,
    /// `None` if these have neither `enum` nor `const`.
    pub(super) fn literals(&mut self, flat: &[Rc<Keywords<'a>>]) -> Result<Option<Vec<Vec<u8>>>> {
        let mut found: Option<Vec<(&'a Json, Vec<u8>)>> = None;
        for schema in flat {
            let Some(values) = schema.values else { continue };
            self.spend(values.len())?;
            let values = values.iter().map(|v| Ok((v, self.bytes(v)?))).collect::<Result<Vec<_>>>()?;
            found = Some(match found {
                None => values,
                Some(mut found) => {
                    let allowed: HashSet<Vec<u8>> = values.into_iter().map(|v| v.1).collect();
                    found.retain(|v| allowed.contains(&v.1));
                    found
                }
            });
        }
        let Some(found) = found else { return Ok(None) };
        let mut valid = Vec::with_capacity(found.len());
        for (value, bytes) in found {
            let mut holds = true;
            for schema in flat {
                holds = holds && self.fits(schema, value, 0)?;
            }
            valid.extend(holds.then_some(bytes));
        }
        Ok(Some(valid))
    }

    /// Whether `value` satisfies the type, size and structure keywords of `schema`.
    fn fits(&mut self, schema: &Keywords<'a>, value: &'a Json, depth: usize) -> Result<bool> {
        self.spend(1)?;
        if let Json::String(text) | Json::Number(text) = value {
            self.spend_text(text.len())?;
        }
        if schema.types.is_some_and(|t| t & type_of(value) == 0) || !schema.limits.hold(value) {
            return Ok(false);
        }
        match value {
            Json::Object(_) => {
                let members = self.members(value);
                self.spend(schema.required.len())?;
                if schema.required.iter().any(|key| members.get(key).is_none()) {
                    return Ok(false);
                }
                if schema.properties.list.is_empty() && schema.additional.is_none() {
                    return Ok(true);
                }
                self.spend(members.list.len())?;
                for &(key, member) in &members.list {
                    if let Some(s) = schema.properties.get(key).or(schema.additional) {
                        if !self.holds(s, member, depth + 1)? {
                            return Ok(false);
                        }
                    }
                }
            }
            Json::Array(items) => {
                if let Some(s) = schema.items {
                    self.spend(items.len())?;
                    for item in items {
                        if !self.holds(s, item, depth + 1)? {
                            return Ok(false);
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(true)
    }

    /// Whether `value` satisfies `schema`.
    fn holds(&mut self, schema: &'a Json, value: &'a Json, depth: usize) -> Result<bool> {
        if depth > MAX_CHECK_DEPTH {
            bail!(Config, "the JSON schema of an 'enum' or 'const' value is nested too deeply");
        }
        match schema {
            Json::Bool(any) => return Ok(*any),
            Json::Object(_) => {}
            _ => return Err(TritError::config("a JSON schema must be an object or a boolean")),
        }
        let key = (address(schema), address(value));
        match self.checks.found.get(&key) {
            Some(Check::Known(holds)) => return Ok(*holds),
            // A schema that needs itself for the same value adds nothing.
            Some(Check::Open(at)) => {
                self.checks.met = self.checks.met.min(*at);
                return Ok(false);
            }
            None => {}
        }
        self.checks.found.insert(key, Check::Open(depth));
        let met = std::mem::replace(&mut self.checks.met, usize::MAX);
        let holds = self.holds_unchecked(schema, value, depth)?;
        if !holds && self.checks.met < depth {
            // An open check this one relied on may still succeed.
            self.checks.found.remove(&key);
            self.checks.met = self.checks.met.min(met);
        } else {
            self.checks.found.insert(key, Check::Known(holds));
            self.checks.met = met;
        }
        Ok(holds)
    }

    fn holds_unchecked(&mut self, schema: &'a Json, value: &'a Json, depth: usize) -> Result<bool> {
        let schema = self.keywords(schema)?;
        if schema.nullable && *value == Json::Null {
            return Ok(true);
        }
        if !self.fits(&schema, value, depth)? {
            return Ok(false);
        }
        if let Some(allowed) = schema.values {
            let value = self.bytes(value)?;
            let mut any = false;
            for allowed in allowed {
                self.spend(1)?;
                any = any || self.bytes(allowed)? == value;
            }
            if !any {
                return Ok(false);
            }
        }
        for part in schema.target.into_iter().chain(schema.all_of.unwrap_or_default()) {
            if !self.holds(part, value, depth + 1)? {
                return Ok(false);
            }
        }
        for alternatives in &schema.any {
            let mut any = false;
            for alternative in *alternatives {
                any = any || self.holds(alternative, value, depth + 1)?;
            }
            if !any {
                return Ok(false);
            }
        }
        Ok(true)
    }
}
