//! Tool calls as the XML that Qwen3.5 and Ternary-Bonsai 27B, 2 and 2.5 are
//! trained to write: string arguments as they are, others as JSON.
//!
//! ```text
//! <function=edit>
//! <parameter=path>
//! src/main.rs
//! </parameter>
//! <parameter=line>
//! 12
//! </parameter>
//! </function>
//! ```
//!
//! `XmlMachine` is both the constraint on the text and what
//! `XmlReader` reads it with, so that a call is always taken as it was
//! checked. A line that starts with `</parameter>` ends the value if the call
//! goes on from there, with whitespace and then `</function>` or the tag of a
//! parameter that may come next. Other text there belongs to the string, but
//! not another tag, unless the string opened what the line closes. A value
//! that its schema admits as JSON other than a string is that, if the call can
//! go on with it, else the string it spells.

mod closing;
mod function;
mod machine;
mod reader;
mod shortest;
#[cfg(test)]
mod tests;
mod texts;
mod value;

use std::sync::Arc;

use serde_json::Value;

use super::super::grammar::{Schema, Work};
use super::super::json::Json;
use crate::Result;
use function::Function;
pub(super) use machine::XmlMachine;
pub(super) use reader::{Read, XmlReader};

/// What the tag of a parameter starts with.
const PARAM_START: &str = "<parameter=";
/// What may end a value.
const VALUE_END: &str = "\n</parameter>";
/// What ends a call.
const FUNCTION_END: &str = "</function>";

/// The functions that calls may name, with their parameters.
#[derive(Debug, Clone)]
pub struct XmlCalls {
    schema: Arc<Schema>,
    functions: Vec<Function>,
}

impl XmlCalls {
    /// Calls of functions with these names and parameter schemas, in replies
    /// that end at any of `stops`. Fails for an invalid schema, for names
    /// that the format cannot spell and for calls that hold a stop string.
    pub fn new<'a>(tools: impl IntoIterator<Item = (&'a str, &'a Value)>, stops: &[String]) -> Result<Self> {
        let mut schema = Schema::any();
        let mut roots = Vec::new();
        for (name, parameters) in tools {
            // Compiled as a whole: the parameters may refer to each other.
            roots.push((name, schema.add(&Json::from_value(parameters), false)?));
        }
        let schema = Arc::new(schema);
        let mut work = Work::default();
        let functions = roots.into_iter().map(|(name, root)| Function::new(&schema, name, root, &mut work)).collect::<Result<Vec<_>>>()?;
        functions.iter().try_for_each(|f| f.check_stops(stops))?;
        Ok(Self { schema, functions })
    }

    /// Have completions fill strings, and names, with `filler`.
    pub(super) fn fill_with(calls: &mut Arc<Self>, filler: u8) {
        if calls.schema.filler() != filler {
            let calls = Arc::make_mut(calls);
            Schema::fill_with(&mut calls.schema, filler);
            // What was not too much work before is not now, but for schemas
            // made to be: their completions stay as they were, and valid.
            let mut work = Work::default();
            calls.functions.iter_mut().for_each(|f| _ = f.write_shortest(&f.nodes(), &calls.schema, &mut work));
        }
    }
}
