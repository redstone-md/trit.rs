//! [`Texts`]: the values of a parameter for every kind of arguments, by their text.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use super::super::super::grammar::{is_ws, NodeId, Schema, Work, MAX_WS};
use super::shortest::{KindSet, Nodes};
use super::value::Reading;
use crate::Result;

/// The values that the schemas of a parameter admit. Many kinds of arguments
/// may name a value of their own for it, so these are looked up.
pub(super) struct Texts {
    /// The kinds that name a value in `enum` or `const`: strings, and other JSON.
    pub(super) strings: HashMap<String, KindSet>,
    json: HashMap<String, KindSet>,
    pub(super) free: Vec<Free>,
}

/// A schema that names no values.
pub(super) struct Free {
    leaf: NodeId,
    pub(super) reading: Reading,
    kinds: KindSet,
}

impl Texts {
    pub(super) fn new(schema: &Arc<Schema>, nodes: &Nodes, work: &mut Work) -> Result<Self> {
        let mut leaves: BTreeMap<NodeId, KindSet> = BTreeMap::new();
        for (node, kinds) in nodes {
            schema.leaves(node).iter().for_each(|&leaf| *leaves.entry(leaf).or_default() |= kinds);
        }
        let mut texts = Self { strings: HashMap::new(), json: HashMap::new(), free: Vec::new() };
        for (leaf, kinds) in leaves {
            let Some(values) = schema.named(leaf) else {
                texts.free.push(Free { leaf, reading: Reading::new(schema, leaf), kinds });
                continue;
            };
            for value in values {
                work.spend_text(value.len())?;
                let named = match serde_json::from_slice(value) {
                    Ok(string) => texts.strings.entry(string),
                    Err(_) => texts.json.entry(String::from_utf8_lossy(value).into_owned()),
                };
                *named.or_default() |= kinds;
            }
        }
        Ok(texts)
    }

    /// The kinds that name `text`: as JSON, and as a string.
    fn named(&self, text: &str) -> (KindSet, KindSet) {
        let kinds = |of: &HashMap<String, KindSet>, text| of.get(text).copied().unwrap_or_default();
        // (Whitespace after the value would be no part of it.)
        let value = text.trim_start_matches(|c| u8::try_from(c).is_ok_and(is_ws));
        let json = if text.len() - value.len() <= usize::from(MAX_WS) { kinds(&self.json, value) } else { 0 };
        (json, kinds(&self.strings, text))
    }

    /// Whether `text` is a value that is JSON (`Some(true)`), or else a
    /// string; `free` has read it.
    pub(super) fn reads(&self, text: &str, free: &[Reading]) -> Option<bool> {
        let (json, string) = self.named(text);
        let json = json != 0 || free.iter().any(Reading::is_json);
        let string = string != 0 || free.iter().any(Reading::is_text);
        json.then_some(true).or_else(|| string.then_some(false))
    }

    /// The kinds that read `text` as JSON, `own` among them, and those that
    /// read it as a string.
    pub(super) fn kinds(&self, text: &str, own: KindSet, schema: &Schema, work: &mut Work) -> Result<(KindSet, KindSet)> {
        let (mut json, mut string) = self.named(text);
        json |= own;
        let chars = text.chars().count();
        for free in &self.free {
            if free.kinds & !json == 0 {
                continue;
            }
            work.spend_text(text.len())?;
            if free.reading.json_only().whole_within(work, text.as_bytes())?.is_some() {
                json |= free.kinds;
            } else if schema.takes_text(free.leaf, chars) {
                string |= free.kinds;
            }
        }
        Ok((json, string & !json))
    }
}
