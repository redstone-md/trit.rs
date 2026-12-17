//! `extract`: the fields of a short note, as a JSON object or a tool call.

mod answer;
mod domains;
mod fields;
mod pools;
mod records;
#[cfg(test)]
mod tests;

use std::ops::RangeInclusive;

use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use self::fields::FieldKind;
use self::records::{domain, Note, Shape, Style};
use crate::improve::{Problem, Task, TaskFamily, Verdict};
use crate::inference::json::Json;
use crate::inference::{tools_system, TOOL_CALL_CLOSE, TOOL_CALL_OPEN};

/// Extracting the fields of a short generated note about an order, a
/// meeting or a payment, some given next to a second value of their kind
/// that the field's description rules out. Levels `json2` to `json6` ask
/// for a JSON object of 2 to 6 fields; `call2` to `call6` offer a tool in
/// the system message, laid out as `trit serve` lays out a request's
/// tools, and ask for one call of it. The reply is the object or the call
/// alone (a JSON object may be fenced); values are compared by meaning
/// (`14.5` is `14.50`, names ignore case and spacing). At the 6-field
/// levels a field may be absent from the note, and is then `null`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Extract;

/// How a reply gives the fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Form {
    /// A JSON object.
    Json,
    /// A call of the offered tool.
    Call,
}

/// A level: its name, the form of its replies and the note it asks about.
struct Level {
    name: &'static str,
    form: Form,
    shape: Shape,
}

const fn level(name: &'static str, form: Form, fields: usize, distractors: usize, extras: usize, style: Style, absent: bool) -> Level {
    Level { name, form, shape: Shape { fields, distractors, extras, style, absent } }
}

/// The levels, numbered from 1: a ladder of JSON levels, then one of call
/// levels, so that a range of names selects a form.
const LEVELS: [Level; 8] = [
    level("json2", Form::Json, 2, 0, 0, Style::Plain, false),
    level("json3", Form::Json, 3, 1, 0, Style::Dates, false),
    level("json4", Form::Json, 4, 2, 1, Style::Free, false),
    level("json6", Form::Json, 6, 3, 2, Style::Free, true),
    level("call2", Form::Call, 2, 0, 0, Style::Plain, false),
    level("call3", Form::Call, 3, 1, 0, Style::Dates, false),
    level("call4", Form::Call, 4, 2, 1, Style::Free, false),
    level("call6", Form::Call, 6, 3, 2, Style::Free, true),
];

/// The line that lets a reply leave a field out.
const NULL_LINE: &str = "Use null for a field the note does not give.";

impl Extract {
    /// Name of the family in specs.
    pub const NAME: &'static str = "extract";
}

/// The level numbered `level`, clamped to the levels.
fn level_of(level: u32) -> &'static Level {
    &LEVELS[(level.clamp(1, LEVELS.len() as u32) - 1) as usize]
}

impl TaskFamily for Extract {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn levels(&self) -> RangeInclusive<u32> {
        1..=LEVELS.len() as u32
    }

    fn level_name(&self, level: u32) -> String {
        level_of(level).name.to_string()
    }

    /// Names only: `extract:2` would read as "2 fields" but be `json3`.
    fn parse_level(&self, name: &str) -> Option<u32> {
        self.levels().find(|&l| self.level_name(l) == name)
    }

    fn generate(&self, rng: &mut StdRng, level: u32) -> Problem {
        let level = level_of(level);
        let note = Note::draw(rng, level.shape);
        let gold = Gold::of(&note, level.form, level.shape.absent);
        let value = serde_json::to_value(&gold).expect("a gold value serializes");
        match level.form {
            Form::Json => Problem::user(question_json(&note, gold.nullable), value),
            Form::Call => {
                let tools = [tool_definition(&gold).python()];
                Problem::with_system(tools_system(None, &tools), question_call(&note, gold.nullable), value)
            }
        }
    }

    fn verify(&self, task: &Task, reply: &str) -> Verdict {
        match Gold::deserialize(&task.gold) {
            Ok(gold) => answer::judge(&gold, reply),
            Err(_) => Verdict::default(),
        }
    }

    fn reference_reply(&self, task: &Task) -> Option<String> {
        Gold::deserialize(&task.gold).ok().map(|gold| gold.reference())
    }
}

/// What a reply is checked against: the form, the tool, whether fields may
/// be `null`, the asked fields in the order the prompt lists them, and the
/// distractors the note gives (for analysis; verdicts ignore them).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Gold {
    form: Form,
    tool: String,
    nullable: bool,
    fields: Vec<GoldField>,
    #[serde(default)]
    distractors: Vec<GoldValue>,
}

/// An asked field: its key, its kind and its value (`null` when the note
/// does not give it; amounts as exact decimal strings).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct GoldField {
    key: String,
    kind: FieldKind,
    value: Value,
}

/// A value the note gives next to a field's own.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct GoldValue {
    key: String,
    value: Value,
}

impl Gold {
    /// The gold of `note`, asked in `form`.
    fn of(note: &Note, form: Form, nullable: bool) -> Self {
        let field =
            |(def, value): &(&records::FieldDef, Value)| GoldField { key: def.key.into(), kind: def.source.kind(), value: value.clone() };
        let distractor = |(def, value): &(&records::FieldDef, Value)| GoldValue { key: def.key.into(), value: value.clone() };
        Self {
            form,
            tool: note.domain.tool.into(),
            nullable,
            fields: note.asked.iter().map(field).collect(),
            distractors: note.distractors.iter().map(distractor).collect(),
        }
    }

    /// The asked object with the gold values (amounts as numbers).
    fn object(&self) -> Json {
        Json::Object(self.fields.iter().map(|f| (f.key.clone(), as_json(&f.kind, &f.value))).collect())
    }

    /// A reply that passes: the object, or the call laid out as chat
    /// templates lay out an assistant's tool call.
    fn reference(&self) -> String {
        match self.form {
            Form::Json => self.object().python(),
            Form::Call => {
                let name = Json::String(self.tool.clone()).python();
                format!("{TOOL_CALL_OPEN}\n{{\"name\": {name}, \"arguments\": {}}}\n{TOOL_CALL_CLOSE}", self.object().python())
            }
        }
    }
}

/// A gold value of a field of `kind` as a reply writes it (amounts as numbers).
fn as_json(kind: &FieldKind, value: &Value) -> Json {
    match (kind, value) {
        (FieldKind::Amount, Value::String(s)) => Json::Number(s.clone()),
        (_, v) => Json::parse(&v.to_string()).expect("a gold value is JSON"),
    }
}

/// The tool a call level offers: its name and description, and the asked
/// fields as its parameters, described as the domain describes them.
fn tool_definition(gold: &Gold) -> Json {
    let domain = domain(&gold.tool);
    let about = |key: &str| domain.and_then(|d| d.field(key)).map(|f| f.about);
    let text = |s: &str| Json::String(s.into());
    let parameters = fields::parameters(gold.fields.iter().map(|f| (f.key.as_str(), &f.kind, about(&f.key))), gold.nullable);
    let function = vec![
        ("name".to_string(), text(&gold.tool)),
        ("description".to_string(), text(domain.map_or("", |d| d.description))),
        ("parameters".to_string(), parameters),
    ];
    Json::Object(vec![("type".into(), text("function")), ("function".into(), Json::Object(function))])
}

/// The question of a JSON level: the fields, each with its type and
/// description, then the note.
fn question_json(note: &Note, nullable: bool) -> String {
    let mut out = String::from("Extract these fields from the note below and reply with only a JSON object:\n");
    for (def, _) in &note.asked {
        out.push_str(&format!("- {} ({}): {}\n", def.key, def.source.kind().label(nullable), def.about));
    }
    if nullable {
        out.push_str(NULL_LINE);
        out.push('\n');
    }
    out.push_str(&format!("\nNote: {}", note.text));
    out
}

/// The question of a call level: the fields are the tool's parameters.
fn question_call(note: &Note, nullable: bool) -> String {
    let null = if nullable { format!("\n{NULL_LINE}") } else { String::new() };
    format!("Use the tool to record the {} in this note.{null}\n\nNote: {}", note.domain.noun, note.text)
}
