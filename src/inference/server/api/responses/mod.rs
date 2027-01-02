//! `/v1/responses`: OpenAI's Responses API, served as chat completions.
//!
//! A request is rewritten as the chat completion request it amounts to
//! ([`ResponsesRequest`]), its reply reported as output items
//! ([`ResponsesDialect`]), and what clients may refer to later kept in
//! memory ([`KeptResponses`]).

mod kept;
mod reply;

pub use kept::KeptResponses;
pub use reply::ResponsesDialect;

use std::sync::Arc;

use serde_json::{json, Value};

use crate::inference::json::Json;
use crate::{bail, Result, TritError};

/// An item of a conversation: a message, reasoning, a call or its output.
pub type Item = Arc<Json>;

/// Fields rewritten for the chat request, or that mean something else there.
const OWN_KEYS: [&str; 15] = [
    "input",
    "instructions",
    "tools",
    "reasoning",
    "text",
    "max_output_tokens",
    "previous_response_id",
    "messages",
    "functions",
    "function_call",
    "response_format",
    "n",
    "logprobs",
    "top_logprobs",
    "prompt",
];

/// A parsed request.
#[derive(Debug, Clone)]
pub struct ResponsesRequest {
    /// The body of the same request to `/v1/chat/completions`.
    pub chat: Vec<u8>,
    /// The whole conversation: that of the previous response, then the input.
    pub items: Vec<Item>,
    /// Keep the response for later requests (`store`, unless it is false).
    pub store: bool,
    /// Report the reasoning as its summary, which the client asked for
    /// (there is no other summary), rather than as its text.
    pub summary: bool,
    /// The response object with what it repeats of the request.
    pub echo: Value,
}

impl ResponsesRequest {
    /// Read the request body `raw`, which may refer to what is `kept`.
    pub fn parse(raw: &[u8], kept: &KeptResponses) -> Result<Self> {
        let text = std::str::from_utf8(raw).map_err(|_| TritError::config("the request body is not UTF-8"))?;
        let body = Json::parse(text)?;
        if !matches!(body, Json::Object(_)) {
            bail!(Config, "the request body must be a JSON object");
        }
        let field = |key: &str| body.get(key).filter(|v| **v != Json::Null);
        for key in ["background", "conversation", "prompt"] {
            if field(key).is_some_and(|v| *v != Json::Bool(false)) {
                bail!(Config, "'{key}' is not supported");
            }
        }
        let mut items = match field("previous_response_id") {
            None => Vec::new(),
            Some(id) => {
                let id = id.as_str().ok_or_else(|| TritError::config("'previous_response_id' must be a string"))?;
                kept.conversation(id).ok_or_else(|| not_kept("the previous response", id))?
            }
        };
        items.extend(parse_input(field("input"), kept)?);
        let summary = field("reasoning").is_some_and(|r| {
            ["summary", "generate_summary"].iter().any(|k| r.get(k).is_some_and(|v| *v != Json::Null && v.as_str() != Some("none")))
        });
        Ok(Self {
            chat: chat_body(&body, &items)?.compact().into_bytes(),
            store: field("store") != Some(&Json::Bool(false)),
            summary,
            echo: echo(&body.to_value()),
            items,
        })
    }
}

fn not_kept(what: &str, id: &str) -> TritError {
    TritError::config(format!(
        "{what} '{id}' is not kept (any more): the server keeps the latest responses in memory only; \
         send the whole conversation as 'input' (with 'store': false, clients do so by themselves)"
    ))
}

/// The items of `input`: a string is a message of the user, and references
/// are replaced by the items `kept`.
fn parse_input(input: Option<&Json>, kept: &KeptResponses) -> Result<Vec<Item>> {
    match input {
        None => Ok(Vec::new()),
        Some(Json::String(_)) => Ok(vec![Arc::new(message("user", input.cloned()))]),
        Some(Json::Array(items)) => items
            .iter()
            .map(|item| match item.get("type").and_then(Json::as_str) {
                Some("item_reference") => {
                    let id = item.get("id").and_then(Json::as_str).ok_or_else(|| TritError::config("an item_reference has no 'id'"))?;
                    kept.item(id).ok_or_else(|| not_kept("the item", id))
                }
                _ => Ok(Arc::new(item.clone())),
            })
            .collect(),
        Some(_) => bail!(Config, "'input' must be a string or an array of items"),
    }
}

fn string(text: impl Into<String>) -> Json {
    Json::String(text.into())
}

fn object<const N: usize>(members: [(&str, Json); N]) -> Json {
    Json::Object(members.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

/// A chat message (`content`: `null` when there is none).
fn message(role: &str, content: Option<Json>) -> Json {
    object([("role", string(role)), ("content", content.unwrap_or(Json::Null))])
}

/// The chat completion request that the request `body` with the
/// conversation `items` amounts to. Fields of the same meaning in both
/// (`stream`, sampling, `tool_choice`, ...) are checked there.
fn chat_body(body: &Json, items: &[Item]) -> Result<Json> {
    let field = |key: &str| body.get(key).filter(|v| **v != Json::Null);
    let mut members: Vec<(String, Json)> =
        body.members().into_iter().filter(|(k, _)| !OWN_KEYS.contains(k)).map(|(k, v)| (k.to_string(), v.clone())).collect();
    let mut add = |key: &str, value: Json| members.push((key.to_string(), value));
    let mut messages: Vec<Json> = field("instructions").map(|i| message("system", Some(i.clone()))).into_iter().collect();
    messages.extend(chat_messages(items)?);
    add("messages", Json::Array(messages));
    if let Some(tools) = field("tools") {
        add("tools", chat_tools(tools));
    }
    if let Some(effort) = field("reasoning").and_then(|r| r.get("effort")) {
        add("reasoning_effort", effort.clone());
    }
    if let Some(format) = field("text").and_then(|t| t.get("format")) {
        add("response_format", format.clone());
    }
    if let Some(max) = field("max_output_tokens") {
        add("max_completion_tokens", max.clone());
    }
    Ok(Json::Object(members))
}

/// The functions among `tools` as chat completions describe them. Other
/// tools (web search, ...) run at OpenAI: the model is not told of them.
fn chat_tools(tools: &Json) -> Json {
    // Anything but an array is refused with the chat request.
    let Some(tools) = tools.as_array() else { return tools.clone() };
    let functions = tools.iter().filter(|t| t.get("type").and_then(Json::as_str) == Some("function"));
    let chat_tool = |tool: &Json| {
        if tool.get("function").is_some() {
            return tool.clone();
        }
        let given = ["name", "description", "parameters"].into_iter().filter_map(|k| Some((k.to_string(), tool.get(k)?.clone())));
        object([("type", string("function")), ("function", Json::Object(given.filter(|(_, v)| *v != Json::Null).collect()))])
    };
    Json::Array(functions.map(chat_tool).collect())
}

/// The turn of the assistant that consecutive items make up.
#[derive(Default)]
struct Turn {
    reasoning: String,
    content: Option<Json>,
    calls: Vec<Json>,
}

impl Turn {
    /// The reply itself has started, not only the reasoning before it.
    fn has_reply(&self) -> bool {
        self.content.is_some() || !self.calls.is_empty()
    }

    /// Move the turn, if there is one, to the end of `messages`.
    fn end(&mut self, messages: &mut Vec<Json>) {
        let Self { reasoning, content, calls } = std::mem::take(self);
        if reasoning.is_empty() && content.is_none() && calls.is_empty() {
            return;
        }
        let mut turn = vec![("role".to_string(), string("assistant")), ("content".to_string(), content.unwrap_or(Json::Null))];
        if !reasoning.is_empty() {
            turn.push(("reasoning_content".into(), string(reasoning)));
        }
        if !calls.is_empty() {
            turn.push(("tool_calls".into(), Json::Array(calls)));
        }
        messages.push(Json::Object(turn));
    }
}

/// The chat messages that `items` amount to.
fn chat_messages(items: &[Item]) -> Result<Vec<Json>> {
    let (mut messages, mut turn) = (Vec::new(), Turn::default());
    for (i, item) in items.iter().enumerate() {
        let text = |key: &str| item.get(key).and_then(Json::as_str);
        let needed = |key: &str| text(key).map(string).ok_or_else(|| TritError::config(format!("input[{i}] has no '{key}'")));
        match text("type").unwrap_or("message") {
            "message" if text("role") == Some("assistant") => {
                if turn.has_reply() {
                    turn.end(&mut messages);
                }
                turn.content = item.get("content").cloned();
            }
            "message" => {
                turn.end(&mut messages);
                let role = text("role").ok_or_else(|| TritError::config(format!("input[{i}] has no 'role'")))?;
                messages.push(message(role, item.get("content").cloned()));
            }
            "reasoning" => {
                if turn.has_reply() {
                    turn.end(&mut messages);
                }
                turn.reasoning.push_str(&reasoning_text(item));
            }
            "function_call" => {
                let function = object([("name", needed("name")?), ("arguments", needed("arguments")?)]);
                turn.calls.push(object([("id", needed("call_id")?), ("type", string("function")), ("function", function)]));
            }
            "function_call_output" => {
                turn.end(&mut messages);
                let id = needed("call_id")?;
                let content = item.get("output").cloned().unwrap_or(Json::Null);
                messages.push(object([("role", string("tool")), ("tool_call_id", id), ("content", content)]));
            }
            other => bail!(Config, "input[{i}]: items of type '{other}' are not supported"),
        }
    }
    turn.end(&mut messages);
    Ok(messages)
}

/// The text of a `reasoning` item, or else its summary.
fn reasoning_text(item: &Json) -> String {
    let parts = |key: &str| {
        let parts = item.get(key).and_then(Json::as_array).unwrap_or_default();
        parts.iter().filter_map(|p| p.get("text").and_then(Json::as_str)).collect::<Vec<_>>().join("\n\n")
    };
    Some(parts("content")).filter(|t| !t.is_empty()).unwrap_or_else(|| parts("summary"))
}

/// The response object's fields that repeat those of the request `body`.
fn echo(body: &Value) -> Value {
    let mut echo = json!({
        "instructions": null, "max_output_tokens": null, "metadata": {}, "parallel_tool_calls": true, "previous_response_id": null,
        "reasoning": { "effort": null, "summary": null }, "store": true, "temperature": null, "text": { "format": { "type": "text" } },
        "tool_choice": "auto", "tools": [], "top_p": null, "truncation": "disabled",
    });
    let fields = echo.as_object_mut().into_iter().flatten();
    fields.filter(|(key, _)| !body[key.as_str()].is_null()).for_each(|(key, value)| *value = body[key.as_str()].clone());
    echo
}

#[cfg(test)]
mod tests;
