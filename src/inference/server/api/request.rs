//! Chat completion requests: messages, images, tools, tool choice and
//! response format.

use serde_json::Value;

use super::super::images::{self, ImageRef};
use super::{field, CallStyle};
use crate::inference::json::Json;
use crate::inference::tools::{ResponseFormat, Tool, ToolChoice};
use crate::inference::{ChatMessage, Effort, Role, Schema, ThinkingChoice, ToolCall, IMAGE_PLACEHOLDER};
use crate::{bail, Result, TritError};

/// A parsed chat completion request (besides the [`Params`](super::Params)).
#[derive(Debug, Clone, PartialEq)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<Tool>,
    pub tool_choice: ToolChoice,
    /// `parallel_tool_calls` (default true): more than one call per reply.
    pub parallel_tool_calls: bool,
    /// The tools came as the deprecated `functions`: the reply makes at
    /// most one call, reported as `function_call`.
    pub legacy_functions: bool,
    pub response_format: ResponseFormat,
    /// `chat_template_kwargs.enable_thinking` and `reasoning_effort`.
    pub thinking: ThinkingChoice,
    /// Images of all messages in order; each is an [`IMAGE_PLACEHOLDER`] in its message's content.
    pub images: Vec<ImageRef>,
}

impl ChatRequest {
    /// Read the chat fields of `body`, whose raw bytes are `raw` (tool
    /// definitions and the response schema keep their key order from them).
    pub fn parse(raw: &[u8], body: &Value) -> Result<Self> {
        let needs_order = ["tools", "functions", "response_format"].iter().any(|k| !body[*k].is_null())
            || body["messages"].as_array().is_some_and(|m| m.iter().any(|m| !m["tool_calls"].is_null() || !m["function_call"].is_null()));
        let ordered = match needs_order {
            true => Some(Json::parse(std::str::from_utf8(raw).map_err(|_| TritError::config("the request body is not UTF-8"))?)?),
            false => None,
        };
        let (messages, images) = parse_conversation(body, ordered.as_ref())?;
        let (tools, legacy_functions) = parse_tools(body, ordered.as_ref())?;
        let tool_choice = parse_tool_choice(body, &tools)?;
        let response_format = parse_response_format(ordered.as_ref().and_then(|o| o.get("response_format")))?;
        Ok(Self {
            messages,
            tools,
            tool_choice,
            parallel_tool_calls: !legacy_functions && body["parallel_tool_calls"].as_bool().unwrap_or(true),
            legacy_functions,
            response_format,
            thinking: parse_thinking(body)?,
            images,
        })
    }

    /// How the reply reports its tool calls.
    pub fn call_style(&self) -> CallStyle {
        match (self.tools.is_empty(), self.legacy_functions) {
            (true, _) => CallStyle::None,
            (false, false) => CallStyle::Tools,
            (false, true) => CallStyle::Functions,
        }
    }

    /// The tool definitions to show the model (as the chat template writes them).
    pub fn rendered_tools(&self) -> Vec<String> {
        self.tools.iter().map(|t| t.rendered.clone()).collect()
    }

    /// Tell the model in the system prompt to answer in JSON when the
    /// reply is constrained to JSON (as other OpenAI-compatible servers do).
    pub fn add_format_instruction(&mut self) {
        let ResponseFormat::Json { schema } = &self.response_format else { return };
        if self.tool_choice.requires_call() {
            return;
        }
        let mut note = "Respond with a JSON object only.".to_string();
        if let Some(schema) = schema {
            note.push_str(&format!(" It must match this JSON schema:\n{}", schema.compact()));
        }
        match self.messages.first_mut() {
            Some(m) if m.role == Role::System && !m.content.is_empty() => m.content = format!("{}\n\n{note}", m.content),
            Some(m) if m.role == Role::System => m.content = note,
            _ => self.messages.insert(0, ChatMessage::new(Role::System, note)),
        }
    }
}

/// The `messages` of a chat completion request. `ordered` is the whole
/// body with its key order, for tool call arguments given as objects.
pub fn parse_messages(body: &Value, ordered: Option<&Json>) -> Result<Vec<ChatMessage>> {
    parse_conversation(body, ordered).map(|(messages, _)| messages)
}

/// The `messages` of a chat completion request and the images of their
/// `image_url` parts (see `message_content`).
pub fn parse_conversation(body: &Value, ordered: Option<&Json>) -> Result<(Vec<ChatMessage>, Vec<ImageRef>)> {
    let mut images = Vec::new();
    let items = body["messages"].as_array().ok_or_else(|| TritError::config("'messages' must be an array"))?;
    if items.is_empty() {
        bail!(Config, "'messages' must not be empty");
    }
    let ordered_items = ordered.and_then(|o| o.get("messages")).and_then(Json::as_array);
    let messages = items
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let name = m["role"].as_str().ok_or_else(|| TritError::config(format!("messages[{i}] has no 'role'")))?;
            let role = Role::parse(name).ok_or_else(|| TritError::config(format!("messages[{i}] has an unknown role '{name}'")))?;
            // Only an assistant turn (one that made tool calls) may come without content.
            if role != Role::Assistant && m["content"].is_null() {
                bail!(Config, "messages[{i}] ({name}) has no 'content'");
            }
            let before = images.len();
            let content = message_content(&m["content"], &mut images).map_err(|e| TritError::config(format!("messages[{i}]: {e}")))?;
            if role == Role::System && images.len() > before {
                bail!(Config, "messages[{i}]: system messages cannot contain images");
            }
            let mut message = ChatMessage::new(role, content);
            if role == Role::Assistant {
                message.reasoning = ["reasoning_content", "reasoning"].iter().find_map(|k| m[*k].as_str()).map(String::from);
                let ordered = ordered_items.and_then(|items| items.get(i));
                message.tool_calls = parse_tool_calls(m, ordered).map_err(|e| TritError::config(format!("messages[{i}]: {e}")))?;
            }
            Ok(message)
        })
        .collect::<Result<_>>()?;
    Ok((messages, images))
}

/// The `tool_calls` (or legacy `function_call`) of an assistant message.
fn parse_tool_calls(m: &Value, ordered: Option<&Json>) -> std::result::Result<Vec<ToolCall>, String> {
    let (calls, ordered_calls): (Vec<&Value>, Vec<Option<&Json>>) = match (&m["tool_calls"], &m["function_call"]) {
        (Value::Array(calls), _) => {
            let ordered = ordered.and_then(|o| o.get("tool_calls")).and_then(Json::as_array);
            (
                calls.iter().map(|c| &c["function"]).collect(),
                (0..calls.len()).map(|j| ordered.and_then(|o| o.get(j)?.get("function"))).collect(),
            )
        }
        (Value::Null, Value::Null) => return Ok(Vec::new()),
        (Value::Null, call @ Value::Object(_)) => (vec![call], vec![ordered.and_then(|o| o.get("function_call"))]),
        _ => return Err("'tool_calls' must be an array".into()),
    };
    calls
        .iter()
        .zip(ordered_calls)
        .map(|(f, ordered)| {
            let name = f["name"].as_str().ok_or("a tool call has no function name")?.to_string();
            let arguments = match (&f["arguments"], ordered.and_then(|o| o.get("arguments"))) {
                (Value::String(s), _) => s.clone(),
                (Value::Null, _) => "{}".to_string(),
                (_, Some(o)) => o.python(),
                (v, None) => v.to_string(),
            };
            Ok(ToolCall { name, arguments })
        })
        .collect()
}

/// The `tools` (or legacy `functions`) of a request, and whether they were `functions`.
fn parse_tools(body: &Value, ordered: Option<&Json>) -> Result<(Vec<Tool>, bool)> {
    let (key, legacy) = match (&body["tools"], &body["functions"]) {
        (Value::Null, Value::Null) => return Ok((Vec::new(), false)),
        (Value::Null, _) => ("functions", true),
        _ => ("tools", false),
    };
    let items = body[key].as_array().ok_or_else(|| TritError::config(format!("'{key}' must be an array")))?;
    let ordered = ordered.and_then(|o| o.get(key)).and_then(Json::as_array).unwrap_or_default();
    let mut tools: Vec<Tool> = Vec::new();
    let mut schemas = Schema::any();
    for (i, item) in items.iter().enumerate() {
        let at = |what: &str| TritError::config(format!("{key}[{i}]: {what}"));
        let function = if legacy { item } else { &item["function"] };
        if !legacy && item["type"].as_str().is_some_and(|t| t != "function") {
            return Err(at("only tools of type 'function' are supported"));
        }
        if !function.is_object() {
            return Err(at("a tool needs a 'function' object"));
        }
        let name = function["name"].as_str().filter(|n| !n.is_empty()).ok_or_else(|| at("a function needs a 'name'"))?;
        if tools.iter().any(|t| t.name == name) {
            return Err(at(&format!("the function name '{name}' is used twice")));
        }
        let parameters = match &function["parameters"] {
            Value::Null => serde_json::json!({ "type": "object", "properties": {} }),
            p @ (Value::Object(_) | Value::Bool(_)) => p.clone(),
            _ => return Err(at("'parameters' must be a JSON schema object")),
        };
        schemas.add(&Json::from_value(&parameters), false).map_err(|e| at(&format!("invalid 'parameters' schema: {e}")))?;
        let tool = ordered.get(i).cloned().unwrap_or(Json::Null);
        let tool =
            if legacy { Json::Object(vec![("type".into(), Json::String("function".into())), ("function".into(), tool)]) } else { tool };
        tools.push(Tool { name: name.to_string(), parameters, rendered: tool.python() });
    }
    Ok((tools, legacy))
}

/// The `tool_choice` (or legacy `function_call`) of a request.
fn parse_tool_choice(body: &Value, tools: &[Tool]) -> Result<ToolChoice> {
    let value = if body["tool_choice"].is_null() { &body["function_call"] } else { &body["tool_choice"] };
    let choice = match value {
        Value::Null => ToolChoice::Auto,
        Value::String(s) => match s.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" | "any" => ToolChoice::Required,
            other => bail!(Config, "unknown tool_choice '{other}' (expected auto, none, required or a function)"),
        },
        Value::Object(_) if value["type"] == "allowed_tools" => parse_allowed_tools(value)?,
        Value::Object(_) => {
            let name = value["function"]["name"].as_str().or_else(|| value["name"].as_str());
            ToolChoice::Function(name.ok_or_else(|| TritError::config("tool_choice names no function"))?.to_string())
        }
        _ => bail!(Config, "'tool_choice' must be a string or an object"),
    };
    if choice == ToolChoice::Required && tools.is_empty() {
        bail!(Config, "tool_choice 'required' needs tools");
    }
    if let Some(name) = choice.names().iter().find(|name| !tools.iter().any(|t| t.name == **name)) {
        bail!(Config, "tool_choice names the function '{name}', which is not among the tools");
    }
    Ok(choice)
}

/// A `tool_choice` of type `allowed_tools`: its mode and tools in a member
/// of that name (chat completions), or beside the type (as in the responses API).
fn parse_allowed_tools(choice: &Value) -> Result<ToolChoice> {
    let allowed = field(choice, "allowed_tools").unwrap_or(choice);
    let required = match allowed["mode"].as_str() {
        Some("auto") => false,
        Some("required") => true,
        _ => bail!(Config, "the mode of 'allowed_tools' must be auto or required"),
    };
    let tools = allowed["tools"].as_array().filter(|t| !t.is_empty());
    let tools = tools.ok_or_else(|| TritError::config("'allowed_tools' needs a list of 'tools' that is not empty"))?;
    let name = |tool: &Value| tool["function"]["name"].as_str().or_else(|| tool["name"].as_str()).map(String::from);
    let names = tools.iter().map(|t| name(t).ok_or_else(|| TritError::config("a tool of 'allowed_tools' names no function")));
    Ok(ToolChoice::Allowed { names: names.collect::<Result<_>>()?, required })
}

/// What a request says about reasoning: `enable_thinking` of
/// `chat_template_kwargs` goes before `reasoning_effort`, whose value `none`
/// turns it off and any other one on.
fn parse_thinking(body: &Value) -> Result<ThinkingChoice> {
    let effort = match field(body, "reasoning_effort") {
        None => None,
        Some(v) => match v.as_str() {
            Some("none") => Some(None),
            Some("minimal" | "low") => Some(Some(Effort::Low)),
            Some("medium") => Some(Some(Effort::Medium)),
            Some("high" | "xhigh" | "max") => Some(Some(Effort::High)),
            _ => bail!(Config, "'reasoning_effort' must be none, minimal, low, medium, high, xhigh or max"),
        },
    };
    let enabled = match field(body, "chat_template_kwargs") {
        None => None,
        Some(kwargs @ Value::Object(_)) => field(kwargs, "enable_thinking")
            .map(|v| v.as_bool().ok_or_else(|| TritError::config("'enable_thinking' must be true or false")))
            .transpose()?,
        Some(_) => bail!(Config, "'chat_template_kwargs' must be an object"),
    };
    Ok(ThinkingChoice { enabled: enabled.or(effort.map(|e| e.is_some())), effort: effort.flatten() })
}

/// A `response_format`: `text`, `json_object` or `json_schema` (also a
/// llama.cpp-style `schema` next to the type).
fn parse_response_format(format: Option<&Json>) -> Result<ResponseFormat> {
    let Some(format) = given(format) else { return Ok(ResponseFormat::Text) };
    if !matches!(format, Json::Object(_)) {
        bail!(Config, "'response_format' must be an object");
    }
    let schema = |s: Option<&Json>| -> Result<Option<Json>> {
        match given(s) {
            None => Ok(None),
            Some(s @ (Json::Object(_) | Json::Bool(_))) => {
                Schema::compile_ordered(s).map_err(|e| TritError::config(format!("invalid response_format schema: {e}")))?;
                Ok(Some(s.clone()))
            }
            Some(_) => bail!(Config, "the response_format schema must be a JSON schema object"),
        }
    };
    match format.get("type").and_then(Json::as_str) {
        Some("text") => Ok(ResponseFormat::Text),
        Some("json_object") => Ok(ResponseFormat::Json { schema: schema(format.get("schema"))? }),
        Some("json_schema") => {
            let named = given(format.get("json_schema").and_then(|s| s.get("schema")));
            let schema = schema(named.or(format.get("schema")))?.ok_or_else(|| TritError::config("json_schema needs a 'schema'"))?;
            Ok(ResponseFormat::Json { schema: Some(schema) })
        }
        _ => bail!(Config, "response_format type must be text, json_object or json_schema"),
    }
}

/// A field that is set: `null` is the same as leaving it out.
fn given(field: Option<&Json>) -> Option<&Json> {
    field.filter(|v| **v != Json::Null)
}

/// Text of a message `content`: a string, `null` (assistant tool calls) or
/// an array of parts. Text parts alone are joined by newlines; with images
/// (appended to `images`) the parts are concatenated, every image as an
/// [`IMAGE_PLACEHOLDER`], and the result trimmed, as the chat template of
/// Qwen3.5 lays them out.
fn message_content(content: &Value, images: &mut Vec<ImageRef>) -> std::result::Result<String, String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let parts = parts.iter().map(part_content).collect::<std::result::Result<Vec<_>, _>>()?;
            let texts: Option<Vec<&str>> = parts.iter().map(|p| if let Part::Text(t) = p { Some(*t) } else { None }).collect();
            if let Some(texts) = texts {
                return Ok(texts.join("\n"));
            }
            let mut out = String::new();
            for part in parts {
                match part {
                    Part::Text(t) => out.push_str(t),
                    Part::Image(image) => {
                        out.push_str(IMAGE_PLACEHOLDER);
                        images.push(image);
                    }
                }
            }
            Ok(out.trim().to_string())
        }
        _ => Err("'content' must be a string or an array of parts".into()),
    }
}

/// One content part.
enum Part<'a> {
    Text(&'a str),
    Image(ImageRef),
}

fn part_content(part: &Value) -> std::result::Result<Part<'_>, String> {
    if let Some(s) = part.as_str() {
        return Ok(Part::Text(s));
    }
    match part["type"].as_str().unwrap_or("text") {
        "text" | "input_text" | "output_text" => {
            part["text"].as_str().map(Part::Text).ok_or_else(|| "a text part has no 'text' string".into())
        }
        "image_url" | "input_image" => images::parse_part(part).map(Part::Image),
        other => Err(format!("content parts of type '{other}' are not supported (text and image_url only)")),
    }
}
