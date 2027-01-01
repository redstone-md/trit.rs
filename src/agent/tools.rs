//! What an agent can do: the tools that the model is told of, and calling them.

use serde::Deserialize;
use serde_json::{json, Value};

use super::shell::Shell;
use super::workspace::Workspace;
use crate::inference::json::Json;
use crate::inference::tools::Tool;
use crate::Result;

/// The tools of an agent on one project.
#[derive(Debug, Clone)]
pub struct Toolbox {
    pub workspace: Workspace,
    pub shell: Shell,
}

/// A call as the model makes it.
#[derive(Debug, Deserialize)]
#[serde(tag = "name", content = "arguments", rename_all = "snake_case")]
enum Call {
    ListFiles {
        #[serde(default)]
        path: Option<String>,
    },
    ReadFile {
        path: String,
        #[serde(default)]
        from_line: Option<usize>,
        #[serde(default)]
        to_line: Option<usize>,
    },
    EditFile {
        path: String,
        old: String,
        new: String,
    },
    WriteFile {
        path: String,
        content: String,
    },
    Run {
        command: String,
    },
}

impl Toolbox {
    /// The definitions of the tools. They are short, since every task
    /// starts with reading them.
    pub fn definitions() -> Result<Vec<Tool>> {
        let string = json!({ "type": "string" });
        let line = json!({ "type": "integer", "minimum": 1 });
        [
            ("list_files", "List the files below a directory (default: the project).", json!({ "path": string }), &[][..]),
            (
                "read_file",
                "Show a file, or some of its lines (at most 200 at once).",
                json!({ "path": string, "from_line": line, "to_line": line }),
                &["path"],
            ),
            (
                "edit_file",
                "Replace text in a file. `old` must be exactly as in the file and occur there once.",
                json!({ "path": string, "old": string, "new": string }),
                &["path", "old", "new"],
            ),
            ("write_file", "Write a whole new file (or replace one).", json!({ "path": string, "content": string }), &["path", "content"]),
            ("run", "Run a shell command in the project, such as its tests or grep.", json!({ "command": string }), &["command"]),
        ]
        .into_iter()
        .map(|(name, description, properties, required)| {
            let parameters = json!({ "type": "object", "properties": properties, "required": required, "additionalProperties": false });
            let function = json!({ "name": name, "description": description, "parameters": parameters });
            let definition = json!({ "type": "function", "function": function });
            Ok(Tool { name: name.into(), parameters, rendered: Json::parse(&definition.to_string())?.python() })
        })
        .collect()
    }

    /// Do what the call of `name` with the JSON text `arguments` asks, and
    /// tell the model what came of it. Fails only if no command can run.
    pub fn call(&self, name: &str, arguments: &str) -> Result<String> {
        let call = serde_json::from_str::<Value>(arguments).and_then(|a| serde_json::from_value(json!({ "name": name, "arguments": a })));
        let files = &self.workspace;
        let done = match call {
            Ok(Call::Run { command }) => return Ok(self.shell.run(&command)?.describe()),
            Ok(Call::ListFiles { path }) => files.list(path.as_deref().unwrap_or(".")),
            Ok(Call::ReadFile { path, from_line, to_line }) => files.read(&path, from_line, to_line),
            Ok(Call::EditFile { path, old, new }) => files.edit(&path, &old, &new),
            Ok(Call::WriteFile { path, content }) => files.write(&path, &content),
            Err(e) => Err(e.into()),
        };
        Ok(done.unwrap_or_else(|e| {
            let text = e.to_string();
            format!("Error: {}", text.strip_prefix("configuration error: ").unwrap_or(&text))
        }))
    }
}
