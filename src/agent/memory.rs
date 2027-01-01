//! What an agent remembers: the whole conversation, which can be told again
//! in less space once the context is full.

use serde_json::Value;

use crate::inference::tools::ParsedReply;
use crate::inference::{ChatMessage, Role, ToolCall};

/// Bytes kept of an old result (its start), and of old reasoning (its end, where it concludes).
const RESULT: usize = 300;
const REASONING: usize = 400;
/// Bytes kept of each text in the arguments of an old call, when those are cut too.
const ARGUMENT: usize = 300;
/// How to tell it, in order, until it fits.
const LEVELS: [Level; 5] = [
    Level { recent: 6, old: Old::Cut },
    Level { recent: 3, old: Old::Cut },
    Level { recent: 3, old: Old::CutCalls },
    Level { recent: 3, old: Old::Forgotten },
    Level { recent: 1, old: Old::Forgotten },
];

/// How much of a conversation to keep.
struct Level {
    /// The last replies kept as they were, with their results.
    recent: usize,
    /// What becomes of those before.
    old: Old,
}

#[derive(Clone, Copy, PartialEq)]
enum Old {
    /// Results and reasoning are cut.
    Cut,
    /// The arguments of calls are cut too.
    CutCalls,
    /// All that follows the task is left out.
    Forgotten,
}

/// The messages of a conversation.
#[derive(Debug, Clone, Default)]
pub(super) struct Memory {
    messages: Vec<ChatMessage>,
}

impl Memory {
    pub fn add(&mut self, messages: impl IntoIterator<Item = ChatMessage>) {
        self.messages.extend(messages);
    }

    pub fn add_reply(&mut self, reply: &ParsedReply) {
        let calls = reply.calls.iter().map(|(_, name, arguments)| ToolCall { name: name.clone(), arguments: arguments.clone() });
        self.messages.push(ChatMessage {
            reasoning: Some(reply.reasoning.clone()).filter(|r| !r.is_empty()),
            tool_calls: calls.collect(),
            ..ChatMessage::new(Role::Assistant, reply.content.as_str())
        });
    }

    /// The conversation in ever fewer words: what is old is cut or
    /// left out, but never the task.
    pub fn shortened(&self) -> impl Iterator<Item = Vec<ChatMessage>> + '_ {
        LEVELS.iter().map(|level| {
            let replies: Vec<usize> = (0..self.messages.len()).filter(|&i| self.messages[i].role == Role::Assistant).collect();
            let forgotten = replies.len().saturating_sub(level.recent);
            let Some(&recent) = replies.get(forgotten).filter(|_| forgotten > 0) else { return self.messages.clone() };
            let (old, recent) = self.messages.split_at(recent);
            let mut told: Vec<_> = match level.old {
                Old::Forgotten => old[..replies[0]].to_vec(),
                kept => old.iter().map(|m| shorten(m, kept == Old::CutCalls)).collect(),
            };
            if let (Old::Forgotten, Some(task)) = (level.old, told.last_mut()) {
                let note =
                    format!("\n\n(Your first {forgotten} steps were left out to save space. See what you changed before you go on.)");
                task.content.push_str(&note);
            }
            told.extend_from_slice(recent);
            told
        })
    }
}

fn shorten(message: &ChatMessage, cut_calls: bool) -> ChatMessage {
    let mut m = message.clone();
    match m.role {
        Role::Tool => m.content = head(&m.content, RESULT, "\n… (the rest was left out to save space; call again if you need it)"),
        Role::Assistant => {
            m.reasoning = m.reasoning.as_deref().map(|r| tail(r, REASONING));
            if cut_calls {
                m.tool_calls.iter_mut().for_each(|call| call.arguments = cut_arguments(&call.arguments));
            }
        }
        Role::System | Role::User => {}
    }
    m
}

/// The first `most` bytes of `text`, with `note` after them if that is not all.
fn head(text: &str, most: usize, note: &str) -> String {
    if text.len() <= most + note.len() {
        return text.to_string();
    }
    let end = (0..=most).rev().find(|&i| text.is_char_boundary(i)).unwrap_or(0);
    format!("{}{note}", &text[..end])
}

/// The last `most` bytes of `text`.
fn tail(text: &str, most: usize) -> String {
    let from = (text.len().saturating_sub(most)..=text.len()).find(|&i| text.is_char_boundary(i)).unwrap_or(0);
    format!("{}{}", if from > 0 { "… " } else { "" }, &text[from..])
}

/// The JSON object `arguments` with its long texts cut.
fn cut_arguments(arguments: &str) -> String {
    let Ok(Value::Object(mut map)) = serde_json::from_str(arguments) else { return arguments.to_string() };
    for value in map.values_mut() {
        if let Value::String(text) = value {
            *text = head(text, ARGUMENT, "… (left out)");
        }
    }
    Value::Object(map).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_steps_are_cut_and_recent_ones_kept() {
        let long = "é".repeat(2000);
        let mut memory = Memory::default();
        memory.add([ChatMessage::new(Role::System, long.as_str()), ChatMessage::new(Role::User, long.as_str())]);
        for i in 0..8 {
            let arguments = serde_json::json!({ "path": "a", "content": long }).to_string();
            let calls = vec![(String::new(), "write_file".into(), arguments)];
            memory.add_reply(&ParsedReply { reasoning: format!("{long}{i}"), calls, ..Default::default() });
            memory.add([ChatMessage::new(Role::Tool, long.as_str())]);
        }
        let size = |messages: &[ChatMessage]| -> usize {
            let calls = |m: &ChatMessage| m.tool_calls.iter().map(|c| c.arguments.len()).sum::<usize>();
            messages.iter().map(|m| m.content.len() + m.reasoning.as_ref().map_or(0, String::len) + calls(m)).sum()
        };
        let levels: Vec<_> = memory.shortened().collect();
        let sizes: Vec<_> = levels.iter().map(|l| size(l)).collect();
        assert!(size(&memory.messages) > sizes[0] && sizes.windows(2).all(|w| w[0] > w[1]), "{sizes:?}");
        for (told, level) in levels.iter().zip(&LEVELS) {
            assert_eq!(told[0], memory.messages[0]);
            assert!(told[1].content.starts_with(&long), "the task is kept");
            let recent = |messages: &[ChatMessage]| messages[messages.len() - 2 * level.recent..].to_vec();
            assert_eq!(recent(told), recent(&memory.messages));
            if level.old == Old::Forgotten {
                assert!(told.len() == 2 + 2 * level.recent && told[1].content.contains("steps were left out"));
                continue;
            }
            assert_eq!((told.len(), &told[1]), (memory.messages.len(), &memory.messages[1]));
            assert!(told[2].reasoning.as_ref().unwrap().ends_with("é0") && told[3].content.contains("call again"));
            assert!(told.iter().flat_map(|m| &m.tool_calls).all(|c| serde_json::from_str::<Value>(&c.arguments).is_ok()));
        }
    }

    #[test]
    fn short_conversations_stay() {
        let mut memory = Memory::default();
        memory.add([ChatMessage::new(Role::User, "hi")]);
        memory.add_reply(&ParsedReply { content: "ho".into(), ..Default::default() });
        assert!(memory.shortened().all(|level| level == memory.messages));
    }
}
