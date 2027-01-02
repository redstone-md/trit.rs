//! Responses kept in memory, which later requests may refer to.

use std::collections::VecDeque;
use std::sync::Arc;

use super::Item;
use crate::inference::json::Json;

/// Most bytes of conversations kept (as JSON text).
const MAX_BYTES: usize = 32 << 20;

/// A response and the conversation it continued.
struct Kept {
    id: String,
    /// The request's items, then those of the response.
    items: Vec<Item>,
    bytes: usize,
}

/// The latest responses, for requests that name the previous one
/// (`previous_response_id`) or refer to single items (`item_reference`).
pub struct KeptResponses {
    /// Oldest first.
    responses: VecDeque<Kept>,
    bytes: usize,
    max_bytes: usize,
}

impl Default for KeptResponses {
    fn default() -> Self {
        Self::with_limit(MAX_BYTES)
    }
}

impl KeptResponses {
    /// Keeps at most `max_bytes` of conversations.
    pub fn with_limit(max_bytes: usize) -> Self {
        Self { responses: VecDeque::new(), bytes: 0, max_bytes }
    }

    /// Keep the response `id`, which ends the conversation `items`; the
    /// oldest ones make room for it.
    pub fn keep(&mut self, id: String, items: Vec<Item>) {
        let bytes = items.iter().map(|item| item.compact().len()).sum();
        self.bytes += bytes;
        self.responses.push_back(Kept { id, items, bytes });
        while self.bytes > self.max_bytes {
            let Some(oldest) = self.responses.pop_front() else { break };
            self.bytes -= oldest.bytes;
        }
    }

    /// The conversation up to the end of the response `id`.
    pub fn conversation(&self, id: &str) -> Option<Vec<Item>> {
        self.responses.iter().rev().find(|r| r.id == id).map(|r| r.items.clone())
    }

    /// The item `id` of any conversation.
    pub fn item(&self, id: &str) -> Option<Item> {
        let mut items = self.responses.iter().rev().flat_map(|r| r.items.iter().rev());
        items.find(|item| item.get("id").and_then(Json::as_str) == Some(id)).map(Arc::clone)
    }
}
