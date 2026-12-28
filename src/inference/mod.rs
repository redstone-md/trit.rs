//! Autoregressive text generation with a persistent KV cache.

mod chat;
mod decode;
mod generation;
mod generator;
pub mod grammar;
mod guide;
pub mod json;
mod mtp;
mod multimodal;
mod parallel;
mod prefill;
pub mod prompt_cache;
mod sampler;
pub mod server;
pub mod speculative;
pub mod tools;

pub(crate) use chat::{tools_system, TOOL_CALL_CLOSE, TOOL_CALL_OPEN};
pub use chat::{
    CallFormat, ChatMessage, ChatSession, ChatTemplate, Effort, Layout, Marks, ReasoningSplitter, ReplyParts, ReplyStart, Role,
    TemplateKind, Thinking, ThinkingChoice, ToolCall, XmlVariant,
};
pub use generation::{Generation, GenerationConfig, GenerationStats, StopReason, TextGeneration, TokenLogprob};
pub use generator::Generator;
pub use grammar::{Constraint, JsonMachine, Schema};
pub use guide::Guide;
pub use mtp::MtpDrafter;
pub use multimodal::{no_vision, rope_positions, ImageSpan, MultimodalPrompt, IMAGE_PLACEHOLDER};
pub use prefill::PrefillHook;
pub use prompt_cache::{CacheHit, DiskConfig, PromptCache, PromptCacheConfig, SavedContext};
pub use sampler::{argmax, derive_seed, json_count, Distribution, Sampler, SamplingConfig, MAX_BIASES};
pub use speculative::{check_same_vocabulary, Drafter, SpeculationConfig, Speculator};

/// Prompt tokens processed per forward pass during prefill.
const PREFILL_CHUNK: usize = 256;

#[cfg(test)]
mod tests;
