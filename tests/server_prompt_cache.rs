//! `trit serve` prompt caching across conversations for a tiny random hybrid
//! (Gated DeltaNet) model: interleaved conversations, files that survive a
//! restart, and warm-up.

mod common;

use std::net::SocketAddr;
use std::time::Duration;

use serde_json::{json, Value};

use common::server::{post, qwen_tokenizer, serve_configured, spawn, Guesses, KEY};
use trit::dtype::DType;
use trit::inference::server::{Server, ServerConfig};
use trit::inference::{ChatTemplate, DiskConfig, Generator, PromptCacheConfig, Thinking, XmlVariant};
use trit::prelude::*;

/// A ChatML server for a tiny random hybrid (Gated DeltaNet) model with a
/// Qwen-like tokenizer, caching prompts as `cache` says, after warming up
/// with the chat request `warm`.
fn start_hybrid(cache: PromptCacheConfig, warm: Option<Value>) -> SocketAddr {
    start_hybrid_as(ChatTemplate::ChatMl { think: Thinking::Unsupported }, cache, warm)
}

/// [`start_hybrid`] with the chat template `template`.
fn start_hybrid_as(template: ChatTemplate, cache: PromptCacheConfig, warm: Option<Value>) -> SocketAddr {
    use trit::testing::tiny_hybrid_config;
    spawn(move |listener| {
        let tok = qwen_tokenizer();
        manual_seed(14);
        let model = Transformer::new(tiny_hybrid_config(tok.vocab_size(), 1024)).unwrap();
        let generator = Generator::with_cache(&model, 1024, DType::F32).unwrap();
        let config = ServerConfig { api_key: Some(KEY.into()), cache, ..ServerConfig::new("tiny-hybrid", template) };
        let mut server = Server::new(generator, &tok, config).unwrap();
        if let Some(body) = warm {
            server.warm(body.to_string().as_bytes()).unwrap();
        }
        server.run(listener).unwrap();
    })
}

fn memory_cache(slots: usize) -> PromptCacheConfig {
    PromptCacheConfig { slots, ram_bytes: 1 << 30, disk: None }
}

/// A conversation: a system prompt and `turns` user messages, each answered by `replies`.
fn conversation(system: &str, turns: &[&str], replies: &[String]) -> Value {
    let mut messages = vec![json!({ "role": "system", "content": system })];
    for (i, turn) in turns.iter().enumerate() {
        messages.push(json!({ "role": "user", "content": turn }));
        if let Some(reply) = replies.get(i) {
            messages.push(json!({ "role": "assistant", "content": reply }));
        }
    }
    json!({ "temperature": 0, "max_tokens": 4, "messages": messages })
}

/// `(prompt tokens, cached tokens, reply)` of a chat request.
fn usage(addr: SocketAddr, body: &Value) -> (u64, u64, String) {
    let v = post(addr, "/v1/chat/completions", body).json();
    let u = &v["usage"];
    let reply = v["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_string();
    (u["prompt_tokens"].as_u64().unwrap(), u["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap(), reply)
}

const AGENT_SYSTEM: &str = "You are a coding agent. Read files before editing them, keep changes minimal, run the tests.";
const TITLE_SYSTEM: &str = "Write a title of three to five words for the conversation.";
/// Tokens of the reply header `<|im_start|>assistant\n` before which the last checkpoint sits.
const REPLY_HEADER: u64 = 11;

#[test]
fn interleaved_conversations_keep_their_prompt_cache() {
    // Turn by turn, an agent's conversation alternates with title requests
    // and with a second conversation on another system prompt.
    let run = |addr: SocketAddr| {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let turns = ["fix the failing test", "now run the linter", "commit nothing yet"];
        let mut cached = Vec::new();
        for i in 0..turns.len() {
            let (pa, ca, ra) = usage(addr, &conversation(AGENT_SYSTEM, &turns[..=i], &a));
            usage(addr, &conversation(TITLE_SYSTEM, &[turns[i]], &[]));
            let (pb, cb, rb) = usage(addr, &conversation("You answer questions about Rust.", &turns[..=i], &b));
            cached.push(((pa, ca), (pb, cb)));
            a.push(ra);
            b.push(rb);
        }
        cached
    };
    let with_slots = run(start_hybrid(memory_cache(4), None));
    for (i, w) in with_slots.windows(2).enumerate() {
        let (((pa, _), (pb, _)), ((_, ca), (_, cb))) = (w[0], w[1]);
        // Everything up to the previous reply header is reused, for both conversations.
        assert_eq!((ca, cb), (pa - REPLY_HEADER, pb - REPLY_HEADER), "turn {}", i + 1);
    }
    // With a single cached context, each request evicts the other conversations.
    let single = run(start_hybrid(memory_cache(0), None));
    assert!(single[1..].iter().all(|&((_, ca), (_, cb))| ca < 8 && cb < 8), "{single:?}");
}

/// The recurrent state only goes back to saved positions, one of which is
/// where the reply starts, before anything that thinking changes.
#[test]
fn switching_thinking_keeps_the_cache_of_a_hybrid_model() {
    let xml = ChatTemplate::QwenXml { think: Thinking::Skip, variant: XmlVariant::JsonScalars };
    let addr = start_hybrid_as(xml, memory_cache(4), None);
    let turns = ["fix the failing test", "run the linter", "commit it", "push it"];
    let mut previous = 0;
    for turn in 0..turns.len() {
        let thinks = turn % 2 == 1;
        let mut body = conversation(AGENT_SYSTEM, &turns[..=turn], &vec!["Done.".to_string(); turn]);
        body["chat_template_kwargs"] = json!({ "enable_thinking": thinks });
        let (prompt, cached, _) = usage(addr, &body);
        assert!(turn == 0 || cached == previous, "turn {turn}: {cached} of {previous}");
        let block = if thinks { "<think>\n" } else { "<think>\n\n</think>\n\n" };
        previous = prompt - REPLY_HEADER - block.len() as u64;
    }
}

#[test]
fn requests_of_gone_clients_cost_no_conversation_its_cache() {
    use std::io::Write;
    // Room for one saved conversation only.
    let addr = start_hybrid(memory_cache(1), None);
    let (prompt, _, reply) = usage(addr, &conversation(AGENT_SYSTEM, &["fix the failing test"], &[]));
    for i in 0..4 {
        let body = conversation(&format!("{i} {}", TITLE_SYSTEM.repeat(10)), &["fix the failing test"], &[]).to_string();
        let mut gone = common::server::connect(addr);
        let head = format!("POST /v1/chat/completions HTTP/1.1\r\nx-api-key: {KEY}\r\nContent-Length: {}\r\n\r\n", body.len());
        gone.write_all(format!("{head}{body}").as_bytes()).unwrap();
    }
    let next = conversation(AGENT_SYSTEM, &["fix the failing test", "run the linter"], &[reply]);
    assert!(usage(addr, &next).1 >= prompt - REPLY_HEADER);
}

#[test]
fn chats_cancelled_during_their_prompt_cost_no_conversation_its_cache() {
    use std::io::{BufRead, BufReader, Write};
    use trit::inference::Thinking::Unsupported;
    let configure = |c: ServerConfig| ServerConfig { heartbeat: Duration::ZERO, choices_ram: Some(1), cache: memory_cache(1), ..c };
    let template = ChatTemplate::ChatMl { think: Unsupported };
    let addr = serve_configured(qwen_tokenizer, template, 8192, Guesses::None, configure);
    let agent = conversation(AGENT_SYSTEM, &["fix the failing test"], &[]);
    let title = conversation(TITLE_SYSTEM, &["fix the failing test"], &[]);
    // Long enough for many passes, the first of which end at its checkpoints.
    let essay = "a b c d e f g ".repeat(250);
    let mut long = conversation(&TITLE_SYSTEM.repeat(2), &["one", "two", "three", &essay], &["1".into(), "2".into(), "3".into()]);
    for retried in [false, true] {
        let (prompt, _, _) = usage(addr, &agent);
        long["stream"] = json!(true);
        let body = long.to_string();
        let mut gone = common::server::connect(addr);
        let head = format!("POST /v1/chat/completions HTTP/1.1\r\nx-api-key: {KEY}\r\nContent-Length: {}\r\n\r\n", body.len());
        gone.write_all(format!("{head}{body}").as_bytes()).unwrap();
        // Until two passes were run (the first ends the system prompt).
        let passes = BufReader::new(&gone).lines().filter(|l| l.as_ref().unwrap().starts_with(": prefill")).take(2).count();
        assert_eq!(passes, 2);
        drop(gone);
        if retried {
            // Going on from the prompt cancelled, but refused before any of it is processed.
            (long["n"], long["stream"]) = (json!(8), json!(false));
            assert_eq!(post(addr, "/v1/chat/completions", &long).status, 400);
        }
        // Its context is not saved in the place of the agent's, the only one there is room for.
        usage(addr, &title);
        assert!(usage(addr, &agent).1 >= prompt - REPLY_HEADER, "retried: {retried}");
    }
}

#[test]
fn the_prompt_cache_survives_restarts_and_warms_up() {
    let dir = trit::testing::TempDir::new("server-prompt-cache");
    let on_disk = || PromptCacheConfig {
        disk: Some(DiskConfig { dir: dir.path().to_path_buf(), max_bytes: 1 << 30, min_tokens: 64 }),
        ..memory_cache(2)
    };
    let system = AGENT_SYSTEM.repeat(2);
    let first = conversation(&system, &["fix the failing test"], &[]);
    let (prompt, cached, reply) = usage(start_hybrid(on_disk(), None), &first);
    assert_eq!(cached, 0);
    // The context is written in the background.
    let files = || std::fs::read_dir(dir.path()).unwrap().flat_map(|d| std::fs::read_dir(d.unwrap().path()).unwrap());
    let saved = || files().filter(|f| f.as_ref().unwrap().path().extension().is_some_and(|e| e == "ctx")).count();
    for _ in 0..600 {
        if saved() > 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    // A restarted server resumes the conversation from the file.
    let next = conversation(&system, &["fix the failing test", "run the linter"], &[reply]);
    let (_, cached, _) = usage(start_hybrid(on_disk(), None), &next);
    assert_eq!(cached, prompt - REPLY_HEADER);
    // A server warmed up with the system prompt starts from it.
    let warm = conversation(&system, &[], &[]);
    let (_, cached, _) = usage(start_hybrid(memory_cache(2), Some(warm)), &next);
    let system_turn = qwen_tokenizer().encode(&format!("<|im_start|>system\n{system}<|im_end|>\n")).len() as u64;
    assert_eq!(cached, system_turn);
}
