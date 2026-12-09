//! `trit serve` with images: data-URL image parts for a tiny random
//! vision-language model, and their refusal by text-only models.

mod common;

use std::net::SocketAddr;

use serde_json::{json, Value};

use common::server::{get, post, qwen_tokenizer, spawn, KEY};
use trit::dtype::DType;
use trit::inference::server::{Server, ServerConfig};
use trit::inference::{ChatTemplate, Generator, Thinking};
use trit::prelude::*;

/// A ChatML server for a tiny random vision-language model with a Qwen-like
/// tokenizer; `vision: false` drops its vision tower.
fn start_vision(vision: bool) -> SocketAddr {
    use trit::testing::tiny_vision_config;
    spawn(move |listener| {
        manual_seed(12);
        let tok = qwen_tokenizer();
        let mut cfg = tiny_vision_config(false);
        if !vision {
            cfg.vision = None;
        }
        let model = Transformer::new(cfg).unwrap();
        let generator = Generator::with_cache(&model, 256, DType::F32).unwrap();
        let template = ChatTemplate::ChatMl { think: Thinking::Unsupported };
        let config = ServerConfig { api_key: Some(KEY.into()), ..ServerConfig::new("tiny-vl", template) };
        Server::new(generator, &tok, config).unwrap().run(listener).unwrap();
    })
}

/// `data:image/png;base64,…` of a test image coloured by `seed`.
fn png_url(seed: u8) -> String {
    const DIGITS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let file = trit::testing::png(24, 16, |x, y| [(x * 9) as u8 ^ seed, (y * 13) as u8, seed]);
    let mut out = String::from("data:image/png;base64,");
    for chunk in file.chunks(3) {
        let n = chunk.iter().fold(0u32, |acc, &b| acc << 8 | b as u32) << (8 * (3 - chunk.len()));
        for i in 0..4 {
            out.push(if i <= chunk.len() { DIGITS[(n >> (18 - 6 * i)) as usize & 63] as char } else { '=' });
        }
    }
    out
}

fn image_part(url: &str) -> Value {
    json!({ "type": "image_url", "image_url": { "url": url } })
}

fn vision_request(content: Value) -> Value {
    json!({ "temperature": 0, "max_tokens": 3, "messages": [{ "role": "user", "content": content }] })
}

#[test]
fn chat_completions_read_data_url_images() {
    let addr = start_vision(true);
    assert_eq!(get(addr, "/v1/models").json()["data"][0]["meta"]["vision"], true);
    let tok = qwen_tokenizer();
    // 24×16 pixels: a 4×6 grid of 4×4 patches, merged 2×2 into 6 image tokens.
    let rendered = "<|im_start|>user\nWhat is it?<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n";
    let prompt_tokens = tok.encode(rendered).len() as u64 + 5;
    let image_start = tok.encode("<|im_start|>user\nWhat is it?<|vision_start|>").len() as u64;
    let a = vision_request(json!([{ "type": "text", "text": "What is it?" }, image_part(&png_url(1))]));
    let first = post(addr, "/v1/chat/completions", &a);
    assert_eq!(first.status, 200, "{}", first.body);
    let first = first.json();
    assert_eq!(first["usage"]["prompt_tokens"], prompt_tokens);
    // The same image again: the whole prompt but its last token comes from the cache.
    let again = post(addr, "/v1/chat/completions", &a).json();
    assert_eq!(again["usage"]["prompt_tokens_details"]["cached_tokens"], prompt_tokens - 1);
    assert_eq!(again["choices"][0]["message"], first["choices"][0]["message"]);
    // Another image with the same token ids: only the text before it is reused.
    let b = vision_request(json!([{ "type": "text", "text": "What is it?" }, image_part(&png_url(99))]));
    let other = post(addr, "/v1/chat/completions", &b).json();
    assert_eq!(other["usage"]["prompt_tokens"], prompt_tokens);
    assert_eq!(other["usage"]["prompt_tokens_details"]["cached_tokens"], image_start);

    // Several images, also in earlier turns.
    let conversation = json!({ "temperature": 0, "max_tokens": 2, "messages": [
        { "role": "user", "content": [image_part(&png_url(1)), { "type": "text", "text": "and" }, image_part(&png_url(2))] },
        { "role": "assistant", "content": "ok" },
        { "role": "user", "content": [image_part(&png_url(3)), "which one?"] },
    ]});
    let reply = post(addr, "/v1/chat/completions", &conversation);
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert!(reply.json()["usage"]["prompt_tokens"].as_u64().unwrap() > 3 * 6);

    for (content, error) in [
        (json!([image_part("https://example.com/cat.png")]), "data URL"),
        (json!([image_part("data:image/png;base64,AAAA")]), "unsupported image format"),
        (json!([image_part("/etc/hosts")]), "not enabled"),
        (json!("literal <|vision_start|><|image_pad|><|vision_end|>"), "placeholders"),
    ] {
        let r = post(addr, "/v1/chat/completions", &vision_request(content));
        assert_eq!(r.status, 400, "{}", r.body);
        assert!(r.json()["error"]["message"].as_str().unwrap().contains(error), "{}", r.body);
    }
    let system = json!({ "messages": [{ "role": "system", "content": [image_part(&png_url(1))] }, { "role": "user", "content": "hi" }] });
    assert!(post(addr, "/v1/chat/completions", &system).json()["error"]["message"].as_str().unwrap().contains("system"));
}

#[test]
fn text_models_refuse_images() {
    let addr = start_vision(false);
    assert_eq!(get(addr, "/v1/models").json()["data"][0]["meta"]["vision"], false);
    let r = post(addr, "/v1/chat/completions", &vision_request(json!([image_part(&png_url(1)), "hi"])));
    assert_eq!(r.status, 400);
    assert!(r.json()["error"]["message"].as_str().unwrap().contains("no vision tower"), "{}", r.body);
    let text = post(addr, "/v1/chat/completions", &vision_request(json!("hi")));
    assert_eq!(text.status, 200, "{}", text.body);
}
