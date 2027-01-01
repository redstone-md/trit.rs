use std::time::Duration;

use super::shell::tests::shell;
use super::*;
use crate::dtype::DType;
use crate::inference::tools::ParsedReply;
use crate::inference::{ChatTemplate, GenerationConfig, Generator, SamplingConfig, Thinking, XmlVariant};
use crate::models::{Transformer, TransformerConfig};
use crate::testing::{qwen_like_tokenizer_json, TempDir};
use crate::tokenizer::{HfBpeTokenizer, Tokenizer};

/// A voice that says what it was given, and keeps what it was told.
struct Script {
    replies: std::vec::IntoIter<Reply>,
    heard: Vec<Input>,
}

impl Voice for Script {
    fn reply(&mut self, input: &Input, _: &mut dyn FnMut(&ReplyEvent) -> bool) -> Result<Option<Reply>> {
        self.heard.push(input.clone());
        Ok(self.replies.next())
    }
}

fn says(text: &str) -> Reply {
    Reply { parsed: ParsedReply { content: text.into(), ..Default::default() }, ..Default::default() }
}

fn calls(calls: &[(&str, &str)]) -> Reply {
    let calls = calls.iter().map(|(name, arguments)| (String::new(), name.to_string(), arguments.to_string())).collect();
    Reply { parsed: ParsedReply { calls, ..Default::default() }, ..Default::default() }
}

fn agent(name: &str, replies: Vec<Reply>, check: Option<&str>) -> (TempDir, Agent<Script>) {
    let dir = TempDir::new(name);
    std::fs::create_dir(dir.path().join("w")).unwrap();
    std::fs::write(dir.path().join("w/n"), "1\n").unwrap();
    let workspace = Workspace::new(&dir.path().join("w")).unwrap();
    let shell = shell(&workspace, Duration::from_secs(20));
    let voice = Script { replies: replies.into_iter(), heard: Vec::new() };
    (dir, Agent { voice, toolbox: Toolbox { workspace, shell }, max_steps: 8, check: check.map(String::from) })
}

#[test]
fn calls_are_made_and_answered_until_the_check_passes() {
    let replies = vec![
        calls(&[("list_files", "{}"), ("read_file", r#"{"path": "n"}"#)]),
        says("Done."),
        calls(&[("edit_file", r#"{"path": "n", "old": "1", "new": "2"}"#), ("run", r#"{"command": "cat n"}"#)]),
        says("Now it is."),
    ];
    let (_dir, mut agent) = agent("agent-check", replies, Some("grep 2 n"));
    let mut checks = Vec::new();
    let outcome = agent
        .run("Make n two.", |e| {
            if let Event::Checked(ran) = e {
                checks.push(ran.status);
            }
            true
        })
        .unwrap();
    assert_eq!((outcome.end, outcome.steps, outcome.answer.as_str()), (End::Done, 4, "Now it is."));
    assert_eq!(checks, [Some(1), Some(0)]);
    let results = |texts: [&str; 2]| Input::Results(texts.map(String::from).to_vec());
    assert_eq!(
        agent.voice.heard,
        [
            Input::User("Make n two.\n\nThe task is done once `grep 2 n` succeeds.".into()),
            results(["n", "1\n"]),
            Input::User("The task is not done: `grep 2 n` fails.\n(no output; exit status 1)".into()),
            results(["Edited n at line 1.", "2\n(exit status 0)"]),
        ]
    );
}

#[test]
fn mistakes_are_told_to_the_model() {
    let wrong = [("read_file", r#"{"path": "../x"}"#), ("fly", "{}"), ("run", "{}"), ("run", "{")];
    let (_dir, mut agent) = agent("agent-mistakes", vec![calls(&wrong), says("I see.")], None);
    assert_eq!(agent.run("Go.", |_| true).unwrap().end, End::Done);
    let Input::Results(results) = &agent.voice.heard[1] else { panic!("no results") };
    assert!(results.len() == 4 && results.iter().all(|r| r.starts_with("Error: ")), "{results:?}");
}

#[test]
fn the_model_knows_how_many_steps_are_left() {
    let counting = (0..8).map(|i| calls(&[("run", &format!(r#"{{"command": "echo {i}"}}"#))])).collect();
    let (_dir, mut agent) = agent("agent-left", counting, None);
    agent.run("Go.", |_| true).unwrap();
    let told = |i: usize| matches!(&agent.voice.heard[i], Input::Results(r) if r[0].contains("Steps left"));
    assert_eq!((1..8).filter(|&i| told(i)).collect::<Vec<_>>(), [4, 5, 6, 7]);
}

#[test]
fn work_that_leads_nowhere_ends() {
    let same = || calls(&[("read_file", r#"{"path": "n"}"#)]);
    let (_dir, mut stuck) = agent("agent-stuck", (0..8).map(|_| same()).collect(), None);
    let outcome = stuck.run("Go.", |_| true).unwrap();
    assert_eq!((outcome.end, outcome.steps), (End::Stuck, REPEATS));
    assert!(matches!(&stuck.voice.heard[2], Input::Results(r) if r[0].contains("Try something else")));
    let counting = (0..9).map(|i| calls(&[("run", &format!(r#"{{"command": "echo {i}"}}"#))])).collect();
    let (_dir, mut steps) = agent("agent-steps", counting, None);
    assert_eq!(steps.run("Go.", |_| true).unwrap().end, End::Steps);
    // No reply left: as a full context.
    let (_dir, mut full) = agent("agent-full", vec![Reply { cut_short: true, ..says("Hm") }], None);
    let outcome = full.run("Go.", |_| true).unwrap();
    assert_eq!((outcome.end, outcome.steps), (End::Context, 1));
    assert!(matches!(&full.voice.heard[1], Input::User(m) if m.contains("cut off")));
    let (_dir, mut stopped) = agent("agent-stopped", vec![same()], None);
    assert_eq!(stopped.run("Go.", |_| false).unwrap().end, End::Stopped);
}

/// A model of chance with the grammar of the tools: whatever it says can be
/// called, and its context is the conversation.
#[test]
fn a_model_keeps_to_the_tools() {
    let tok = HfBpeTokenizer::from_tokenizer_json(&qwen_like_tokenizer_json()).unwrap();
    crate::rng::manual_seed(4);
    let model = Transformer::new(TransformerConfig::new(tok.vocab_size(), 16, 1, 2, 1, 4096)).unwrap();
    let tools = Toolbox::definitions().unwrap();
    for variant in [XmlVariant::Qwen4, XmlVariant::JsonScalars] {
        let template = ChatTemplate::QwenXml { think: Thinking::Skip, variant };
        let start = template.default_start();
        let sampling = SamplingConfig { seed: Some(1), ..SamplingConfig::UNFILTERED };
        let cfg = GenerationConfig { max_new_tokens: 20, sampling, ..Default::default() };
        let generator = Generator::with_cache(&model, 4096, DType::F32).unwrap();
        let mut voice = ModelVoice::new(generator, &tok, template, start, SYSTEM, &tools, cfg).unwrap();
        let first = voice.reply(&Input::User("hi".into()), &mut |_| true).unwrap().unwrap();
        let next = voice.reply(&Input::Results(vec!["a".into(), "b".into()]), &mut |_| true).unwrap().unwrap();
        assert!(next.stats.prompt_tokens < first.stats.prompt_tokens / 4, "only what is new is read");
        // Results that the context cannot all hold: it is filled, and cut, over and over.
        let mut shortened = 0;
        for i in 0..40 {
            let results = vec![format!("{i} {}", "long ".repeat(60))];
            let reply = voice.reply(&Input::Results(results), &mut |_| true).unwrap().expect("there is room");
            shortened += usize::from(reply.shortened);
        }
        assert!((2..20).contains(&shortened), "{shortened}");
        assert!(voice.reply(&Input::User("long ".repeat(4096)), &mut |_| true).unwrap().is_none());
    }
}
