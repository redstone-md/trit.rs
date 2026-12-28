//! `trit generate` and `trit chat` as commands: where the prompt comes from,
//! chat turns of one question, and the lines and commands a chat reads.

mod common;

use common::cli::{failure, trit, trit_ok, trit_ok_with_input, trit_with_input};
use common::models::{export_random, tiny_chat_config};
use trit::testing::TempDir;

/// A random model in a directory of its own, and its path.
fn model(name: &str) -> (TempDir, String) {
    let dir = TempDir::new(name);
    let path = dir.file("m.trit");
    export_random(&path, tiny_chat_config(), 3);
    let path = path.to_str().unwrap().to_string();
    (dir, path)
}

/// The prompt tokens in a line (or the first such line) of the statistics.
fn prompt_tokens(log: &str) -> usize {
    count_after(log, "prompt eval:")
}

/// The number after the first `label` in the statistics.
fn count_after(log: &str, label: &str) -> usize {
    let (_, rest) = log.split_once(label).unwrap_or_else(|| panic!("no {label:?} in {log}"));
    rest.split_whitespace().next().unwrap().parse().unwrap()
}

const NO_PROMPT: &str = "no prompt: pass -p TEXT, -f FILE or pipe text";

#[test]
fn generate_reads_its_prompt_from_every_source_alike() {
    let (dir, m) = model("generate-sources");
    let base = ["generate", "-m", &m, "-n", "6", "--temp", "0"];
    let args = |extra: &[&str]| -> Vec<String> { base.iter().chain(extra).map(|s| s.to_string()).collect() };
    let run = |extra: &[&str], input: &str| {
        let args = args(extra);
        trit_ok_with_input(1, &args.iter().map(String::as_str).collect::<Vec<_>>(), input)
    };
    let file = dir.file("p.txt");
    std::fs::write(&file, "Once upon").unwrap();
    let file = file.to_str().unwrap();

    let want = run(&["-p", "Once upon"], "");
    assert!(want.starts_with("Once upon") && want.len() > "Once upon\n".len(), "{want:?}");
    assert_eq!(run(&["Once upon"], ""), want, "as an argument");
    assert_eq!(run(&["-f", file], ""), want, "from a file");
    for input in ["Once upon", "Once upon\n", "Once upon\r\n"] {
        assert_eq!(run(&[], input), want, "piped {input:?}");
        assert_eq!(run(&["-f", "-"], input), want, "-f - with {input:?}");
    }
    // One given on the command line wins over whatever standard input is.
    assert_eq!(run(&["-p", "Once upon"], "other"), want);
    // Only the last line end is dropped.
    assert!(run(&[], "Once\n\n").starts_with("Once\n"));
    // Generation from nothing must be asked for.
    assert!(run(&["-p", ""], "ignored").len() > 1);
}

#[test]
fn generate_refuses_missing_and_ambiguous_prompts_before_loading() {
    // A model that does not exist: the prompt is checked first.
    let run = |extra: &[&str], input: &[u8]| failure(trit_with_input(1, &[&["generate", "-m", "none.trit"][..], extra].concat(), input));
    for (extra, input) in [(&[][..], &b""[..]), (&[], b"\n"), (&["-f", "-"], b"")] {
        let (failed, err) = run(extra, input);
        assert!(failed && err.contains(NO_PROMPT), "{extra:?}: {err}");
    }
    let (failed, err) = run(&[], b"\xff\xfe");
    assert!(failed && err.contains("not valid UTF-8"), "{err}");
    for extra in [&["-p", "a", "-f", "b"][..], &["a", "-p", "b"], &["a", "-f", "b"]] {
        let (failed, err) = run(extra, b"");
        assert!(failed && err.contains("cannot be used with"), "{extra:?}: {err}");
    }
}

#[test]
fn generate_lays_out_one_chat_turn() {
    let (_dir, m) = model("generate-chat");
    let run = |extra: &[&str]| trit_ok(1, &[&["generate", "-m", &m, "-n", "8", "--temp", "0", "-p", "color?"][..], extra].concat());
    let raw = run(&[]);
    let chat = run(&["--chat"]);
    assert!(raw.starts_with("color?") && !chat.contains("color?"), "{raw:?}, {chat:?}");
    // The reply is the first one of `trit chat`.
    let first = |extra: &[&str]| trit_ok_with_input(1, &[&["chat", "-m", &m, "-n", "8", "--temp", "0"][..], extra].concat(), "color?\n");
    assert_eq!(chat, first(&[]));
    assert_eq!(run(&["--system", "Be brief."]), first(&["--system", "Be brief."]));
    let tokens = |extra: &[&str]| {
        let out = trit(1, &[&["generate", "-m", &m, "-n", "1", "-p", "color?"][..], extra].concat());
        prompt_tokens(&String::from_utf8_lossy(&out.stderr))
    };
    let (raw, chat, system) = (tokens(&[]), tokens(&["--chat"]), tokens(&["--system", "Be brief."]));
    assert!(raw == "color?".len() && chat > raw && system > chat + "Be brief.".len(), "{raw}, {chat}, {system}");
    // The template flags apply to a chat turn.
    let plain = ["--template", "plain", "--user-prefix", "Q: "];
    assert_eq!(run(&[&["--chat"][..], &plain].concat()), first(&plain));
    let (failed, err) = failure(trit(1, &[&["generate", "-m", &m, "-p", "color?"][..], &plain].concat()));
    assert!(failed && err.contains("--chat"), "{err}");
}

#[test]
fn generate_goes_on_after_the_end_of_a_chat_turn_with_ignore_eos() {
    let (_dir, m) = model("generate-ignore-eos");
    // Draws at random until the end of the turn comes up (as token 22).
    let base = [
        "generate", "-m", &m, "--chat", "-p", "hi", "-n", "200", "--temp", "9", "--top-k", "0", "--top-p", "1", "--min-p", "0", "--seed",
        "11",
    ];
    let generated = |extra: &[&str]| {
        let out = trit(1, &[&base[..], extra].concat());
        let log = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{log}");
        count_after(&log, "\n       eval:")
    };
    assert!(generated(&[]) < 200);
    assert_eq!(generated(&["--ignore-eos"]), 200);
}

#[test]
fn chat_reads_messages_commands_and_blocks() {
    let (_dir, m) = model("chat-input");
    let run = |input: &str| {
        let out = trit_with_input(1, &["chat", "-m", &m, "-n", "4", "--temp", "0"], input.as_bytes());
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        (String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let replies = |log: &str| log.matches("prompt eval").count();
    let tokens = |input: &str| {
        let log = run(input).1;
        assert_eq!(replies(&log), 1, "{input:?}: {log}");
        prompt_tokens(&log)
    };
    // Piped, the output is the replies alone.
    let (out, log) = run("color?\nsize?\n");
    assert_eq!(replies(&log), 2);
    assert!(!out.contains("> "), "{out:?}");

    // Commands are not sent, known or not; `//` and paths are.
    let (out, log) = run("/help\n/rset\n/reset\n\n");
    assert_eq!((replies(&log), out.as_str()), (0, ""));
    for part in ["/exit", "\"\"\"", "unknown command /rset", "(context cleared)"] {
        assert!(log.contains(part), "no {part:?} in {log}");
    }
    // The byte tokenizer makes the prompt's length that of the message.
    let empty = tokens("x\n") - 1;
    for (input, sent) in [
        ("//help\n", "/help"),
        ("/etc/hosts\n", "/etc/hosts"),
        ("/reset it please\n", "/reset it please"),
        ("\"\"\"\na\n  /exit\n\nb\n\"\"\"\n", "a\n  /exit\n\nb"),
        ("\"\"\"one line\"\"\"\n", "one line"),
        ("\"\"\"a\nb\"\"\"\n", "a\nb"),
    ] {
        assert_eq!(tokens(input) - empty, sent.len(), "{input:?}");
    }
    // A block that the input ends in is not sent.
    let (_, log) = run("\"\"\"\nhalf");
    assert!(replies(&log) == 0 && log.contains("not sent"), "{log}");
}

#[test]
fn temperature_is_an_alias_of_temp() {
    let (_dir, m) = model("temperature-alias");
    let run = |flag: &str| trit_ok(1, &["generate", "-m", &m, "-p", "hi", "-n", "4", flag, "0"]);
    assert_eq!(run("--temperature"), run("--temp"));
}
