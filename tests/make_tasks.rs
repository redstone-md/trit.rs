//! `trit make-tasks` writes tasks with replies that their verifiers accept.

mod common;

use serde_json::Value;

use common::cli::{trit, trit_ok};
use trit::improve::TaskSpec;
use trit::testing::TempDir;

#[test]
fn examples_are_the_tasks_of_the_seed_with_right_replies() {
    let dir = TempDir::new("make-tasks");
    let out = dir.file("tasks.jsonl");
    trit_ok(1, &["make-tasks", "--family", "manual:page1+book2,extract:call2", "--n", "3", "--seed", "5", "-o", out.to_str().unwrap()]);
    let text = std::fs::read_to_string(&out).unwrap();
    let mut lines = text.lines();
    for spec in ["manual:page1+book2", "extract:call2"].map(|s| TaskSpec::parse(s).unwrap()) {
        for task in spec.tasks(3, 5) {
            let example: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
            let (reply, asked) = example["messages"].as_array().unwrap().split_last().unwrap();
            assert_eq!(Value::from(asked), serde_json::to_value(&task).unwrap()["messages"]);
            assert_eq!(reply["role"], "assistant");
            assert!(spec.family.verify(&task, reply["content"].as_str().unwrap()).passed);
        }
    }
    assert_eq!(lines.next(), None);
}

#[test]
fn the_seed_must_be_given() {
    let out = trit(1, &["make-tasks", "--family", "manual", "-o", "never-written.jsonl"]);
    assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("--seed"));
}
