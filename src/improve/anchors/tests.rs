//! Tests of the anchor prompts and the base model's replies to them.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use super::*;
use crate::improve::config::SetSizes;
use crate::improve::curriculum::LevelQuota;
use crate::improve::families;
use crate::improve::sets::{Split, TaskSets};
use crate::improve::task::TaskSpec;
use crate::testing::TempDir;

/// `lines` as an anchor file, split with `guard_share`.
fn set(lines: &[&str], guard_share: f64) -> AnchorSet {
    AnchorSet::split(prompts(&lines.join("\n"), "anchors.txt").unwrap(), guard_share)
}

/// The anchors of `cfg` with `path`, or the error's text.
fn of(path: PathBuf, builtin: bool) -> std::result::Result<AnchorSet, String> {
    AnchorSet::of(&AnchorConfig { builtin, path: Some(path), ..AnchorConfig::default() }).map_err(|e| e.to_string())
}

#[test]
fn anchor_files_hold_one_prompt_per_line() {
    let text =
        "# a comment\n\n  First prompt.  \r\nSecond:\\nline two, a \\\\ backslash\\\\n\n\t# an indented comment\r\nThird \\t stays.\n";
    let anchors = prompts(text, "anchors.txt").unwrap();
    let texts: Vec<&str> = anchors.iter().map(|a| a.text.as_str()).collect();
    assert_eq!(texts, ["First prompt.", "Second:\nline two, a \\ backslash\\n", "Third \\t stays."]);
    let origins: Vec<&str> = anchors.iter().map(|a| a.origin.as_str()).collect();
    assert_eq!(origins, ["anchors.txt line 3", "anchors.txt line 4", "anchors.txt line 6"]);
    assert_eq!(anchors[1].id, name_hash("Second:\nline two, a \\ backslash\\n"));
    assert_eq!(anchors[0].messages()[0].content, "First prompt.");
    // A byte-order mark, which some editors write first, is not read.
    assert_eq!(prompts(&format!("\u{feff}{text}"), "anchors.txt").unwrap(), anchors);
    assert_eq!(prompts("\u{feff}Say hello.\n", "anchors.txt").unwrap()[0].text, "Say hello.");
    // A file comes after the built-in prompts, which name their lines too.
    let dir = TempDir::new("anchor-lines");
    std::fs::write(dir.file("anchors.txt"), text).unwrap();
    let both = of(dir.file("anchors.txt"), true).unwrap();
    assert_eq!(both.len(), 163);
    assert!(both.anchors()[0].origin.starts_with("built-in line "));
    assert_eq!(both.anchors()[162].origin, format!("{} line 6", dir.file("anchors.txt").display()));
    assert_eq!(of(dir.file("anchors.txt"), false).unwrap().len(), 3);
}

#[test]
fn empty_or_repeated_anchors_are_refused_with_their_lines() {
    let dir = TempDir::new("anchor-refusals");
    let file = |name: &str, text: String| {
        std::fs::write(dir.file(name), text).unwrap();
        dir.file(name)
    };
    let path = |name: &str| dir.file(name).display().to_string();
    let err = of(file("empty.txt", "# nothing\n\n".into()), false).unwrap_err();
    assert!(err.contains(&format!("{}: no anchor prompt (one per line; lines starting with # are comments)", path("empty.txt"))), "{err}");
    let err = of(file("repeats.txt", "Say yes.\n# comment\nSay no.\n\nSay maybe.\n\nSay no.\n".into()), false).unwrap_err();
    assert!(err.contains(&format!("{}: line 7 repeats the anchor prompt of line 3", path("repeats.txt"))), "{err}");
    let builtin = prompts(BUILTIN, "built-in").unwrap()[5].text.clone();
    let both = file("builtin.txt", format!("Say yes.\n{builtin}\n"));
    let err = of(both.clone(), true).unwrap_err();
    let refusal = "line 2 repeats a built-in anchor prompt (set anchors.builtin=false to use the file alone)";
    assert!(err.contains(&format!("{}: {refusal}", path("builtin.txt"))), "{err}");
    assert_eq!(of(both, false).unwrap().len(), 2);
    // At most 1024 prompts, the built-in ones included.
    let lines = |n: usize| (0..n).map(|i| format!("Say the word number {i}.\n")).collect::<String>();
    assert_eq!(of(file("most.txt", lines(1024)), false).unwrap().len(), 1024);
    let err = of(file("many.txt", lines(1025)), false).unwrap_err();
    assert!(err.contains(&format!("{}: 1025 anchor prompts; at most 1024", path("many.txt"))), "{err}");
    let err = of(file("more.txt", lines(865)), true).unwrap_err();
    assert!(err.contains(&format!("{}: 1025 anchor prompts (with the 160 built-in ones); at most 1024", path("more.txt"))), "{err}");
    assert_eq!(of(dir.file("more.txt"), false).unwrap().len(), 865);
    let err = of(dir.file("missing.txt"), false).unwrap_err();
    assert!(err.contains(&path("missing.txt")), "{err}");
}

#[test]
fn anchors_that_are_evaluation_tasks_are_refused() {
    let specs = vec![TaskSpec::parse("repeat:2").unwrap()];
    let sets = TaskSets::new(&specs, 0, &SetSizes { gate: 4, test: 4, confirm: 4 });
    let first = |split| sets.split(split).unwrap()[0].question().to_string();
    let (gate, confirm) = (first(Split::Gate), first(Split::Confirm(2)));
    let train = sets.train(1, &[LevelQuota { family: "repeat".into(), level: 2, tasks: 1 }]).unwrap()[0].question().to_string();
    let err = set(&["Say hello.", &gate], 0.5).check_disjoint(&sets, 2).unwrap_err().to_string();
    assert!(err.contains("anchor prompt anchors.txt line 2 is a prompt of the run's gate set (repeat:2)"), "{err}");
    let err = set(&[&confirm], 0.5).check_disjoint(&sets, 2).unwrap_err().to_string();
    assert!(err.contains("anchor prompt anchors.txt line 1 is a prompt of the run's confirm set of round 2 (repeat:2)"), "{err}");
    assert!(err.contains("anchors must not be evaluation tasks"), "{err}");
    // Rounds not scheduled are not compared, nor are training prompts.
    set(&[&confirm], 0.5).check_disjoint(&sets, 1).unwrap();
    set(&[&train, "Say hello."], 0.5).check_disjoint(&sets, 2).unwrap();
}

#[test]
fn anchors_split_by_hash_whatever_their_order() {
    let lines: Vec<String> = (0..10).map(|i| format!("Name a colour, number {i}.")).collect();
    let mut order: Vec<&str> = lines.iter().map(String::as_str).collect();
    let forward = set(&order, 0.4);
    order.reverse();
    let roles = |s: &AnchorSet| s.anchors().iter().map(|a| (a.text.clone(), a.role)).collect::<HashMap<_, _>>();
    assert_eq!(roles(&forward), roles(&set(&order, 0.4)));
    let guards = |s: &AnchorSet| s.anchors().iter().filter(|a| a.role == AnchorRole::Guard).count();
    assert_eq!(guards(&forward), 4);
    // The guards come first by hash.
    let mut ids: Vec<(u64, &str, AnchorRole)> = forward.anchors().iter().map(|a| (a.id, a.text.as_str(), a.role)).collect();
    ids.sort_by_key(|&(id, text, _)| (id, text));
    assert!(ids.iter().enumerate().all(|(i, a)| (a.2 == AnchorRole::Guard) == (i < 4)));
    assert_eq!([0.0, 0.25, 0.5, 1.0].map(|share| guards(&set(&order, share))), [0, 3, 5, 10]);
}

/// Whether `text` holds a product such as `12*3`, `4 x 5` or `6×7`.
fn has_product(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    let digit_at = |i: usize| chars.get(i).is_some_and(char::is_ascii_digit);
    (0..chars.len()).filter(|&i| digit_at(i) && !digit_at(i + 1)).any(|i| {
        let mut j = i + 1;
        j += usize::from(chars.get(j) == Some(&' '));
        if !matches!(chars.get(j), Some('*' | '×' | 'x')) {
            return false;
        }
        j += 1;
        j += usize::from(chars.get(j) == Some(&' '));
        digit_at(j)
    })
}

#[test]
fn the_builtin_anchors_are_distinct_short_and_off_task() {
    assert!(has_product("what is 12 * 3") && has_product("4x5") && has_product("6 ×7") && !has_product("x 2 and 3 x"));
    // Distinct, or `of` refuses them.
    let builtin = AnchorSet::of(&AnchorConfig::default()).unwrap();
    assert_eq!(builtin.len(), 160);
    assert_eq!(builtin.anchors().iter().filter(|a| a.role == AnchorRole::Guard).count(), 64);
    for a in builtin.anchors() {
        assert!(a.text.len() <= 200, "{}: {} bytes", a.origin, a.text.len());
        for shape in ["Answer:", "Repeat exactly", "JSON", "<tool", "tool", "using each of the numbers"] {
            assert!(!a.text.contains(shape), "{}: {shape}", a.origin);
        }
        assert!(!has_product(&a.text), "{}: a product", a.origin);
    }
    // No task of a built-in family is an anchor.
    let keys: HashSet<String> = builtin.anchors().iter().map(|a| messages_key(&a.messages())).collect();
    let texts: HashSet<&str> = builtin.anchors().iter().map(|a| a.text.as_str()).collect();
    for name in families::names() {
        let family = families::by_name(name).unwrap();
        for level in family.levels() {
            for i in 0..20 {
                let task = family.task(level, 0, i);
                assert!(!keys.contains(&task_key(&task)) && !texts.contains(task.question()), "{name}:{level} task {i}");
            }
        }
    }
}

#[test]
fn anchor_fingerprints_follow_ids_roles_and_cuts() {
    let first = AnchorReply {
        id: 1,
        role: AnchorRole::Guard,
        prompt: "Say yes.".into(),
        prompt_ids: vec![1, 2],
        seed: 3,
        reply: "yes".into(),
        reply_ids: vec![4, 5],
        truncated: false,
    };
    let second = AnchorReply { id: 2, role: AnchorRole::Distil, truncated: true, ..first.clone() };
    let fingerprint = |change: &dyn Fn(&mut AnchorReply)| {
        let mut changed = first.clone();
        change(&mut changed);
        Anchors::new(vec![changed, second.clone()]).fingerprint()
    };
    let base = fingerprint(&|_| {});
    let changes: [&dyn Fn(&mut AnchorReply); 7] = [
        &|r| r.id = 9,
        &|r| r.role = AnchorRole::Distil,
        &|r| r.prompt_ids[0] = 7,
        &|r| r.seed = 4,
        &|r| r.reply_ids[1] = 6,
        &|r| r.truncated = true,
        // A token moved from the prompt to the reply.
        &|r| (r.prompt_ids, r.reply_ids) = (vec![1], vec![2, 4, 5]),
    ];
    for (i, change) in changes.iter().enumerate() {
        assert_ne!(fingerprint(change), base, "change {i}");
    }
    assert_eq!(fingerprint(&|r| (r.prompt, r.reply) = ("Say no.".into(), "no".into())), base);
    assert_ne!(Anchors::new(vec![second.clone(), first.clone()]).fingerprint(), base);
    // What base_eval.json records, and the warning when over a fifth is cut.
    let summary = Anchors::new(vec![first.clone(), second.clone()]).summary(1.5);
    assert_eq!((summary.guard, summary.distil, summary.truncated, summary.mean_tokens), (1, 1, 1, 2.0));
    assert_eq!((summary.fingerprint, summary.secs), (base, 1.5));
    let warning = summary.cut_warning(128).unwrap();
    assert!(warning.starts_with("warning: 1 of 2 anchor replies were cut at 128 tokens (anchors.reply_tokens)"), "{warning}");
    let five = Anchors::new(vec![first.clone(), first.clone(), first.clone(), first, second]);
    assert_eq!(five.summary(0.0).cut_warning(128), None);
}
