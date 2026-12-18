//! Tests of the anchor prompts and the base model's replies to them.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use super::divergence::position;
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

#[test]
fn anchor_records_come_from_complete_distil_replies() {
    let reply = |id: u64, role, truncated| AnchorReply {
        id,
        role,
        prompt: format!("Prompt {id}."),
        prompt_ids: vec![1, id as u32],
        seed: id,
        reply: "yes".into(),
        reply_ids: vec![id as u32, 2, 3],
        truncated,
    };
    // Distil anchors 10..20 are complete; 20 and 21 were cut, 30 is a guard anchor.
    let mut replies: Vec<AnchorReply> = (10..20).map(|id| reply(id, AnchorRole::Distil, false)).collect();
    replies.extend([reply(20, AnchorRole::Distil, true), reply(21, AnchorRole::Distil, true), reply(30, AnchorRole::Guard, false)]);
    let anchors = Anchors::new(replies.clone());
    let records = anchors.records(4, 6, 7);
    assert_eq!(records.len(), 6);
    assert_eq!(anchors.records(4, 6, 7), records, "seeded");
    assert_ne!(anchors.records(4, 6, 8), records);
    let ids: HashSet<u64> = records.iter().map(|r| r.task).collect();
    assert!(ids.len() == 6 && ids.iter().all(|id| (10..20).contains(id)), "{ids:?}");
    for r in &records {
        let from = &replies[r.task as usize - 10];
        assert!(r.anchor && !r.replay && r.round == 4 && r.family == "anchor" && r.level == 0, "{r:?}");
        assert_eq!((&r.prompt_ids, &r.completion_ids), (&from.prompt_ids, &from.reply_ids));
    }
    // Capped by the complete distil replies; none without any.
    assert_eq!(anchors.records(4, 50, 7).len(), 10);
    assert_eq!(anchors.records(4, 0, 7), []);
    assert_eq!(Anchors::new(replies[10..].to_vec()).records(4, 5, 7), []);
}

#[test]
fn position_statistics_match_closed_forms() {
    let close = |got: [f64; 3], want: [f64; 3], tol: f64| {
        assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() < tol), "{got:?} against {want:?}");
    };
    let third = 3.0f32.ln();
    // p_base = (1/2, 1/2), p_cand = (3/4, 1/4).
    let h_cand = -(0.75 * 0.75f64.ln() + 0.25 * 0.25f64.ln());
    close(position(&[0.0, 0.0], &[third, 0.0]), [0.5 * (4.0f64 / 3.0).ln(), 2.0f64.ln(), h_cand], 1e-7);
    // Exact logits: closed forms in e².
    let e2 = 2.0f64.exp();
    let exact = position(&[0.0, 0.0], &[2.0, 0.0]);
    close(exact, [(e2 + 1.0).ln() - 1.0 - 2.0f64.ln(), 2.0f64.ln(), (e2 + 1.0).ln() - 2.0 * e2 / (e2 + 1.0)], 1e-12);
    let row = [0.3, -1.2, 2.5, 0.0];
    let same = position(&row, &row);
    assert_eq!(same[0], 0.0);
    assert_eq!(same[1], same[2]);
    // Shifts cancel: exactly for exact sums, within f32 rounding otherwise.
    assert_eq!(position(&[1024.0, 1024.0], &[1026.0, 1024.0]).map(f64::to_bits), exact.map(f64::to_bits));
    close(position(&[1000.0, 1000.0], &[1000.0 + third, 1000.0]), position(&[0.0, 0.0], &[third, 0.0]), 1e-5);
    let far = position(&[1e4, -1e4, 0.0], &[-1e4, 1e4, 0.0]);
    assert!(far.iter().all(|v| v.is_finite()) && far[0] > 1e4, "{far:?}");
}

#[test]
fn divergence_is_zero_without_a_change_and_grows_with_b() {
    use crate::models::{Transformer, TransformerConfig};
    use crate::nn::{LoraConfig, Module};
    use crate::tensor::Tensor;
    crate::rng::manual_seed(31);
    let reply = |id: u64, role, prompt_ids: Vec<u32>, reply_ids: Vec<u32>| AnchorReply {
        id,
        role,
        prompt: String::new(),
        prompt_ids,
        seed: 0,
        reply: String::new(),
        reply_ids,
        truncated: false,
    };
    let anchors = Anchors::new(vec![
        reply(1, AnchorRole::Guard, vec![1, 2, 3], vec![4, 5, 6, 7]),
        reply(2, AnchorRole::Distil, vec![9, 8], vec![7, 6, 5, 4, 3, 2]),
        reply(3, AnchorRole::Guard, vec![10, 11], vec![12, 13]),
    ]);
    let cfg = TransformerConfig::new(64, 32, 1, 4, 2, 64);
    let stats = anchors.divergence(&mut Transformer::new(cfg.clone()).unwrap()).unwrap();
    assert_eq!((stats.prompts, stats.tokens, stats.kl, stats.worst_kl), (2, 6, 0.0, 0.0), "a model without adapters");
    assert!(stats.entropy == stats.base_entropy && stats.entropy > 0.0 && stats.is_finite(), "{stats:?}");
    let lora = LoraConfig { rank: 2, alpha: 4.0, targets: Vec::new(), layers: None };
    let mut model = Transformer::new(TransformerConfig { lora: Some(lora), ..cfg }).unwrap();
    let zero = anchors.divergence(&mut model).unwrap();
    assert_eq!((zero.prompts, zero.tokens, zero.kl, zero.worst_kl), (2, 6, 0.0, 0.0), "B = 0");
    assert_eq!(zero.entropy, zero.base_entropy);
    for (_, t) in model.named_parameters().into_iter().filter(|(n, _)| n.ends_with("lora_b")) {
        t.copy_(&Tensor::randn(t.dims().to_vec())).unwrap();
    }
    let moved = anchors.divergence(&mut model).unwrap();
    assert!(moved.kl > 0.0 && moved.is_finite() && moved.worst_kl >= moved.kl, "{moved:?}");
    assert!([1, 3].contains(&moved.worst_line), "a guard anchor's line: {moved:?}");
    assert_eq!(moved.base_entropy, zero.base_entropy, "the base is the model with its adapters off");
    let distil = Anchors::new(anchors.replies().iter().filter(|r| r.role == AnchorRole::Distil).cloned().collect());
    assert_eq!(distil.divergence(&mut model).unwrap(), AnchorStats::default());
    let beyond = Anchors::new(vec![reply(4, AnchorRole::Distil, vec![1], vec![2]), reply(5, AnchorRole::Guard, vec![1], vec![2, 64])]);
    let err = beyond.divergence(&mut model).unwrap_err().to_string();
    assert!(err.contains("anchors.jsonl line 2: token 64 is beyond the model's vocabulary of 64"), "{err}");
}
