//! How `extract` draws its notes and poses its questions.

use std::collections::{HashMap, HashSet};

use rand::SeedableRng;

use super::super::domains::DOMAINS;
use super::super::records::{Rank, Source};
use super::*;
use crate::improve::{prompt_hash, task_key, SetSizes, TaskSets, TaskSpec};
use crate::inference::Role;

#[test]
fn levels_ask_for_their_fields_in_their_form() {
    for level in Extract.levels() {
        let shape = level_of(level).shape;
        for i in 0..100 {
            let task = Extract.task(level, 21, i);
            let gold = gold(&task);
            assert_eq!(gold.fields.len(), shape.fields);
            assert_eq!(gold.form, level_of(level).form);
            assert_eq!(gold.nullable, shape.absent);
            match gold.form {
                Form::Call => {
                    assert_eq!(task.messages.len(), 2);
                    assert_eq!(task.messages[0].role, Role::System);
                    assert_eq!(task.messages[0].content, tools_system(None, &[tool_definition(&gold).python()]));
                    assert_eq!(task.messages[1].role, Role::User);
                }
                Form::Json => {
                    assert_eq!(task.messages.len(), 1);
                    assert_eq!(task.messages[0].role, Role::User);
                    for f in &gold.fields {
                        assert!(task.question().contains(&format!("\n- {} (", f.key)), "{}", task.question());
                    }
                }
            }
            if shape.style == Style::Plain {
                for f in gold.fields.iter().filter(|f| f.kind != FieldKind::Bool) {
                    let shown = f.value.as_str().map_or_else(|| f.value.to_string(), str::to_string);
                    assert!(task.question().contains(&shown), "{shown} in {}", task.question());
                }
            }
        }
    }
}

/// A gold date, amount or count as one number that orders them.
fn magnitude(value: &Value) -> u64 {
    match value {
        Value::Number(n) => n.as_u64().unwrap(),
        Value::String(s) => s.replace(['-', '.'], "").parse().unwrap(),
        _ => panic!("{value}"),
    }
}

/// Whether a gold value of `source` lies in its range.
fn in_range(source: Source, value: &Value) -> bool {
    let (lo, hi) = source.support();
    match source {
        Source::Count(..) | Source::Money(..) => (lo..=hi).contains(&(magnitude(value) as u32)),
        Source::Date => {
            let parts: Vec<u32> = value.as_str().unwrap().split('-').map(|p| p.parse().unwrap()).collect();
            (2024..=2026).contains(&parts[0]) && (1..=12).contains(&parts[1]) && (1..=28).contains(&parts[2])
        }
        _ => unreachable!(),
    }
}

/// A shape whose notes give each domain's ranked fields a distractor often.
const RANKED: Shape = Shape { fields: 4, distractors: 4, extras: 0, style: Style::Plain, absent: false };

#[test]
fn ranked_distractors_keep_their_order() {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for seed in 0..30_000 {
        let note = Note::draw(&mut StdRng::seed_from_u64(seed), RANKED);
        for (def, d) in &note.distractors {
            let Some(rank) = def.rank else { continue };
            let v = &note.asked.iter().find(|(f, _)| f.key == def.key).unwrap().1;
            assert!(in_range(def.source, v) && in_range(def.source, d), "{v} {d}");
            let (v, d) = (magnitude(v), magnitude(d));
            assert!(if rank == Rank::Above { d > v } else { d < v }, "{}: {d} against {v}", def.key);
            *counts.entry(def.key).or_default() += 1;
        }
    }
    assert_eq!(counts.len(), 4, "{counts:?}");
    assert!(counts.values().all(|&n| n >= 2000), "{counts:?}");
}

/// Every source the domains use.
fn sources() -> Vec<Source> {
    let mut out: Vec<Source> = Vec::new();
    for source in DOMAINS.iter().flat_map(|d| d.fields.iter().map(|f| f.source)) {
        if !out.contains(&source) {
            out.push(source);
        }
    }
    out
}

#[test]
fn fallback_values_stay_in_range() {
    let wraps = |source: Source, from: u32, to: u32| assert_eq!(source.next(from), to, "{source:?}");
    wraps(Source::Date, 27, 0);
    wraps(Source::Date, 12 * 28 + 27, 12 * 28);
    wraps(Source::Count(1, 500), 500, 1);
    wraps(Source::Code("ORD-", 5), 99_999, 10_000);
    wraps(Source::Clock, 43, 0);
    wraps(Source::Minutes, 12, 1);
    assert_eq!((Source::Clock.gold(43), Source::Clock.gold(0)), (json!("18:45"), json!("08:00")));
    assert_eq!((Source::Minutes.gold(12), Source::Minutes.gold(1)), (json!(180), json!(15)));
    for source in sources() {
        let (lo, hi) = source.support();
        assert_eq!(source.next(hi), if source == Source::Date { hi - DAYS_IN_MONTH + 1 } else { lo }, "{source:?}");
        let step = ((hi - lo) / 5000).max(1);
        for v in (lo..=hi).step_by(step as usize).chain([hi]) {
            assert!((lo..=hi).contains(&source.next(v)), "{source:?} {v}");
        }
    }
}

/// Days of a month in notes.
const DAYS_IN_MONTH: u32 = 28;

/// The longest piece of `template` between its placeholders.
fn fragment(template: &str) -> &str {
    template.split(['{', '}']).filter(|p| *p != "v" && *p != "d").max_by_key(|p| p.len()).unwrap()
}

/// Whether `text` holds `word` with no letter or digit right before or after.
fn holds(text: &str, word: &str) -> bool {
    text.match_indices(word).any(|(at, _)| {
        let before = text[..at].chars().next_back().is_none_or(|c| !c.is_alphanumeric());
        before && text[at + word.len()..].chars().next().is_none_or(|c| !c.is_alphanumeric())
    })
}

#[test]
fn absent_fields_are_not_given() {
    for level in [4, 8] {
        let shape = level_of(level).shape;
        let mut absent = 0;
        for seed in 0..2000 {
            let note = Note::draw(&mut StdRng::seed_from_u64(seed + 100_000 * u64::from(level)), shape);
            let Some((def, value)) = note.hidden else { continue };
            absent += 1;
            assert!(def.may_be_absent && def.key != "currency");
            assert_eq!(note.asked.iter().filter(|(_, v)| v.is_null()).count(), 1);
            for template in def.mentions.iter().chain(&def.distractor) {
                assert!(!note.text.contains(fragment(template)), "{template} in {}", note.text);
            }
            let by_chance = matches!(def.source, Source::Flag | Source::Count(..) | Source::Minutes | Source::Money(..) | Source::Clock);
            if !by_chance {
                for style in [Style::Plain, Style::Dates, Style::Free] {
                    for variant in 0..2 {
                        let shown = def.source.render(value, style, 0, variant);
                        assert!(!holds(&note.text, &shown), "{shown} in {}", note.text);
                    }
                }
            }
        }
        assert!((800..1200).contains(&absent), "{absent}");
    }
}

#[test]
fn prompts_are_distinct() {
    for level in Extract.levels() {
        let keys: HashSet<String> = (0..2000).map(|i| task_key(&Extract.task(level, 22, i))).collect();
        assert!(keys.len() >= 1990, "{}: {}", Extract.level_name(level), keys.len());
    }
}

#[test]
fn levels_are_named() {
    assert_eq!(TaskSpec::parse("extract:json2-json6").unwrap().levels, [1, 2, 3, 4]);
    assert_eq!(TaskSpec::parse("extract:call2-call6").unwrap().levels, [5, 6, 7, 8]);
    for name in ["json5", "2"] {
        let err = TaskSpec::parse(&format!("extract:{name}")).err().unwrap().to_string();
        let levels = "levels: json2, json3, json4, json6, call2, call3, call4, call6";
        assert!(err.contains(&format!("extract has no level '{name}' ({levels})")), "{err}");
    }
}

#[test]
fn every_level_holds_the_default_sets_of_ten_rounds() {
    for level in Extract.levels() {
        let spec = [TaskSpec::parse(&format!("extract:{}", Extract.level_name(level))).unwrap()];
        TaskSets::new(&spec, 0, &SetSizes::default()).check(10).unwrap();
    }
}

/// Changing a pinned value changes every task set, its seeds and the
/// prompts a run's base_eval.json fingerprints: it needs a new
/// [`TaskFamily::version`] of `Extract`.
#[test]
fn task_sets_are_pinned() {
    let task = Extract.task(2, 1, 0);
    let gold = gold(&task);
    assert_eq!(task.id, 13_907_720_566_461_095_031);
    assert_eq!(gold.tool, "register_payment");
    assert_eq!(gold.object().python(), r#"{"invoice": "INV-3818", "amount": 35349.47, "currency": "GBP"}"#);
    let hashes: Vec<u64> = Extract.levels().map(|l| prompt_hash(&Extract.task(l, 1, 0))).collect();
    let pinned = [
        12_948_448_567_154_058_819,
        12_667_252_810_333_277_840,
        9_278_428_345_692_358_930,
        618_932_586_898_729_626,
        16_458_645_151_026_204_370,
        9_815_764_482_792_592_211,
        2_854_728_567_099_220_595,
        12_137_795_479_064_455_150,
    ];
    assert_eq!(hashes, pinned);
}
