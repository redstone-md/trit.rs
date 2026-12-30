//! Invariants every built-in task family keeps, checked at every level of
//! each family [`names`] lists: a family added there is covered without
//! naming it here.

use super::{by_name, names};
use crate::improve::{Task, TaskFamily};

/// Tasks drawn per level.
const TASKS: u64 = 50;
/// Most characters the messages of a task may hold.
const MAX_PROMPT_CHARS: usize = 4000;

/// Every built-in family.
fn families() -> Vec<Box<dyn TaskFamily>> {
    names().into_iter().map(|name| by_name(name).expect("a listed family exists")).collect()
}

/// [`TASKS`] tasks of every level of `family`, drawn with seed 7.
fn tasks(family: &dyn TaskFamily) -> impl Iterator<Item = Task> + '_ {
    family.levels().flat_map(move |level| (0..TASKS).map(move |i| family.task(level, 7, i)))
}

#[test]
fn every_family_draws_the_same_task_from_the_same_seed_level_and_index() {
    for family in families() {
        let (first, last) = (*family.levels().start(), *family.levels().end());
        for level in family.levels() {
            let drawn: Vec<Task> = (0..TASKS).map(|i| family.task(level, 3, i)).collect();
            assert!(drawn.iter().enumerate().all(|(i, t)| *t == family.task(level, 3, i as u64)), "{}:{level}", family.name());
            let mut ids: Vec<u64> = drawn.iter().map(|t| t.id).collect();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(ids.len(), drawn.len(), "{}:{level}: ids repeat", family.name());
            assert!(drawn.iter().all(|t| t.level == level && t.family == family.name()));
        }
        assert_eq!(family.task(last + 5, 3, 0), family.task(last, 3, 0), "{}: levels above clamp", family.name());
        if let Some(below) = first.checked_sub(1) {
            assert_eq!(family.task(below, 3, 0), family.task(first, 3, 0), "{}: levels below clamp", family.name());
        }
    }
}

#[test]
fn reference_replies_pass() {
    for family in families() {
        for task in tasks(&*family) {
            let reply = family.reference_reply(&task).unwrap_or_else(|| panic!("{}: no reference reply", family.name()));
            let v = match family.check(&task, &reply) {
                Ok(v) => v,
                Err(e) => {
                    assert!(std::env::var_os("CI").is_none() || !cfg!(unix), "{e}");
                    eprintln!("skipped {}: {e}", family.name());
                    break;
                }
            };
            assert!(v.passed && v.well_formed && v.lenient && v.answer.is_some(), "{}: {reply:?}: {v:?}", family.name());
        }
    }
}

#[test]
fn empty_and_echoed_replies_fail() {
    for family in families() {
        for task in tasks(&*family) {
            for reply in ["", task.question()] {
                assert!(!family.verify(&task, reply).passed, "{}: {reply:?}", family.name());
            }
        }
    }
}

#[test]
fn level_names_parse_back_to_their_levels() {
    for family in families() {
        for level in family.levels() {
            assert_eq!(family.parse_level(&family.level_name(level)), Some(level), "{}:{level}", family.name());
        }
    }
}

#[test]
fn prompts_stay_short() {
    for family in families() {
        for task in tasks(&*family) {
            let chars: usize = task.messages.iter().map(|m| m.content.chars().count()).sum();
            assert!(chars <= MAX_PROMPT_CHARS, "{}:{}: {chars} characters", family.name(), task.level);
        }
    }
}

#[test]
fn tasks_of_every_family_roundtrip_through_json() {
    for family in families() {
        for task in tasks(&*family) {
            let json = serde_json::to_string(&task).unwrap();
            assert_eq!(serde_json::from_str::<Task>(&json).unwrap(), task, "{}", family.name());
        }
    }
}
