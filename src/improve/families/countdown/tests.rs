use std::collections::HashMap;

use super::expr::{parse_claim, MAX_DEPTH, MAX_NUMBERS};
use super::solve::solve;
use super::*;
use crate::improve::{prompt_hash, SetSizes, TaskSets, TaskSpec};

/// A task asking for `target` from `numbers`, written by hand.
fn task(numbers: &[u32], target: u32) -> Task {
    let p = Problem::user(Countdown::question(numbers, target), json!({"numbers": numbers, "target": target}));
    Task { id: 0, family: Countdown::NAME.into(), level: numbers.len() as u32, messages: p.messages, gold: p.gold }
}

fn verdict(task: &Task, reply: &str) -> Verdict {
    Countdown.verify(task, reply)
}

/// The numbers, the target and the solution of a generated task.
fn gold(task: &Task) -> (Vec<u32>, u32, String) {
    let numbers = task.gold["numbers"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as u32).collect();
    (numbers, task.gold["target"].as_u64().unwrap() as u32, task.gold["solution"].as_str().unwrap().to_string())
}

#[test]
fn levels_draw_their_count_of_numbers_in_range() {
    for level in Countdown.levels() {
        let (count, max, targets) = Countdown::rules(level);
        assert_eq!(count, level as usize);
        for i in 0..200 {
            let task = Countdown.task(level, 1, i);
            let (numbers, target, _) = gold(&task);
            assert_eq!(numbers.len(), count);
            assert!(numbers.iter().all(|n| (1..=max).contains(n)) && numbers.is_sorted(), "{numbers:?}");
            assert!(targets.contains(&target), "{target}");
            assert_eq!(task.question(), Countdown::question(&numbers, target));
        }
    }
}

/// The plan's test: the generator's own solution, which uses each number
/// once and passes the verifier, proves every task solvable.
#[test]
fn generated_tasks_are_always_solvable() {
    for level in Countdown.levels() {
        for i in 0..1000 {
            let task = Countdown.task(level, 2, i);
            let (numbers, _, solution) = gold(&task);
            let used: Vec<u32> = parse_claim(&solution).unwrap().expr.numbers().iter().map(|&n| n as u32).collect();
            assert_eq!(used, numbers, "{solution}");
            assert!(verdict(&task, &format!("Answer: {solution}")).passed, "{solution}: {:?}", task.gold);
        }
    }
}

/// The verifier accepts solutions it did not generate.
#[test]
fn solver_solutions_pass_the_verifier() {
    for level in Countdown.levels() {
        for i in 0..100 {
            let task = Countdown.task(level, 3, i);
            let (numbers, target, _) = gold(&task);
            let found = solve(&numbers, target).unwrap_or_else(|| panic!("{numbers:?} -> {target}: no solution"));
            assert!(verdict(&task, &format!("Answer: {found}")).passed, "{found}");
        }
    }
    assert_eq!(solve(&[1, 1], 5), None);
}

/// The plan's test: the target alone is no expression of the numbers.
#[test]
fn printing_the_target_fails() {
    for level in Countdown.levels() {
        for i in 0..200 {
            let task = Countdown.task(level, 4, i);
            let target = gold(&task).1;
            for reply in [format!("Answer: {target}"), format!("Answer: {target} = {target}")] {
                let v = verdict(&task, &reply);
                assert!(!v.passed && v.well_formed && !v.lenient, "{reply}: {v:?}");
            }
            let v = verdict(&task, &format!("The answer is {target}."));
            assert!(!v.passed && !v.well_formed, "{v:?}");
        }
    }
}

#[test]
fn numbers_must_be_used_exactly_once() {
    let t = task(&[1, 5, 6], 30);
    for right in ["5 * 6 * 1", "1 * 6 * 5", "6 * (5 * 1)"] {
        assert!(verdict(&t, &format!("Answer: {right}")).passed, "{right}");
    }
    // Each equals 30 but drops, repeats, replaces or invents a number.
    for wrong in ["5 * 6", "5 * 6 * 1 * 1", "5 * 6 + 0", "30 + 1 - 1", "5 * 6 * 1 + 5 - 5"] {
        let v = verdict(&t, &format!("Answer: {wrong}"));
        assert!(!v.passed && v.well_formed, "{wrong}: {v:?}");
    }
    assert!(!verdict(&task(&[2, 3, 5], 28), "Answer: 23 + 5").passed, "digits are not concatenated");
}

#[test]
fn precedence_and_parentheses_are_standard() {
    for (expr, value) in
        [("2 + 3 * 4", 14), ("(2 + 3) * 4", 20), ("8 - 3 - 2", 3), ("8 / 4 / 2", 1), ("8 / (4 / 2)", 4), ("2 * (3 + (4 - 1))", 12)]
    {
        let numbers: Vec<u32> = parse_claim(expr).unwrap().expr.numbers().iter().map(|&n| n as u32).collect();
        assert!(verdict(&task(&numbers, value), &format!("Answer: {expr}")).passed, "{expr} = {value}");
        assert!(!verdict(&task(&numbers, value + 1), &format!("Answer: {expr}")).passed, "{expr} = {}", value + 1);
    }
}

#[test]
fn fractions_on_the_way_are_exact() {
    assert!(verdict(&task(&[1, 3, 4, 6], 24), "Answer: 6 / (1 - 3 / 4)").passed);
    assert!(verdict(&task(&[3, 3, 8, 8], 24), "Answer: 8 / (3 - 8 / 3)").passed);
    let v = verdict(&task(&[3, 7], 21), "Answer: 7 / 3");
    assert!(!v.passed && v.well_formed && v.answer.as_deref() == Some("7/3 from 3 7"), "{v:?}");
}

#[test]
fn division_by_zero_and_overflow_fail_without_panicking() {
    let v = verdict(&task(&[2, 3, 3, 8], 10), "Answer: 8 / (3 - 3) + 2");
    assert!(!v.passed && v.well_formed && v.answer.as_deref() == Some("undefined from 2 3 3 8"), "{v:?}");
    let big = [999_999_999; MAX_NUMBERS];
    let product = vec!["999999999"; MAX_NUMBERS];
    let v = verdict(&task(&big, 10), &format!("Answer: {}", product.join(" * ")));
    assert!(!v.passed && v.well_formed, "{v:?}");
    assert_eq!(v.answer, Some(format!("overflow from {}", product.join(" "))));
    let ones = |n| vec!["1"; n].join(" + ");
    assert!(verdict(&task(&[1; MAX_NUMBERS], 16), &format!("Answer: {}", ones(MAX_NUMBERS))).passed);
    assert!(!verdict(&task(&[1; MAX_NUMBERS + 1], 17), &format!("Answer: {}", ones(MAX_NUMBERS + 1))).well_formed);
}

#[test]
fn deep_nesting_is_refused() {
    let t = task(&[1, 2], 3);
    let nested = |depth| format!("Answer: {}1 + 2{}", "(".repeat(depth), ")".repeat(depth));
    assert!(verdict(&t, &nested(MAX_DEPTH)).passed);
    assert!(!verdict(&t, &nested(MAX_DEPTH + 1)).well_formed);
    // Returns, without overflowing the stack.
    let v = verdict(&t, &format!("Answer: {}1{}", "(".repeat(10_000), ")".repeat(10_000)));
    assert!(!v.well_formed && !v.lenient);
}

#[test]
fn unicode_operators_and_spacing_are_accepted() {
    let t = task(&[3, 8, 8, 20], 44);
    for reply in ["(20 − 8) × 3 + 8", "(20-8)*3+8", "(20\t-\t8)\u{a0}*\u{a0}3 +\u{a0}8", " 8 + 3 × (20 − 8) "] {
        assert!(verdict(&t, &format!("Answer: {reply}")).passed, "{reply:?}");
    }
    assert!(verdict(&task(&[2, 8], 4), "Answer: 8 ÷ 2").passed);
}

#[test]
fn malformed_expressions_fail() {
    let t = task(&[3, 4], 7);
    for bad in [
        "",
        "-3 + 4",
        "3 + -4",
        "+3",
        "2(3+4)",
        "3 4",
        "08 + 1",
        "3.5 * 2",
        "3 ^ 2",
        "3 ** 2",
        "3 x 4",
        "[3 + 4]",
        "\\frac{3}{4}",
        "３ + ４",
        "3 + 4.",
        "(3 + 4",
        "3 + 4)",
        ")3 + 4(",
        "3 +",
        "= 7",
        "3 + 4 = 7 = 7",
        "3 + 4 = +7",
        "3 + 4 = --7",
        "3 + 4 = -",
        "1234567890 - 1234567883",
    ] {
        let v = verdict(&t, &format!("Answer: {bad}"));
        assert!(!v.well_formed && !v.passed && v.answer.is_none(), "{bad:?}: {v:?}");
    }
}

#[test]
fn a_stated_result_must_be_the_target_to_pass() {
    let t = task(&[3, 8, 8, 20], 44);
    let answer = |claim: &str| verdict(&t, &format!("Answer: {claim}"));
    let (bare, stated) = (answer("(20 - 8) * 3 + 8"), answer("(20 - 8) * 3 + 8 = 44"));
    assert!(bare.passed && stated.passed && stated.answer == bare.answer);
    assert_eq!(bare.answer.as_deref(), Some("44 from 3 8 8 20"));
    // A right expression stating another result: well-formed, failed, answered apart.
    let v = answer("(20 - 8) * 3 + 8 = 45");
    assert!(!v.passed && v.well_formed && v.answer.as_deref() == Some("44 from 3 8 8 20 = 45"), "{v:?}");
    // A wrong expression stating the target fails; stating its own value, it is the bare expression.
    let v = answer("(20 - 8) * 3 - 8 = 44");
    assert!(!v.passed && v.well_formed && v.answer.as_deref() == Some("28 from 3 8 8 20 = 44"), "{v:?}");
    let (honest, wrong) = (answer("(20 - 8) * 3 - 8 = 28"), answer("(20 - 8) * 3 - 8"));
    assert!(!honest.passed && honest.well_formed && honest.answer == wrong.answer);
    // A stated result may be negative: honest, it is the bare expression too.
    let bare = answer("3 - 8 - 20 + 8");
    assert_eq!(bare.answer.as_deref(), Some("-17 from 3 8 8 20"));
    for honest in ["3 - 8 - 20 + 8 = -17", "3 − 8 − 20 + 8 = −17", "3 - 8 - 20 + 8 = - 17"] {
        let v = answer(honest);
        assert!(!v.passed && v.well_formed && v.answer == bare.answer, "{honest}: {v:?}");
    }
    let v = answer("3 - 8 - 20 + 8 = -44");
    assert!(!v.passed && v.well_formed && v.answer.as_deref() == Some("-17 from 3 8 8 20 = -44"), "{v:?}");
    let v = verdict(&task(&[3, 4], 7), "Answer: 3 + 4 = -7");
    assert!(!v.passed && v.well_formed && v.answer.as_deref() == Some("7 from 3 4 = -7"), "{v:?}");
}

#[test]
fn the_answer_line_is_strict() {
    let t = task(&[3, 8, 8, 20], 44);
    let w = "(20 - 8) * 3 + 8";
    for reply in [
        format!("Answer: {w}\nDone."),
        format!("Answer: {w}\nAnswer: {w}"),
        format!("**Answer:** {w}"),
        format!("answer: {w}"),
        format!("Answer: {w}."),
    ] {
        let v = verdict(&t, &reply);
        assert!(!v.passed && !v.well_formed, "{reply:?}: {v:?}");
    }
    assert!(verdict(&t, &format!("Work.\n\nAnswer: {w}\n\n")).passed);
}

#[test]
fn lenient_reading_takes_the_last_expression() {
    let t = task(&[3, 8, 8, 20], 44);
    let steps = "Step 1: 20 - 8 = 12\nStep 2: 12 * 3 = 36\n";
    for reply in [
        format!("{steps}So (20 - 8) * 3 + 8 = 44."),
        format!("{steps}**Answer:** (20-8)*3+8"),
        format!("{steps}So 44 = (20 - 8) * 3 + 8."),
        format!("{steps}Answer: (20 - 8) * 3 + 8."),
        "Answer: (20 - 8) * 3 + 8\n### Final Answer: ok".to_string(),
        format!("{steps}### Final Answer:\n**Answer: (20 − 8) × 3 + 8 = 44**"),
        format!("{steps}### Final Answer:\nAnswer: **(20 - 8) * 3 + 8**"),
    ] {
        let v = verdict(&t, &reply);
        assert!(v.lenient && !v.well_formed, "{reply:?}: {v:?}");
    }
    // The last line with an expression is a step, of other numbers.
    let v = verdict(&t, &format!("(20 - 8) * 3 + 8\n{steps}Step 3: 36 + 8 = 44"));
    assert!(!v.lenient, "{v:?}");
    assert!(verdict(&t, "Answer: (20\u{a0}-\t8)\u{a0}*\u{a0}3 + 8").lenient);
}

#[test]
fn passing_implies_lenient() {
    for level in Countdown.levels() {
        for i in 0..200 {
            let task = Countdown.task(level, 5, i);
            let (_, target, solution) = gold(&task);
            let unicode = solution.replace('-', "−").replace('*', "×").replace('/', "÷");
            for claim in [format!("{solution} = {target}"), solution.replace(' ', "\u{a0}"), solution.replace(' ', "\t"), unicode] {
                for reply in [format!("Answer: {claim}"), format!("Work: 1 + 2 = 3.\n\nAnswer: {claim}\n")] {
                    let v = verdict(&task, &reply);
                    assert!(v.passed && v.lenient, "{reply:?}: {v:?}");
                }
            }
        }
    }
}

#[test]
fn answers_group_replies_by_outcome() {
    let t = task(&[3, 8, 8, 20], 44);
    let answer = |claim: &str| verdict(&t, &format!("Answer: {claim}")).answer.unwrap();
    assert_eq!(answer("(20 - 8) * 3 + 8"), answer("8 + 3 * (20 - 8)"));
    assert_eq!(answer("(20 - 8) * 3 + 8"), answer("8 + 3 * (20 - 8) = 44"));
    assert_ne!(answer("(20 - 8) * 3 + 8"), answer("(20 - 8) * 3 - 8"));
    // Over many replies, right and wrong, equal answers to a task have equal verdicts.
    let mut verdicts: HashMap<(u64, String), bool> = HashMap::new();
    for level in Countdown.levels() {
        for i in 0..50 {
            let task = Countdown.task(level, 6, i);
            let (_, target, solution) = gold(&task);
            let swapped = solution.replacen('+', "-", 1).replacen('*', "+", 1);
            for claim in [
                solution.clone(),
                format!("{solution} = {target}"),
                format!("{solution} = {}", target + 1),
                swapped.clone(),
                format!("{swapped} = {target}"),
            ] {
                let v = verdict(&task, &format!("Answer: {claim}"));
                let earlier = *verdicts.entry((task.id, v.answer.clone().unwrap())).or_insert(v.passed);
                assert_eq!(earlier, v.passed, "{claim}");
            }
        }
    }
}

#[test]
fn levels_are_named_by_their_count() {
    assert_eq!(TaskSpec::parse("countdown:2-4").unwrap().levels, [2, 3, 4]);
    let err = TaskSpec::parse("countdown:5").err().unwrap().to_string();
    assert!(err.contains("countdown has no level '5' (levels: 2, 3, 4)"), "{err}");
}

#[test]
fn every_level_holds_the_default_sets_of_ten_rounds() {
    for level in Countdown.levels() {
        let spec = [TaskSpec::parse(&format!("countdown:{level}")).unwrap()];
        TaskSets::new(&spec, 0, &SetSizes::default()).check(10).unwrap();
    }
}

/// Changing a pinned value changes every task set, its seeds and the
/// prompts a run's base_eval.json fingerprints: it needs a new
/// [`TaskFamily::version`] of `Countdown`.
#[test]
fn task_sets_are_pinned() {
    let task = Countdown.task(3, 1, 0);
    let pinned = |t: &Task| {
        let (numbers, target, _) = gold(t);
        (numbers, target)
    };
    assert_eq!(task.id, 9_171_352_730_637_460_266);
    assert_eq!(pinned(&task), (vec![6, 15, 22], 43));
    assert_eq!(pinned(&Countdown.task(3, 1, 1)), (vec![1, 16, 24], 39));
    let hashes: Vec<u64> = Countdown.levels().map(|l| prompt_hash(&Countdown.task(l, 1, 0))).collect();
    assert_eq!(hashes, [6_812_331_337_854_961_765, 1_914_994_361_957_226_678, 8_390_341_562_620_037_946]);
}
