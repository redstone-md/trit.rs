//! The acceptance gate of a round: a candidate adapter replaces the
//! incumbent policy only if it is significantly better on the gate set,
//! does no harm by any guard, and is better on a fresh confirm set too.

use serde::{Deserialize, Serialize};

use super::config::{ensure, share};
use super::paired::Paired;
use super::scorecard::Scorecard;
use crate::Result;

/// Thresholds of the gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GateConfig {
    /// Least gain of greedy pass@1 on the gate set.
    pub min_delta: f64,
    /// Largest exact one-sided McNemar p-value of the gain.
    pub alpha: f64,
    /// Largest relative rise of the perplexity of the guard text over the base model's.
    pub perplexity_tolerance: f64,
    /// A drop of the share of well-formed replies below the incumbent's
    /// fails when its exact one-sided McNemar p-value is at most this.
    pub well_formed_alpha: f64,
    /// Largest drop of the share of well-formed replies that passes even
    /// when it is significant.
    pub well_formed_tolerance: f64,
    /// Largest rise of the share of truncated replies over the incumbent's.
    pub truncation_tolerance: f64,
    /// Largest mean reply length, as a multiple of the base model's.
    pub length_ratio: f64,
    /// With several families: least change of each family's pass@1.
    pub family_min_delta: f64,
    /// With several families: a family's drop is significant when its
    /// one-sided McNemar p-value is at most this.
    pub family_alpha: f64,
    /// Require a gain on a fresh confirm set as well.
    pub confirm: bool,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            min_delta: 0.02,
            alpha: 0.05,
            perplexity_tolerance: 0.03,
            well_formed_alpha: 0.05,
            well_formed_tolerance: 0.0,
            truncation_tolerance: 0.02,
            length_ratio: 1.5,
            family_min_delta: -0.02,
            family_alpha: 0.10,
            confirm: true,
        }
    }
}

impl GateConfig {
    /// Fails on thresholds out of their range: a percentage typed for a
    /// share would turn a check off.
    pub fn validate(&self) -> Result<()> {
        let length = self.length_ratio;
        [
            share("gate.min_delta", self.min_delta, 0.0, 1.0, false),
            share("gate.alpha", self.alpha, 0.0, 1.0, true),
            share("gate.perplexity_tolerance", self.perplexity_tolerance, 0.0, 1.0, false),
            share("gate.well_formed_alpha", self.well_formed_alpha, 0.0, 1.0, true),
            share("gate.well_formed_tolerance", self.well_formed_tolerance, 0.0, 1.0, false),
            share("gate.truncation_tolerance", self.truncation_tolerance, 0.0, 1.0, false),
            share("gate.family_min_delta", self.family_min_delta, -1.0, 0.0, false),
            share("gate.family_alpha", self.family_alpha, 0.0, 1.0, true),
            ensure(length > 0.0 && length.is_finite(), || format!("gate.length_ratio must be a positive number, not {length}")),
        ]
        .into_iter()
        .collect()
    }
}

/// Perplexities of the guard text.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Perplexities {
    /// Of the base model.
    pub base: f64,
    /// Of the candidate.
    pub candidate: f64,
}

/// What the guards compare beyond the incumbent's and candidate's results.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GuardStats {
    /// Mean greedy reply length of the base model on the gate set.
    pub base_mean_tokens: f64,
    /// Perplexities of the guard text, if one is set.
    pub perplexity: Option<Perplexities>,
}

/// One criterion of the gate and how the candidate fared.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Check {
    /// Short name (`gain`, `perplexity`, …).
    pub name: String,
    /// Whether the candidate meets it.
    pub passed: bool,
    /// The numbers behind it.
    pub detail: String,
}

/// The gate's verdict on the gate set: (a) a significant gain, (b–c) no
/// guard tripped, (d) no family harmed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Decision {
    /// Every check passed.
    pub accept: bool,
    /// Incumbent against candidate on the whole gate set.
    pub paired: Paired,
    /// The same per family, with several families.
    pub families: Vec<(String, Paired)>,
    /// Every check, in order.
    pub checks: Vec<Check>,
}

impl Decision {
    /// The details of the failed checks.
    pub fn reasons(&self) -> Vec<String> {
        self.checks.iter().filter(|c| !c.passed).map(|c| format!("{}: {}", c.name, c.detail)).collect()
    }
}

/// The verdict on the confirm set (e): incumbent and candidate answer a
/// fresh set, which guards against adapting to the gate set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Confirmation {
    /// The candidate gained.
    pub accept: bool,
    /// Incumbent against candidate.
    pub paired: Paired,
}

/// Decides whether candidates replace the incumbent.
#[derive(Debug, Clone, Default)]
pub struct Gate {
    cfg: GateConfig,
}

impl Gate {
    /// A gate with the thresholds of `cfg`.
    pub fn new(cfg: GateConfig) -> Self {
        Self { cfg }
    }

    /// Its thresholds.
    pub fn config(&self) -> &GateConfig {
        &self.cfg
    }

    /// Compare the candidate's greedy results on the gate set with the
    /// incumbent's (`best`), task by task, and check the guards.
    pub fn decide(&self, best: &Scorecard, cand: &Scorecard, guards: &GuardStats) -> Result<Decision> {
        let c = &self.cfg;
        let paired = best.paired(cand)?;
        let mut checks = vec![
            check(
                "gain",
                paired.reaches(c.min_delta) && paired.p_better <= c.alpha,
                format!(
                    "pass@1 {:.1}% -> {:.1}% ({:+.1} pp, need {:+.1}), {} gained / {} lost, p = {:.4} (need <= {})",
                    100.0 * paired.first,
                    100.0 * paired.second,
                    100.0 * paired.delta,
                    100.0 * c.min_delta,
                    paired.n01,
                    paired.n10,
                    paired.p_better,
                    c.alpha
                ),
            ),
            match guards.perplexity {
                Some(p) => {
                    let rise = p.candidate / p.base - 1.0;
                    let ok = p.candidate.is_finite() && rise <= c.perplexity_tolerance;
                    let detail = format!(
                        "{:.3} vs base {:.3} ({:+.2}%, limit +{:.2}%)",
                        p.candidate,
                        p.base,
                        100.0 * rise,
                        100.0 * c.perplexity_tolerance
                    );
                    check("perplexity", ok, detail)
                }
                None => check("perplexity", true, "no guard text".into()),
            },
            well_formed_check(best, cand, c)?,
            share_check("truncated", -cand.truncation_rate(), -best.truncation_rate(), -c.truncation_tolerance),
            {
                let limit = c.length_ratio * guards.base_mean_tokens;
                let mean = cand.mean_tokens();
                check("length", mean <= limit, format!("{mean:.1} tokens per reply (limit {limit:.1}: {}x the base)", c.length_ratio))
            },
        ];
        let mut families = Vec::new();
        let names = best.families();
        if names.len() > 1 {
            for name in names {
                let p = best.family(name).paired(&cand.family(name))?;
                let ok = p.reaches(c.family_min_delta) && p.p_worse > c.family_alpha;
                let detail = format!(
                    "{:+.1} pp (limit {:+.1}), {} gained / {} lost, p(worse) = {:.4} (need > {})",
                    100.0 * p.delta,
                    100.0 * c.family_min_delta,
                    p.n01,
                    p.n10,
                    p.p_worse,
                    c.family_alpha
                );
                checks.push(check(&format!("family {name}"), ok, detail));
                families.push((name.to_string(), p));
            }
        }
        Ok(Decision { accept: checks.iter().all(|c| c.passed), paired, families, checks })
    }

    /// Compare incumbent and candidate on a fresh confirm set: accepted
    /// when the candidate passes more tasks.
    pub fn confirm(&self, best: &Scorecard, cand: &Scorecard) -> Result<Confirmation> {
        let paired = best.paired(cand)?;
        Ok(Confirmation { accept: paired.delta > 0.0, paired })
    }
}

fn check(name: &str, passed: bool, detail: String) -> Check {
    Check { name: name.to_string(), passed, detail }
}

/// The candidate's share `cand` of replies must not fall below the
/// incumbent's `best` by more than `-slack` (negated shares: must not rise).
fn share_check(name: &str, cand: f64, best: f64, slack: f64) -> Check {
    let detail = format!("{:.1}% of replies vs {:.1}% (slack {:.1} pp)", 100.0 * cand.abs(), 100.0 * best.abs(), -100.0 * slack);
    check(name, cand >= best + slack - 1e-12, detail)
}

/// The candidate's share of well-formed replies must not drop below the
/// incumbent's: a drop fails when an exact one-sided McNemar test on the
/// replies that became malformed against those that became well-formed
/// finds it significant, unless it is within the tolerance.
fn well_formed_check(best: &Scorecard, cand: &Scorecard, c: &GateConfig) -> Result<Check> {
    let p = best.paired_by(cand, |o| o.well_formed)?;
    let ok = p.p_worse > c.well_formed_alpha || -p.delta <= c.well_formed_tolerance + 1e-12;
    let detail = format!(
        "{:.1}% of replies vs {:.1}%, {} became malformed / {} well-formed, p(worse) = {:.4} (need > {} or a drop of at most {:.1} pp)",
        100.0 * p.second,
        100.0 * p.first,
        p.n10,
        p.n01,
        p.p_worse,
        c.well_formed_alpha,
        100.0 * c.well_formed_tolerance
    );
    Ok(check("well-formed", ok, detail))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::improve::scorecard::tests::outcome;

    /// `n` tasks of `family`, those of `passed` passing (ids from `first`).
    fn card(first: u64, family: &str, passed: &[bool]) -> Scorecard {
        Scorecard { outcomes: passed.iter().enumerate().map(|(i, &p)| outcome(first + i as u64, family, p, 5)).collect() }
    }

    fn pattern(n: usize, pass: impl Fn(usize) -> bool) -> Vec<bool> {
        (0..n).map(pass).collect()
    }

    fn guards() -> GuardStats {
        GuardStats { base_mean_tokens: 5.0, perplexity: Some(Perplexities { base: 10.0, candidate: 10.2 }) }
    }

    #[test]
    fn significant_gains_without_harm_are_accepted() {
        let gate = Gate::default();
        let best = card(0, "a", &pattern(100, |i| i < 40));
        // 8 gained, 0 lost: p = 1/256.
        let cand = card(0, "a", &pattern(100, |i| i < 48));
        let d = gate.decide(&best, &cand, &guards()).unwrap();
        assert!(d.accept, "{:?}", d.reasons());
        assert_eq!((d.paired.n01, d.paired.n10), (8, 0));
        assert!(d.families.is_empty() && d.reasons().is_empty());
        assert!(gate.confirm(&best, &cand).unwrap().accept);
        assert!(!gate.confirm(&best, &best).unwrap().accept, "no gain on the confirm set");
    }

    #[test]
    fn small_or_insignificant_gains_are_rejected() {
        let gate = Gate::default();
        let best = card(0, "a", &pattern(100, |i| i < 40));
        // +1 pp is too little however clean.
        let d = gate.decide(&best, &card(0, "a", &pattern(100, |i| i < 41)), &guards()).unwrap();
        assert!(!d.accept && d.reasons()[0].starts_with("gain:"), "{:?}", d.reasons());
        // +4 pp of 12 gained and 8 lost is noise (p ≈ 0.25).
        let noisy = card(0, "a", &pattern(100, |i| (8..52).contains(&i)));
        let d = gate.decide(&best, &noisy, &guards()).unwrap();
        assert_eq!((d.paired.n01, d.paired.n10, d.accept), (12, 8, false));
        assert!((d.paired.delta - 0.04).abs() < 1e-12);
    }

    #[test]
    fn guards_reject_harmful_candidates() {
        let gate = Gate::default();
        let best = card(0, "a", &pattern(100, |i| i < 40));
        let cand = card(0, "a", &pattern(100, |i| i < 60));
        let failed = |cand: &Scorecard, guards: &GuardStats| {
            let d = gate.decide(&best, cand, guards).unwrap();
            assert!(!d.accept);
            d.checks.into_iter().filter(|c| !c.passed).map(|c| c.name).collect::<Vec<_>>()
        };
        let worse_ppl = GuardStats { perplexity: Some(Perplexities { base: 10.0, candidate: 10.4 }), ..guards() };
        assert_eq!(failed(&cand, &worse_ppl), ["perplexity"]);
        let nan = GuardStats { perplexity: Some(Perplexities { base: 10.0, candidate: f64::NAN }), ..guards() };
        assert_eq!(failed(&cand, &nan), ["perplexity"]);
        let mut long = cand.clone();
        long.outcomes.iter_mut().for_each(|o| o.tokens = 8);
        assert_eq!(failed(&long, &guards()), ["length"]);
        let mut cut = cand.clone();
        cut.outcomes[60..63].iter_mut().for_each(|o| o.truncated = true);
        assert_eq!(failed(&cut, &guards()), ["truncated"]);
        // Well-formed: 70% of the incumbent's replies, 40% of these (30 became malformed).
        let mut sloppy = cand.clone();
        sloppy.outcomes[40..].iter_mut().for_each(|o| o.well_formed = false);
        assert_eq!(failed(&sloppy, &guards()), ["well-formed"]);
        let d = gate.decide(&best, &cand, &GuardStats { perplexity: None, ..guards() }).unwrap();
        assert!(d.accept && d.checks[1].detail == "no guard text");
    }

    #[test]
    fn only_a_significant_drop_of_well_formed_replies_is_rejected() {
        let gate = Gate::default();
        let well_formed = |passed: Vec<bool>| {
            let mut c = card(0, "a", &passed);
            c.outcomes.iter_mut().for_each(|o| o.well_formed = true);
            c
        };
        let best = well_formed(pattern(300, |i| i < 100));
        let mut cand = well_formed(pattern(300, |i| i < 130));
        // One malformed reply of 300 (99.7% against 100%) is chance: p = 1/2.
        cand.outcomes[200].well_formed = false;
        let d = gate.decide(&best, &cand, &guards()).unwrap();
        assert!(d.accept, "{:?}", d.reasons());
        assert!(d.checks[2].detail.contains("1 became malformed / 0 well-formed, p(worse) = 0.5000"), "{}", d.checks[2].detail);
        // Four malformed are not significant (p = 1/16), five are (p = 1/32).
        cand.outcomes[201..204].iter_mut().for_each(|o| o.well_formed = false);
        assert!(gate.decide(&best, &cand, &guards()).unwrap().accept);
        cand.outcomes[204].well_formed = false;
        let d = gate.decide(&best, &cand, &guards()).unwrap();
        assert_eq!(d.reasons().len(), 1);
        assert!(d.reasons()[0].starts_with("well-formed: 98.3% of replies vs 100.0%"), "{:?}", d.reasons());
        // Replies that became well-formed offset those that did not.
        let mut worse = best.clone();
        worse.outcomes[250..253].iter_mut().for_each(|o| o.well_formed = false);
        let d = gate.decide(&worse, &cand, &guards()).unwrap();
        assert!(d.accept, "{:?}", d.reasons());
        // A drop within the tolerance passes however significant.
        let tolerant = Gate::new(GateConfig { well_formed_tolerance: 0.02, ..GateConfig::default() });
        assert!(tolerant.decide(&best, &cand, &guards()).unwrap().accept);
    }

    /// A gain of exactly the least gain, or a family's drop of exactly its
    /// limit, passes whatever the counts it starts from.
    #[test]
    fn limits_are_met_in_whole_tasks() {
        let gate = Gate::default();
        for k in 0..=294 {
            // +6 of 300 tasks: +2 pp.
            let d = gate.decide(&card(0, "a", &pattern(300, |i| i < k)), &card(0, "a", &pattern(300, |i| i < k + 6)), &guards()).unwrap();
            assert!(d.checks[0].passed, "{k}: {}", d.checks[0].detail);
        }
        let join = |a: Scorecard, b: Scorecard| Scorecard { outcomes: [a.outcomes, b.outcomes].concat() };
        for k in 9..=144 {
            // Family b gains 6 of 150 and loses 9: -2 pp.
            let best = join(card(0, "a", &pattern(100, |i| i < 40)), card(100, "b", &pattern(150, |i| i < k)));
            let cand = join(card(0, "a", &pattern(100, |i| i < 70)), card(100, "b", &pattern(150, |i| (9..k + 6).contains(&i))));
            let d = gate.decide(&best, &cand, &guards()).unwrap();
            assert!(d.accept, "{k}: {:?}", d.reasons());
        }
    }

    #[test]
    fn every_family_must_hold_its_ground() {
        let gate = Gate::default();
        let join = |a: Scorecard, b: Scorecard| Scorecard { outcomes: [a.outcomes, b.outcomes].concat() };
        let best = join(card(0, "a", &pattern(100, |i| i < 40)), card(100, "b", &pattern(100, |i| i < 50)));
        // Family a gains 30 tasks, b loses 6 of 50 (-6 pp).
        let cand = join(card(0, "a", &pattern(100, |i| i < 70)), card(100, "b", &pattern(100, |i| i < 44)));
        let d = gate.decide(&best, &cand, &guards()).unwrap();
        assert!(!d.accept);
        assert_eq!(d.families.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(d.reasons().len(), 1);
        assert!(d.reasons()[0].starts_with("family b: -6.0 pp"), "{:?}", d.reasons());
        // Losing 1 of 50 is within the limit.
        let cand = join(card(0, "a", &pattern(100, |i| i < 70)), card(100, "b", &pattern(100, |i| i < 49)));
        assert!(gate.decide(&best, &cand, &guards()).unwrap().accept);
    }
}
