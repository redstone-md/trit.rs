//! The acceptance gate of a round: a candidate adapter replaces the
//! incumbent policy only if it is significantly better on the gate set,
//! does no harm by any guard, and is better on a fresh confirm set too.

use serde::{Deserialize, Serialize};

use super::config::{ensure, share};
use super::guards::GuardStats;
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
    /// Largest mean KL(base ‖ candidate) per token on the guard anchors'
    /// base replies, in nats.
    pub kl_limit: f64,
    /// Least mean entropy of the candidate's next-token distributions on
    /// those replies, as a multiple of the base model's…
    pub entropy_ratio: f64,
    /// …unless it is at most this many nats per token below the base's
    /// (for bases with little entropy to lose).
    pub entropy_slack: f64,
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
            kl_limit: 0.1,
            entropy_ratio: 0.5,
            entropy_slack: 0.05,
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
        let (length, kl, slack) = (self.length_ratio, self.kl_limit, self.entropy_slack);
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
            ensure(kl > 0.0 && kl.is_finite(), || format!("gate.kl_limit must be a positive number of nats per token, not {kl}")),
            share("gate.entropy_ratio", self.entropy_ratio, 0.0, 1.0, false),
            ensure(slack >= 0.0 && slack.is_finite(), || {
                format!("gate.entropy_slack must be a finite number of nats of at least 0, not {slack}")
            }),
        ]
        .into_iter()
        .collect()
    }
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
        let mut checks = vec![check(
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
        )];
        checks.extend(guards.checks(best, cand, c)?);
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

/// A check named `name` with its outcome and the numbers behind it.
pub(super) fn check(name: &str, passed: bool, detail: String) -> Check {
    Check { name: name.to_string(), passed, detail }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::improve::anchors::AnchorStats;
    use crate::improve::guards::Perplexities;
    use crate::improve::scorecard::tests::outcome;

    /// `n` tasks of `family`, those of `passed` passing (ids from `first`).
    pub(crate) fn card(first: u64, family: &str, passed: &[bool]) -> Scorecard {
        Scorecard { outcomes: passed.iter().enumerate().map(|(i, &p)| outcome(first + i as u64, family, p, 5)).collect() }
    }

    /// Whether each of `n` tasks passes.
    pub(crate) fn pattern(n: usize, pass: impl Fn(usize) -> bool) -> Vec<bool> {
        (0..n).map(pass).collect()
    }

    /// Guard statistics every candidate of these tests passes.
    pub(crate) fn guards() -> GuardStats {
        let anchors = AnchorStats { prompts: 64, tokens: 5000, kl: 0.05, worst_kl: 0.08, worst_line: 17, base_entropy: 1.5, entropy: 1.0 };
        GuardStats { base_mean_tokens: 5.0, perplexity: Some(Perplexities { base: 10.0, candidate: 10.2 }), anchors: Some(anchors) }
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
