//! The guards of the gate: what a candidate must not harm besides the
//! tasks it gains on (the guard text's perplexity, well-formed and
//! truncated replies, their length, and how far it drifts from the base
//! model on the anchors).

use serde::{Deserialize, Serialize};

use super::anchors::AnchorStats;
use super::gate::{check, Check, GateConfig};
use super::scorecard::Scorecard;
use crate::Result;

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
    /// The candidate against the base model on the guard anchors (none for
    /// a run without anchors; `prompts == 0` without guard anchors).
    #[serde(default)]
    pub anchors: Option<AnchorStats>,
}

impl GuardStats {
    /// The guard checks of a candidate against the incumbent (`best`), in
    /// order: perplexity, well-formed, truncated, length, kl, entropy.
    pub(super) fn checks(&self, best: &Scorecard, cand: &Scorecard, c: &GateConfig) -> Result<Vec<Check>> {
        Ok(vec![
            self.perplexity_check(c),
            well_formed_check(best, cand, c)?,
            share_check("truncated", -cand.truncation_rate(), -best.truncation_rate(), -c.truncation_tolerance),
            self.length_check(cand, c),
            self.anchor_check("kl", |a| kl_check(a, c)),
            self.anchor_check("entropy", |a| entropy_check(a, c)),
        ])
    }

    /// Check `name` of the guard anchors' statistics, which passes without them.
    fn anchor_check(&self, name: &str, of: impl Fn(&AnchorStats) -> (bool, String)) -> Check {
        let (ok, detail) = match self.anchors {
            None => (true, "no anchors".into()),
            Some(a) if a.prompts == 0 => (true, "no guard anchors".into()),
            Some(a) => of(&a),
        };
        check(name, ok, detail)
    }

    /// The guard text's perplexity must not rise by more than the tolerance.
    fn perplexity_check(&self, c: &GateConfig) -> Check {
        let Some(p) = self.perplexity else { return check("perplexity", true, "no guard text".into()) };
        let rise = p.candidate / p.base - 1.0;
        let ok = p.candidate.is_finite() && rise <= c.perplexity_tolerance;
        let detail =
            format!("{:.3} vs base {:.3} ({:+.2}%, limit +{:.2}%)", p.candidate, p.base, 100.0 * rise, 100.0 * c.perplexity_tolerance);
        check("perplexity", ok, detail)
    }

    /// The candidate's replies must not grow longer than the base model's by more than the ratio.
    fn length_check(&self, cand: &Scorecard, c: &GateConfig) -> Check {
        let limit = c.length_ratio * self.base_mean_tokens;
        let mean = cand.mean_tokens();
        check("length", mean <= limit, format!("{mean:.1} tokens per reply (limit {limit:.1}: {}x the base)", c.length_ratio))
    }
}

/// The candidate's mean KL from the base model must be at most the limit.
fn kl_check(a: &AnchorStats, c: &GateConfig) -> (bool, String) {
    let detail = format!(
        "{:.4} nats per token from the base on {} tokens of {} anchors (limit {}; worst: anchor {}, {:.4})",
        a.kl, a.tokens, a.prompts, c.kl_limit, a.worst_line, a.worst_kl
    );
    (a.kl.is_finite() && a.kl <= c.kl_limit, detail)
}

/// The candidate's mean entropy must keep the ratio of the base model's,
/// or fall at most the slack below it, whichever asks less.
fn entropy_check(a: &AnchorStats, c: &GateConfig) -> (bool, String) {
    let b = a.base_entropy;
    let need = (c.entropy_ratio * b).min(b - c.entropy_slack);
    let detail = format!(
        "{:.3} nats per token against the base's {b:.3} ({:.2}x; need {}x, or at most {} below)",
        a.entropy,
        a.entropy / b,
        c.entropy_ratio,
        c.entropy_slack
    );
    (a.entropy.is_finite() && a.entropy >= need - 1e-12, detail)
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
    use crate::improve::gate::tests::{card, guards, pattern};
    use crate::improve::Gate;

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
    fn guards_reject_drift_and_collapse_from_the_base() {
        let gate = Gate::default();
        let best = card(0, "a", &pattern(100, |i| i < 40));
        let cand = card(0, "a", &pattern(100, |i| i < 60));
        let decide = |anchors: Option<AnchorStats>| gate.decide(&best, &cand, &GuardStats { anchors, ..guards() }).unwrap();
        let failed = |a: AnchorStats| decide(Some(a)).checks.into_iter().filter(|c| !c.passed).map(|c| c.name).collect::<Vec<_>>();
        let stats = guards().anchors.unwrap();
        let d = decide(Some(stats));
        assert!(d.accept, "{:?}", d.reasons());
        let names: Vec<&str> = d.checks.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["gain", "perplexity", "well-formed", "truncated", "length", "kl", "entropy"]);
        let kl = "0.0500 nats per token from the base on 5000 tokens of 64 anchors (limit 0.1; worst: anchor 17, 0.0800)";
        assert_eq!(d.checks[5].detail, kl);
        assert_eq!(d.checks[6].detail, "1.000 nats per token against the base's 1.500 (0.67x; need 0.5x, or at most 0.05 below)");
        assert_eq!(failed(AnchorStats { kl: 0.2, ..stats }), ["kl"]);
        // 0.47x of the base's entropy.
        assert_eq!(failed(AnchorStats { entropy: 0.7, ..stats }), ["entropy"]);
        assert!(failed(AnchorStats { kl: 0.1, entropy: 0.75, ..stats }).is_empty(), "the limits pass");
        // A base with little entropy may lose the slack: here at most min(0.04, 0.03).
        assert!(failed(AnchorStats { base_entropy: 0.04, entropy: 0.0, ..stats }).is_empty());
        assert_eq!(failed(AnchorStats { base_entropy: 0.08, entropy: 0.02, ..stats }), ["entropy"]);
        assert!(failed(AnchorStats { base_entropy: 0.08, entropy: 0.03, ..stats }).is_empty());
        let nan = decide(Some(AnchorStats { kl: f64::NAN, ..stats }));
        assert!(!nan.accept && nan.checks[5].detail.starts_with("NaN nats per token"), "{:?}", nan.reasons());
        assert_eq!(failed(AnchorStats { entropy: f64::NAN, ..stats }), ["entropy"]);
        for (anchors, detail) in [(None, "no anchors"), (Some(AnchorStats::default()), "no guard anchors")] {
            let d = decide(anchors);
            assert!(d.accept && d.checks[5].detail == detail && d.checks[6].detail == detail, "{:?}", d.checks);
        }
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
}
