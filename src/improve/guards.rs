//! The guards of the gate: what a candidate must not harm besides the
//! tasks it gains on (the guard text's perplexity, well-formed and
//! truncated replies, their length).

use serde::{Deserialize, Serialize};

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
}

impl GuardStats {
    /// The guard checks of a candidate against the incumbent (`best`), in
    /// order: perplexity, well-formed, truncated, length.
    pub(super) fn checks(&self, best: &Scorecard, cand: &Scorecard, c: &GateConfig) -> Result<Vec<Check>> {
        Ok(vec![
            self.perplexity_check(c),
            well_formed_check(best, cand, c)?,
            share_check("truncated", -cand.truncation_rate(), -best.truncation_rate(), -c.truncation_tolerance),
            self.length_check(cand, c),
        ])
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
