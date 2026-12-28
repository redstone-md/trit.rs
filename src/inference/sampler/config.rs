//! Sampling settings: defaults, checks and JSON overrides.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::derive_seed;
use crate::{bail, Result, TritError};

/// Sampling hyper-parameters (`temperature = 0` means greedy).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingConfig {
    pub temperature: f32,
    /// Keep the `k` most likely tokens (0 = disabled).
    pub top_k: usize,
    /// Nucleus sampling threshold (1 = disabled).
    pub top_p: f32,
    /// Drop tokens whose probability is below `min_p · p_max` (0 = disabled).
    pub min_p: f32,
    /// Penalty for recently generated tokens (1 = disabled).
    pub repetition_penalty: f32,
    /// How many recent tokens the penalty considers.
    pub repetition_window: usize,
    pub seed: Option<u64>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl SamplingConfig {
    /// Default sampling settings.
    pub const DEFAULT: Self =
        Self { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05, repetition_penalty: 1.0, repetition_window: 64, seed: None };

    /// Plain temperature-1 sampling from the full distribution (every filter off).
    pub const UNFILTERED: Self = Self { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, repetition_penalty: 1.0, ..Self::DEFAULT };

    /// Always pick the most likely token.
    pub fn greedy() -> Self {
        Self { temperature: 0.0, ..Self::UNFILTERED }
    }

    /// The settings of sample `i` of several drawn for one prompt
    /// ([`Generator::sample_n`](super::Generator::sample_n)): the seed, if
    /// any, becomes [`derive_seed`]`(seed, i)`.
    pub fn for_sample(&self, i: usize) -> Self {
        Self { seed: self.seed.map(|s| derive_seed(s, i)), ..self.clone() }
    }

    /// The settings of the first `n` of several samples of one prompt:
    /// [`SamplingConfig::for_sample`] of `0..n`.
    pub fn samples(&self, n: usize) -> Vec<Self> {
        (0..n).map(|i| self.for_sample(i)).collect()
    }

    /// Copy with fields replaced by the matching keys of a JSON object.
    ///
    /// Unknown keys are ignored, and so are `null` and the `-1` that clients
    /// send as "unset" for `seed`, `top_k` and `repeat_last_n`. llama.cpp
    /// spellings (`repeat_penalty`, `repeat_last_n`) take precedence over the
    /// canonical ones. Fails for a value (of any spelling) of the wrong type
    /// or out of range (see [`SamplingConfig::validate`]).
    pub fn with_overrides(&self, overrides: &Value) -> Result<Self> {
        let Some(obj) = overrides.as_object() else { return Ok(self.clone()) };
        // The spellings of a setting that are set, the first one applied last.
        let set = |keys: &'static [&'static str]| keys.iter().rev().filter_map(|&k| obj.get(k).filter(|v| !v.is_null()).map(|v| (k, v)));
        let mut c = self.clone();
        for ((keys, allowed, range), field) in FLOATS.iter().zip(c.floats()) {
            for (key, v) in set(keys) {
                let x = v.as_f64().map(|x| x as f32).filter(|&x| allowed(x));
                *field = x.ok_or_else(|| TritError::config(format!("'{key}' must be {range}, not {v}")))?;
            }
        }
        for (keys, field) in [(&["top_k"][..], &mut c.top_k), (&["repeat_last_n", "repetition_window"], &mut c.repetition_window)] {
            for (key, v) in set(keys) {
                *field = json_count(key, v, true)?.map_or(*field, |n| n as usize);
            }
        }
        for (key, v) in set(&["seed"]) {
            c.seed = json_count(key, v, true)?.or(c.seed);
        }
        Ok(c)
    }

    /// The fields of [`FLOATS`].
    fn floats(&mut self) -> [&mut f32; 4] {
        [&mut self.temperature, &mut self.top_p, &mut self.min_p, &mut self.repetition_penalty]
    }

    /// Fails for values sampling is not defined for: a negative or non-finite
    /// temperature, `top_p` or `min_p` outside `[0, 1]`, a penalty <= 0.
    pub fn validate(&self) -> Result<()> {
        let mut c = self.clone();
        if let Some(((keys, _, range), x)) = FLOATS.iter().zip(c.floats()).find(|((_, allowed, _), x)| !allowed(**x)) {
            bail!(Config, "'{}' must be {range}, not {x}", keys[keys.len() - 1]);
        }
        Ok(())
    }

    /// Whether the most likely token is always picked: at temperature 0, or
    /// one so small that dividing logits by it would overflow.
    pub fn is_greedy(&self) -> bool {
        self.temperature.is_nan() || self.temperature < MIN_TEMPERATURE
    }
}

type FloatSetting = (&'static [&'static str], fn(f32) -> bool, &'static str);
/// Float settings of [`SamplingConfig::with_overrides`]: their keys
/// (llama.cpp's first, the field last), which values are allowed, and how to say so.
const FLOATS: [FloatSetting; 4] = [
    (&["temperature"], |t| t.is_finite() && t >= 0.0, "a number >= 0"),
    (&["top_p"], |p| (0.0..=1.0).contains(&p), "between 0 and 1"),
    (&["min_p"], |p| (0.0..=1.0).contains(&p), "between 0 and 1"),
    (&["repeat_penalty", "repetition_penalty"], |r| r.is_finite() && r > 0.0, "a number > 0"),
];

/// Temperatures below this sample greedily (see [`SamplingConfig::is_greedy`]).
const MIN_TEMPERATURE: f32 = 1e-6;

/// A non-negative integer JSON value `v` of `key` (integral floats such as
/// `5.0` too, huge ones saturated), or `None` for `-1` where `minus_one_unset`;
/// fails for anything else.
pub fn json_count(key: &str, v: &Value, minus_one_unset: bool) -> Result<Option<u64>> {
    let whole = v.as_i64().map(i128::from).or_else(|| v.as_u64().map(i128::from)).or_else(|| {
        let f = v.as_f64()?;
        (f.is_finite() && f.fract() == 0.0).then_some(f as i128)
    });
    match whole {
        Some(-1) if minus_one_unset => Ok(None),
        Some(n) if n >= 0 => Ok(Some(u64::try_from(n).unwrap_or(u64::MAX))),
        _ if minus_one_unset => bail!(Config, "'{key}' must be a non-negative integer (or -1 for the default), not {v}"),
        _ => bail!(Config, "'{key}' must be a non-negative integer, not {v}"),
    }
}
