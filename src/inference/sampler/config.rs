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
    /// Subtracted once from the logit of every recent token (0 = disabled).
    #[serde(default)]
    pub presence_penalty: f32,
    /// Subtracted from the logit of every recent token as many times as it
    /// occurs (0 = disabled).
    #[serde(default)]
    pub frequency_penalty: f32,
    /// How many recent tokens the three penalties consider; those of the
    /// prompt count too.
    pub repetition_window: usize,
    /// Token ids with a bias added to their logits, from [`BAN`] (never
    /// sampled) to 100; ids outside the vocabulary are ignored.
    #[serde(default)]
    pub logit_bias: Vec<(u32, f32)>,
    pub seed: Option<u64>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl SamplingConfig {
    /// Default sampling settings.
    pub const DEFAULT: Self = Self::filtered(0.8, 40, 0.95, 0.05);

    /// Plain temperature-1 sampling from the full distribution (every filter off).
    pub const UNFILTERED: Self = Self::filtered(1.0, 0, 1.0, 0.0);

    /// Sampling with these filters, without penalties, biases or a seed
    /// (for constants, which cannot take the rest of another one's fields).
    pub const fn filtered(temperature: f32, top_k: usize, top_p: f32, min_p: f32) -> Self {
        Self {
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_window: 64,
            logit_bias: Vec::new(),
            seed: None,
        }
    }

    /// Always pick the most likely token.
    pub fn greedy() -> Self {
        Self { temperature: 0.0, ..Self::UNFILTERED }
    }

    /// The tokens that the logit biases ban.
    pub(in crate::inference) fn banned(&self) -> impl Iterator<Item = u32> + '_ {
        self.logit_bias.iter().filter(|(_, bias)| *bias <= BAN).map(|b| b.0)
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
    /// or out of range (see [`SamplingConfig::validate`]). `logit_bias` is
    /// OpenAI's object `{"id": bias}` or llama.cpp's array of `[id, bias]`
    /// pairs, in which `false` bans a token, with at most [`MAX_BIASES`]
    /// entries; it replaces the present one.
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
        for (key, v) in set(&["logit_bias"]) {
            let entries = v.as_object().map_or(0, |o| o.len()).max(v.as_array().map_or(0, Vec::len));
            if entries > MAX_BIASES {
                bail!(Config, "'{key}' must have at most {MAX_BIASES} entries, not {entries}");
            }
            c.logit_bias = json_bias(v).ok_or_else(|| TritError::config(format!("'{key}' must be {BIAS_RANGE}, not {v}")))?;
        }
        Ok(c)
    }

    /// The fields of [`FLOATS`].
    fn floats(&mut self) -> [&mut f32; 6] {
        [
            &mut self.temperature,
            &mut self.top_p,
            &mut self.min_p,
            &mut self.repetition_penalty,
            &mut self.presence_penalty,
            &mut self.frequency_penalty,
        ]
    }

    /// Fails for values sampling is not defined for: a negative or non-finite
    /// temperature, `top_p` or `min_p` outside `[0, 1]`, a
    /// repetition penalty <= 0, a presence or frequency penalty outside
    /// `[-2, 2]`, a logit bias outside `[-100, 100]`.
    pub fn validate(&self) -> Result<()> {
        let mut c = self.clone();
        if let Some(((keys, _, range), x)) = FLOATS.iter().zip(c.floats()).find(|((_, allowed, _), x)| !allowed(**x)) {
            bail!(Config, "'{}' must be {range}, not {x}", keys[keys.len() - 1]);
        }
        if let Some((id, bias)) = self.logit_bias.iter().find(|(_, bias)| !is_bias(*bias)) {
            bail!(Config, "'logit_bias' must be {BIAS_RANGE}, not {bias} for {id}");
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
const FLOATS: [FloatSetting; 6] = [
    (&["temperature"], |t| t.is_finite() && t >= 0.0, "a number >= 0"),
    (&["top_p"], |p| (0.0..=1.0).contains(&p), "between 0 and 1"),
    (&["min_p"], |p| (0.0..=1.0).contains(&p), "between 0 and 1"),
    (&["repeat_penalty", "repetition_penalty"], |r| r.is_finite() && r > 0.0, "a number > 0"),
    (&["presence_penalty"], |p| (-2.0..=2.0).contains(&p), "between -2 and 2"),
    (&["frequency_penalty"], |p| (-2.0..=2.0).contains(&p), "between -2 and 2"),
];

/// The bias that bans a token, however likely it is.
pub(super) const BAN: f32 = -100.0;
/// Most entries of a `logit_bias` in JSON: every choice of a request keeps
/// its own copy, and every draw reads all of it.
pub const MAX_BIASES: usize = 4096;
const BIAS_RANGE: &str = "token ids with biases between -100 and 100";

fn is_bias(bias: f32) -> bool {
    (BAN..=-BAN).contains(&bias)
}

/// [`SamplingConfig::logit_bias`] of a JSON value (see
/// [`SamplingConfig::with_overrides`]), `None` if it is not one.
fn json_bias(v: &Value) -> Option<Vec<(u32, f32)>> {
    let bias = |v: &Value| match v {
        Value::Bool(false) => Some(BAN),
        _ => v.as_f64().map(|b| b as f32).filter(|&b| is_bias(b)),
    };
    match v {
        Value::Object(map) => map.iter().map(|(id, v)| Some((id.parse().ok()?, bias(v)?))).collect(),
        Value::Array(pairs) => pairs
            .iter()
            .map(|pair| match pair.as_array()?.as_slice() {
                [id, v] => Some((u32::try_from(id.as_u64()?).ok()?, bias(v)?)),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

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
