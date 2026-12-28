//! Limits on sizes and integers: `minItems`, `maxItems`, `minLength`,
//! `maxLength`, `minimum`, `maximum` and the exclusive bounds.

use super::keywords::Members;
use super::schema::types;
use crate::inference::json::Json;

/// Largest magnitude of a bounded integer: its digits and sign fit in a number.
const LARGEST: i128 = 10i128.pow(super::MAX_NUMBER as u32 - 1) - 1;

/// The values from `min` to `max`, both included.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Span<T> {
    pub(super) min: T,
    pub(super) max: T,
}

impl<T: Ord + Copy> Span<T> {
    pub(super) fn contains(&self, x: T) -> bool {
        (self.min..=self.max).contains(&x)
    }

    fn is_empty(&self) -> bool {
        self.min > self.max
    }

    fn and(self, other: Self) -> Self {
        Self { min: self.min.max(other.min), max: self.max.min(other.max) }
    }
}

impl Span<usize> {
    pub(super) const ALL: Self = Self { min: 0, max: usize::MAX };
}

/// The limits a value must keep to, by its type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Limits {
    /// Items of an array.
    pub(super) items: Span<usize>,
    /// Characters of a string.
    pub(super) chars: Span<usize>,
    /// Value of an integer (`None`: any).
    pub(super) value: Option<Span<i128>>,
}

impl Limits {
    pub(super) const NONE: Self = Self { items: Span::ALL, chars: Span::ALL, value: None };

    /// The keywords read here.
    pub(super) const KEYWORDS: [&str; 8] =
        ["minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"];

    /// The limits `schema` sets (values that are no limits are ignored, as other keywords are).
    pub(super) fn of(schema: &Members) -> Self {
        let count = |keyword: &str| integer(schema.get(keyword)?, f64::ceil).and_then(|n| usize::try_from(n).ok());
        let size = |min: &str, max: &str| Span { min: count(min).unwrap_or(0), max: count(max).unwrap_or(usize::MAX) };
        // The exclusive bounds are numbers, or (in older drafts) flags of the inclusive ones.
        let bound = |keyword: &str, exclusive: &str, inwards: i128, round: fn(f64) -> f64, outwards: fn(f64) -> f64| {
            let flag = schema.get(exclusive) == Some(&Json::Bool(true));
            let at =
                |k: &str, open: bool| Some(integer(schema.get(k)?, if open { outwards } else { round })? + if open { inwards } else { 0 });
            [at(keyword, flag), at(exclusive, true)]
        };
        let min = bound("minimum", "exclusiveMinimum", 1, f64::ceil, f64::floor).into_iter().flatten().max();
        let max = bound("maximum", "exclusiveMaximum", -1, f64::floor, f64::ceil).into_iter().flatten().min();
        let value = (min.is_some() || max.is_some()).then(|| Span { min: min.unwrap_or(-LARGEST), max: max.unwrap_or(LARGEST) });
        Self { items: size("minItems", "maxItems"), chars: size("minLength", "maxLength"), value }
    }

    /// The limits that keep to both.
    pub(super) fn and(self, other: Self) -> Self {
        let value = match (self.value, other.value) {
            (Some(a), Some(b)) => Some(a.and(b)),
            (a, b) => a.or(b),
        };
        Self { items: self.items.and(other.items), chars: self.chars.and(other.chars), value }
    }

    /// Those of `mask`'s types that have a value within the limits.
    pub(super) fn possible(&self, mask: u8) -> u8 {
        let mut mask = mask;
        for (kind, none) in [(types::ARRAY, self.items.is_empty()), (types::STRING, self.chars.is_empty())] {
            mask &= if none { !kind } else { types::ALL };
        }
        // (The bounds of other numbers are not enforced.)
        if mask & types::NUMBER == 0 && self.value.is_some_and(|v| v.is_empty()) {
            mask &= !types::INTEGER;
        }
        mask
    }

    /// Whether `value` keeps to the limits (numbers that are no integers always do).
    pub(super) fn hold(&self, value: &Json) -> bool {
        match value {
            Json::Array(items) => self.items.contains(items.len()),
            Json::String(s) => self.chars.contains(s.chars().count()),
            Json::Number(n) if n.parse::<f64>().is_ok_and(|x| x.fract() == 0.0) => {
                integer(value, f64::round).is_none_or(|n| self.value.is_none_or(|v| v.contains(n)))
            }
            _ => true,
        }
    }
}

/// The integer nearest to a number in the direction of `round`, at most [`LARGEST`] in size.
fn integer(number: &Json, round: fn(f64) -> f64) -> Option<i128> {
    let Json::Number(raw) = number else { return None };
    let exact = raw.parse::<i128>().ok();
    let n = exact.or_else(|| raw.parse::<f64>().ok().map(|x| round(x) as i128))?;
    Some(n.clamp(-LARGEST, LARGEST))
}
