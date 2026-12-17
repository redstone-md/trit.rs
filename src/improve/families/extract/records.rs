//! The notes `extract` asks about: three domains of eight fields each, the
//! values the fields hold, and the sentences that give them, some with a
//! second value of the same kind that the field's description rules out.

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::Rng;
use serde_json::{json, Value};

use super::fields::FieldKind;
use super::pools::{CITIES, COMPANIES, CURRENCIES, CURRENCY_NAMES, CURRENCY_SIGNS, FIRST_NAMES, ITEMS, LAST_NAMES, MONTHS, TOPICS};

/// How freely a note writes its values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Style {
    /// As the JSON wants them.
    Plain,
    /// Dates in words.
    Dates,
    /// Dates in words, amounts with currency signs and separators, 12-hour
    /// times, durations in hours, currencies by name.
    Free,
}

/// Where a field's values come from. A value is a number in the source's
/// support ([`Source::support`]): an entry of a pool, a count, cents, a day
/// or a quarter hour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Source {
    Person,
    City,
    Item,
    Topic,
    Company,
    /// A prefix and a number of this many digits.
    Code(&'static str, u32),
    /// A whole number in this range.
    Count(u32, u32),
    /// A duration of 15 to 180 minutes, in quarter hours.
    Minutes,
    /// An amount, in cents in this range.
    Money(u32, u32),
    /// A day of 2024 to 2026, every month taken to have 28 days.
    Date,
    /// A quarter hour from 08:00 to 18:45.
    Clock,
    Currency,
    /// Yes (1) or no (0).
    Flag,
}

/// The currency of amounts in a domain without a currency field.
const USD: u32 = 1;
/// Days of a month, and the first year, of [`Source::Date`].
const DAYS: u32 = 28;
const FIRST_YEAR: u32 = 2024;

impl Source {
    /// The values of the source: from the first to the last, inclusive.
    pub(super) fn support(self) -> (u32, u32) {
        match self {
            Self::Person => (0, (FIRST_NAMES.len() * LAST_NAMES.len()) as u32 - 1),
            Self::City => (0, CITIES.len() as u32 - 1),
            Self::Item => (0, ITEMS.len() as u32 - 1),
            Self::Topic => (0, TOPICS.len() as u32 - 1),
            Self::Company => (0, COMPANIES.len() as u32 - 1),
            Self::Code(_, digits) => (10u32.pow(digits - 1), 10u32.pow(digits) - 1),
            Self::Count(lo, hi) | Self::Money(lo, hi) => (lo, hi),
            Self::Minutes => (1, 12),
            Self::Date => (0, 3 * 12 * DAYS - 1),
            Self::Clock => (0, 11 * 4 - 1),
            Self::Currency => (0, CURRENCIES.len() as u32 - 1),
            Self::Flag => (0, 1),
        }
    }

    /// How a reply gives the value.
    pub(super) fn kind(self) -> FieldKind {
        match self {
            Self::Person | Self::City | Self::Item | Self::Topic | Self::Company => FieldKind::Text,
            Self::Code(..) => FieldKind::Code,
            Self::Count(..) | Self::Minutes => FieldKind::Integer,
            Self::Money(..) => FieldKind::Amount,
            Self::Date => FieldKind::Date,
            Self::Clock => FieldKind::Time,
            Self::Currency => FieldKind::Choice(CURRENCIES.iter().map(|c| c.to_string()).collect()),
            Self::Flag => FieldKind::Bool,
        }
    }

    /// A value drawn uniformly (from a `u32` range, which draws the same
    /// on every target).
    fn draw(self, rng: &mut StdRng) -> u32 {
        let (lo, hi) = self.support();
        rng.gen_range(lo..=hi)
    }

    /// The value after `v`, cycling through the support: the next day of
    /// the same month for a date.
    pub(super) fn next(self, v: u32) -> u32 {
        let (lo, hi) = self.support();
        match self {
            Self::Date => v - v % DAYS + (v % DAYS + 1) % DAYS,
            _ if v >= hi => lo,
            _ => v + 1,
        }
    }

    /// `v` as the gold answer holds it (amounts as exact decimal strings).
    pub(super) fn gold(self, v: u32) -> Value {
        let (y, m, d) = (FIRST_YEAR + v / (12 * DAYS), v / DAYS % 12 + 1, v % DAYS + 1);
        match self {
            Self::Person => json!(format!("{} {}", FIRST_NAMES[(v / 20) as usize], LAST_NAMES[(v % 20) as usize])),
            Self::City => json!(CITIES[v as usize]),
            Self::Item => json!(ITEMS[v as usize]),
            Self::Topic => json!(TOPICS[v as usize]),
            Self::Company => json!(COMPANIES[v as usize]),
            Self::Code(prefix, _) => json!(format!("{prefix}{v}")),
            Self::Count(..) => json!(v),
            Self::Minutes => json!(v * 15),
            Self::Money(..) => json!(format!("{}.{:02}", v / 100, v % 100)),
            Self::Date => json!(format!("{y}-{m:02}-{d:02}")),
            Self::Clock => json!(format!("{:02}:{:02}", 8 + v / 4, v % 4 * 15)),
            Self::Currency => json!(CURRENCIES[v as usize]),
            Self::Flag => json!(v == 1),
        }
    }

    /// `v` as a note in `style` writes it, amounts in `currency`, in one
    /// of two ways where the style allows several (`variant` 0 or 1).
    pub(super) fn render(self, v: u32, style: Style, currency: u32, variant: u32) -> String {
        let gold = self.gold(v);
        let text = gold.as_str().map_or_else(|| gold.to_string(), str::to_string);
        match (self, style) {
            (Self::Minutes, Style::Free) => match (v * 15 / 60, v * 15 % 60) {
                (0, m) => format!("{m} minutes"),
                (h, 0) => format!("{h} hour{}", if h > 1 { "s" } else { "" }),
                (h, m) => format!("{h} hour{} {m} minutes", if h > 1 { "s" } else { "" }),
            },
            (Self::Minutes, _) => format!("{} minutes", v * 15),
            (Self::Money(..), Style::Free) => {
                let amount = format!("{}.{:02}", grouped(v / 100), v % 100);
                match variant {
                    0 => format!("{}{amount}", CURRENCY_SIGNS[currency as usize]),
                    _ => format!("{amount} {}", CURRENCIES[currency as usize]),
                }
            }
            (Self::Date, Style::Dates | Style::Free) => {
                let (y, month, d) = (FIRST_YEAR + v / (12 * DAYS), MONTHS[(v / DAYS % 12) as usize], v % DAYS + 1);
                match variant {
                    0 => format!("{month} {d}, {y}"),
                    _ => format!("{d} {month} {y}"),
                }
            }
            (Self::Clock, Style::Free) => {
                let (h, m) = (8 + v / 4, v % 4 * 15);
                format!("{}:{m:02} {}", (h + 11) % 12 + 1, if h < 12 { "am" } else { "pm" })
            }
            (Self::Currency, Style::Free) => CURRENCY_NAMES[v as usize].to_string(),
            _ => text,
        }
    }
}

/// `n` with commas between groups of three digits.
fn grouped(n: u32) -> String {
    let digits = n.to_string();
    let head = digits.len() % 3;
    let mut out = digits[..head].to_string();
    for (i, group) in digits.as_bytes()[head..].chunks(3).enumerate() {
        if i > 0 || head > 0 {
            out.push(',');
        }
        out.push_str(std::str::from_utf8(group).expect("ASCII digits"));
    }
    out
}

/// Where a distractor lies against the value, when its sentence says so.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rank {
    /// The distractor is the greater (a total against what was paid).
    Above,
    /// The distractor is the smaller (sent before it arrived).
    Below,
}

/// A field of a domain.
#[derive(Debug)]
pub(super) struct FieldDef {
    pub(super) key: &'static str,
    pub(super) source: Source,
    /// Its description, with the form a reply gives it in.
    pub(super) about: &'static str,
    /// Sentences that give the value `{v}`; for a flag, those that say yes,
    /// then as many that say no.
    pub(super) mentions: &'static [&'static str],
    /// A sentence that gives the value `{v}` and another value `{d}` of
    /// its kind, which the description rules out.
    pub(super) distractor: Option<&'static str>,
    pub(super) rank: Option<Rank>,
    /// Whether a note may leave it out (a currency is always given by the
    /// amounts a note writes).
    pub(super) may_be_absent: bool,
}

/// A kind of record, the tool that records it and its fields.
#[derive(Debug)]
pub(super) struct Domain {
    pub(super) noun: &'static str,
    pub(super) tool: &'static str,
    pub(super) description: &'static str,
    pub(super) fields: [FieldDef; 8],
}

impl Domain {
    /// The field called `key`.
    pub(super) fn field(&self, key: &str) -> Option<&FieldDef> {
        self.fields.iter().find(|f| f.key == key)
    }
}

/// The domain whose tool is called `tool`.
pub(super) fn domain(tool: &str) -> Option<&'static Domain> {
    super::domains::DOMAINS.iter().find(|d| d.tool == tool)
}

/// A drawn note: its domain, the asked fields with their values, the
/// distractors and the text.
#[derive(Debug)]
pub(super) struct Note {
    pub(super) domain: &'static Domain,
    /// The asked fields, in domain order, with their gold values (`null`
    /// for the one a note may leave out).
    pub(super) asked: Vec<(&'static FieldDef, Value)>,
    /// The fields given a distractor, with its value.
    pub(super) distractors: Vec<(&'static FieldDef, Value)>,
    /// The asked field left out and the value it would have had (for tests).
    #[cfg(test)]
    pub(super) hidden: Option<(&'static FieldDef, u32)>,
    pub(super) text: String,
}

/// What a level asks of a note.
#[derive(Debug, Clone, Copy)]
pub(super) struct Shape {
    pub(super) fields: usize,
    pub(super) distractors: usize,
    /// Unasked fields the note gives too.
    pub(super) extras: usize,
    pub(super) style: Style,
    /// In half of the notes, one asked field is left out.
    pub(super) absent: bool,
}

impl Note {
    /// A note of `shape`: the domain, the fields given distractors, the
    /// other asked fields, the one left out, the extras, the values (of
    /// one kind distinct, distractors in the order their sentences say)
    /// and the sentences, shuffled.
    pub(super) fn draw(rng: &mut StdRng, shape: Shape) -> Self {
        let domains = &super::domains::DOMAINS;
        let domain = &domains[rng.gen_range(0..domains.len() as u32) as usize];
        let fields = &domain.fields;
        let all: Vec<usize> = (0..fields.len()).collect();
        let distracted = pick(rng, all.iter().filter(|&&i| fields[i].distractor.is_some()), shape.distractors);
        let others = pick(rng, all.iter().filter(|i| !distracted.contains(i)), shape.fields - shape.distractors);
        let mut asked: Vec<usize> = distracted.iter().chain(&others).copied().collect();
        asked.sort_unstable();
        let hidden = if shape.absent && rng.gen_range(0..2u32) == 0 {
            pick(rng, others.iter().filter(|&&i| fields[i].may_be_absent), 1).first().copied()
        } else {
            None
        };
        let extras = pick(rng, all.iter().filter(|i| !asked.contains(i)), shape.extras);
        let currency = if fields.iter().any(|f| f.source == Source::Currency) { Source::Currency.draw(rng) } else { USD };
        let mut record: Vec<usize> = asked.iter().chain(&extras).copied().collect();
        record.sort_unstable();
        let mut taken = Vec::new();
        let mut values: Vec<u32> = Vec::new();
        for &i in &record {
            let source = fields[i].source;
            let v = if source == Source::Currency { currency } else { distinct(rng, source, &taken) };
            taken.push((source, v));
            values.push(v);
        }
        let value_of = |i: usize, values: &[u32]| values[record.iter().position(|&r| r == i).expect("recorded")];
        let mut decoys = Vec::new();
        for &i in &distracted {
            let source = fields[i].source;
            let d = distinct(rng, source, &taken);
            taken.push((source, d));
            let v = value_of(i, &values);
            let swap = match fields[i].rank {
                Some(Rank::Above) => d < v,
                Some(Rank::Below) => d > v,
                None => false,
            };
            let at = record.iter().position(|&r| r == i).expect("recorded");
            decoys.push(if swap {
                values[at] = d;
                v
            } else {
                d
            });
        }
        let mut sentences = Vec::new();
        for (at, &i) in record.iter().enumerate() {
            if hidden == Some(i) {
                continue;
            }
            let (field, v) = (&fields[i], values[at]);
            let say = |template: &str, v: u32, rng: &mut StdRng| {
                let variant = rng.gen_range(0..2u32);
                template.replace("{v}", &field.source.render(v, shape.style, currency, variant))
            };
            let sentence = match distracted.iter().position(|&d| d == i) {
                Some(k) => {
                    let with_value = say(field.distractor.expect("a distractor field"), v, rng);
                    say(&with_value.replace("{d}", "{v}"), decoys[k], rng)
                }
                None if field.source == Source::Flag => {
                    let half = field.mentions.len() as u32 / 2;
                    field.mentions[((1 - v) * half + rng.gen_range(0..half)) as usize].to_string()
                }
                None => say(field.mentions[rng.gen_range(0..field.mentions.len() as u32) as usize], v, rng),
            };
            sentences.push(sentence);
        }
        sentences.shuffle(rng);
        let gold = |i: usize| if hidden == Some(i) { Value::Null } else { fields[i].source.gold(value_of(i, &values)) };
        Self {
            domain,
            asked: asked.iter().map(|&i| (&fields[i], gold(i))).collect(),
            distractors: distracted.iter().zip(&decoys).map(|(&i, &d)| (&fields[i], fields[i].source.gold(d))).collect(),
            #[cfg(test)]
            hidden: hidden.map(|i| (&fields[i], value_of(i, &values))),
            text: sentences.join(" "),
        }
    }
}

/// `n` of the indices `from` yields, chosen at random, in ascending order.
fn pick<'a>(rng: &mut StdRng, from: impl Iterator<Item = &'a usize>, n: usize) -> Vec<usize> {
    let mut all: Vec<usize> = from.copied().collect();
    all.shuffle(rng);
    all.truncate(n);
    all.sort_unstable();
    all
}

/// A value of `source` whose gold differs from that of every value `taken`
/// of its kind: drawn up to 32 times, then stepped through the support.
fn distinct(rng: &mut StdRng, source: Source, taken: &[(Source, u32)]) -> u32 {
    let kind = source.kind();
    let clashes = |v: u32| taken.iter().any(|&(s, t)| s.kind() == kind && s.gold(t) == source.gold(v));
    let mut v = source.draw(rng);
    for _ in 1..32 {
        if !clashes(v) {
            return v;
        }
        v = source.draw(rng);
    }
    while clashes(v) {
        v = source.next(v);
    }
    v
}
