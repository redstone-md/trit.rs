//! Scalar JSON tokens read byte by byte: whitespace, strings and numbers.

use super::limits::Span;
use super::{MAX_EXPONENT, MAX_NUMBER};

/// Whether `b` is JSON whitespace.
pub(in crate::inference) fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

/// Progress of a `\u` escape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Esc {
    None,
    /// After a backslash.
    Backslash,
    /// Hex digits of a `\u` escape: `left` still to come, `value` so far; `low`
    /// when it must be the low half of a surrogate pair.
    Hex {
        left: u32,
        value: u32,
        low: bool,
    },
    /// After a high surrogate: `\` of the low half expected.
    PairBackslash,
    /// After a high surrogate and `\`: `u` expected.
    PairU,
}

/// Position inside a string: escapes and multi-byte UTF-8 characters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct StrState {
    pub(super) esc: Esc,
    /// Continuation bytes still expected, and the range of the next one.
    pub(super) need: u8,
    pub(super) lo: u8,
    pub(super) hi: u8,
}

/// What a string byte did.
pub(super) enum StrStep {
    Continue,
    Close,
    Reject,
}

impl StrState {
    pub(super) const NEW: Self = Self { esc: Esc::None, need: 0, lo: 0x80, hi: 0xBF };

    pub(super) fn step(&mut self, b: u8) -> StrStep {
        if self.need > 0 {
            if !(self.lo..=self.hi).contains(&b) {
                return StrStep::Reject;
            }
            self.need -= 1;
            (self.lo, self.hi) = (0x80, 0xBF);
            return StrStep::Continue;
        }
        match self.esc {
            Esc::Backslash => {
                self.esc = match b {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => Esc::None,
                    b'u' => Esc::Hex { left: 4, value: 0, low: false },
                    _ => return StrStep::Reject,
                };
                StrStep::Continue
            }
            Esc::Hex { left, value, low } => {
                let Some(d) = (b as char).to_digit(16) else { return StrStep::Reject };
                let (value, left) = ((value << 4) | d, left - 1);
                // The code units this escape can still reach.
                let (min, max) = (value << (4 * left), ((value + 1) << (4 * left)) - 1);
                let viable = if low { max >= 0xDC00 && min <= 0xDFFF } else { !(min >= 0xDC00 && max <= 0xDFFF) };
                if !viable {
                    return StrStep::Reject;
                }
                self.esc = match left {
                    0 if !low && (0xD800..=0xDBFF).contains(&value) => Esc::PairBackslash,
                    0 => Esc::None,
                    _ => Esc::Hex { left, value, low },
                };
                StrStep::Continue
            }
            Esc::PairBackslash if b == b'\\' => {
                self.esc = Esc::PairU;
                StrStep::Continue
            }
            Esc::PairU if b == b'u' => {
                self.esc = Esc::Hex { left: 4, value: 0, low: true };
                StrStep::Continue
            }
            Esc::PairBackslash | Esc::PairU => StrStep::Reject,
            Esc::None => match b {
                b'"' => StrStep::Close,
                b'\\' => {
                    self.esc = Esc::Backslash;
                    StrStep::Continue
                }
                0..=0x1F => StrStep::Reject,
                0x20..=0x7F => StrStep::Continue,
                _ => match utf8_lead(b) {
                    Some((need, lo, hi)) => {
                        (self.need, self.lo, self.hi) = (need, lo, hi);
                        StrStep::Continue
                    }
                    None => StrStep::Reject,
                },
            },
        }
    }

    /// Whether the string may be closed by the next byte.
    pub(super) fn clean(&self) -> bool {
        self.need == 0 && self.esc == Esc::None
    }

    /// Write what the string needs before its closing quote.
    pub(super) fn end(mut self, out: &mut Vec<u8>) {
        while !self.clean() {
            let b = self.suggest();
            let read = self.step(b);
            debug_assert!(matches!(read, StrStep::Continue));
            out.push(b);
        }
    }

    /// A byte that keeps the string valid and moves towards its end.
    fn suggest(&self) -> u8 {
        if self.need > 0 {
            return self.lo;
        }
        match self.esc {
            Esc::None => b'"',
            Esc::Backslash => b'n',
            Esc::PairBackslash => b'\\',
            Esc::PairU => b'u',
            Esc::Hex { left, low, .. } => {
                // A digit of the smallest reachable code unit: 0 (or a low surrogate).
                let target: u32 = if low { 0xDC00 } else { 0 };
                b"0123456789abcdef"[((target >> (4 * (left - 1))) & 0xF) as usize]
            }
        }
    }
}

/// The text of a string value and the characters it may have.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Text {
    s: StrState,
    /// Whole characters so far.
    chars: usize,
    allowed: Span<usize>,
}

impl Text {
    pub(super) fn new(allowed: Span<usize>) -> Self {
        Self { s: StrState::NEW, chars: 0, allowed }
    }

    pub(super) fn step(&mut self, b: u8) -> StrStep {
        if self.s.clean() && if b == b'"' { self.chars < self.allowed.min } else { self.chars >= self.allowed.max } {
            return StrStep::Reject;
        }
        let read = self.s.step(b);
        self.chars += usize::from(matches!(read, StrStep::Continue) && self.s.clean());
        read
    }

    /// Write the shortest rest of the string, its closing quote included.
    pub(super) fn end(&self, out: &mut Vec<u8>) {
        self.s.end(out);
        out.resize(out.len() + self.lacks(), FILLER);
        out.push(b'"');
    }

    /// How many bytes [`Text::end`] writes.
    pub(super) fn ending_size(&self) -> usize {
        let mut rest = Vec::new();
        self.s.end(&mut rest);
        rest.len() + self.lacks() + 1
    }

    /// Characters the string needs after the current one.
    fn lacks(&self) -> usize {
        self.allowed.min.saturating_sub(self.chars + usize::from(!self.s.clean()))
    }
}

/// What strings that must be longer are filled with.
const FILLER: u8 = b'_';

/// Continuation bytes after a UTF-8 lead byte and the range of the first one.
fn utf8_lead(b: u8) -> Option<(u8, u8, u8)> {
    match b {
        0xC2..=0xDF => Some((1, 0x80, 0xBF)),
        0xE0 => Some((2, 0xA0, 0xBF)),
        0xE1..=0xEC | 0xEE..=0xEF => Some((2, 0x80, 0xBF)),
        0xED => Some((2, 0x80, 0x9F)),
        0xF0 => Some((3, 0x90, 0xBF)),
        0xF1..=0xF3 => Some((3, 0x80, 0xBF)),
        0xF4 => Some((3, 0x80, 0x8F)),
        _ => None,
    }
}

/// Position inside a number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum NumAt {
    Minus,
    Zero,
    Int,
    Dot,
    Frac,
    Exp,
    ExpSign,
    ExpDigits,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Num {
    pub(super) at: NumAt,
    pub(super) integer: bool,
    pub(super) len: u8,
    /// Exponent digits so far.
    pub(super) exp: u8,
    /// Values an integer may have (`None`: any).
    range: Option<Span<i128>>,
    /// Sign and digits so far (of a number with a range).
    negative: bool,
    digits: i128,
}

pub(super) enum NumStep {
    Continue,
    /// The number ended before this byte.
    End,
    Reject,
}

/// Whether a number may end at `at`.
fn endable(at: NumAt) -> bool {
    matches!(at, NumAt::Zero | NumAt::Int | NumAt::Frac | NumAt::ExpDigits)
}

impl Num {
    /// A number to be started ([`Num::step`] with `first`): an integer
    /// within `range` or, if not `integer`, any.
    pub(super) fn new(integer: bool, range: Option<Span<i128>>) -> Self {
        Self { at: NumAt::Minus, integer, len: 0, exp: 0, range: range.filter(|_| integer), negative: false, digits: 0 }
    }

    pub(super) fn can_end(&self) -> bool {
        endable(self.at) && self.range.is_none_or(|r| r.contains(if self.negative { -self.digits } else { self.digits }))
    }

    pub(super) fn step(&mut self, b: u8, first: bool) -> NumStep {
        use NumAt::*;
        let next = match (first, self.at, b) {
            (true, _, b'-') => Some(Minus),
            (true, _, b'0') | (false, Minus, b'0') => Some(Zero),
            (true, _, b'1'..=b'9') | (false, Minus, b'1'..=b'9') => Some(Int),
            (false, Int, b'0'..=b'9') => Some(Int),
            (false, Zero | Int, b'.') if !self.integer => Some(Dot),
            (false, Dot | Frac, b'0'..=b'9') => Some(Frac),
            (false, Zero | Int | Frac, b'e' | b'E') if !self.integer => Some(Exp),
            (false, Exp, b'+' | b'-') => Some(ExpSign),
            // Two exponent digits at most, so that the value fits a float.
            (false, Exp | ExpSign | ExpDigits, b'0'..=b'9') if self.exp < MAX_EXPONENT => Some(ExpDigits),
            _ => None,
        };
        match next {
            // Within the length limit, leaving room for a digit the number still needs.
            Some(at) if self.len + 1 + !endable(at) as u8 <= MAX_NUMBER => {
                self.exp += (at == ExpDigits) as u8;
                self.at = at;
                self.len += 1;
                if self.range.is_some() {
                    match b {
                        b'-' => self.negative = true,
                        _ => self.digits = self.digits * 10 + i128::from(b - b'0'),
                    }
                    if self.rest().is_none() {
                        return NumStep::Reject;
                    }
                }
                NumStep::Continue
            }
            _ if !first && self.can_end() => NumStep::End,
            _ => NumStep::Reject,
        }
    }

    /// The fewest digits after which the number can end, `None` if none do.
    pub(super) fn rest(&self) -> Option<String> {
        let Some(range) = self.range else { return Some(if self.can_end() { "" } else { "0" }.into()) };
        // The magnitudes within the range on this side of zero.
        let (min, max) = if self.negative { (-range.max, -range.min) } else { (range.min, range.max) };
        let min = min.max(0);
        match self.at {
            NumAt::Minus => (min <= max).then(|| min.to_string()),
            NumAt::Zero => self.can_end().then(String::new),
            _ => {
                // With `n` more digits the number is one of `low..low + many`.
                let (mut low, mut many, mut n) = (self.digits, 1, 0);
                while low <= max {
                    if low + many > min {
                        return Some(if n == 0 { String::new() } else { format!("{:0n$}", min.max(low) - low) });
                    }
                    (low, many, n) = (low * 10, many * 10, n + 1);
                }
                None
            }
        }
    }
}
