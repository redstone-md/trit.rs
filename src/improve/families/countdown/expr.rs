//! The expressions of `countdown` replies: a strict grammar with limits,
//! and exact evaluation over checked fractions.
//!
//! ```text
//! claim  = expr [ "=" [ "-" | "−" ] number ]
//! expr   = term { ("+" | "-" | "−") term }
//! term   = factor { ("*" | "×" | "/" | "÷") factor }
//! factor = number | "(" expr ")"
//! number = "0" | [1-9][0-9]{0,8}
//! ```
//!
//! Whitespace may come between tokens and at either end; both levels of
//! operators are left-associative. Nothing else is an expression: no signs
//! (only a stated result may be negative), decimals, powers or implicit
//! products, at most [`MAX_NUMBERS`] numbers and [`MAX_DEPTH`] nested
//! parentheses, so that neither parsing nor evaluation can recurse deeply.

use std::fmt;

/// Most numbers an expression may hold.
pub(super) const MAX_NUMBERS: usize = 16;
/// Most parentheses an expression may nest.
pub(super) const MAX_DEPTH: usize = 16;
/// Most digits of a number.
const MAX_DIGITS: usize = 9;

/// One of the four operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Op {
    Add,
    Sub,
    Mul,
    Div,
}

impl Op {
    /// The ASCII symbol of the operation.
    pub(super) fn symbol(self) -> char {
        match self {
            Self::Add => '+',
            Self::Sub => '-',
            Self::Mul => '*',
            Self::Div => '/',
        }
    }

    /// How tightly the operation binds: products tighter than sums.
    pub(super) fn precedence(self) -> u8 {
        match self {
            Self::Add | Self::Sub => 1,
            Self::Mul | Self::Div => 2,
        }
    }

    /// The operation written `c` (ASCII, or `−`, `×`, `÷`).
    fn of(c: char) -> Option<Self> {
        match c {
            '+' => Some(Self::Add),
            '-' | '−' => Some(Self::Sub),
            '*' | '×' => Some(Self::Mul),
            '/' | '÷' => Some(Self::Div),
            _ => None,
        }
    }
}

/// Why an expression has no value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EvalError {
    DivisionByZero,
    /// A numerator or denominator beyond `i128`.
    Overflow,
}

/// An exact fraction in lowest terms, with a positive denominator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Ratio {
    num: i128,
    den: i128,
}

impl Ratio {
    pub(super) fn integer(n: i128) -> Self {
        Self { num: n, den: 1 }
    }

    /// `num / den` in lowest terms; `None` when `den` is 0 (or its sign
    /// cannot move to the numerator).
    pub(super) fn new(num: i128, den: i128) -> Option<Self> {
        if den == 0 {
            return None;
        }
        let (num, den) = if den < 0 { (num.checked_neg()?, den.checked_neg()?) } else { (num, den) };
        // The divisor divides `den`, which is positive, so it fits.
        let g = gcd(num.unsigned_abs(), den.unsigned_abs()) as i128;
        Some(Self { num: num / g, den: den / g })
    }

    /// `self op rhs`, exactly.
    pub(super) fn apply(self, op: Op, rhs: Self) -> Result<Self, EvalError> {
        let mul = |a: i128, b: i128| a.checked_mul(b).ok_or(EvalError::Overflow);
        let (num, den) = match op {
            Op::Add => (mul(self.num, rhs.den)?.checked_add(mul(rhs.num, self.den)?), mul(self.den, rhs.den)?),
            Op::Sub => (mul(self.num, rhs.den)?.checked_sub(mul(rhs.num, self.den)?), mul(self.den, rhs.den)?),
            Op::Mul => (Some(mul(self.num, rhs.num)?), mul(self.den, rhs.den)?),
            Op::Div if rhs.num == 0 => return Err(EvalError::DivisionByZero),
            Op::Div => (Some(mul(self.num, rhs.den)?), mul(self.den, rhs.num)?),
        };
        num.and_then(|num| Self::new(num, den)).ok_or(EvalError::Overflow)
    }
}

impl fmt::Display for Ratio {
    /// `7`, or `-3/4` for a fraction.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.den {
            1 => write!(f, "{}", self.num),
            den => write!(f, "{}/{den}", self.num),
        }
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// A parsed expression.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Expr {
    Number(u64),
    Apply(Box<Expr>, Op, Box<Expr>),
}

impl Expr {
    /// The exact value.
    pub(super) fn value(&self) -> Result<Ratio, EvalError> {
        match self {
            Self::Number(n) => Ok(Ratio::integer((*n).into())),
            Self::Apply(a, op, b) => a.value()?.apply(*op, b.value()?),
        }
    }

    /// The numbers written, in ascending order.
    pub(super) fn numbers(&self) -> Vec<u64> {
        fn collect(e: &Expr, out: &mut Vec<u64>) {
            match e {
                Expr::Number(n) => out.push(*n),
                Expr::Apply(a, _, b) => {
                    collect(a, out);
                    collect(b, out);
                }
            }
        }
        let mut out = Vec::new();
        collect(self, &mut out);
        out.sort_unstable();
        out
    }
}

/// An expression, and the result stated after it (`… = 44`, `… = -4`), if any.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Claim {
    pub(super) expr: Expr,
    pub(super) stated: Option<i64>,
}

/// Whether `c` belongs to the grammar: a digit, an operator, a
/// parenthesis, `=` or whitespace.
pub(super) fn is_expression_char(c: char) -> bool {
    c.is_ascii_digit() || c.is_whitespace() || matches!(c, '(' | ')' | '=') || Op::of(c).is_some()
}

/// `text` as a claim; `None` when it is malformed.
pub(super) fn parse_claim(text: &str) -> Option<Claim> {
    let mut p = Parser { tokens: tokens(text)?, at: 0 };
    let expr = p.expr()?;
    let stated = match p.next() {
        None => None,
        Some(Token::Equals) => match p.next()? {
            Token::Number(n) => Some(i64::try_from(n).ok()?),
            Token::Op(Op::Sub) => match p.next()? {
                Token::Number(n) => Some(-i64::try_from(n).ok()?),
                _ => return None,
            },
            _ => return None,
        },
        Some(_) => return None,
    };
    (p.next().is_none() && expr.numbers().len() <= MAX_NUMBERS).then_some(Claim { expr, stated })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Token {
    Number(u64),
    Op(Op),
    Open,
    Close,
    Equals,
}

/// The tokens of `text`; `None` at a character outside the grammar, a
/// malformed number, more numbers than a claim may hold, or parentheses
/// closed before they open or nested deeper than [`MAX_DEPTH`] (which
/// bounds the parser's recursion, and the work spent on hostile text).
fn tokens(text: &str) -> Option<Vec<Token>> {
    let (mut out, mut numbers, mut depth) = (Vec::new(), 0, 0);
    let mut chars = text.char_indices().peekable();
    while let Some((start, c)) = chars.next() {
        let token = match c {
            c if c.is_whitespace() => continue,
            '0'..='9' => {
                let mut end = start + 1;
                while let Some((at, _)) = chars.next_if(|(_, d)| d.is_ascii_digit()) {
                    end = at + 1;
                }
                let digits = &text[start..end];
                numbers += 1;
                if digits.len() > MAX_DIGITS || (digits.len() > 1 && digits.starts_with('0')) || numbers > MAX_NUMBERS + 1 {
                    return None;
                }
                Token::Number(digits.parse().ok()?)
            }
            '(' if depth < MAX_DEPTH => {
                depth += 1;
                Token::Open
            }
            ')' if depth > 0 => {
                depth -= 1;
                Token::Close
            }
            '=' => Token::Equals,
            '(' | ')' => return None,
            c => Token::Op(Op::of(c)?),
        };
        out.push(token);
    }
    Some(out)
}

/// Recursive descent over tokens whose parentheses nest at most
/// [`MAX_DEPTH`] deep.
struct Parser {
    tokens: Vec<Token>,
    at: usize,
}

impl Parser {
    fn next(&mut self) -> Option<Token> {
        let token = self.tokens.get(self.at).copied();
        self.at += 1;
        token
    }

    /// Operations of `ops` between operands read by `operand`, left to right.
    fn chain(&mut self, ops: [Op; 2], operand: fn(&mut Self) -> Option<Expr>) -> Option<Expr> {
        let mut left = operand(self)?;
        while let Some(&Token::Op(op)) = self.tokens.get(self.at).filter(|t| matches!(t, Token::Op(op) if ops.contains(op))) {
            self.at += 1;
            left = Expr::Apply(Box::new(left), op, Box::new(operand(self)?));
        }
        Some(left)
    }

    fn expr(&mut self) -> Option<Expr> {
        self.chain([Op::Add, Op::Sub], Self::term)
    }

    fn term(&mut self) -> Option<Expr> {
        self.chain([Op::Mul, Op::Div], Self::factor)
    }

    fn factor(&mut self) -> Option<Expr> {
        match self.next()? {
            Token::Number(n) => Some(Expr::Number(n)),
            Token::Open => {
                let inner = self.expr()?;
                (self.next()? == Token::Close).then_some(inner)
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ratios_are_exact_reduced_and_checked() {
        let r = |n, d| Ratio::new(n, d).unwrap();
        assert_eq!(r(6, 4), Ratio { num: 3, den: 2 });
        assert_eq!(r(3, -6), Ratio { num: -1, den: 2 }, "the sign goes to the numerator");
        assert_eq!(r(0, -5), Ratio::integer(0));
        assert_eq!(Ratio::new(1, 0), None);
        assert_eq!(r(1, 3).apply(Op::Add, r(1, 6)), Ok(r(1, 2)));
        assert_eq!(r(1, 3).apply(Op::Sub, r(1, 2)), Ok(r(-1, 6)));
        assert_eq!(r(2, 3).apply(Op::Mul, r(3, 4)), Ok(r(1, 2)));
        assert_eq!(r(2, 3).apply(Op::Div, r(-4, 9)), Ok(r(-3, 2)));
        assert_eq!(r(7, 1).apply(Op::Div, Ratio::integer(0)), Err(EvalError::DivisionByZero));
        assert_eq!(Ratio::integer(i128::MAX).apply(Op::Mul, Ratio::integer(2)), Err(EvalError::Overflow));
        assert_eq!(Ratio::integer(i128::MAX).apply(Op::Add, Ratio::integer(1)), Err(EvalError::Overflow));
        assert_eq!(r(1, i128::MAX).apply(Op::Add, r(1, i128::MAX - 1)), Err(EvalError::Overflow));
        assert_eq!([r(7, 1).to_string(), r(-3, 4).to_string()], ["7", "-3/4"]);
    }
}
