//! The built-in task families.

mod arith;
#[cfg(test)]
mod conformance;
mod countdown;
mod extract;
mod repeat;

pub use arith::Arith;
pub use countdown::Countdown;
pub use extract::Extract;
pub use repeat::Repeat;

use super::TaskFamily;

/// Names of the built-in families.
pub fn names() -> Vec<&'static str> {
    vec![Arith::NAME, Countdown::NAME, Extract::NAME, Repeat::NAME]
}

/// The built-in family called `name`.
pub fn by_name(name: &str) -> Option<Box<dyn TaskFamily>> {
    match name {
        Arith::NAME => Some(Box::new(Arith)),
        Countdown::NAME => Some(Box::new(Countdown)),
        Extract::NAME => Some(Box::new(Extract)),
        Repeat::NAME => Some(Box::new(Repeat)),
        _ => None,
    }
}
