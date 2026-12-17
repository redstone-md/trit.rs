//! The built-in task families.

mod arith;
#[cfg(test)]
mod conformance;
mod repeat;

pub use arith::Arith;
pub use repeat::Repeat;

use super::TaskFamily;

/// Names of the built-in families.
pub fn names() -> Vec<&'static str> {
    vec![Arith::NAME, Repeat::NAME]
}

/// The built-in family called `name`.
pub fn by_name(name: &str) -> Option<Box<dyn TaskFamily>> {
    match name {
        Arith::NAME => Some(Box::new(Arith)),
        Repeat::NAME => Some(Box::new(Repeat)),
        _ => None,
    }
}
