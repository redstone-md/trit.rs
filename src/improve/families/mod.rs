//! The built-in task families.

mod arith;

pub use arith::Arith;

use super::TaskFamily;

/// Names of the built-in families.
pub fn names() -> Vec<&'static str> {
    vec![Arith::NAME]
}

/// The built-in family called `name`.
pub fn by_name(name: &str) -> Option<Box<dyn TaskFamily>> {
    match name {
        Arith::NAME => Some(Box::new(Arith)),
        _ => None,
    }
}
