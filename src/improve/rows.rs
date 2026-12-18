//! How many replies to a task decode together, as the rows of one batch.

use std::sync::OnceLock;

use crate::memory::MemoryBudget;

/// Whether a sampler decodes a task's replies together, and the memory
/// their caches may take.
#[derive(Debug, Clone, Copy)]
pub(super) struct Rows {
    on: bool,
    /// Taken when first needed: half of the memory available then.
    budget: Option<MemoryBudget>,
}

impl Rows {
    /// Most replies decoded together. Beyond a batch of about 8 rows the
    /// int8 kernels are bound by arithmetic, so more rows add memory and
    /// little speed (16 rows of Ternary-Bonsai-1.7B decode 5 to 14% faster
    /// than 8 on 4 threads); default runs decode at most 5, a greedy reply
    /// and 4 samples.
    pub const MAX: usize = 16;
    /// Whether rows are on when `TRIT_ROWS` does not say.
    const BY_DEFAULT: bool = true;

    /// As the `TRIT_ROWS` environment variable says (`on` or `1`: together;
    /// `off` or `0`: one after another), else [`Rows::BY_DEFAULT`]. It is
    /// read once per process; any other value is ignored with a warning on
    /// stderr.
    pub fn from_env() -> Self {
        static ON: OnceLock<bool> = OnceLock::new();
        let on = *ON.get_or_init(|| {
            let Some(value) = std::env::var_os("TRIT_ROWS") else { return Self::BY_DEFAULT };
            let value = value.to_string_lossy();
            parse(&value).unwrap_or_else(|| {
                eprintln!("warning: TRIT_ROWS={value} is neither on, off, 1 nor 0; ignored");
                Self::BY_DEFAULT
            })
        });
        Self { on, budget: None }
    }

    /// Decode replies together (`true`) or one after another.
    pub fn set(&mut self, on: bool) {
        self.on = on;
    }

    /// Size groups to fit `budget` rather than half the memory available.
    pub fn set_budget(&mut self, budget: MemoryBudget) {
        self.budget = Some(budget);
    }

    /// The budget the rows' caches fit in: [`Rows::set_budget`]'s, else half
    /// of the memory available at the first call. The other half stays for
    /// the model's mapped pages (which the system counts as available) and
    /// for other processes.
    pub fn budget(&mut self) -> MemoryBudget {
        *self.budget.get_or_insert_with(|| {
            let now = MemoryBudget::detect();
            MemoryBudget { available: now.available / 2, ..now }
        })
    }

    /// How many of `n` replies decode together: 1 with rows off, for one
    /// reply or when the model cannot batch them (`batches`), else the most
    /// up to [`Rows::MAX`] whose caches `fit` the [budget](Rows::budget) (1
    /// if not even 2 do). Only then is the budget taken.
    pub fn group(&mut self, n: usize, batches: bool, fit: impl Fn(usize, &MemoryBudget) -> bool) -> usize {
        if !self.on || !batches || n < 2 {
            return 1;
        }
        let budget = self.budget();
        (2..=n.min(Self::MAX)).rev().find(|&rows| fit(rows, &budget)).unwrap_or(1)
    }
}

/// `TRIT_ROWS` read as a switch, `None` for anything else.
fn parse(value: &str) -> Option<bool> {
    match value.to_ascii_lowercase().as_str() {
        "on" | "1" => Some(true),
        "off" | "0" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(on: bool) -> Rows {
        Rows { on, budget: Some(MemoryBudget { total: 100, available: 50 }) }
    }

    #[test]
    fn groups_take_every_reply_that_fits_up_to_the_most() {
        let mut r = rows(true);
        assert_eq!(r.group(9, true, |_, _| true), 9);
        assert_eq!(r.group(21, true, |_, _| true), Rows::MAX);
        assert_eq!(r.group(9, true, |rows, _| rows <= 3), 3);
        assert_eq!(r.group(9, true, |rows, _| rows < 2), 1);
        // The caches are checked against the budget set.
        assert_eq!(r.group(9, true, |rows, budget| rows as u64 * 10 <= budget.available), 5);
    }

    #[test]
    fn one_reply_rows_off_or_no_batching_decode_alone() {
        let never = |_: usize, _: &MemoryBudget| -> bool { panic!("no memory is checked") };
        assert_eq!(rows(true).group(1, true, never), 1);
        assert_eq!(rows(true).group(0, true, never), 1);
        assert_eq!(rows(false).group(9, true, never), 1);
        assert_eq!(rows(true).group(9, false, never), 1);
        // Nor is the memory available read.
        let mut off = Rows { on: false, budget: None };
        assert_eq!(off.group(9, true, never), 1);
        assert!(off.budget.is_none());
        off.set(true);
        off.set_budget(MemoryBudget { total: 8, available: 4 });
        assert_eq!(off.group(9, true, |rows, budget| rows as u64 <= budget.available), 4);
    }

    #[test]
    fn trit_rows_is_read_as_a_switch() {
        for (value, on) in [("on", Some(true)), ("1", Some(true)), ("ON", Some(true)), ("off", Some(false)), ("0", Some(false))] {
            assert_eq!(parse(value), on, "{value}");
        }
        for value in ["maybe", "", "yes", " on"] {
            assert_eq!(parse(value), None, "{value:?}");
        }
    }
}
