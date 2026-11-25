//! Small numeric helpers for throughput reporting.

/// `count / secs`, guarded against zero durations.
pub fn per_second(count: usize, secs: f64) -> f64 {
    count as f64 / secs.max(1e-9)
}
