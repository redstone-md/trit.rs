//! Small numeric helpers shared by reporting and tests.

/// `count / secs`, guarded against zero durations.
pub fn per_second(count: usize, secs: f64) -> f64 {
    count as f64 / secs.max(1e-9)
}

/// `|a - b| <= atol + rtol · |b|` element-wise (`torch.allclose`).
pub fn all_close(a: &[f32], b: &[f32], rtol: f32, atol: f32) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= atol + rtol * y.abs())
}
