//! Running the `trit` binary and reading its training logs.

use std::process::{Command, Output};

/// Run `trit -t <threads> <args>`.
pub fn trit(threads: usize, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_trit")).args(["-t", &threads.to_string()]).args(args).output().unwrap()
}

/// Run `trit -t <threads> <args>`, which must succeed; its standard output.
pub fn trit_ok(threads: usize, args: &[&str]) -> String {
    let out = trit(threads, args);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    stdout
}

/// Whether a run failed, and its standard error.
pub fn failure(out: Output) -> (bool, String) {
    (!out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// The values of `field` (e.g. `loss`) in the log lines of `kind` (`step`
/// or `eval`) of a training run, such as `step 3 | loss 2.5 | lr 1e-3`.
pub fn logged(stdout: &str, kind: &str, field: &str) -> Vec<f32> {
    let value = |line: &str| {
        let entry = line.split('|').find_map(|e| e.trim().strip_prefix(field)?.strip_prefix(' '));
        entry.unwrap_or_else(|| panic!("no {field} in {line:?}")).parse().unwrap()
    };
    stdout.lines().filter(|l| l.starts_with(kind)).map(value).collect()
}
