//! Running the `trit` binary and reading its training logs.

use std::io::{BufRead, BufReader, Write};
use std::net::SocketAddr;
use std::process::{Child, Command, Output, Stdio};

/// `trit -t <threads> <args>`, not yet run.
fn command(threads: usize, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_trit"));
    command.args(["-t", &threads.to_string()]).args(args);
    command
}

/// Run `trit -t <threads> <args>`.
pub fn trit(threads: usize, args: &[&str]) -> Output {
    trit_with_env(threads, &[], args)
}

/// Run `trit -t <threads> <args>` with the environment variables `env` set.
pub fn trit_with_env(threads: usize, env: &[(&str, &str)], args: &[&str]) -> Output {
    command(threads, args).envs(env.iter().copied()).output().unwrap()
}

/// The standard output of a run that must have succeeded.
fn succeeded(out: Output) -> String {
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    stdout
}

/// Run `trit -t <threads> <args>`, which must succeed; its standard output.
pub fn trit_ok(threads: usize, args: &[&str]) -> String {
    succeeded(trit(threads, args))
}

/// Run `trit -t <threads> <args>` with `input` as its standard input, which
/// must succeed; its standard output.
pub fn trit_ok_with_input(threads: usize, args: &[&str], input: &str) -> String {
    succeeded(trit_with_input(threads, args, input.as_bytes()))
}

/// Run `trit -t <threads> <args>` with `input` as its standard input.
pub fn trit_with_input(threads: usize, args: &[&str], input: &[u8]) -> Output {
    let mut child = spawn(threads, args);
    // A run that fails before reading its input reports why on its stderr.
    child.stdin.take().unwrap().write_all(input).ok();
    child.wait_with_output().unwrap()
}

/// Start `trit -t <threads> <args>` with its standard streams piped.
pub fn spawn(threads: usize, args: &[&str]) -> Child {
    command(threads, args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap()
}

/// Whether a run failed, and its standard error.
pub fn failure(out: Output) -> (bool, String) {
    (!out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// A `trit serve` process on an ephemeral port, stopped when dropped.
pub struct Served {
    child: Child,
    /// Where it listens.
    pub addr: SocketAddr,
}

impl Served {
    /// Start `trit -t <threads> serve --port 0 <args>` and read the address
    /// it listens on from its log.
    pub fn start(threads: usize, args: &[&str]) -> Self {
        let args = [&["serve", "--port", "0"][..], args].concat();
        let mut child = command(threads, &args).stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap();
        let mut log = BufReader::new(child.stderr.take().unwrap()).lines().map_while(Result::ok);
        let mut read = Vec::new();
        let addr = log.by_ref().find_map(|line| {
            let addr = line.split_once("API at http://").and_then(|(_, at)| at.strip_suffix("/v1")?.parse().ok());
            read.push(line);
            addr
        });
        let addr = addr.unwrap_or_else(|| panic!("trit serve exited before listening:\n{}", read.join("\n")));
        // Keep reading the log, so that the server never blocks on a full pipe.
        std::thread::spawn(move || log.for_each(drop));
        Self { child, addr }
    }
}

impl Drop for Served {
    fn drop(&mut self) {
        self.child.kill().ok();
        self.child.wait().ok();
    }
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
