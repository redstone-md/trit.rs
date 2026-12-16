//! `trit` command-line tool.

mod cli;

use clap::Parser;

fn main() {
    let args = cli::Cli::parse();
    // A server must outlive any client or pipe that hangs up.
    if !matches!(args.command, cli::Command::Serve(_)) {
        end_on_closed_pipe();
    }
    if let Err(e) = cli::run(args) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// End the process quietly when it writes to a pipe whose reader has gone
/// (`trit generate ... | head`), as other command-line tools do: Rust ignores
/// SIGPIPE, so the write would fail and `print!` would panic instead.
#[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
fn end_on_closed_pipe() {
    use std::ffi::c_int;
    extern "C" {
        /// The C library's `signal`; a handler is a pointer-sized value.
        fn signal(signum: c_int, handler: usize) -> usize;
    }
    const SIGPIPE: c_int = 13;
    const SIG_DFL: usize = 0;
    // SAFETY: SIG_DFL is a valid disposition for SIGPIPE, and no other code
    // changes signal handlers.
    unsafe { signal(SIGPIPE, SIG_DFL) };
}

#[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
fn end_on_closed_pipe() {}

#[cfg(all(test, any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
mod tests {
    use std::io::{BufRead, BufReader};
    use std::os::unix::process::ExitStatusExt;
    use std::process::{Command, Stdio};

    /// Set for the copy of this test that writes to the closed pipe.
    const WRITER: &str = "TRIT_TEST_CLOSED_PIPE_WRITER";

    #[test]
    fn a_closed_stdout_pipe_ends_the_process_quietly() {
        if std::env::var_os(WRITER).is_some() {
            super::end_on_closed_pipe();
            loop {
                println!("ready");
            }
        }
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tests::a_closed_stdout_pipe_ends_the_process_quietly", "--nocapture", "--test-threads=1"])
            .env(WRITER, "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // Hang up once the writer is past the test harness's own output.
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        while stdout.read_line(&mut line).unwrap() > 0 && line.trim() != "ready" {
            line.clear();
        }
        drop(stdout);
        let out = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.signal(), Some(13), "{:?}: {stderr}", out.status);
        assert!(!stderr.contains("panicked"), "{stderr}");
    }
}
