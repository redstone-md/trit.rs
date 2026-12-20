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
///
/// macOS sends SIGPIPE to the process, which takes it on the main thread, so
/// a writer on another thread sees its write fail before the signal ends the
/// process. Such a writer raises the signal on itself rather than report the
/// failed print as a panic. If the process is already ending from the first
/// signal, macOS ignores the second and lets the writer run until it next
/// calls into the kernel: it waits there, so that nothing is reported.
#[cfg(unix)]
fn end_on_closed_pipe() {
    use std::ffi::c_int;
    extern "C" {
        /// The C library's `signal`; a handler is a pointer-sized value.
        fn signal(signum: c_int, handler: usize) -> usize;
        /// The C library's `raise`: signals the calling thread.
        fn raise(signum: c_int) -> c_int;
    }
    const SIG_DFL: usize = 0;
    // SAFETY: SIG_DFL is a valid disposition for SIGPIPE, and no other code
    // changes signal handlers.
    unsafe { signal(SIGPIPE, SIG_DFL) };
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if is_closed_stdout(info.payload_as_str()) {
            // SAFETY: SIGPIPE's disposition is SIG_DFL, so this ends the process.
            unsafe { raise(SIGPIPE) };
            // Still here: the process is ending from the write's SIGPIPE, which
            // takes this thread in the sleep. Report only if it does not.
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
        report(info);
    }));
}

/// Whether a panic's message is `print!` failing because stdout's reader has
/// gone: std's "failed printing to stdout: <error>", where the error is the
/// operating system's broken pipe.
#[cfg(unix)]
fn is_closed_stdout(message: Option<&str>) -> bool {
    let os_error = |m: &str| -> Option<i32> {
        let (_, code) = m.strip_prefix("failed printing to stdout: ")?.rsplit_once("(os error ")?;
        code.strip_suffix(')')?.parse().ok()
    };
    message.and_then(os_error).is_some_and(|code| std::io::Error::from_raw_os_error(code).kind() == std::io::ErrorKind::BrokenPipe)
}

/// The signal number of SIGPIPE: 13 on every Unix but Haiku.
#[cfg(unix)]
const SIGPIPE: std::ffi::c_int = if cfg!(target_os = "haiku") { 7 } else { 13 };

#[cfg(not(unix))]
fn end_on_closed_pipe() {}

#[cfg(all(test, unix))]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::process::ExitStatusExt;
    use std::process::{Command, Stdio};

    /// Set for the copy of a test that writes to the closed pipe.
    const WRITER: &str = "TRIT_TEST_CLOSED_PIPE_WRITER";

    /// The error a write to a pipe whose reader has gone fails with. A child
    /// that a test on another thread spawns between `pipe` and `drop` holds a
    /// copy of the reader until it execs, so the first writes may still
    /// succeed: write until the last copy is gone.
    fn broken_pipe() -> std::io::Error {
        let (reader, mut writer) = std::io::pipe().unwrap();
        drop(reader);
        loop {
            if let Err(e) = writer.write_all(b"x") {
                return e;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Runs `test` again as the writer, on a stdout pipe that this end closes
    /// once the writer prints "ready", and checks that SIGPIPE ended it with
    /// nothing reported. On macOS the writer's thread races the signal, and a
    /// race lost shows in about one run in twenty: so it runs several times.
    fn assert_ends_quietly(test: &str) {
        for _ in 0..8 {
            assert_writer_ends_quietly(test);
        }
    }

    fn assert_writer_ends_quietly(test: &str) {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture", "--test-threads=1"])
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
        assert_eq!(out.status.signal(), Some(super::SIGPIPE), "{:?}: {stderr}", out.status);
        assert!(!stderr.contains("panicked"), "{stderr}");
    }

    #[test]
    fn only_a_print_to_a_closed_stdout_counts_as_a_closed_pipe() {
        let full = std::io::Error::from_raw_os_error(28);
        let printing = |to: &str, e: &std::io::Error| format!("failed printing to {to}: {e}");
        assert!(super::is_closed_stdout(Some(&printing("stdout", &broken_pipe()))));
        assert!(!super::is_closed_stdout(Some(&printing("stderr", &broken_pipe()))));
        assert!(!super::is_closed_stdout(Some(&printing("stdout", &full))));
        assert!(!super::is_closed_stdout(Some("index out of bounds")));
        assert!(!super::is_closed_stdout(None));
    }

    #[test]
    fn a_closed_stdout_pipe_ends_the_process_quietly() {
        if std::env::var_os(WRITER).is_some() {
            super::end_on_closed_pipe();
            loop {
                println!("ready");
            }
        }
        assert_ends_quietly("tests::a_closed_stdout_pipe_ends_the_process_quietly");
    }

    /// What macOS does: SIGPIPE goes to the main thread, and the print on
    /// another thread fails and panics.
    #[test]
    fn a_print_failing_on_another_thread_ends_the_process_quietly() {
        if std::env::var_os(WRITER).is_some() {
            // Before SIGPIPE ends this process on the write that makes it.
            let message = format!("failed printing to stdout: {}", broken_pipe());
            super::end_on_closed_pipe();
            println!("ready");
            let _ = std::thread::spawn(move || panic!("{message}")).join();
            return;
        }
        assert_ends_quietly("tests::a_print_failing_on_another_thread_ends_the_process_quietly");
    }
}
