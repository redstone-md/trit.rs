//! Unix signals, through the C library: SIGPIPE for every command, and
//! Ctrl-C while `trit chat` generates a reply.

/// While it lives, the first Ctrl-C only sets a flag; the second ends the
/// process, as Ctrl-C does before and after. Without Unix signals the flag
/// is never set, and every Ctrl-C ends the process.
pub struct Interrupt {
    /// What Ctrl-C did before.
    #[cfg(unix)]
    before: usize,
}

#[cfg(not(unix))]
impl Interrupt {
    pub fn watch() -> Self {
        Self {}
    }

    pub fn pressed(&self) -> bool {
        false
    }
}

#[cfg(unix)]
pub use unix::{raise, signal, SIGPIPE, SIG_DFL};

#[cfg(unix)]
mod unix {
    use std::ffi::c_int;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::Interrupt;

    extern "C" {
        /// The C library's `signal`; a handler is a pointer-sized value.
        pub fn signal(signum: c_int, handler: usize) -> usize;
        /// The C library's `raise`: signals the calling thread.
        pub fn raise(signum: c_int) -> c_int;
    }

    pub const SIG_DFL: usize = 0;
    const SIG_IGN: usize = 1;
    const SIG_ERR: usize = usize::MAX;

    /// The signal number of SIGPIPE: 13 on every Unix but Haiku.
    pub const SIGPIPE: c_int = if cfg!(target_os = "haiku") { 7 } else { 13 };
    /// The signal of Ctrl-C.
    const SIGINT: c_int = 2;

    static PRESSED: AtomicBool = AtomicBool::new(false);

    extern "C" fn on_interrupt(_: c_int) {
        if PRESSED.swap(true, Ordering::Relaxed) {
            // SAFETY: both may be called in a signal handler. The raised signal
            // ends the process, at the latest when this handler returns.
            unsafe {
                signal(SIGINT, SIG_DFL);
                raise(SIGINT);
            }
        }
    }

    impl Interrupt {
        pub fn watch() -> Self {
            PRESSED.store(false, Ordering::Relaxed);
            // SAFETY: the handler has the signature `signal` calls, and only
            // touches an atomic and calls functions allowed in a handler.
            let before = unsafe { signal(SIGINT, on_interrupt as *const () as usize) };
            let interrupt = Self { before };
            if before == SIG_IGN {
                // Started to ignore Ctrl-C, as in the background of a script.
                interrupt.restore();
            }
            interrupt
        }

        /// Whether Ctrl-C was pressed since [`Interrupt::watch`].
        pub fn pressed(&self) -> bool {
            PRESSED.load(Ordering::Relaxed)
        }

        fn restore(&self) {
            if self.before != SIG_ERR {
                // SAFETY: a disposition that `signal` returned is valid for it.
                unsafe { signal(SIGINT, self.before) };
            }
        }
    }

    impl Drop for Interrupt {
        fn drop(&mut self) {
            self.restore();
        }
    }

    #[cfg(test)]
    mod tests {
        use std::os::unix::process::ExitStatusExt;
        use std::process::Command;

        use super::*;

        /// Set for the copy of the test that signals itself.
        const SIGNALLED: &str = "TRIT_TEST_INTERRUPT";

        #[test]
        fn the_second_interrupt_ends_the_process() {
            // SAFETY: SIGINT is a valid signal number.
            let press = || unsafe { raise(SIGINT) };
            // SAFETY: only used with SIG_IGN and SIG_DFL, which are valid.
            let set = |to| unsafe { signal(SIGINT, to) };
            if std::env::var_os(SIGNALLED).is_some() {
                // Ignored before, it stays so, during and after.
                set(SIG_IGN);
                let interrupt = Interrupt::watch();
                press();
                assert!(!interrupt.pressed());
                drop(interrupt);
                assert_eq!(set(SIG_DFL), SIG_IGN);
                for _ in 0..2 {
                    let interrupt = Interrupt::watch();
                    assert!(!interrupt.pressed());
                    press();
                    assert!(interrupt.pressed());
                }
                assert_eq!(set(SIG_DFL), SIG_DFL);
                let _interrupt = Interrupt::watch();
                press();
                eprintln!("still here");
                press();
                eprintln!("not here");
                return;
            }
            let test = "cli::signals::unix::tests::the_second_interrupt_ends_the_process";
            let out = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", test, "--nocapture", "--test-threads=1"])
                .env(SIGNALLED, "1")
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert_eq!(out.status.signal(), Some(SIGINT), "{:?}: {stderr}", out.status);
            assert!(stderr.contains("still here") && !stderr.contains("not here"), "{stderr}");
        }
    }
}
