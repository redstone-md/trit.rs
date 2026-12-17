//! One process at a time writes a run: it holds the lock of `run.lock`
//! (which holds its pid), released by the operating system when the
//! process ends, however it ends.

use std::fs::{File, OpenOptions, TryLockError};
use std::io::Write;
use std::time::Duration;

use super::ledger::{files, RunDir};
use crate::{bail, Result, TritError};

/// Tries to lock a run that only [`RunDir::holder`] holds, which it does for
/// a moment to probe the lock, [`LOCK_RETRY`] apart.
const LOCK_TRIES: u32 = 50;
/// Wait between two tries of [`LOCK_TRIES`].
const LOCK_RETRY: Duration = Duration::from_millis(10);

/// The lock of a run directory, held until dropped.
pub struct RunLock {
    file: File,
}

impl Drop for RunLock {
    /// Unlocked here, not when the file closes: a process started meanwhile
    /// shares the file until its program starts, and with it the lock.
    fn drop(&mut self) {
        self.file.unlock().ok();
    }
}

impl RunDir {
    /// Lock the run for this process; fails while another holds it.
    pub fn lock(&self) -> Result<RunLock> {
        let path = self.file(files::LOCK);
        let at = |e| TritError::io_at(&path, e);
        let mut file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&path).map_err(at)?;
        let mut tries = 1;
        loop {
            match file.try_lock() {
                Ok(()) => break,
                Err(TryLockError::WouldBlock) => match self.holder() {
                    // Held shared by `holder` (`trit improve status`) only.
                    None if tries < LOCK_TRIES => {
                        tries += 1;
                        std::thread::sleep(LOCK_RETRY);
                    }
                    holder => {
                        let holder = holder.unwrap_or_else(|| "another process".into());
                        bail!(Config, "{} is in use by {holder}: wait for it to finish", self.root().display())
                    }
                },
                Err(TryLockError::Error(e)) => return Err(at(e)),
            }
        }
        file.set_len(0).map_err(at)?;
        write!(file, "{}", std::process::id()).map_err(at)?;
        Ok(RunLock { file })
    }

    /// The process holding the run's lock (`process 123`), if one does.
    pub fn holder(&self) -> Option<String> {
        let path = self.file(files::LOCK);
        let file = File::open(&path).ok()?;
        match file.try_lock_shared() {
            Err(TryLockError::WouldBlock) => {
                // Some systems keep a locked file from being read.
                let pid = std::fs::read_to_string(&path).ok().and_then(|s| s.trim().parse::<u32>().ok());
                Some(pid.map_or("another process".into(), |pid| format!("process {pid}")))
            }
            Ok(()) => {
                // As in `RunLock::drop`.
                file.unlock().ok();
                None
            }
            Err(TryLockError::Error(_)) => None,
        }
    }

    /// Fails unless the directory holds nothing (but its lock): where a run starts.
    pub fn check_empty(&self) -> Result<()> {
        if self.file(files::CONFIG).exists() {
            bail!(Config, "{} already holds a run (see `trit improve run`)", self.root().display());
        }
        let Ok(entries) = std::fs::read_dir(self.root()) else { return Ok(()) };
        let mut names: Vec<String> =
            entries.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n != files::LOCK).collect();
        names.sort();
        if let Some(first) = names.first() {
            bail!(Config, "{} is not empty (it holds {first}): a run starts in a new or empty directory", self.root().display());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TempDir;

    #[test]
    fn one_process_at_a_time_holds_a_run() {
        let dir = TempDir::new("improve-lock");
        let run = RunDir::new(dir.path());
        assert_eq!(run.holder(), None);
        run.check_empty().unwrap();
        let lock = run.lock().unwrap();
        let me = format!("process {}", std::process::id());
        if cfg!(unix) {
            assert_eq!(run.holder().as_deref(), Some(me.as_str()));
        } else {
            assert!(run.holder().is_some());
        }
        let err = run.lock().err().unwrap().to_string();
        assert!(err.contains("is in use by") && err.contains("wait for it to finish"), "{err}");
        run.check_empty().unwrap();
        drop(lock);
        assert_eq!(run.holder(), None);
        drop(run.lock().unwrap());
        std::fs::write(dir.file("rounds.jsonl"), "").unwrap();
        assert!(run.check_empty().unwrap_err().to_string().contains("is not empty (it holds rounds.jsonl)"));
        std::fs::write(dir.file(files::CONFIG), "{}").unwrap();
        assert!(run.check_empty().unwrap_err().to_string().contains("already holds a run"));
    }

    /// `holder` holds the lock shared for a moment to probe it: a lock
    /// taken meanwhile waits for the probe instead of failing.
    #[test]
    fn a_probe_of_the_holder_does_not_fail_a_lock() {
        let dir = TempDir::new("improve-lock-probe");
        let run = RunDir::new(dir.path());
        drop(run.lock().unwrap());
        let probe = File::open(run.file(files::LOCK)).unwrap();
        probe.try_lock_shared().unwrap();
        let release = std::thread::spawn(move || {
            std::thread::sleep(LOCK_RETRY * 5);
            probe.unlock().unwrap();
        });
        drop(run.lock().unwrap());
        release.join().unwrap();
    }

    #[test]
    fn a_copy_of_the_lock_file_does_not_keep_a_run_locked() {
        let dir = TempDir::new("improve-lock-copy");
        let run = RunDir::new(dir.path());
        let lock = run.lock().unwrap();
        // What a process started meanwhile holds until its program starts.
        let copy = lock.file.try_clone().unwrap();
        drop(lock);
        drop(run.lock().unwrap());
        drop(copy);
    }
}
