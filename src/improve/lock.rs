//! One process at a time writes a run: it holds the lock of `run.lock`,
//! released by the operating system when the process ends, however it
//! ends, and `run.holder` tells its pid and what it does. That is a file
//! of its own because some systems (Windows) keep a locked file from being
//! read by other processes.

use std::fmt;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::Write;
use std::time::Duration;

use super::ledger::{files, RunDir};
use crate::storage::write_atomic;
use crate::{bail, Result, TritError};

/// Tries to lock a run that only [`RunDir::holder`] holds, which it does for
/// a moment to probe the lock, [`LOCK_RETRY`] apart.
const LOCK_TRIES: u32 = 50;
/// Wait between two tries of [`LOCK_TRIES`].
const LOCK_RETRY: Duration = Duration::from_millis(10);

/// What the process holding a run's lock does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunActivity {
    /// Starts the run (`trit improve init`), evaluating the base model.
    Init,
    /// Runs rounds (`trit improve run`).
    Run,
    /// Evaluates an adapter (`trit improve eval`).
    Eval,
}

impl RunActivity {
    const ALL: [Self; 3] = [Self::Init, Self::Run, Self::Eval];

    /// Its name in `run.holder`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Init => "init",
            Self::Run => "run",
            Self::Eval => "eval",
        }
    }
}

/// The process holding a run's lock, as far as `run.holder` tells.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockHolder {
    /// Its pid (none until the holder has written it).
    pub pid: Option<u32>,
    /// What it does (none until the holder has written it).
    pub activity: Option<RunActivity>,
}

impl fmt::Display for LockHolder {
    /// `process 123`, or `another process`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.pid {
            Some(pid) => write!(f, "process {pid}"),
            None => write!(f, "another process"),
        }
    }
}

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
    /// Lock the run for this process, which does `activity`; fails while
    /// another holds it.
    pub fn lock(&self, activity: RunActivity) -> Result<RunLock> {
        let path = self.file(files::LOCK);
        let at = |e| TritError::io_at(&path, e);
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&path).map_err(at)?;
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
                        let holder = holder.unwrap_or(LockHolder { pid: None, activity: None });
                        let doing = holder.activity.map_or(String::new(), |a| format!(", which runs `trit improve {}`", a.name()));
                        bail!(Config, "{} is in use by {holder}{doing}: wait for it to finish", self.root().display())
                    }
                },
                Err(TryLockError::Error(e)) => return Err(at(e)),
            }
        }
        // Written whole, so a probe never reads half of it.
        let record = format!("{} {}", std::process::id(), activity.name());
        write_atomic(self.file(files::HOLDER), |w| w.write_all(record.as_bytes()).map_err(TritError::from))?;
        Ok(RunLock { file })
    }

    /// The process holding the run's lock, if one does.
    pub fn holder(&self) -> Option<LockHolder> {
        let path = self.file(files::LOCK);
        let file = File::open(&path).ok()?;
        match file.try_lock_shared() {
            Err(TryLockError::WouldBlock) => {
                // Missing or stale only until the holder writes it, just after locking.
                let text = std::fs::read_to_string(self.file(files::HOLDER)).unwrap_or_default();
                let mut words = text.split_whitespace();
                let pid = words.next().and_then(|w| w.parse().ok());
                let activity = words.next().and_then(|w| RunActivity::ALL.into_iter().find(|a| a.name() == w));
                Some(LockHolder { pid, activity })
            }
            Ok(()) => {
                // As in `RunLock::drop`.
                file.unlock().ok();
                None
            }
            Err(TryLockError::Error(_)) => None,
        }
    }

    /// Fails unless the directory holds nothing (but its lock and holder):
    /// where a run starts.
    pub fn check_empty(&self) -> Result<()> {
        if self.file(files::CONFIG).exists() {
            bail!(Config, "{} already holds a run (see `trit improve run`)", self.root().display());
        }
        let Ok(entries) = std::fs::read_dir(self.root()) else { return Ok(()) };
        let mut names: Vec<String> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n != files::LOCK && n != files::HOLDER)
            .collect();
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
        let lock = run.lock(RunActivity::Eval).unwrap();
        // On every system: the holder is told by a file that is not locked.
        assert_eq!(run.holder().unwrap(), LockHolder { pid: Some(std::process::id()), activity: Some(RunActivity::Eval) });
        let err = run.lock(RunActivity::Run).err().unwrap().to_string();
        let held = format!("is in use by process {}, which runs `trit improve eval`: wait for it to finish", std::process::id());
        assert!(err.contains(&held), "{err}");
        run.check_empty().unwrap();
        drop(lock);
        assert_eq!(run.holder(), None);
        drop(run.lock(RunActivity::Run).unwrap());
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
        drop(run.lock(RunActivity::Run).unwrap());
        let probe = File::open(run.file(files::LOCK)).unwrap();
        probe.try_lock_shared().unwrap();
        let release = std::thread::spawn(move || {
            std::thread::sleep(LOCK_RETRY * 5);
            probe.unlock().unwrap();
        });
        drop(run.lock(RunActivity::Run).unwrap());
        release.join().unwrap();
    }

    #[test]
    fn a_copy_of_the_lock_file_does_not_keep_a_run_locked() {
        let dir = TempDir::new("improve-lock-copy");
        let run = RunDir::new(dir.path());
        let lock = run.lock(RunActivity::Run).unwrap();
        // What a process started meanwhile holds until its program starts.
        let copy = lock.file.try_clone().unwrap();
        drop(lock);
        drop(run.lock(RunActivity::Run).unwrap());
        drop(copy);
    }
}
