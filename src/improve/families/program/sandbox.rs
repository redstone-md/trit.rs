//! Running the Python of a reply where it can do no harm: in a container of
//! its own, without network, files to write or privileges.

use std::io::{BufRead, BufReader, Read};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::{Result, TritError};

/// What runs in the container.
const DRIVER: &str = include_str!("driver.py");
/// Time for a container to start, then for its program to end (which the
/// driver ends itself after 15 seconds).
const TIME: Duration = Duration::from_secs(20);
/// Time for an engine's command that is done to end.
const LEAVE: Duration = Duration::from_secs(10);
/// Waits before a program is tried again when no container started: an
/// engine that restarts must not end a run of hours.
const RETRIES: [Duration; 4] = [Duration::from_secs(1), Duration::from_secs(5), Duration::from_secs(15), Duration::from_secs(40)];
/// Most bytes read of a line that a run writes.
const OUTPUT: u64 = 64 << 10;
/// Most bytes of a job, which is an argument of the driver.
const JOB: usize = 24 << 10;
/// First line of the driver: what goes wrong after it is the reply's doing.
const READY: &str = "ready\n";
/// Exit status of an engine's command when the engine failed.
const ENGINE_FAILED: i32 = 125;
/// Limits of a container (its processes' CPU time is the driver's to limit).
const LIMITS: [&str; 21] = [
    "--network",
    "none",
    "--read-only",
    "--cap-drop",
    "ALL",
    "--security-opt",
    "no-new-privileges",
    "--user",
    "65534:65534",
    "--pids-limit",
    "32",
    "--memory",
    "256m",
    "--memory-swap",
    "256m",
    "--cpus",
    "1",
    "--ulimit",
    "core=0",
    "--log-driver",
    "none",
];

/// Where programs run.
#[derive(Debug, Clone)]
pub(super) enum Sandbox {
    /// A fresh container per program.
    Container { engine: String, image: String },
    /// This machine: only for the programs that the tests write.
    #[cfg(test)]
    Unprotected,
}

impl Default for Sandbox {
    #[cfg(not(test))]
    fn default() -> Self {
        Self::from_env()
    }

    #[cfg(test)]
    fn default() -> Self {
        Self::Unprotected
    }
}

impl Sandbox {
    /// `docker` with `python:3-alpine`, unless `TRIT_SANDBOX` names another
    /// engine with its command line (`podman`) and `TRIT_SANDBOX_IMAGE`
    /// another image with `python3`.
    fn from_env() -> Self {
        let var = |name, default: &str| std::env::var(name).ok().filter(|v| !v.is_empty()).unwrap_or_else(|| default.to_string());
        Self::Container { engine: var("TRIT_SANDBOX", "docker"), image: var("TRIT_SANDBOX_IMAGE", "python:3-alpine") }
    }

    /// Fails if programs cannot run here.
    pub(super) fn ready(&self) -> Result<()> {
        self.run(&json!({ "code": "", "inputs": [] }).to_string()).map(drop)
    }

    /// What the function `solve` of `code` returns for each of `inputs`
    /// (`Null`: it failed); `None` if there is no such function or the
    /// program broke a limit. An error if programs cannot run here.
    pub(super) fn solve(&self, code: &str, inputs: &[&[i64]]) -> Result<Option<Vec<Value>>> {
        let job = json!({ "code": code, "inputs": inputs }).to_string();
        if job.len() > JOB {
            return Ok(None);
        }
        let mut results = self.run(&job);
        for wait in RETRIES.iter().filter(|_| self.engine().is_some()) {
            if results.is_ok() {
                break;
            }
            std::thread::sleep(*wait);
            results = self.run(&job);
        }
        Ok(serde_json::from_str(&results?).unwrap_or(None))
    }

    /// The line of results that the driver writes when given `job`, empty if
    /// it writes none in time.
    fn run(&self, job: &str) -> Result<String> {
        let name = format!("trit-{:016x}", rand::random::<u64>());
        let mut command = self.command(&name, job);
        command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = command.spawn().map_err(|e| self.unusable(&e.to_string()))?;
        let mut out = BufReader::new(child.stdout.take().expect("piped"));
        let (send, receive) = mpsc::channel();
        std::thread::spawn(move || {
            for _ in 0..2 {
                let mut line = Vec::new();
                let read = out.by_ref().take(OUTPUT).read_until(b'\n', &mut line);
                if read.is_err() || send.send(String::from_utf8_lossy(&line).into_owned()).is_err() {
                    return;
                }
            }
        });
        let line = || receive.recv_timeout(TIME).unwrap_or_default();
        if line() != READY {
            // An engine that ended has said why; one that hangs is ended.
            let _ = wait(&mut child, Duration::from_secs(1));
            let _ = child.kill();
            let mut said = String::new();
            let _ = child.stderr.take().expect("piped").take(OUTPUT).read_to_string(&mut said);
            self.leave(child, name, true);
            return Err(self.unusable(said.trim()));
        }
        let results = line();
        let complete = results.ends_with('\n');
        let failed = !complete && wait(&mut child, Duration::from_secs(1)).is_some_and(|s| s.code() == Some(ENGINE_FAILED));
        self.leave(child, name, !complete);
        if failed {
            return Err(self.unusable("it failed while a program ran"));
        }
        Ok(results)
    }

    /// Let the engine's command end by itself, or with `force` end it and
    /// its container, which outlives it; nobody waits for either.
    fn leave(&self, mut child: Child, name: String, force: bool) {
        let engine = self.engine().map(str::to_string);
        std::thread::spawn(move || {
            if force || wait(&mut child, LEAVE).is_none() {
                let _ = child.kill();
                let _ = child.wait();
                let Some(engine) = engine else { return };
                let mut remove = Command::new(engine);
                remove.args(["rm", "-f", &name]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
                if let Ok(mut remove) = remove.spawn() {
                    if wait(&mut remove, LEAVE).is_none() {
                        let _ = remove.kill();
                        let _ = remove.wait();
                    }
                }
            }
        });
    }

    fn engine(&self) -> Option<&str> {
        match self {
            Self::Container { engine, .. } => Some(engine),
            #[cfg(test)]
            Self::Unprotected => None,
        }
    }

    fn command(&self, name: &str, job: &str) -> Command {
        let mut command = match self {
            Self::Container { engine, image } => {
                let mut c = Command::new(engine);
                c.args(["run", "--rm", "--pull", "never", "--name", name]).args(LIMITS).args([image, "python3"]);
                c
            }
            #[cfg(test)]
            Self::Unprotected => Command::new("python3"),
        };
        command.args(["-I", "-c", DRIVER, job]);
        command
    }

    fn unusable(&self, why: &str) -> TritError {
        let (engine, image) = match self {
            Self::Container { engine, image } => (engine.as_str(), image.as_str()),
            #[cfg(test)]
            Self::Unprotected => ("python3", "-"),
        };
        TritError::config(format!(
            "Python tasks run the replies' programs in containers, which '{engine}' could not start ({why}); it needs the image \
             '{image}' (`{engine} pull {image}`). TRIT_SANDBOX and TRIT_SANDBOX_IMAGE name another engine and image"
        ))
    }
}

/// The exit status of `child` once it ends, if it does within `time`.
fn wait(child: &mut Child, time: Duration) -> Option<ExitStatus> {
    let end = Instant::now() + time;
    loop {
        match child.try_wait() {
            Ok(None) if Instant::now() < end => std::thread::sleep(Duration::from_millis(10)),
            ended => return ended.ok().flatten(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The results of `code` on two lists; `None` where Python is missing.
    fn solve(code: &str) -> Option<Option<Vec<Value>>> {
        match Sandbox::Unprotected.solve(code, &[&[1, 2], &[]]) {
            Ok(results) => Some(results),
            Err(e) => {
                assert!(std::env::var_os("CI").is_none() || !cfg!(unix), "{e}");
                eprintln!("skipped: {e}");
                None
            }
        }
    }

    fn assert_results(code: &str, want: Option<Vec<Value>>) {
        if let Some(results) = solve(code) {
            assert_eq!(results, want, "{code}");
        }
    }

    #[test]
    fn functions_are_called_with_every_input() {
        assert_results("def solve(xs):\n    print('noise')\n    return xs[::-1]\n", Some(vec![json!([2, 1]), json!([])]));
        assert_results("def solve(xs):\n    return xs[0]\n", Some(vec![json!(1), Value::Null]));
        assert_results("import sys\ndef solve(xs):\n    sys.exit()\n", Some(vec![Value::Null; 2]));
    }

    #[test]
    fn results_are_kept_as_they_were_returned() {
        assert_results(
            "out = []\ndef solve(xs):\n    out.clear()\n    out.extend(xs)\n    return out\n",
            Some(vec![json!([1, 2]), json!([])]),
        );
    }

    #[test]
    fn long_programs_and_results_have_no_results() {
        assert_results(&format!("def solve(xs):\n    return 1\n# {}", "x".repeat(JOB)), None);
        assert_results("def solve(xs):\n    return 'x' * 100000\n", None);
    }

    #[test]
    fn values_that_are_no_json_are_failures() {
        for value in ["{1}", "float('nan')", "solve", "iter(xs)"] {
            assert_results(&format!("def solve(xs):\n    return {value}\n"), Some(vec![Value::Null; 2]));
        }
    }

    #[test]
    fn programs_without_the_function_have_no_results() {
        for code in ["", "def other(xs):\n    return xs\n", "def solve(xs) return xs", "import os\nos._exit(3)\n", "raise SystemExit\n"] {
            assert_results(code, None);
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn endless_programs_are_ended() {
        assert_results("while True: pass\n", None);
    }

    #[test]
    fn containers_have_no_network_files_or_privileges() {
        let sandbox = Sandbox::from_env();
        let args: Vec<String> = sandbox.command("trit-1", "{}").get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        let args = args.join(" ");
        for limit in ["--network none", "--read-only", "--cap-drop ALL", "--user 65534:65534", "--pids-limit 32", "--memory 256m"] {
            assert!(args.contains(limit), "{limit}: {args}");
        }
        assert!(!args.contains("--volume") && !args.contains("--privileged"));
    }

    #[test]
    fn a_missing_engine_is_an_error_that_names_the_way_out() {
        let sandbox = Sandbox::Container { engine: "no-such-engine".into(), image: "python:3-alpine".into() };
        let e = sandbox.ready().unwrap_err().to_string();
        assert!(e.contains("no-such-engine pull python:3-alpine") && e.contains("TRIT_SANDBOX"), "{e}");
    }
}
