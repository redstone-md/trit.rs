//! Running what a model wrote in a container that can do no harm: without
//! network, privileges or a file system to write to, but for what a caller adds.

use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// Time for an engine's command that is done to end.
pub(crate) const LEAVE: Duration = Duration::from_secs(10);
/// What no container may do.
const LIMITS: [&str; 11] = [
    "--network",
    "none",
    "--read-only",
    "--cap-drop",
    "ALL",
    "--security-opt",
    "no-new-privileges",
    "--ulimit",
    "core=0",
    "--log-driver",
    "none",
];

/// A container engine with its command line, and the image that it starts.
#[derive(Debug, Clone)]
pub(crate) struct Container {
    pub engine: String,
    pub image: String,
}

impl Container {
    /// `docker` with `image`, unless `TRIT_SANDBOX` names another engine
    /// (`podman`) and `TRIT_SANDBOX_IMAGE` another image.
    pub fn from_env(image: &str) -> Self {
        let var = |name, default: &str| std::env::var(name).ok().filter(|v| !v.is_empty()).unwrap_or_else(|| default.to_string());
        Self { engine: var("TRIT_SANDBOX", "docker"), image: var("TRIT_SANDBOX_IMAGE", image) }
    }

    /// A name for a container.
    pub fn name() -> String {
        format!("trit-{:016x}", rand::random::<u64>())
    }

    /// The command that starts a container `name` within `limits` beside
    /// those of every one; what to run there is still to be added. Images
    /// are never downloaded.
    pub fn command(&self, name: &str, limits: &[&str]) -> Command {
        let mut c = Command::new(&self.engine);
        c.args(["run", "--rm", "--pull", "never", "--name", name]).args(LIMITS).args(limits).arg(&self.image);
        c
    }

    /// End `child`, the command that started the container `name`, and the
    /// container, which outlives it.
    pub fn end(&self, child: &mut Child, name: &str) {
        let _ = child.kill();
        let _ = child.wait();
        let mut remove = Command::new(&self.engine);
        remove.args(["rm", "-f", name]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        if let Ok(mut remove) = remove.spawn() {
            if wait(&mut remove, LEAVE).is_none() {
                let _ = remove.kill();
                let _ = remove.wait();
            }
        }
    }
}

/// The exit status of `child` once it ends, if it does within `time`.
pub(crate) fn wait(child: &mut Child, time: Duration) -> Option<ExitStatus> {
    let end = Instant::now() + time;
    loop {
        match child.try_wait() {
            Ok(None) if Instant::now() < end => std::thread::sleep(Duration::from_millis(10)),
            ended => return ended.ok().flatten(),
        }
    }
}
