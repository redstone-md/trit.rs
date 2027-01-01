//! Commands of an agent: each in a container of its own that holds the
//! project, and can write nothing else that lasts.

use std::collections::VecDeque;
use std::io::Read;
use std::process::Stdio;
use std::time::Duration;

use super::workspace::{Workspace, MOUNT};
use crate::container::{wait, Container};
use crate::{bail, Result, TritError};

/// Bytes shown of an output: of its start, and of its end, where failures are summed up.
const HEAD: usize = 2_000;
const TAIL: usize = 6_000;
/// Limits of a container beside those of [`Container::command`].
const LIMITS: [&str; 16] = [
    "--pids-limit",
    "512",
    "--memory",
    "2g",
    "--memory-swap",
    "2g",
    "--cpus",
    "4",
    "--tmpfs",
    "/tmp:rw,exec,size=512m",
    "--env",
    "HOME=/tmp",
    "--env",
    "PYTHONDONTWRITEBYTECODE=1",
    "--workdir",
    MOUNT,
];
/// Exit statuses of an engine's command when nothing ran: the engine failed,
/// or the image has no shell.
const ENGINE_FAILED: [i32; 3] = [125, 126, 127];

/// Runs commands on a [`Workspace`] in containers of one image.
#[derive(Debug, Clone)]
pub struct Shell {
    container: Container,
    limits: Vec<String>,
    time: Duration,
}

/// What a command did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ran {
    /// What it wrote, without the middle if that is long.
    pub output: String,
    /// Its exit status; `None`: it was ended, for its time was up.
    pub status: Option<i32>,
}

impl Ran {
    pub fn succeeded(&self) -> bool {
        self.status == Some(0)
    }

    /// The text that the model is shown.
    pub fn describe(&self) -> String {
        let end = match self.status {
            Some(0) => "exit status 0".to_string(),
            Some(status) => format!("exit status {status}"),
            None => "ended: it took too long".to_string(),
        };
        match self.output.trim_end() {
            "" => format!("(no output; {end})"),
            output => format!("{output}\n({end})"),
        }
    }
}

impl Shell {
    /// Commands on `workspace` in containers of `image`, each for at most
    /// `time`. Fails if none can be started; `TRIT_SANDBOX` names another
    /// engine than `docker`.
    pub fn new(workspace: &Workspace, image: &str, time: Duration) -> Result<Self> {
        let container = Container { image: image.to_string(), ..Container::from_env(image) };
        let source = workspace.root().to_string_lossy();
        if source.contains([',', '"', '\n']) {
            bail!(Config, "{source}: a project whose path has commas, quotes or line breaks cannot be shown to containers");
        }
        let mut limits: Vec<String> = LIMITS.iter().map(ToString::to_string).collect();
        limits.extend(["--mount".into(), format!("type=bind,source={source},target={MOUNT}")]);
        #[cfg(unix)]
        {
            // Files that commands make belong to whom the project belongs to.
            use std::os::unix::fs::MetadataExt;
            let owner = std::fs::metadata(workspace.root()).map_err(|e| TritError::io_at(workspace.root(), e))?;
            limits.extend(["--user".into(), format!("{}:{}", owner.uid(), owner.gid())]);
        }
        let shell = Self { container, limits, time };
        let ran = shell.run("true")?;
        if !ran.succeeded() {
            let Container { engine, image } = &shell.container;
            bail!(
                Config,
                "commands run in containers, which '{engine}' could not start ({}); it needs the image '{image}' with a shell \
                 (`{engine} pull {image}`). TRIT_SANDBOX names another engine",
                ran.describe()
            );
        }
        Ok(shell)
    }

    /// Run `command` with `sh` in the project.
    pub fn run(&self, command: &str) -> Result<Ran> {
        let name = Container::name();
        let limits: Vec<&str> = self.limits.iter().map(String::as_str).collect();
        let mut start = self.container.command(&name, &limits);
        start.args(["sh", "-c", "exec 2>&1\neval \"$1\"", "sh", command]);
        start.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = start.spawn().map_err(|e| TritError::config(format!("cannot run '{}': {e}", self.container.engine)))?;
        let (out, err) = (child.stdout.take().expect("piped"), child.stderr.take().expect("piped"));
        let output = std::thread::spawn(move || ends(out));
        // What the engine itself has to say.
        let engine = std::thread::spawn(move || ends(err));
        let status = wait(&mut child, self.time);
        if status.is_none() {
            self.container.end(&mut child, &name);
        }
        let mut output = output.join().unwrap_or_default();
        let engine = engine.join().unwrap_or_default();
        // (-1: ended by a signal.)
        let status = status.map(|s| s.code().unwrap_or(-1));
        if status.is_some_and(|s| ENGINE_FAILED.contains(&s)) {
            output.push_str(engine.trim());
        }
        Ok(Ran { output, status })
    }
}

/// All of a short text, the start and the end of a long one.
fn ends(mut from: impl Read) -> String {
    let (mut head, mut tail, mut left_out) = (Vec::new(), VecDeque::new(), 0);
    let mut buffer = [0; 4096];
    while let Ok(n @ 1..) = from.read(&mut buffer) {
        let (first, rest) = buffer[..n].split_at(n.min(HEAD - head.len()));
        head.extend_from_slice(first);
        tail.extend(rest);
        let over = tail.len().saturating_sub(TAIL);
        tail.drain(..over);
        left_out += over;
    }
    let tail: Vec<u8> = tail.into();
    if left_out == 0 {
        head.extend(tail);
        return String::from_utf8_lossy(&head).into_owned();
    }
    format!("{}\n… ({left_out} bytes left out) …\n{}", String::from_utf8_lossy(&head), String::from_utf8_lossy(&tail))
}

#[cfg(all(test, unix))]
pub(super) mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;
    use crate::testing::TempDir;

    /// An "engine" that runs the command in the project, without a container.
    const ENGINE: &str = r#"#!/bin/sh
[ "$1" = run ] || exit 0
while [ "$1" != no-image ]; do
    case "$1" in type=bind,source=*) dir=${1#type=bind,source=}; dir=${dir%,target=/work};; esac
    shift
done
shift
cd "$dir" && exec "$@"
"#;

    pub fn shell(dir: &TempDir, workspace: &Workspace, time: Duration) -> Shell {
        let engine = dir.path().join("engine");
        std::fs::write(&engine, ENGINE).unwrap();
        std::fs::set_permissions(&engine, std::fs::Permissions::from_mode(0o755)).unwrap();
        let container = Container { engine: engine.to_string_lossy().into_owned(), image: "no-image".into() };
        let mount = format!("type=bind,source={},target={MOUNT}", workspace.root().display());
        Shell { container, limits: vec!["--mount".into(), mount], time }
    }

    fn project(name: &str) -> (TempDir, Workspace) {
        let dir = TempDir::new(name);
        std::fs::create_dir(dir.path().join("w")).unwrap();
        let workspace = Workspace::new(&dir.path().join("w")).unwrap();
        (dir, workspace)
    }

    #[test]
    fn commands_run_in_the_project() {
        let (dir, w) = project("agent-shell");
        let shell = shell(&dir, &w, Duration::from_secs(20));
        let ran = shell.run("echo \"it's $((1 + 1))\" > out; cat out; echo bad >&2; exit 3").unwrap();
        assert_eq!(ran, Ran { output: "it's 2\nbad\n".into(), status: Some(3) });
        assert_eq!(ran.describe(), "it's 2\nbad\n(exit status 3)");
        assert!(w.root().join("out").exists());
        assert_eq!(shell.run("true").unwrap().describe(), "(no output; exit status 0)");
    }

    #[test]
    fn long_commands_are_ended() {
        let (dir, w) = project("agent-slow");
        let ran = shell(&dir, &w, Duration::from_millis(300)).run("echo on; exec sleep 30").unwrap();
        assert_eq!(ran, Ran { output: "on\n".into(), status: None });
    }

    #[test]
    fn a_missing_engine_or_image_is_an_error() {
        let (_dir, w) = project("agent-engine");
        let container = Container { engine: "no-such-engine".into(), image: "x".into() };
        let shell = Shell { container, limits: vec![], time: Duration::from_secs(1) };
        assert!(shell.run("true").unwrap_err().to_string().contains("no-such-engine"));
        assert!(w.list(".").is_ok());
    }

    #[test]
    fn long_outputs_lose_their_middle() {
        let text = format!("{}{}{}", "a".repeat(HEAD), "b".repeat(50_000), "c".repeat(TAIL));
        let shown = ends(text.as_bytes());
        assert_eq!(shown, format!("{}\n… (50000 bytes left out) …\n{}", "a".repeat(HEAD), "c".repeat(TAIL)));
        assert_eq!(ends(&b"short"[..]), "short");
    }
}
