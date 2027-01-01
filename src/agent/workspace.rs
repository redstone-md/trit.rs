//! The project that an agent works on: a directory it cannot leave.

use std::io::Read;
use std::path::{Component, Path, PathBuf};

use crate::{bail, Result, TritError};

/// Where containers see the project; paths may start with it.
pub(super) const MOUNT: &str = "/work";
/// Most entries of a list.
const ENTRIES: usize = 200;
/// Most lines shown of a file at once, and most bytes.
const LINES: usize = 200;
const BYTES: usize = 10_000;
/// Largest file read.
const LARGEST: u64 = 4 << 20;
/// Directories that hold what tools made rather than the project.
const SKIPPED: [&str; 7] = [".git", "target", "node_modules", "__pycache__", ".venv", ".pytest_cache", ".mypy_cache"];

/// A directory whose files can be listed, read and changed by paths that
/// stay within it, links included. Errors are meant for the model.
#[derive(Debug, Clone)]
pub struct Workspace {
    root: PathBuf,
}

impl Workspace {
    pub fn new(root: &Path) -> Result<Self> {
        let root = root.canonicalize().map_err(|e| TritError::io_at(root, e))?;
        if !root.is_dir() {
            bail!(Config, "{} is not a directory", root.display());
        }
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The place of `path`, which need not exist.
    fn place(&self, path: &str) -> Result<PathBuf> {
        let inside =
            path.strip_prefix(MOUNT).filter(|rest| rest.is_empty() || rest.starts_with('/')).map(|rest| rest.trim_start_matches('/'));
        let relative = Path::new(inside.unwrap_or(path));
        if !relative.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir)) {
            bail!(Config, "{path}: only relative paths within the project can be used");
        }
        let place = self.root.join(relative);
        // The part that exists, its links followed, must be in the project.
        let mut known = place.as_path();
        while known.symlink_metadata().is_err() {
            known = known.parent().unwrap_or(&self.root);
        }
        if !known.canonicalize().is_ok_and(|real| real.starts_with(&self.root)) {
            bail!(Config, "{path}: the path leads out of the project");
        }
        Ok(place)
    }

    /// The files below `path`, one a line; directories end with `/`.
    pub fn list(&self, path: &str) -> Result<String> {
        let top = self.place(path)?;
        let mut out = Vec::new();
        self.list_into(&top, &mut out).map_err(|e| TritError::config(format!("{path}: {e}")))?;
        let more = out.len() > ENTRIES;
        out.truncate(ENTRIES);
        let mut text = out.join("\n");
        if more {
            text.push_str(&format!("\n(only the first {ENTRIES} entries; list a directory of them for more)"));
        }
        Ok(if text.is_empty() { "(empty)".into() } else { text })
    }

    fn list_into(&self, dir: &Path, out: &mut Vec<String>) -> std::io::Result<()> {
        let mut entries = std::fs::read_dir(dir)?.collect::<std::io::Result<Vec<_>>>()?;
        entries.sort_by_key(std::fs::DirEntry::file_name);
        for entry in entries {
            if out.len() > ENTRIES {
                break;
            }
            let path = entry.path();
            let shown = path.strip_prefix(&self.root).unwrap_or(&path).to_string_lossy().replace('\\', "/");
            // (Links are shown, not followed.)
            if !entry.file_type()?.is_dir() {
                out.push(shown);
            } else if SKIPPED.iter().any(|s| entry.file_name() == *s) {
                out.push(format!("{shown}/ (not listed)"));
            } else {
                out.push(format!("{shown}/"));
                self.list_into(&path, out)?;
            }
        }
        Ok(())
    }

    /// The text of the file `path`.
    fn text(&self, path: &str) -> Result<String> {
        let place = self.place(path)?;
        let fail = |e: std::io::Error| TritError::config(format!("{path}: {e}"));
        if !place.metadata().map_err(fail)?.is_file() {
            bail!(Config, "{path} is not a file");
        }
        let mut bytes = Vec::new();
        std::fs::File::open(&place).and_then(|f| f.take(LARGEST + 1).read_to_end(&mut bytes)).map_err(fail)?;
        if bytes.len() as u64 > LARGEST {
            bail!(Config, "{path} is larger than {LARGEST} bytes");
        }
        String::from_utf8(bytes).map_err(|_| TritError::config(format!("{path} is not a text file")))
    }

    /// Lines `from` to `to` (from 1, both included) of a file, as many as
    /// are shown at once; a note says which if they are not all.
    pub fn read(&self, path: &str, from: Option<usize>, to: Option<usize>) -> Result<String> {
        let text = self.text(path)?;
        let total = text.lines().count();
        if total == 0 {
            return Ok("(empty)".into());
        }
        let from = from.unwrap_or(1).max(1);
        if from > total {
            bail!(Config, "{path} has only {total} lines");
        }
        let wanted = to.unwrap_or(total).min(total).max(from) - from + 1;
        let mut shown = String::new();
        let mut count = 0;
        for line in text.split_inclusive('\n').skip(from - 1).take(wanted.min(LINES)) {
            if count > 0 && shown.len() + line.len() > BYTES {
                break;
            }
            shown.push_str(line);
            count += 1;
        }
        if shown.len() > BYTES {
            let end = (0..=BYTES).rev().find(|&i| shown.is_char_boundary(i)).unwrap_or(0);
            shown.truncate(end);
            shown.push_str("… (the line goes on)");
        }
        let last = from + count - 1;
        Ok(if (from, last) == (1, total) { shown } else { format!("(lines {from}-{last} of {total})\n{shown}") })
    }

    /// Put `new` in the place of the one `old` in a file.
    pub fn edit(&self, path: &str, old: &str, new: &str) -> Result<String> {
        let text = self.text(path)?;
        if old.is_empty() {
            bail!(Config, "the old text is empty; write_file writes whole files");
        }
        let places: Vec<usize> = text.match_indices(old).map(|(at, _)| at).collect();
        match places[..] {
            [at] => {
                let line = text[..at].matches('\n').count() + 1;
                self.store(path, &format!("{}{new}{}", &text[..at], &text[at + old.len()..]))?;
                Ok(format!("Edited {path} at line {line}."))
            }
            [] => bail!(Config, "{path} does not contain the old text; it must be exactly as in the file, spaces included"),
            _ => bail!(Config, "{path} contains the old text {} times; give more of the lines around it", places.len()),
        }
    }

    /// Write the whole file `path`, making its directories.
    pub fn write(&self, path: &str, text: &str) -> Result<String> {
        let end = if text.is_empty() || text.ends_with('\n') { "" } else { "\n" };
        self.store(path, &format!("{text}{end}"))?;
        Ok(format!("Wrote {path} ({} lines).", text.lines().count()))
    }

    fn store(&self, path: &str, text: &str) -> Result<()> {
        let place = self.place(path)?;
        let dirs = place.parent().map_or(Ok(()), std::fs::create_dir_all);
        dirs.and_then(|()| std::fs::write(&place, text)).map_err(|e| TritError::config(format!("{path}: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TempDir;

    fn workspace(name: &str) -> (TempDir, Workspace) {
        let dir = TempDir::new(name);
        std::fs::create_dir_all(dir.path().join("w/src")).unwrap();
        std::fs::write(dir.path().join("w/src/a.py"), "a = 1\nb = 1\n").unwrap();
        std::fs::write(dir.path().join("secret"), "x").unwrap();
        let workspace = Workspace::new(&dir.path().join("w")).unwrap();
        (dir, workspace)
    }

    #[test]
    fn files_are_listed_read_and_changed() {
        let (_dir, w) = workspace("agent-files");
        std::fs::create_dir(w.root().join(".git")).unwrap();
        assert_eq!(w.list(".").unwrap(), ".git/ (not listed)\nsrc/\nsrc/a.py");
        assert_eq!(w.read("/work/src/a.py", None, None).unwrap(), "a = 1\nb = 1\n");
        assert_eq!(w.read("src/a.py", Some(2), Some(9)).unwrap(), "(lines 2-2 of 2)\nb = 1\n");
        assert!(w.edit("src/a.py", "= 1", "= 2").unwrap_err().to_string().contains("2 times"));
        assert!(w.edit("src/a.py", "c", "d").unwrap_err().to_string().contains("does not contain"));
        assert_eq!(w.edit("src/a.py", "b = 1", "b = 2").unwrap(), "Edited src/a.py at line 2.");
        assert_eq!(w.write("new/dir/b.py", "x").unwrap(), "Wrote new/dir/b.py (1 lines).");
        assert_eq!(w.read("new/dir/b.py", None, None).unwrap(), "x\n");
        assert!(w.read("src/a.py", Some(3), None).is_err() && w.read("src", None, None).is_err());
    }

    #[test]
    fn long_files_are_shown_in_parts() {
        let (_dir, w) = workspace("agent-long");
        let text: String = (1..=500).map(|i| format!("line {i}\n")).collect();
        w.write("long.txt", &text).unwrap();
        let shown = w.read("long.txt", Some(101), None).unwrap();
        assert!(shown.starts_with("(lines 101-300 of 500)\nline 101\n") && shown.ends_with("line 300\n"));
        w.write("wide.txt", &"é".repeat(BYTES)).unwrap();
        assert!(w.read("wide.txt", None, None).unwrap().ends_with("(the line goes on)"));
    }

    #[test]
    fn nothing_outside_is_reached() {
        let (_dir, w) = workspace("agent-outside");
        for path in ["../secret", "/etc/passwd", "src/../../secret", "/workshop"] {
            assert!(w.read(path, None, None).is_err() && w.write(path, "y").is_err() && w.list(path).is_err(), "{path}");
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink("../secret", w.root().join("link")).unwrap();
            symlink("..", w.root().join("up")).unwrap();
            symlink("../nothing", w.root().join("dangling")).unwrap();
            for path in ["link", "up/secret", "up/new", "dangling"] {
                assert!(w.read(path, None, None).is_err() && w.write(path, "y").is_err(), "{path}");
            }
            assert!(!w.list(".").unwrap().contains("secret"));
        }
    }
}
