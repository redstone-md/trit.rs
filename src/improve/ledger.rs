//! A run on disk: its directory, the ledger of finished rounds, the files
//! every phase of a round leaves behind (written atomically, so a phase is
//! done exactly when its file exists) and the `best` link.
//!
//! ```text
//! config.json  base_eval.json  anchors.jsonl  rounds.jsonl  final.json  best -> round-002
//! run.lock  run.holder
//! round-001/  round.json rollouts.jsonl train.jsonl train.log train.json
//!             adapter.safetensors gate.json confirm.json
//! ```

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use super::anchors::AnchorStats;
use super::curriculum::LevelStats;
use super::gate::{Confirmation, Decision};
use super::learn::TrainReport;
use super::metrics::ReplyStats;
use crate::storage::{read_json, write_atomic, write_json};
use crate::{Result, TritError};

/// Files of a run directory.
pub mod files {
    /// The settings.
    pub const CONFIG: &str = "config.json";
    /// The base model's evaluation.
    pub const BASE_EVAL: &str = "base_eval.json";
    /// The base model's replies to the anchor prompts, one per line.
    pub const ANCHORS: &str = "anchors.jsonl";
    /// One [`RoundRecord`](super::RoundRecord) per finished round.
    pub const ROUNDS: &str = "rounds.jsonl";
    /// Link to the round directory of the best adapter.
    pub const BEST: &str = "best";
    /// Locked by the process writing the run.
    pub const LOCK: &str = "run.lock";
    /// The pid of the process holding [`LOCK`] and what it does.
    pub const HOLDER: &str = "run.holder";
    /// The final evaluation on the sealed test set.
    pub const FINAL: &str = "final.json";
    /// A round's tasks and the settings it runs with, from when it started.
    pub const PLAN: &str = "round.json";
    /// A round's samples, one task per line.
    pub const ROLLOUTS: &str = "rollouts.jsonl";
    /// A round's training examples.
    pub const TRAIN: &str = "train.jsonl";
    /// A round's training log.
    pub const TRAIN_LOG: &str = "train.log";
    /// A round's training summary.
    pub const TRAIN_REPORT: &str = "train.json";
    /// A round's adapter.
    pub const ADAPTER: &str = "adapter.safetensors";
    /// The candidate's results on the gate set and the gate's decision.
    pub const GATE: &str = "gate.json";
    /// Both policies' results on the confirm set.
    pub const CONFIRM: &str = "confirm.json";
}

/// One finished round: a line of `rounds.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoundRecord {
    /// Number of the round, from 1.
    pub round: usize,
    /// Round of the adapter that sampled (none: the base model).
    pub incumbent: Option<usize>,
    /// The samples per family and level.
    pub levels: Vec<LevelStats>,
    /// All samples of the round.
    pub samples: ReplyStats,
    /// The round's own training examples (`|D_r|`).
    pub examples: usize,
    /// Examples replayed from earlier accepted rounds.
    pub replayed: usize,
    /// The base model's replies to anchor prompts trained on besides.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub distilled: usize,
    /// The adapter's training (none without examples).
    pub train: Option<TrainReport>,
    /// The decision on the gate set (none without an adapter).
    pub gate: Option<Decision>,
    /// The candidate's perplexity of the guard text, if one is set.
    pub perplexity: Option<f64>,
    /// The candidate against the base model on the guard anchors, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchors: Option<AnchorStats>,
    /// The decision on the confirm set, if the gate set was passed.
    pub confirm: Option<Confirmation>,
    /// The adapter became the incumbent.
    pub accepted: bool,
    /// Why it did not.
    pub reasons: Vec<String>,
    /// Time the process that finished the round spent on it.
    pub secs: f64,
}

/// Whether `n` is 0 (left out of `rounds.jsonl`).
fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// A run directory.
#[derive(Debug, Clone)]
pub struct RunDir {
    root: PathBuf,
}

impl RunDir {
    /// The run directory at `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Where it is.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The file `name` of the run.
    pub fn file(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    /// Name of the directory of `round`.
    pub fn round_name(round: usize) -> String {
        format!("round-{round:03}")
    }

    /// The directory of `round`.
    pub fn round(&self, round: usize) -> RoundDir {
        RoundDir { path: self.root.join(Self::round_name(round)) }
    }

    /// The adapter of `round`, which must have one.
    pub fn adapter(&self, round: usize) -> Result<PathBuf> {
        let adapter = self.round(round).file(files::ADAPTER);
        if !adapter.is_file() {
            return Err(TritError::config(format!("round {round} has no adapter ({})", adapter.display())));
        }
        Ok(adapter)
    }

    /// Read the JSON file `name`.
    pub fn read<T: DeserializeOwned>(&self, name: &str) -> Result<T> {
        read_json(self.file(name))
    }

    /// Write the JSON file `name` atomically.
    pub fn write<T: Serialize>(&self, name: &str, value: &T) -> Result<()> {
        write_json(self.file(name), value)
    }

    /// Point `best` at the directory of `round` (or remove it): a relative
    /// symbolic link where links are cheap, else a copy of the adapter.
    pub fn point_best(&self, round: Option<usize>) -> Result<()> {
        let link = self.file(files::BEST);
        let at = |e| TritError::io_at(&link, e);
        #[cfg(unix)]
        if let Some(r) = round {
            let tmp = self.file(".best.tmp");
            std::fs::remove_file(&tmp).ok();
            std::os::unix::fs::symlink(Self::round_name(r), &tmp).map_err(at)?;
            // Replaces an older link in one step.
            return std::fs::rename(&tmp, &link).map_err(at);
        }
        match std::fs::symlink_metadata(&link) {
            Ok(m) if m.is_dir() => std::fs::remove_dir_all(&link).map_err(at)?,
            Ok(_) => std::fs::remove_file(&link).map_err(at)?,
            Err(_) => {}
        }
        if let Some(r) = round {
            std::fs::create_dir_all(&link).map_err(at)?;
            std::fs::copy(self.round(r).file(files::ADAPTER), link.join(files::ADAPTER)).map_err(at)?;
        }
        Ok(())
    }
}

/// The directory of one round.
#[derive(Debug, Clone)]
pub struct RoundDir {
    path: PathBuf,
}

impl RoundDir {
    /// Where it is.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The file `name` of the round.
    pub fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    /// Whether the file `name` was written (its phase is done).
    pub fn has(&self, name: &str) -> bool {
        self.file(name).is_file()
    }

    /// Read the JSON file `name`.
    pub fn read<T: DeserializeOwned>(&self, name: &str) -> Result<T> {
        read_json(self.file(name))
    }

    /// Write the JSON file `name` atomically, creating the directory.
    pub fn write<T: Serialize>(&self, name: &str, value: &T) -> Result<()> {
        std::fs::create_dir_all(&self.path).map_err(|e| TritError::io_at(&self.path, e))?;
        write_json(self.file(name), value)
    }
}

/// The complete lines of a JSON Lines file (none if it does not exist): a
/// last line without its newline was cut short and is left out.
pub fn read_lines<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    lines(path, true)
}

/// [`read_lines`] of a file that must exist.
pub fn require_lines<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    lines(path, false)
}

fn lines<T: DeserializeOwned>(path: &Path, missing_is_empty: bool) -> Result<Vec<T>> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) if missing_is_empty && e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(TritError::io_at(path, e)),
    };
    let mut out = Vec::new();
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    while reader.read_line(&mut line).map_err(|e| TritError::io_at(path, e))? > 0 {
        if !line.ends_with('\n') {
            break;
        }
        let item = serde_json::from_str(&line).map_err(|e| TritError::format_at(path, format!("line {}: {e}", out.len() + 1)))?;
        out.push(item);
        line.clear();
    }
    Ok(out)
}

/// Write `items` as a JSON Lines file atomically.
pub fn write_lines<T: Serialize>(path: &Path, items: &[T]) -> Result<()> {
    // `write_atomic` names the path of I/O errors itself.
    write_atomic(path, |w| {
        for item in items {
            serde_json::to_writer(&mut *w, item).map_err(|e| TritError::from(e).at(path))?;
            w.write_all(b"\n")?;
        }
        Ok(())
    })
}

/// Appends lines to a JSON Lines file one at a time, each flushed, so a
/// killed process loses at most the line it was writing.
pub struct LineAppender {
    file: File,
    path: PathBuf,
}

impl LineAppender {
    /// Open `path` for appending, first cutting off a last line without its newline.
    pub fn open(path: &Path) -> Result<Self> {
        let at = |e| TritError::io_at(path, e);
        if let Ok(bytes) = std::fs::read(path) {
            let complete = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
            if complete < bytes.len() {
                OpenOptions::new().write(true).open(path).and_then(|f| f.set_len(complete as u64)).map_err(at)?;
            }
        }
        let file = OpenOptions::new().create(true).append(true).open(path).map_err(at)?;
        Ok(Self { file, path: path.to_path_buf() })
    }

    /// Start `path` afresh, dropping what it held.
    pub fn create(path: &Path) -> Result<Self> {
        let file = File::create(path).map_err(|e| TritError::io_at(path, e))?;
        Ok(Self { file, path: path.to_path_buf() })
    }

    /// Append `item` as one line.
    pub fn push<T: Serialize>(&mut self, item: &T) -> Result<()> {
        let mut line = serde_json::to_vec(item)?;
        line.push(b'\n');
        self.file.write_all(&line).and_then(|()| self.file.flush()).map_err(|e| TritError::io_at(&self.path, e))
    }
}

/// The finished rounds of a run.
pub struct Ledger {
    dir: RunDir,
    rounds: Vec<RoundRecord>,
}

impl Ledger {
    /// The ledger of the run in `dir`.
    pub fn open(dir: RunDir) -> Result<Self> {
        let rounds = read_lines(&dir.file(files::ROUNDS))?;
        Ok(Self { dir, rounds })
    }

    /// The finished rounds, in order.
    pub fn rounds(&self) -> &[RoundRecord] {
        &self.rounds
    }

    /// Number of the next round.
    pub fn next_round(&self) -> usize {
        self.rounds.len() + 1
    }

    /// The last accepted round, whose adapter is the incumbent.
    pub fn best(&self) -> Option<usize> {
        self.rounds.iter().rev().find(|r| r.accepted).map(|r| r.round)
    }

    /// Rejected rounds since the last accepted one.
    pub fn rejections_in_a_row(&self) -> usize {
        self.rounds.iter().rev().take_while(|r| !r.accepted).count()
    }

    /// Record a finished round, then point `best` at the incumbent.
    pub fn append(&mut self, record: RoundRecord) -> Result<()> {
        self.rounds.push(record);
        write_lines(&self.dir.file(files::ROUNDS), &self.rounds)?;
        self.sync_best()
    }

    /// Point `best` at the incumbent (after a crash between the two writes).
    pub fn sync_best(&self) -> Result<()> {
        self.dir.point_best(self.best())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::improve::Paired;
    use crate::testing::TempDir;

    fn record(round: usize, accepted: bool) -> RoundRecord {
        RoundRecord {
            round,
            incumbent: None,
            levels: Vec::new(),
            samples: ReplyStats::default(),
            examples: 3,
            replayed: 0,
            distilled: 0,
            train: None,
            gate: Some(Decision { accept: accepted, paired: Paired::default(), families: Vec::new(), checks: Vec::new() }),
            perplexity: None,
            anchors: None,
            confirm: None,
            accepted,
            reasons: Vec::new(),
            secs: 1.0,
        }
    }

    #[test]
    fn cut_lines_are_dropped_and_appending_resumes() {
        let dir = TempDir::new("improve-lines");
        let path = dir.file("x.jsonl");
        assert!(read_lines::<u32>(&path).unwrap().is_empty());
        let mut out = LineAppender::open(&path).unwrap();
        out.push(&1u32).unwrap();
        out.push(&22u32).unwrap();
        drop(out);
        // A process killed while writing the third line.
        std::fs::OpenOptions::new().append(true).open(&path).unwrap().write_all(b"33").unwrap();
        assert_eq!(read_lines::<u32>(&path).unwrap(), [1, 22]);
        LineAppender::open(&path).unwrap().push(&4u32).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "1\n22\n4\n");
        std::fs::write(&path, "1\nx\n").unwrap();
        let err = read_lines::<u32>(&path).unwrap_err().to_string();
        assert!(err.contains("line 2"), "{err}");
        write_lines(&path, &[5u32, 6]).unwrap();
        assert_eq!(read_lines::<u32>(&path).unwrap(), [5, 6]);
        LineAppender::create(&path).unwrap().push(&7u32).unwrap();
        assert_eq!(read_lines::<u32>(&path).unwrap(), [7]);
        assert_eq!(require_lines::<u32>(&path).unwrap(), [7]);
        let missing = dir.file("missing.jsonl");
        let err = require_lines::<u32>(&missing).unwrap_err().to_string();
        assert!(err.contains("missing.jsonl"), "{err}");
    }

    /// A full disk while appending names the file.
    #[cfg(target_os = "linux")]
    #[test]
    fn append_errors_name_the_file() {
        let err = LineAppender::create(Path::new("/dev/full")).unwrap().push(&1u32).unwrap_err().to_string();
        assert!(err.contains("/dev/full"), "{err}");
    }

    /// Floats read back from a run's files are the values written, so that
    /// a round finished from its phase files records what an uninterrupted
    /// one does.
    #[test]
    fn floats_survive_a_round_trip_through_their_files() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        for _ in 0..100_000 {
            let (x, y) = (f64::from_bits(rng.gen()), f32::from_bits(rng.gen()));
            if x.is_finite() {
                let back: f64 = serde_json::from_str(&serde_json::to_string(&x).unwrap()).unwrap();
                assert_eq!(back.to_bits(), x.to_bits(), "{x:e}");
            }
            if y.is_finite() {
                let back: f32 = serde_json::from_str(&serde_json::to_string(&y).unwrap()).unwrap();
                assert_eq!(back.to_bits(), y.to_bits(), "{y:e}");
            }
            let share: f64 = rng.gen_range(1.0..2.0);
            assert_eq!(serde_json::from_str::<f64>(&serde_json::to_string(&share).unwrap()).unwrap(), share);
        }
    }

    #[test]
    fn the_ledger_tracks_the_incumbent_and_points_best_at_it() {
        let dir = TempDir::new("improve-ledger");
        let run = RunDir::new(dir.path());
        let mut ledger = Ledger::open(run.clone()).unwrap();
        assert_eq!((ledger.next_round(), ledger.best(), ledger.rejections_in_a_row()), (1, None, 0));
        for r in 1..=3 {
            run.round(r).write(files::PLAN, &r).unwrap();
            std::fs::write(run.round(r).file(files::ADAPTER), format!("adapter {r}")).unwrap();
        }
        ledger.append(record(1, false)).unwrap();
        assert!(!run.file(files::BEST).exists());
        ledger.append(record(2, true)).unwrap();
        ledger.append(record(3, false)).unwrap();
        assert_eq!((ledger.next_round(), ledger.best(), ledger.rejections_in_a_row()), (4, Some(2), 1));
        let best = std::fs::read_to_string(run.file(files::BEST).join(files::ADAPTER)).unwrap();
        assert_eq!(best, "adapter 2");
        let reopened = Ledger::open(run.clone()).unwrap();
        assert_eq!(reopened.rounds(), ledger.rounds());
        assert_eq!(run.round(3).read::<usize>(files::PLAN).unwrap(), 3);
        assert!(run.round(3).has(files::PLAN) && !run.round(3).has(files::GATE));
        run.point_best(None).unwrap();
        assert!(!run.file(files::BEST).exists());
        reopened.sync_best().unwrap();
        assert!(run.file(files::BEST).join(files::ADAPTER).exists());
    }
}
