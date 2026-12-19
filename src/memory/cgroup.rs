//! Memory limit of the control group this process runs in. Containers
//! (Docker, Kubernetes, notebook services such as Kaggle) cap memory this
//! way, while `/proc/meminfo` keeps reporting the whole machine: a budget
//! taken from it alone lets a large allocation through, and the kernel then
//! kills the process instead of trit refusing with a clear message.

use std::path::Path;

use super::MemoryBudget;

/// Limits above this are "no limit" (cgroup v1 reports `i64::MAX` rounded
/// down to a page).
const UNLIMITED: u64 = 1 << 60;

/// The tightest memory limit on the way from this process's cgroup to the
/// root of its hierarchy, and what is left under it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CgroupMemory {
    /// Lowest limit, in bytes.
    pub limit: u64,
    /// Least headroom under any limit: the limit minus the memory charged to
    /// that cgroup that the kernel cannot drop. Clean file pages it can drop
    /// before killing anything, so they count as free, as in `MemAvailable`.
    pub headroom: u64,
}

impl CgroupMemory {
    /// The limits of this process: `/proc/self/cgroup` resolved under
    /// `/sys/fs/cgroup`. `None` without a limit.
    pub fn of_self() -> Option<Self> {
        let cgroups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
        Self::read(Path::new("/sys/fs/cgroup"), &cgroups)
    }

    /// The limits of the cgroups listed in `cgroups` (the text of
    /// `/proc/<pid>/cgroup`) in the hierarchies mounted under `root`: the
    /// unified (v2) one, else the v1 `memory` controller.
    pub fn read(root: &Path, cgroups: &str) -> Option<Self> {
        let unified = root.join("cgroup.controllers").is_file();
        let (mount, version) = if unified { (root.to_path_buf(), Version::V2) } else { (root.join("memory"), Version::V1) };
        let path = cgroups.lines().find_map(|line| version.path(line))?;
        // Without a cgroup namespace the path is the host's, which a container
        // does not see: its own cgroup is then mounted at the root.
        let leaf = Some(mount.join(path.trim_start_matches('/'))).filter(|d| d.is_dir()).unwrap_or_else(|| mount.clone());
        leaf.ancestors()
            .take_while(|dir| dir.starts_with(&mount))
            .filter_map(|dir| version.limit(dir))
            .reduce(|a, b| Self { limit: a.limit.min(b.limit), headroom: a.headroom.min(b.headroom) })
    }

    /// `budget` within these limits.
    pub fn cap(self, budget: MemoryBudget) -> MemoryBudget {
        MemoryBudget { total: budget.total.min(self.limit), available: budget.available.min(self.headroom) }
    }
}

/// Layout of a cgroup hierarchy.
#[derive(Clone, Copy)]
enum Version {
    /// Unified hierarchy: `memory.max`, `memory.current` and `memory.stat`.
    V2,
    /// `memory` controller: `memory.limit_in_bytes`, `memory.usage_in_bytes`
    /// and the `total_` (whole subtree) counts of `memory.stat`.
    V1,
}

impl Version {
    /// The cgroup path in one line of `/proc/<pid>/cgroup`
    /// (`id:controllers:path`), if it is in this hierarchy.
    fn path(self, line: &str) -> Option<&str> {
        let mut fields = line.splitn(3, ':');
        let (id, controllers, path) = (fields.next()?, fields.next()?, fields.next()?);
        let ours = match self {
            Self::V2 => id == "0" && controllers.is_empty(),
            Self::V1 => controllers.split(',').any(|c| c == "memory"),
        };
        ours.then_some(path)
    }

    /// The limit set on the cgroup at `dir` and the headroom under it; `None`
    /// without a limit.
    fn limit(self, dir: &Path) -> Option<CgroupMemory> {
        let (max, current, file, unwritten) = match self {
            Self::V2 => ("memory.max", "memory.current", ["active_file", "inactive_file"], ["file_dirty", "file_writeback"]),
            Self::V1 => (
                "memory.limit_in_bytes",
                "memory.usage_in_bytes",
                ["total_active_file", "total_inactive_file"],
                ["total_dirty", "total_writeback"],
            ),
        };
        let limit = number(&dir.join(max)).filter(|&l| l < UNLIMITED)?;
        let charged = number(&dir.join(current)).unwrap_or(0);
        let stats = std::fs::read_to_string(dir.join("memory.stat")).unwrap_or_default();
        let sum = |keys: [&str; 2]| keys.iter().filter_map(|key| stat(&stats, key)).sum::<u64>();
        // File pages not yet written back must be written before they can go.
        let reclaimable = sum(file).saturating_sub(sum(unwritten));
        Some(CgroupMemory { limit, headroom: limit.saturating_sub(charged.saturating_sub(reclaimable)) })
    }
}

/// The number in a cgroup file (`max`, and anything unreadable, is `None`).
fn number(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// The value of `key` in the text of a `memory.stat` file.
fn stat(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|line| line.strip_prefix(key)?.strip_prefix(' ')?.trim().parse().ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    const MIB: u64 = 1 << 20;

    /// A fake `/sys/fs/cgroup` in a fresh temporary directory.
    struct Tree(PathBuf);

    impl Tree {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("trit-cgroup-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        /// Write `files` (name, contents) into the cgroup directory `rel`.
        fn cgroup(&self, rel: &str, files: &[(&str, String)]) -> &Self {
            let dir = self.0.join(rel);
            fs::create_dir_all(&dir).unwrap();
            for (name, text) in files {
                fs::write(dir.join(name), text).unwrap();
            }
            self
        }
    }

    impl Drop for Tree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A v2 cgroup with `clean` bytes of file pages, split between the two lists.
    fn v2(max: &str, current: u64, clean: u64) -> Vec<(&'static str, String)> {
        let (inactive, active) = (clean / 2, clean - clean / 2);
        let stat =
            format!("anon 1\nfile 2\nfile_mapped 8\ninactive_anon 3\ninactive_file {inactive}\nactive_file {active}\nfile_dirty 0\n");
        vec![("memory.max", format!("{max}\n")), ("memory.current", format!("{current}\n")), ("memory.stat", stat)]
    }

    /// A v1 cgroup whose subtree holds `clean` bytes of file pages; the
    /// counts without `total_` (this cgroup alone) are ignored.
    fn v1(limit: u64, usage: u64, clean: u64) -> Vec<(&'static str, String)> {
        let (inactive, active) = (clean / 2, clean - clean / 2);
        let stat =
            format!("cache 9\ninactive_file 5\nactive_file 6\ndirty 7\ntotal_inactive_file {inactive}\ntotal_active_file {active}\n");
        vec![("memory.limit_in_bytes", format!("{limit}\n")), ("memory.usage_in_bytes", format!("{usage}\n")), ("memory.stat", stat)]
    }

    #[test]
    fn unified_hierarchy_takes_the_tightest_ancestor() {
        let t = Tree::new("v2");
        t.cgroup("", &[("cgroup.controllers", "cpu memory\n".into())])
            .cgroup("user.slice", &v2(&(4096 * MIB).to_string(), 3000 * MIB, 1000 * MIB))
            .cgroup("user.slice/job", &v2("max", 1500 * MIB, 500 * MIB));
        let got = CgroupMemory::read(&t.0, "0::/user.slice/job\n").unwrap();
        // The parent's limit binds: 4096 - (3000 - 1000) MiB left.
        assert_eq!(got, CgroupMemory { limit: 4096 * MIB, headroom: 2096 * MIB });
    }

    #[test]
    fn a_namespaced_container_sees_its_own_cgroup_at_the_root() {
        let t = Tree::new("ns");
        t.cgroup("", &[("cgroup.controllers", "memory\n".into())]).cgroup("", &v2(&(16384 * MIB).to_string(), 2048 * MIB, 0));
        let got = CgroupMemory::read(&t.0, "0::/\n").unwrap();
        assert_eq!(got, CgroupMemory { limit: 16384 * MIB, headroom: 14336 * MIB });
    }

    #[test]
    fn a_host_path_the_container_cannot_see_falls_back_to_the_mount() {
        let t = Tree::new("v1-host-path");
        t.cgroup("memory", &v1(8192 * MIB, 1024 * MIB, 512 * MIB));
        let got = CgroupMemory::read(&t.0, "5:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n").unwrap();
        assert_eq!(got, CgroupMemory { limit: 8192 * MIB, headroom: 7680 * MIB });
    }

    #[test]
    fn clean_file_pages_count_as_free_and_unwritten_ones_do_not() {
        let t = Tree::new("dirty");
        let stat = format!(
            "anon {}\nfile_mapped {}\nactive_file {}\ninactive_file {}\nfile_dirty {}\nfile_writeback {}\n",
            1000 * MIB,
            300 * MIB,
            600 * MIB,
            400 * MIB,
            100 * MIB,
            50 * MIB
        );
        let files = [("memory.max", format!("{}\n", 4096 * MIB)), ("memory.current", format!("{}\n", 2000 * MIB)), ("memory.stat", stat)];
        t.cgroup("", &[("cgroup.controllers", "memory\n".into())]).cgroup("", &files);
        // 1000 MiB of the 2000 charged are file pages, 150 MiB of them not yet written back.
        let got = CgroupMemory::read(&t.0, "0::/\n").unwrap();
        assert_eq!(got, CgroupMemory { limit: 4096 * MIB, headroom: (4096 - 2000 + 850) * MIB });
    }

    #[test]
    fn v1_controller_lists_and_unlimited_values() {
        let t = Tree::new("v1");
        t.cgroup("memory", &v1(9_223_372_036_854_771_712, 50 * MIB, 0))
            .cgroup("memory/a", &v1(9_223_372_036_854_771_712, 40 * MIB, 0))
            .cgroup("memory/a/b", &v1(2048 * MIB, 4096 * MIB, 0));
        // Usage above the limit (a racy read) leaves no headroom rather than wrapping.
        let got = CgroupMemory::read(&t.0, "7:memory,hugetlb:/a/b\n").unwrap();
        assert_eq!(got, CgroupMemory { limit: 2048 * MIB, headroom: 0 });
        // No limit anywhere on the path: nothing to report.
        assert_eq!(CgroupMemory::read(&t.0, "7:memory:/a\n"), None);
    }

    #[test]
    fn no_memory_hierarchy_or_no_matching_line_reports_nothing() {
        let t = Tree::new("none");
        assert_eq!(CgroupMemory::read(&t.0, "0::/\n"), None);
        t.cgroup("", &[("cgroup.controllers", "memory\n".into())]).cgroup("", &v2("max", 1, 0));
        assert_eq!(CgroupMemory::read(&t.0, "0::/\n"), None);
        assert_eq!(CgroupMemory::read(&t.0, "3:cpu:/x\n"), None);
    }

    #[test]
    fn cap_keeps_the_smaller_of_machine_and_cgroup() {
        let machine = MemoryBudget { total: 64 * 1024 * MIB, available: 60 * 1024 * MIB };
        let limits = CgroupMemory { limit: 30 * 1024 * MIB, headroom: 28 * 1024 * MIB };
        let capped = limits.cap(machine);
        assert_eq!((capped.total, capped.available), (30 * 1024 * MIB, 28 * 1024 * MIB));
        let small = MemoryBudget { total: 8 * 1024 * MIB, available: 2 * 1024 * MIB };
        let capped = limits.cap(small);
        assert_eq!((capped.total, capped.available), (8 * 1024 * MIB, 2 * 1024 * MIB));
    }
}
