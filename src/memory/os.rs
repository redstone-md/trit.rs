//! Physical memory as the operating system reports it: `/proc/meminfo` on
//! Linux (within the limits of the process's cgroup), `GlobalMemoryStatusEx`
//! on Windows, `sysctl` and the Mach VM statistics on macOS. Other systems
//! report nothing.

use super::MemoryBudget;

/// Total and available RAM, within the memory limits of the process's cgroup
/// (a container's, for instance).
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn query() -> Option<MemoryBudget> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let field = |key: &str| {
        info.lines()
            .find(|l| l.starts_with(key))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .map(|kb| kb * 1024)
    };
    let machine = MemoryBudget { total: field("MemTotal:")?, available: field("MemAvailable:")? };
    Some(super::cgroup::CgroupMemory::of_self().map_or(machine, |limits| limits.cap(machine)))
}

/// Total and available RAM.
#[cfg(windows)]
pub fn query() -> Option<MemoryBudget> {
    /// `MEMORYSTATUSEX` of `<sysinfoapi.h>`.
    #[repr(C)]
    #[derive(Default)]
    #[allow(dead_code, reason = "the C layout: only the physical memory is read")]
    struct MemoryStatus {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatus) -> i32;
    }
    let mut status = MemoryStatus { length: std::mem::size_of::<MemoryStatus>() as u32, ..Default::default() };
    // SAFETY: `status` is a `MEMORYSTATUSEX` with its length set, as the call requires.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    ok.then_some(MemoryBudget { total: status.total_phys, available: status.avail_phys })
}

/// Total RAM, and what Activity Monitor does not count as used (free pages,
/// file caches and purgeable memory) as available.
#[cfg(target_os = "macos")]
pub fn query() -> Option<MemoryBudget> {
    use std::ffi::{c_char, c_int, c_void, CStr};
    use std::sync::OnceLock;

    /// `vm_statistics64` of `<mach/vm_statistics.h>`: page counts and events.
    #[repr(C)]
    #[derive(Default)]
    #[allow(dead_code, reason = "the C layout: only the pages in use are read")]
    struct VmStatistics64 {
        free: u32,
        active: u32,
        inactive: u32,
        wired: u32,
        /// Zero fills, reactivations, page-ins, page-outs, faults, copy-on-write
        /// faults, lookups, hits and purges.
        events: [u64; 9],
        purgeable: u32,
        speculative: u32,
        /// Decompressions, compressions, swap-ins and swap-outs.
        compressor_events: [u64; 4],
        compressor: u32,
        throttled: u32,
        external: u32,
        internal: u32,
        uncompressed_in_compressor: u64,
    }
    const HOST_VM_INFO64: c_int = 4;
    /// `HOST_VM_INFO64_COUNT`: the size of the statistics in `integer_t`s.
    const COUNT: u32 = (std::mem::size_of::<VmStatistics64>() / std::mem::size_of::<c_int>()) as u32;
    const _: () = assert!(COUNT == 38);
    extern "C" {
        fn sysctlbyname(name: *const c_char, old: *mut c_void, old_len: *mut usize, new: *mut c_void, new_len: usize) -> c_int;
        fn mach_host_self() -> u32;
        fn host_statistics64(host: u32, flavor: c_int, info: *mut c_int, count: *mut u32) -> c_int;
    }
    /// An integer `sysctl` value (4 or 8 bytes, little-endian).
    fn sysctl(name: &CStr) -> Option<u64> {
        let (mut value, mut len) = (0u64, std::mem::size_of::<u64>());
        // SAFETY: `value` is writable for `len` bytes; no new value is set.
        let ok = unsafe { sysctlbyname(name.as_ptr(), (&raw mut value).cast(), &mut len, std::ptr::null_mut(), 0) } == 0;
        (ok && (len == 4 || len == 8)).then_some(value)
    }

    let (total, page) = (sysctl(c"hw.memsize")?, sysctl(c"hw.pagesize")?);
    // Every call of `mach_host_self` adds a reference to the port: take one.
    static HOST: OnceLock<u32> = OnceLock::new();
    // SAFETY: no preconditions.
    let host = *HOST.get_or_init(|| unsafe { mach_host_self() });
    let (mut vm, mut count) = (VmStatistics64::default(), COUNT);
    // SAFETY: `vm` holds `count` integers, the size `HOST_VM_INFO64` writes.
    if unsafe { host_statistics64(host, HOST_VM_INFO64, (&raw mut vm).cast(), &mut count) } != 0 {
        return Some(MemoryBudget::new(total));
    }
    // Activity Monitor's memory used: app memory (anonymous pages that are
    // not purgeable), wired and compressed pages.
    let used = u64::from(vm.internal.saturating_sub(vm.purgeable)) + u64::from(vm.wired) + u64::from(vm.compressor);
    Some(MemoryBudget { total, available: total.saturating_sub(used.saturating_mul(page)) })
}

/// Nothing: this system has no supported way to tell.
#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos", windows)))]
pub fn query() -> Option<MemoryBudget> {
    None
}
