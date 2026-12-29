//! The process's private memory (specs/0013 SEN-14): what the process has
//! allocated for itself, without the file-backed pages of the libraries it
//! mapped, which the runtime reservation already accounts for; and its
//! resident memory (specs/0021), which counts every page in RAM, mapped
//! model weights included.

use std::io;

/// The private memory of this process.
#[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
pub fn private_memory_bytes() -> io::Result<u64> {
    private_memory_bytes_of(std::process::id())
}

/// The private memory of the process `process_id`, which the caller may
/// read: its own, or one of the same user.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn private_memory_bytes_of(process_id: u32) -> io::Result<u64> {
    let status_path = format!("/proc/{process_id}/status");
    let status = std::fs::read_to_string(&status_path)?;
    let anonymous = status
        .lines()
        .find_map(|line| line.strip_prefix("RssAnon:"))
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("{status_path} has no RssAnon line"),
            )
        })?;
    let kilobytes = anonymous
        .trim()
        .strip_suffix("kB")
        .and_then(|value| value.trim().parse::<u64>().ok())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("RssAnon is {anonymous:?}, not a count in kB"),
            )
        })?;
    Ok(kilobytes * 1024)
}

/// The physical footprint: the pages the process has dirtied, those the
/// system has compressed among them, which resident memory leaves out.
#[cfg(target_os = "macos")]
pub fn private_memory_bytes_of(process_id: u32) -> io::Result<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
    let pid = libc::c_int::try_from(process_id)
        .map_err(|_| io::Error::other("the process id does not fit a C int"))?;
    // Apple's own callers pass the struct's address cast to a pointer to
    // `rusage_info_t`, which is how the header declares the parameter.
    let status = unsafe {
        libc::proc_pid_rusage(
            pid,
            libc::RUSAGE_INFO_V4,
            usage.as_mut_ptr().cast::<libc::rusage_info_t>(),
        )
    };
    if status != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { usage.assume_init() }.ri_phys_footprint)
}

#[cfg(windows)]
pub fn private_memory_bytes() -> io::Result<u64> {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut counters = std::mem::MaybeUninit::<PROCESS_MEMORY_COUNTERS_EX>::zeroed();
    let size = u32::try_from(std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>())
        .map_err(|_| io::Error::other("the counters structure does not fit a u32"))?;
    let ok = unsafe {
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            counters.as_mut_ptr().cast::<PROCESS_MEMORY_COUNTERS>(),
            size,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    let counters = unsafe { counters.assume_init() };
    u64::try_from(counters.PrivateUsage)
        .map_err(|_| io::Error::other("the private usage does not fit a u64"))
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    windows
)))]
pub fn private_memory_bytes() -> io::Result<u64> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        format!(
            "the engine cannot read a process's private memory on {}",
            std::env::consts::OS
        ),
    ))
}

/// Every page of the process in RAM: private, shared and file-backed
/// alike (`VmRSS`, `ri_resident_size`, `WorkingSetSize`). The mapped
/// weights of a model count here and not in `private_memory_bytes`.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn resident_memory_bytes() -> io::Result<u64> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let resident = status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                "/proc/self/status has no VmRSS line",
            )
        })?;
    let kilobytes = resident
        .trim()
        .strip_suffix("kB")
        .and_then(|value| value.trim().parse::<u64>().ok())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("VmRSS is {resident:?}, not a count in kB"),
            )
        })?;
    Ok(kilobytes * 1024)
}

#[cfg(target_os = "macos")]
pub fn resident_memory_bytes() -> io::Result<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
    let pid = libc::c_int::try_from(std::process::id())
        .map_err(|_| io::Error::other("the process id does not fit a C int"))?;
    let status = unsafe {
        libc::proc_pid_rusage(
            pid,
            libc::RUSAGE_INFO_V4,
            usage.as_mut_ptr().cast::<libc::rusage_info_t>(),
        )
    };
    if status != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { usage.assume_init() }.ri_resident_size)
}

#[cfg(windows)]
pub fn resident_memory_bytes() -> io::Result<u64> {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut counters = std::mem::MaybeUninit::<PROCESS_MEMORY_COUNTERS_EX>::zeroed();
    let size = u32::try_from(std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>())
        .map_err(|_| io::Error::other("the counters structure does not fit a u32"))?;
    let ok = unsafe {
        K32GetProcessMemoryInfo(
            GetCurrentProcess(),
            counters.as_mut_ptr().cast::<PROCESS_MEMORY_COUNTERS>(),
            size,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    let counters = unsafe { counters.assume_init() };
    u64::try_from(counters.WorkingSetSize)
        .map_err(|_| io::Error::other("the working set size does not fit a u64"))
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    windows
)))]
pub fn resident_memory_bytes() -> io::Result<u64> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        format!(
            "the engine cannot read a process's resident memory on {}",
            std::env::consts::OS
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOUCHED_BYTES: usize = 64 << 20;

    /// SEN-14
    #[test]
    fn private_memory_rises_with_touched_allocations() {
        let before = private_memory_bytes().expect("Failed to read the private memory");
        assert!(before > 0, "a running process has private memory");
        let touched = vec![1u8; TOUCHED_BYTES];
        let after = private_memory_bytes().expect("Failed to read the private memory");
        let growth = after.saturating_sub(before);
        assert!(
            growth >= (TOUCHED_BYTES as u64) * 3 / 4,
            "private memory rose by {growth} bytes after touching {TOUCHED_BYTES}"
        );
        assert_eq!(
            touched.iter().map(|byte| u64::from(*byte)).sum::<u64>(),
            TOUCHED_BYTES as u64
        );
    }
}
