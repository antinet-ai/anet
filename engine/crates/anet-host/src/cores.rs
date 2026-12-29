//! How many cores the engine counts and how many threads it may use of them
//! (specs/0194). OpenVINO's CPU plugin runs one inference thread per
//! physical core unless told to use simultaneous multithreading, so a CPU
//! decision model is limited by the physical cores and everything else by
//! the logical ones. The counts come from the operating system and fail
//! closed: a machine that cannot say how many physical cores it has gets no
//! CPU decision model.

use crate::errors::CoreCountError;
use std::num::NonZeroU32;

/// The physical cores of every processor package, counted once each
/// however many logical processors they run.
pub fn physical_cores() -> Result<NonZeroU32, CoreCountError> {
    let cores = platform::physical_cores()?;
    NonZeroU32::new(cores).ok_or(CoreCountError::NoCores)
}

/// The logical cores this process may run on. On Linux a limit on processor
/// time counts too, rounded down to whole cores and never below one.
pub fn cores_of_this_process() -> std::io::Result<NonZeroU32> {
    let cores = std::thread::available_parallelism()?;
    NonZeroU32::try_from(cores).map_err(std::io::Error::other)
}

/// The most threads the engine may use of `cores`: one fewer, so that one
/// stays free for other software, or one where there is only one (specs/0194,
/// OCS-1 and OCS-5).
pub fn most_threads_of(cores: NonZeroU32) -> NonZeroU32 {
    NonZeroU32::new(cores.get() - 1).unwrap_or(NonZeroU32::MIN)
}

/// The most threads a CPU inference may use of the physical cores.
pub fn cpu_inference_thread_cap() -> Result<NonZeroU32, CoreCountError> {
    Ok(most_threads_of(physical_cores()?))
}

#[cfg(windows)]
mod platform {
    use crate::errors::CoreCountError;
    use std::io;
    use windows_sys::Win32::Foundation::{ERROR_INSUFFICIENT_BUFFER, GetLastError};
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationProcessorCore,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };

    /// One `RelationProcessorCore` record per physical core, across every
    /// processor group.
    pub(super) fn physical_cores() -> Result<u32, CoreCountError> {
        let mut length = 0u32;
        let probed = unsafe {
            GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                std::ptr::null_mut(),
                &mut length,
            )
        };
        if probed != 0 || unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER {
            return Err(CoreCountError::Unreadable(io::Error::last_os_error()));
        }
        // u64 elements keep the records aligned for the reads below.
        let mut buffer = vec![0u64; (length as usize).div_ceil(8)];
        if unsafe {
            GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                buffer.as_mut_ptr().cast(),
                &mut length,
            )
        } == 0
        {
            return Err(CoreCountError::Unreadable(io::Error::last_os_error()));
        }
        let bytes = buffer.as_ptr().cast::<u8>();
        let mut offset = 0usize;
        let mut cores = 0u32;
        while offset < length as usize {
            // SAFETY: the system wrote `length` bytes of variable-size
            // records, each starting with its relationship and size.
            let record = unsafe {
                &*bytes
                    .add(offset)
                    .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>()
            };
            if record.Size == 0 {
                return Err(CoreCountError::Unreadable(io::Error::other(
                    "a processor record of size zero",
                )));
            }
            if record.Relationship == RelationProcessorCore {
                cores += 1;
            }
            offset += record.Size as usize;
        }
        Ok(cores)
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod platform {
    use crate::errors::CoreCountError;
    use std::collections::BTreeSet;
    use std::fs;

    /// The distinct (package, core) pairs of the online logical processors.
    pub(super) fn physical_cores() -> Result<u32, CoreCountError> {
        let online = fs::read_to_string("/sys/devices/system/cpu/online")
            .map_err(CoreCountError::Unreadable)?;
        let mut cores = BTreeSet::new();
        for cpu in parse_cpu_list(online.trim())? {
            let topology = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
            let read = |name: &str| -> Result<String, CoreCountError> {
                fs::read_to_string(format!("{topology}/{name}"))
                    .map(|text| text.trim().to_string())
                    .map_err(CoreCountError::Unreadable)
            };
            cores.insert((read("physical_package_id")?, read("core_id")?));
        }
        u32::try_from(cores.len()).map_err(|_| CoreCountError::NoCores)
    }

    /// The kernel's list form, such as `0-3,6,8-11`.
    pub(super) fn parse_cpu_list(list: &str) -> Result<Vec<u32>, CoreCountError> {
        let invalid = || {
            CoreCountError::Unreadable(std::io::Error::other(format!(
                "the online CPU list {list:?} is not a list of ranges"
            )))
        };
        let mut cpus = Vec::new();
        for part in list.split(',').filter(|part| !part.is_empty()) {
            match part.split_once('-') {
                Some((first, last)) => {
                    let first: u32 = first.parse().map_err(|_| invalid())?;
                    let last: u32 = last.parse().map_err(|_| invalid())?;
                    if last < first {
                        return Err(invalid());
                    }
                    cpus.extend(first..=last);
                }
                None => cpus.push(part.parse().map_err(|_| invalid())?),
            }
        }
        Ok(cpus)
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use crate::errors::CoreCountError;

    pub(super) fn physical_cores() -> Result<u32, CoreCountError> {
        let mut cores: libc::c_int = 0;
        let mut size = std::mem::size_of::<libc::c_int>();
        let read = unsafe {
            libc::sysctlbyname(
                c"hw.physicalcpu".as_ptr(),
                (&raw mut cores).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if read != 0 {
            return Err(CoreCountError::Unreadable(std::io::Error::last_os_error()));
        }
        u32::try_from(cores).map_err(|_| CoreCountError::NoCores)
    }
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    windows
)))]
mod platform {
    use crate::errors::CoreCountError;

    pub(super) fn physical_cores() -> Result<u32, CoreCountError> {
        Err(CoreCountError::Unreadable(std::io::Error::other(
            "this platform has no physical core count",
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_machine_reports_at_most_its_logical_processors() {
        let physical = physical_cores().expect("Failed to read the physical cores");
        let logical = std::thread::available_parallelism().unwrap().get();
        assert!(physical.get() as usize <= logical, "{physical} > {logical}");
    }

    /// OCS-1, OCS-5
    #[test]
    fn one_core_stays_free_wherever_there_is_more_than_one() {
        for (cores, most) in [(1, 1), (2, 1), (6, 5), (8, 7)] {
            let cores = NonZeroU32::new(cores).unwrap();
            assert_eq!(most_threads_of(cores).get(), most, "{cores} cores");
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn cpu_lists_parse_ranges_and_singles() {
        assert_eq!(
            platform::parse_cpu_list("0-3,6,8-9").unwrap(),
            vec![0, 1, 2, 3, 6, 8, 9]
        );
        assert!(platform::parse_cpu_list("3-1").is_err());
        assert!(platform::parse_cpu_list("a").is_err());
    }
}
