//! The machine's installed memory, which sizes a personal site's budget
//! (specs/0147): on a person's own machine the engine may use most of it,
//! where an enterprise site keeps the floor's fixed share beside other
//! software.

use std::io;

/// The bytes of memory installed in this machine.
pub fn installed_memory_bytes() -> io::Result<u64> {
    platform::installed_memory_bytes()
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod platform {
    use std::io;

    pub(super) fn installed_memory_bytes() -> io::Result<u64> {
        let meminfo = std::fs::read_to_string("/proc/meminfo")?;
        parse_mem_total(&meminfo).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "/proc/meminfo names no MemTotal",
            )
        })
    }

    pub(super) fn parse_mem_total(meminfo: &str) -> Option<u64> {
        let line = meminfo.lines().find(|line| line.starts_with("MemTotal:"))?;
        let mut fields = line.split_whitespace().skip(1);
        let kibibytes: u64 = fields.next()?.parse().ok()?;
        (fields.next()? == "kB").then(|| kibibytes.saturating_mul(1024))
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use std::io;

    pub(super) fn installed_memory_bytes() -> io::Result<u64> {
        let mut bytes: u64 = 0;
        let mut size = std::mem::size_of::<u64>();
        let read = unsafe {
            libc::sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&raw mut bytes).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if read != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(bytes)
    }
}

#[cfg(windows)]
mod platform {
    use std::io;
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    pub(super) fn installed_memory_bytes() -> io::Result<u64> {
        let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(status.ullTotalPhys)
    }
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    windows
)))]
mod platform {
    use std::io;

    pub(super) fn installed_memory_bytes() -> io::Result<u64> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "this system's installed memory cannot be read",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn this_machine_reports_its_memory() {
        let bytes = installed_memory_bytes().unwrap();
        assert!(bytes >= 1 << 30, "{bytes}");
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn mem_total_is_read_in_kibibytes() {
        assert_eq!(
            platform::parse_mem_total("MemTotal:        8034560 kB\nMemFree: 1 kB\n"),
            Some(8_034_560 * 1024)
        );
        assert_eq!(platform::parse_mem_total("MemFree: 1 kB\n"), None);
    }
}
