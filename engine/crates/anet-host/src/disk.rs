//! What a disk has free.

use std::io;
use std::path::Path;

/// The bytes this account may still write to the disk `folder` is on.
#[cfg(unix)]
pub fn free_disk_bytes(folder: &Path) -> io::Result<u64> {
    let disk = rustix::fs::statvfs(folder)?;
    Ok(disk.f_bavail.saturating_mul(disk.f_frsize))
}

#[cfg(windows)]
pub fn free_disk_bytes(folder: &Path) -> io::Result<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

    let folder: Vec<u16> = folder.as_os_str().encode_wide().chain([0]).collect();
    let mut free_bytes = 0;
    // SAFETY: `folder` ends in a zero and outlives the call, `free_bytes` is
    // written by it, and the two figures not asked for may be null.
    let answered = unsafe {
        GetDiskFreeSpaceExW(
            folder.as_ptr(),
            &raw mut free_bytes,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if answered == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(free_bytes)
}

#[cfg(test)]
mod tests {
    use super::free_disk_bytes;

    #[test]
    fn a_folder_has_room_and_a_missing_one_is_an_error() {
        let folder = std::env::temp_dir();
        assert!(free_disk_bytes(&folder).unwrap() > 0);
        assert!(free_disk_bytes(&folder.join("no such folder")).is_err());
    }
}
