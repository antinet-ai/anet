//! The steps by which a file changes place with its new version (specs/0177, CHG-23).

use cap_std::fs::{Dir, File, OpenOptions};
use std::io::{self, ErrorKind};

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub(crate) use on_unix::{finish_swap, keep_identity, move_without_replacing, swap, sync_folder};
#[cfg(windows)]
pub(crate) use on_windows::{
    finish_swap, keep_identity, move_without_replacing, swap, sync_folder,
};

/// Makes a file that is not there yet. A private one is for the engine's
/// account alone until it has the identity of the file it replaces.
pub(crate) fn create_new(folder: &Dir, name: &str, is_private: bool) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    if is_private {
        use cap_std::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    #[cfg(windows)]
    let _ = is_private;
    folder.open_with(name, &options)
}

/// Removes a file of our own, which may not have been made. The access list
/// it took over from the file it was to replace can forbid that.
pub(crate) fn remove_ours(folder: &Dir, name: &str) -> io::Result<()> {
    match folder.remove_file(name) {
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        #[cfg(target_os = "macos")]
        Err(error) if error.kind() == ErrorKind::PermissionDenied => {
            on_unix::clear_access_list(&folder.open(name)?)?;
            folder.remove_file(name)
        }
        removed => removed,
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod on_unix {
    use cap_std::fs::{Dir, File, MetadataExt};
    use rustix::fs::{RenameFlags, renameat_with};
    use std::io;

    pub(crate) fn swap(folder: &Dir, one: &str, other: &str) -> io::Result<()> {
        Ok(renameat_with(
            folder,
            one,
            folder,
            other,
            RenameFlags::EXCHANGE,
        )?)
    }

    /// The two change places in one step here, so none is left half done.
    pub(crate) fn finish_swap(_folder: &Dir, _one: &str, _other: &str) -> io::Result<()> {
        Ok(())
    }

    pub(crate) fn move_without_replacing(folder: &Dir, from: &str, to: &str) -> io::Result<()> {
        Ok(renameat_with(
            folder,
            from,
            folder,
            to,
            RenameFlags::NOREPLACE,
        )?)
    }

    pub(crate) fn sync_folder(folder: &Dir) -> io::Result<()> {
        folder.open(".")?.sync_all()
    }

    /// Gives `new` the owner, permissions, access list and attributes of
    /// `original`, or fails.
    pub(crate) fn keep_identity(original: &File, new: &File) -> io::Result<()> {
        copy_identity(original, new)?;
        let (wanted, given) = (original.metadata()?, new.metadata()?);
        if (wanted.uid(), wanted.gid(), wanted.mode()) != (given.uid(), given.gid(), given.mode()) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "its owner and permissions cannot be kept",
            ));
        }
        #[cfg(target_os = "macos")]
        if access_list(original)? != access_list(new)? {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "its access list cannot be kept",
            ));
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn copy_identity(original: &File, new: &File) -> io::Result<()> {
        use rustix::fs::{
            CopyfileFlags, Timespec, Timestamps, UTIME_NOW, copyfile_state_alloc,
            copyfile_state_free, fcopyfile, futimens,
        };
        // The copy below adds to what the new file took over from its folder.
        if access_list(new)?.is_some() {
            clear_access_list(new)?;
        }
        let flags = CopyfileFlags::STAT | CopyfileFlags::ACL | CopyfileFlags::XATTR;
        let state = copyfile_state_alloc()?;
        // SAFETY: the state was allocated above and is freed once, after its only use.
        let copied = unsafe {
            let copied = fcopyfile(original, new, state, flags);
            copyfile_state_free(state)?;
            copied
        };
        copied?;
        // The file is changed now, which programs that watch it have to see.
        let now = Timespec {
            tv_sec: 0,
            tv_nsec: UTIME_NOW,
        };
        Ok(futimens(
            new,
            &Timestamps {
                last_access: now,
                last_modification: now,
            },
        )?)
    }

    #[cfg(target_os = "macos")]
    pub(super) fn clear_access_list(file: &File) -> io::Result<()> {
        use std::ffi::{c_int, c_void};
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn acl_init(count: c_int) -> *mut c_void;
            fn acl_set_fd(fd: c_int, acl: *mut c_void) -> c_int;
            fn acl_free(object: *mut c_void) -> c_int;
        }
        // SAFETY: the list is checked, given to an open file and freed once.
        unsafe {
            let empty = acl_init(0);
            if empty.is_null() {
                return Err(io::Error::last_os_error());
            }
            let set = acl_set_fd(file.as_raw_fd(), empty);
            let failure = io::Error::last_os_error();
            acl_free(empty);
            if set != 0 {
                return Err(failure);
            }
        }
        Ok(())
    }

    /// The file's access list in words, or `None` where it has none.
    #[cfg(target_os = "macos")]
    fn access_list(file: &File) -> io::Result<Option<String>> {
        use rustix::io::Errno;
        use std::ffi::{CStr, c_char, c_int, c_void};
        use std::os::fd::AsRawFd;
        unsafe extern "C" {
            fn acl_get_fd_np(fd: c_int, kind: c_int) -> *mut c_void;
            fn acl_to_text(acl: *mut c_void, length: *mut isize) -> *mut c_char;
            fn acl_free(object: *mut c_void) -> c_int;
        }
        const ACL_TYPE_EXTENDED: c_int = 0x100;
        // SAFETY: the list and its text are checked before use and freed once.
        unsafe {
            let list = acl_get_fd_np(file.as_raw_fd(), ACL_TYPE_EXTENDED);
            if list.is_null() {
                let failure = io::Error::last_os_error();
                return match Errno::from_io_error(&failure) {
                    Some(Errno::NOENT | Errno::NOTSUP) => Ok(None),
                    _ => Err(failure),
                };
            }
            let text = acl_to_text(list, std::ptr::null_mut());
            let failure = io::Error::last_os_error();
            acl_free(list);
            if text.is_null() {
                return Err(failure);
            }
            let words = CStr::from_ptr(text).to_string_lossy().into_owned();
            acl_free(text.cast());
            Ok(Some(words))
        }
    }

    #[cfg(target_os = "linux")]
    fn copy_identity(original: &File, new: &File) -> io::Result<()> {
        use rustix::fs::{Gid, Mode, XattrFlags, fchmod, fchown, fremovexattr, fsetxattr};
        let wanted = original.metadata()?;
        if new.metadata()?.gid() != wanted.gid() {
            fchown(new, None, Some(Gid::from_raw(wanted.gid())))?;
        }
        let wanted_names = attribute_names(original)?;
        for name in attribute_names(new)? {
            if !wanted_names.contains(&name) {
                fremovexattr(new, name.as_c_str())?;
            }
        }
        for name in &wanted_names {
            let value = attribute(original, name)?;
            if attribute(new, name).ok().as_ref() != Some(&value) {
                fsetxattr(new, name.as_c_str(), &value, XattrFlags::empty())?;
            }
        }
        Ok(fchmod(new, Mode::from_raw_mode(wanted.mode()))?)
    }

    #[cfg(target_os = "linux")]
    const MAX_ATTRIBUTE_BYTES: usize = 64 * 1024;

    #[cfg(target_os = "linux")]
    fn attribute_names(file: &File) -> io::Result<Vec<std::ffi::CString>> {
        let mut names = vec![0_u8; MAX_ATTRIBUTE_BYTES];
        let length = match rustix::fs::flistxattr(file, names.as_mut_slice()) {
            Ok(length) => length,
            Err(rustix::io::Errno::NOTSUP) => 0,
            Err(error) => return Err(error.into()),
        };
        names[..length]
            .split_inclusive(|&byte| byte == 0)
            .map(|name| {
                std::ffi::CStr::from_bytes_with_nul(name)
                    .map(Into::into)
                    .map_err(io::Error::other)
            })
            .collect()
    }

    #[cfg(target_os = "linux")]
    fn attribute(file: &File, name: &std::ffi::CStr) -> io::Result<Vec<u8>> {
        let mut value = vec![0_u8; MAX_ATTRIBUTE_BYTES];
        let length = rustix::fs::fgetxattr(file, name, value.as_mut_slice())?;
        value.truncate(length);
        Ok(value)
    }
}

/// The system replaces a file in one step and keeps its access list, but
/// puts the old one under a third name, from which it is then moved.
#[cfg(windows)]
mod on_windows {
    use cap_std::fs::{Dir, File};
    use std::io::{self, ErrorKind};
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        GetFinalPathNameByHandleW, MOVEFILE_WRITE_THROUGH, MoveFileExW, ReplaceFileW,
    };

    const OUT_ENDING: &str = ".out";

    pub(crate) fn swap(folder: &Dir, one: &str, other: &str) -> io::Result<()> {
        let out = format!("{one}{OUT_ENDING}");
        let [new, old, out_path] = paths_in(folder, [one, other, &out])?;
        // SAFETY: the three paths end in a zero and live through the call.
        let replaced = unsafe {
            ReplaceFileW(
                old.as_ptr(),
                new.as_ptr(),
                out_path.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        };
        if replaced == 0 {
            let failure = io::Error::last_os_error();
            finish_swap(folder, one, other)?;
            return Err(failure);
        }
        move_without_replacing(folder, &out, one)
    }

    /// Finishes or takes back a swap that stopped between its two steps.
    pub(crate) fn finish_swap(folder: &Dir, one: &str, other: &str) -> io::Result<()> {
        let out = format!("{one}{OUT_ENDING}");
        if !is_there(folder, &out)? {
            return Ok(());
        }
        let place = if is_there(folder, other)? { one } else { other };
        move_without_replacing(folder, &out, place)
    }

    pub(crate) fn move_without_replacing(folder: &Dir, from: &str, to: &str) -> io::Result<()> {
        let [from, to] = paths_in(folder, [from, to])?;
        // SAFETY: both paths end in a zero and live through the call.
        if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_WRITE_THROUGH) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// A folder cannot be flushed here, and the moves write through.
    pub(crate) fn sync_folder(_folder: &Dir) -> io::Result<()> {
        Ok(())
    }

    /// The call that replaces the file gives the new one its access list,
    /// attributes and streams.
    pub(crate) fn keep_identity(_original: &File, _new: &File) -> io::Result<()> {
        Ok(())
    }

    fn is_there(folder: &Dir, name: &str) -> io::Result<bool> {
        match folder.symlink_metadata(name) {
            Ok(_) => Ok(true),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Whole paths by where the open folder is, ending in a zero.
    fn paths_in<const COUNT: usize>(
        folder: &Dir,
        names: [&str; COUNT],
    ) -> io::Result<[Vec<u16>; COUNT]> {
        const LONGEST_PATH: usize = 32_768;
        let mut path = vec![0_u16; LONGEST_PATH];
        // SAFETY: the handle is open and the buffer is as long as is said.
        let length = unsafe {
            GetFinalPathNameByHandleW(
                folder.as_raw_handle(),
                path.as_mut_ptr(),
                LONGEST_PATH as u32,
                0,
            )
        } as usize;
        if length == 0 || length >= LONGEST_PATH {
            return Err(io::Error::last_os_error());
        }
        path.truncate(length);
        Ok(names.map(|name| {
            let mut whole = path.clone();
            whole.push(u16::from(b'\\'));
            whole.extend(std::ffi::OsStr::new(name).encode_wide());
            whole.push(0);
            whole
        }))
    }
}
