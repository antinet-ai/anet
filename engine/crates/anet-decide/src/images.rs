//! Checks that the runtime's code runs only from the verified bundle
//! (DEC-4 and DEC-5): after the libraries, plugins and frontends are loaded,
//! every OpenVINO or TBB image in the process must be inside the bundle
//! directory, and on Linux each library the engine loaded itself must be
//! mapped from the very file that was hashed.

use crate::errors::ImageCheckError;
use std::path::Path;

/// The images whose origin is checked, by file name prefix. OpenVINO's own
/// libraries, plugins and frontends all start with `libopenvino`
/// (`openvino` on Windows), and its thread pool is TBB.
pub(crate) fn is_runtime_image(path: &Path) -> bool {
    let prefixes: [&str; 2] = if cfg!(windows) {
        ["openvino", "tbb"]
    } else {
        ["libopenvino", "libtbb"]
    };
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| prefixes.iter().any(|prefix| name.starts_with(prefix)))
}

/// A library the engine loaded itself, with the handle the store hashed it
/// through.
pub(crate) struct LoadedLibrary<'bundle> {
    pub name: &'bundle str,
    pub path: &'bundle Path,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub handle: &'bundle std::fs::File,
}

#[cfg(any(target_os = "linux", target_os = "android"))]
struct MappedImage {
    path: std::path::PathBuf,
    device_major: u32,
    device_minor: u32,
    inode: u64,
}

/// Every file-backed mapping of this process from `/proc/self/maps`, whose
/// fields are address, permissions, offset, device as `major:minor` in hex,
/// inode and path.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn mapped_images() -> Result<Vec<MappedImage>, ImageCheckError> {
    let maps =
        std::fs::read_to_string("/proc/self/maps").map_err(ImageCheckError::ImagesUnreadable)?;
    let mut images = Vec::new();
    for line in maps.lines() {
        let mut fields = line.splitn(6, ' ');
        let (
            Some(_address),
            Some(_permissions),
            Some(_offset),
            Some(device),
            Some(inode),
            Some(path),
        ) = (
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
            fields.next(),
        )
        else {
            continue;
        };
        let path = path.trim_start();
        if !path.starts_with('/') {
            continue;
        }
        let Some((major, minor)) = device.split_once(':') else {
            continue;
        };
        let parsed = (
            u32::from_str_radix(major, 16),
            u32::from_str_radix(minor, 16),
            inode.parse::<u64>(),
        );
        let (Ok(device_major), Ok(device_minor), Ok(inode)) = parsed else {
            continue;
        };
        images.push(MappedImage {
            path: std::path::PathBuf::from(path),
            device_major,
            device_minor,
            inode,
        });
    }
    Ok(images)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn check_runtime_images(
    directory: &Path,
    loaded: &[LoadedLibrary<'_>],
) -> Result<(), ImageCheckError> {
    use std::os::unix::fs::MetadataExt;

    let images = mapped_images()?;
    for image in &images {
        if is_runtime_image(&image.path) && !image.path.starts_with(directory) {
            return Err(ImageCheckError::ImageOutsideBundle {
                path: image.path.clone(),
                directory: directory.to_path_buf(),
            });
        }
    }
    for library in loaded {
        let metadata =
            library
                .handle
                .metadata()
                .map_err(|source| ImageCheckError::FileUnreadable {
                    name: library.name.to_string(),
                    source,
                })?;
        let device = metadata.dev();
        let expected_major = device_number_part(libc::major(device));
        let expected_minor = device_number_part(libc::minor(device));
        let mapped_from_verified_file = images.iter().any(|image| {
            image.path == library.path
                && image.inode == metadata.ino()
                && Some(u64::from(image.device_major)) == expected_major
                && Some(u64::from(image.device_minor)) == expected_minor
        });
        if !mapped_from_verified_file {
            return Err(ImageCheckError::LibraryNotMappedFromVerifiedFile {
                name: library.name.to_string(),
                path: library.path.to_path_buf(),
            });
        }
    }
    Ok(())
}

// `libc::major` and `libc::minor` return an unsigned number on Linux and a
// signed one on Android; a negative Android value matches no mapping.
#[cfg(target_os = "linux")]
fn device_number_part(part: libc::c_uint) -> Option<u64> {
    Some(u64::from(part))
}

#[cfg(target_os = "android")]
fn device_number_part(part: libc::c_int) -> Option<u64> {
    u64::try_from(part).ok()
}

// dyld's image list, declared here because the `libc` crate marks these
// as deprecated in favour of a further dependency; they are stable dyld API.
#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn _dyld_image_count() -> u32;
    fn _dyld_get_image_name(image_index: u32) -> *const std::ffi::c_char;
}

#[cfg(target_os = "macos")]
pub(crate) fn check_runtime_images(
    directory: &Path,
    loaded: &[LoadedLibrary<'_>],
) -> Result<(), ImageCheckError> {
    use std::ffi::CStr;

    let count = unsafe { _dyld_image_count() };
    let mut images = Vec::with_capacity(count as usize);
    for index in 0..count {
        let name = unsafe { _dyld_get_image_name(index) };
        if name.is_null() {
            continue;
        }
        let path = unsafe { CStr::from_ptr(name) }.to_str().map_err(|error| {
            ImageCheckError::ImagesUnreadable(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("image {index} has a name that is not UTF-8: {error}"),
            ))
        })?;
        images.push(std::path::PathBuf::from(path));
    }
    for path in &images {
        if is_runtime_image(path) && !path.starts_with(directory) {
            return Err(ImageCheckError::ImageOutsideBundle {
                path: path.clone(),
                directory: directory.to_path_buf(),
            });
        }
    }
    for library in loaded {
        let mapped_from_verified_file = images.iter().any(|image| image == library.path);
        if !mapped_from_verified_file {
            return Err(ImageCheckError::LibraryNotMappedFromVerifiedFile {
                name: library.name.to_string(),
                path: library.path.to_path_buf(),
            });
        }
    }
    Ok(())
}

/// Windows lists the process's modules and checks each runtime image's path
/// and each loaded library's presence by its full path. Written against the
/// documented API and not run here (specs/0005 scope).
#[cfg(windows)]
pub(crate) fn check_runtime_images(
    directory: &Path,
    loaded: &[LoadedLibrary<'_>],
) -> Result<(), ImageCheckError> {
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::ProcessStatus::{
        K32EnumProcessModules, K32GetModuleFileNameExW,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let process = unsafe { GetCurrentProcess() };
    let mut modules: Vec<HMODULE> = vec![std::ptr::null_mut(); 256];
    loop {
        let capacity_bytes = u32::try_from(modules.len() * std::mem::size_of::<HMODULE>())
            .map_err(|_| {
                ImageCheckError::ImagesUnreadable(std::io::Error::other("too many modules"))
            })?;
        let mut needed_bytes = 0u32;
        let listed = unsafe {
            K32EnumProcessModules(
                process,
                modules.as_mut_ptr(),
                capacity_bytes,
                &mut needed_bytes,
            )
        };
        if listed == 0 {
            return Err(ImageCheckError::ImagesUnreadable(
                std::io::Error::last_os_error(),
            ));
        }
        let needed = needed_bytes as usize / std::mem::size_of::<HMODULE>();
        if needed <= modules.len() {
            modules.truncate(needed);
            break;
        }
        modules.resize(needed, std::ptr::null_mut());
    }
    let mut images = Vec::with_capacity(modules.len());
    for module in modules {
        let mut buffer = vec![0u16; 32_768];
        let length = unsafe {
            K32GetModuleFileNameExW(process, module, buffer.as_mut_ptr(), buffer.len() as u32)
        };
        if length == 0 {
            return Err(ImageCheckError::ImagesUnreadable(
                std::io::Error::last_os_error(),
            ));
        }
        buffer.truncate(length as usize);
        images.push(std::path::PathBuf::from(std::ffi::OsString::from_wide(
            &buffer,
        )));
    }
    // The loader reports the plain form of a path while the bundle directory
    // is canonical, in the verbatim `\\?\` form; compare both plain.
    let plain_directory = plain_windows_path(directory);
    for path in &images {
        if is_runtime_image(path) && !plain_windows_path(path).starts_with(&plain_directory) {
            return Err(ImageCheckError::ImageOutsideBundle {
                path: path.clone(),
                directory: directory.to_path_buf(),
            });
        }
    }
    for library in loaded {
        let wide: Vec<u16> = library
            .path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let handle = unsafe { GetModuleHandleW(wide.as_ptr()) };
        if handle.is_null() {
            return Err(ImageCheckError::LibraryNotMappedFromVerifiedFile {
                name: library.name.to_string(),
                path: library.path.to_path_buf(),
            });
        }
    }
    Ok(())
}

/// `\\?\C:\x` as `C:\x` and `\\?\UNC\server\share\x` as `\\server\share\x`;
/// any other path unchanged.
#[cfg(any(windows, test))]
fn plain_windows_path(path: &Path) -> std::path::PathBuf {
    let text = path.as_os_str().to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        return std::path::PathBuf::from(format!(r"\\{rest}"));
    }
    match text.strip_prefix(r"\\?\") {
        Some(rest) if rest.as_bytes().get(1) == Some(&b':') => std::path::PathBuf::from(rest),
        _ => path.to_path_buf(),
    }
}

#[cfg(test)]
mod plain_path_tests {
    use super::plain_windows_path;
    use std::path::{Path, PathBuf};

    #[test]
    fn verbatim_paths_become_plain() {
        assert_eq!(
            plain_windows_path(Path::new(r"\\?\C:\store\bundles\x")),
            PathBuf::from(r"C:\store\bundles\x")
        );
        assert_eq!(
            plain_windows_path(Path::new(r"\\?\UNC\server\share\x")),
            PathBuf::from(r"\\server\share\x")
        );
        assert_eq!(
            plain_windows_path(Path::new(r"C:\store")),
            PathBuf::from(r"C:\store")
        );
        assert_eq!(
            plain_windows_path(Path::new(r"\\?\GLOBALROOT\Device\x")),
            PathBuf::from(r"\\?\GLOBALROOT\Device\x")
        );
    }
}

/// No other platform runs the engine (specs/0001 and specs/0004 name the
/// supported ones), so the check refuses rather than passes.
#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    windows
)))]
pub(crate) fn check_runtime_images(
    _directory: &Path,
    loaded: &[LoadedLibrary<'_>],
) -> Result<(), ImageCheckError> {
    Err(ImageCheckError::ImagesUnreadable(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        format!(
            "the engine cannot list loaded images on {} ({} libraries to check)",
            std::env::consts::OS,
            loaded.len()
        ),
    )))
}
