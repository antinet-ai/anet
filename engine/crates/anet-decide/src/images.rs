//! Checks that the runtime's code runs only from the verified bundle
//! (DEC-4 and DEC-5): after the libraries, plugins and frontends are loaded,
//! every OpenVINO or TBB image in the process must be inside the bundle
//! directory, and on Linux each library the engine loaded itself must be
//! mapped from the very file that was hashed.

use crate::errors::ImageCheckError;
use std::path::Path;

/// The images whose origin is checked, by file name prefix. OpenVINO's own
/// libraries, plugins and frontends all start with `libopenvino`, and its
/// thread pool is TBB.
pub(crate) fn is_runtime_image(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with("libopenvino") || name.starts_with("libtbb"))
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
        let expected_major = libc::major(device);
        let expected_minor = libc::minor(device);
        let mapped_from_verified_file = images.iter().any(|image| {
            image.path == library.path
                && image.inode == metadata.ino()
                && image.device_major == expected_major
                && image.device_minor == expected_minor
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

/// Windows has no check yet; the module list after a load is a TODO goal
/// (specs/0005 scope).
#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
pub(crate) fn check_runtime_images(
    _directory: &Path,
    _loaded: &[LoadedLibrary<'_>],
) -> Result<(), ImageCheckError> {
    Ok(())
}
