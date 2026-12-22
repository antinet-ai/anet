//! The check a worker makes on a handed model file before reading it (specs/0028 WRK-5,
//! specs/0088 NPC-3): an in-memory file that carries every seal, so its bytes can no longer change
//! from what the service verified.

use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd};

const ALL_SEALS: libc::c_int =
    libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE;

#[derive(Debug, thiserror::Error)]
pub enum SealError {
    #[error("is not a sealable in-memory file: {0}")]
    NotSealable(#[source] std::io::Error),
    #[error("is not sealed against change")]
    NotSealed,
    #[error("holds {found} bytes; the service named {expected}")]
    WrongSize { found: u64, expected: u64 },
    #[error("could not be read: {0}")]
    Unreadable(#[source] std::io::Error),
    #[error("could not be mapped: {0}")]
    NotMapped(#[source] std::io::Error),
}

pub fn check_sealed(descriptor: BorrowedFd<'_>) -> Result<(), SealError> {
    // SAFETY: F_GET_SEALS reads the seals of a descriptor this process holds open.
    let seals = unsafe { libc::fcntl(descriptor.as_raw_fd(), libc::F_GET_SEALS) };
    if seals < 0 {
        return Err(SealError::NotSealable(std::io::Error::last_os_error()));
    }
    if seals & ALL_SEALS != ALL_SEALS {
        return Err(SealError::NotSealed);
    }
    Ok(())
}

/// A sealed in-memory file mapped read-only, for as long as the model read from it lives.
pub struct SealedMapping {
    address: *mut libc::c_void,
    length: usize,
    file: OwnedFd,
}

// SAFETY: the mapping is read-only and its file sealed against change, so it may be read from any
// thread.
unsafe impl Send for SealedMapping {}
unsafe impl Sync for SealedMapping {}

impl SealedMapping {
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping is `length` readable bytes of a file sealed against change, and it
        // lives as long as `self`.
        unsafe { std::slice::from_raw_parts(self.address.cast::<u8>(), self.length) }
    }

    /// The sealed file itself, which a worker can name as `/proc/self/fd/<n>` for a runtime that
    /// reads its model by path (specs/0107 NAB-3): the name resolves to this same sealed file.
    pub fn descriptor(&self) -> BorrowedFd<'_> {
        self.file.as_fd()
    }
}

impl AsRef<[u8]> for SealedMapping {
    fn as_ref(&self) -> &[u8] {
        self.bytes()
    }
}

impl Drop for SealedMapping {
    fn drop(&mut self) {
        // SAFETY: the address and length are those mmap returned, unmapped once, here.
        unsafe { libc::munmap(self.address, self.length) };
    }
}

/// The handed file, which must be a sealed in-memory file of exactly `expected_bytes` bytes
/// (specs/0088 NPC-3), mapped read-only.
pub fn map_sealed(file: OwnedFd, expected_bytes: u64) -> Result<SealedMapping, SealError> {
    check_sealed(file.as_fd())?;
    let size = std::fs::File::from(file.try_clone().map_err(SealError::Unreadable)?)
        .metadata()
        .map_err(SealError::Unreadable)?
        .len();
    if size != expected_bytes || size == 0 {
        return Err(SealError::WrongSize {
            found: size,
            expected: expected_bytes,
        });
    }
    let length = usize::try_from(size).map_err(|_| SealError::WrongSize {
        found: size,
        expected: expected_bytes,
    })?;
    // SAFETY: a read-only private mapping of a sealed file this process holds open.
    let address = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            length,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            0,
        )
    };
    if address == libc::MAP_FAILED {
        return Err(SealError::NotMapped(std::io::Error::last_os_error()));
    }
    Ok(SealedMapping {
        address,
        length,
        file,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::fd::FromRawFd;

    fn sealed_file(bytes: &[u8]) -> OwnedFd {
        // SAFETY: memfd_create takes a NUL-terminated name and flags; the result is checked.
        let raw = unsafe { libc::memfd_create(c"sealed-test".as_ptr(), libc::MFD_ALLOW_SEALING) };
        assert!(
            raw >= 0,
            "memfd_create: {}",
            std::io::Error::last_os_error()
        );
        // SAFETY: `raw` is a descriptor this test just opened and owns.
        let file = unsafe { OwnedFd::from_raw_fd(raw) };
        std::fs::File::from(file.try_clone().unwrap())
            .write_all(bytes)
            .unwrap();
        // SAFETY: F_ADD_SEALS on a descriptor this test owns.
        let added = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, ALL_SEALS) };
        assert_eq!(added, 0, "F_ADD_SEALS: {}", std::io::Error::last_os_error());
        file
    }

    /// specs/0107 NAB-3: the mapping's descriptor names the same sealed file under /proc/self/fd.
    #[test]
    fn the_descriptor_names_the_sealed_file() {
        let mapping = map_sealed(sealed_file(b"weights"), 7).unwrap();
        let name = format!("/proc/self/fd/{}", mapping.descriptor().as_raw_fd());
        assert_eq!(std::fs::read(&name).unwrap(), b"weights");
        assert_eq!(mapping.bytes(), b"weights");
        check_sealed(mapping.descriptor()).unwrap();
    }
}
