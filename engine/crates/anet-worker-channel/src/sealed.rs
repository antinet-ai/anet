//! The check a worker makes on a handed model file before reading it (specs/0028 WRK-5,
//! specs/0088 NPC-3): an in-memory file that carries every seal, so its bytes can no longer change
//! from what the service verified.

use std::os::fd::{AsRawFd, BorrowedFd};

const ALL_SEALS: libc::c_int =
    libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE;

#[derive(Debug, thiserror::Error)]
pub enum SealError {
    #[error("is not a sealable in-memory file: {0}")]
    NotSealable(#[source] std::io::Error),
    #[error("is not sealed against change")]
    NotSealed,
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
