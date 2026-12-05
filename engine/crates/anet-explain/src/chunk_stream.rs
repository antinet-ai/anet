//! The model file as the runtime reads it in a chunk-verified load
//! (specs/0137, CVL-2, CVL-3): a C stream whose reads are served by a
//! `VerifiedChunkReader`, so the runtime only ever receives bytes from
//! chunks that still match the digests recorded at verification.

use anet_trust::{ChunkReadError, VerifiedChunkReader, VerifiedChunks};
use std::io::{Read, Seek, SeekFrom};
use std::os::raw::{c_char, c_int, c_void};
use std::ptr::NonNull;

type CookieRead = unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> isize;
type CookieWrite = unsafe extern "C" fn(*mut c_void, *const c_char, usize) -> isize;
type CookieSeek = unsafe extern "C" fn(*mut c_void, *mut i64, c_int) -> c_int;
type CookieClose = unsafe extern "C" fn(*mut c_void) -> c_int;

/// The C library's `cookie_io_functions_t`: four function pointers, a null
/// write making the stream read-only. glibc and musl lay it out the same,
/// with a 64-bit offset for the seek function.
#[repr(C)]
struct CookieIoFunctions {
    read: Option<CookieRead>,
    write: Option<CookieWrite>,
    seek: Option<CookieSeek>,
    close: Option<CookieClose>,
}

unsafe extern "C" {
    fn fopencookie(
        cookie: *mut c_void,
        mode: *const c_char,
        functions: CookieIoFunctions,
    ) -> *mut libc::FILE;
}

/// An open C stream over a bundle's verified chunks. The reader it serves
/// from is boxed, so the address the C library holds stays valid until the
/// stream is closed in `drop`.
pub(crate) struct ChunkStream<'chunks> {
    file: NonNull<libc::FILE>,
    reader: Box<VerifiedChunkReader<'chunks>>,
}

impl<'chunks> ChunkStream<'chunks> {
    pub(crate) fn open(chunks: &'chunks VerifiedChunks) -> std::io::Result<Self> {
        let mut reader = Box::new(chunks.reader());
        let functions = CookieIoFunctions {
            read: Some(read_chunks),
            write: None,
            seek: Some(seek_chunks),
            close: Some(close_chunks),
        };
        let cookie =
            std::ptr::from_mut::<VerifiedChunkReader<'chunks>>(&mut reader).cast::<c_void>();
        // SAFETY: the cookie points at the boxed reader, which `self` owns
        // and outlives the stream; the mode is a NUL-terminated literal.
        let file = unsafe { fopencookie(cookie, c"rb".as_ptr(), functions) };
        let file = NonNull::new(file).ok_or_else(std::io::Error::last_os_error)?;
        Ok(Self { file, reader })
    }

    /// The stream as the runtime takes it.
    pub(crate) fn as_ptr(&self) -> *mut libc::FILE {
        self.file.as_ptr()
    }

    /// The first chunk that failed while the runtime read, if any (CVL-3).
    pub(crate) fn take_failure(&mut self) -> Option<ChunkReadError> {
        self.reader.take_failure()
    }
}

impl Drop for ChunkStream<'_> {
    fn drop(&mut self) {
        // SAFETY: the stream was opened by `fopencookie` and is closed once;
        // its close function only reports success, and the reader it points
        // at is dropped after this, with `self`.
        unsafe {
            libc::fclose(self.file.as_ptr());
        }
    }
}

/// # Safety
/// `cookie` is the `VerifiedChunkReader` a `ChunkStream` boxed, and
/// `buffer` holds `size` writable bytes, as the C library guarantees.
unsafe extern "C" fn read_chunks(cookie: *mut c_void, buffer: *mut c_char, size: usize) -> isize {
    // A panic must not unwind into the C library.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: see the function's contract.
        let reader = unsafe { &mut *cookie.cast::<VerifiedChunkReader<'_>>() };
        // SAFETY: see the function's contract.
        let output = unsafe { std::slice::from_raw_parts_mut(buffer.cast::<u8>(), size) };
        match reader.read(output) {
            Ok(count) => isize::try_from(count).unwrap_or(-1),
            Err(_) => {
                set_errno(libc::EIO);
                -1
            }
        }
    }))
    .unwrap_or(-1)
}

/// # Safety
/// `cookie` is the `VerifiedChunkReader` a `ChunkStream` boxed, and
/// `offset` points at a writable 64-bit offset.
unsafe extern "C" fn seek_chunks(cookie: *mut c_void, offset: *mut i64, whence: c_int) -> c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: see the function's contract.
        let reader = unsafe { &mut *cookie.cast::<VerifiedChunkReader<'_>>() };
        // SAFETY: see the function's contract.
        let requested = unsafe { *offset };
        let target = match whence {
            libc::SEEK_SET => match u64::try_from(requested) {
                Ok(position) => SeekFrom::Start(position),
                Err(_) => return invalid_seek(),
            },
            libc::SEEK_CUR => SeekFrom::Current(requested),
            libc::SEEK_END => SeekFrom::End(requested),
            _ => return invalid_seek(),
        };
        match reader.seek(target).map(i64::try_from) {
            Ok(Ok(position)) => {
                // SAFETY: see the function's contract.
                unsafe { *offset = position };
                0
            }
            _ => invalid_seek(),
        }
    }))
    .unwrap_or(-1)
}

unsafe extern "C" fn close_chunks(_cookie: *mut c_void) -> c_int {
    0
}

fn invalid_seek() -> c_int {
    set_errno(libc::EINVAL);
    -1
}

fn set_errno(code: c_int) {
    // SAFETY: the C library gives each thread its own errno location.
    unsafe { *libc::__errno_location() = code };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{signed_store_of, test_model_path, TestStore};
    use anet_trust::VerifiedBundle;
    use std::os::unix::fs::{FileExt, PermissionsExt};

    const MIB: usize = 1024 * 1024;

    fn chunked_test_bundle() -> (TestStore, VerifiedBundle) {
        let store = signed_store_of(std::path::Path::new(&test_model_path()));
        let bundle = store
            .store
            .verified_bundle_chunked(store.digest)
            .expect("the test model verifies in chunks");
        (store, bundle)
    }

    /// Reads through the C stream exactly as the runtime does: seek, tell
    /// and fixed-size reads (`llama_file` over a `FILE *`).
    fn read_through_stdio(stream: &ChunkStream<'_>, start: i64, length: usize) -> Option<Vec<u8>> {
        let file = stream.as_ptr();
        let mut output = vec![0u8; length];
        // SAFETY: `file` is an open stream and `output` holds `length` bytes.
        unsafe {
            if libc::fseeko(file, start, libc::SEEK_SET) != 0 {
                return None;
            }
            if libc::ftello(file) != start {
                return None;
            }
            if length > 0 && libc::fread(output.as_mut_ptr().cast(), length, 1, file) != 1 {
                return None;
            }
        }
        Some(output)
    }

    #[test]
    fn the_runtime_reads_the_verified_bytes_through_the_stream() {
        let (_store, bundle) = chunked_test_bundle();
        let chunks = bundle.entry_chunks().expect("the entry is chunk-verified");
        let bytes = std::fs::read(test_model_path()).unwrap();
        let stream = ChunkStream::open(chunks).unwrap();
        // SAFETY: the stream is open.
        let end = unsafe {
            libc::fseeko(stream.as_ptr(), 0, libc::SEEK_END);
            libc::ftello(stream.as_ptr())
        };
        assert_eq!(end as usize, bytes.len());
        for (start, length) in [(0usize, 16usize), (MIB - 5, 10), (40, 2 * MIB + 9)] {
            let read = read_through_stdio(&stream, start as i64, length).unwrap();
            assert_eq!(read, bytes[start..start + length], "{start}+{length}");
        }
    }

    #[test]
    fn a_chunk_changed_after_verification_fails_the_read_and_is_named() {
        let (_store, bundle) = chunked_test_bundle();
        let stored = bundle.entry_path().to_path_buf();
        std::fs::set_permissions(&stored, std::fs::Permissions::from_mode(0o600)).unwrap();
        let writer = std::fs::OpenOptions::new()
            .write(true)
            .open(&stored)
            .unwrap();
        let mut byte = [0u8; 1];
        writer.read_at(&mut byte, (MIB + 3) as u64).ok();
        writer
            .write_all_at(&[byte[0] ^ 0xff], (MIB + 3) as u64)
            .unwrap();

        let chunks = bundle.entry_chunks().expect("the entry is chunk-verified");
        let mut stream = ChunkStream::open(chunks).unwrap();
        assert!(read_through_stdio(&stream, 0, 1024).is_some());
        assert!(read_through_stdio(&stream, MIB as i64, 1024).is_none());
        let failure = stream.take_failure().expect("the failed chunk is kept");
        assert_eq!(failure.chunk_index(), 1);
    }
}
