//! A model file verified in place, chunk by chunk (specs/0137, CVL-1 to
//! CVL-3). One pass over the stored file checks its signed size and digest
//! and records the digest of every chunk; a reader then serves the file's
//! bytes only from whole chunks whose digest still matches, so a loader gets
//! the signed bytes without a second copy of the file in memory.

use crate::digest::Sha256Digest;
use crate::errors::StoreError;
use crate::manifest::FileEntry;
use crate::store::{check_file_contents, io_error};
use aws_lc_rs::digest::{Context, SHA256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::path::Path;

/// The size of every chunk but the last, which holds the rest.
pub const VERIFIED_CHUNK_BYTES: u64 = 1 << 20;

/// The stored file, open read-only, with the digest of each of its chunks.
#[derive(Debug)]
pub struct VerifiedChunks {
    file: File,
    size: u64,
    digests: Vec<Sha256Digest>,
}

/// Why a chunk could not be served.
#[derive(Debug, thiserror::Error)]
pub enum ChunkReadError {
    #[error("chunk {index} of the verified model file has changed since it was verified")]
    Changed { index: u64 },
    #[error("chunk {index} of the verified model file could not be read: {source}")]
    Unreadable {
        index: u64,
        #[source]
        source: std::io::Error,
    },
    #[error("chunk {index} is past the end of the verified model file")]
    OutOfRange { index: u64 },
}

impl ChunkReadError {
    /// The index of the chunk that failed.
    pub fn chunk_index(&self) -> u64 {
        match self {
            Self::Changed { index }
            | Self::Unreadable { index, .. }
            | Self::OutOfRange { index } => *index,
        }
    }
}

impl VerifiedChunks {
    /// Reads `file` once, checking it against its signed entry and
    /// recording the digest of every chunk. One byte past the signed size is
    /// asked for, so a file that grew is caught without reading all of it.
    pub(crate) fn verify(
        path: &Path,
        file: File,
        expected: &FileEntry,
    ) -> Result<Self, StoreError> {
        let chunk_bytes = VERIFIED_CHUNK_BYTES as usize;
        let mut whole_file = Context::new(&SHA256);
        let mut digests = Vec::with_capacity(chunk_count(expected.size) as usize);
        let mut buffer = vec![0u8; chunk_bytes];
        let mut offset = 0u64;
        let byte_limit = expected.size + 1;
        while offset < byte_limit {
            let wanted = (byte_limit - offset).min(VERIFIED_CHUNK_BYTES) as usize;
            let read =
                read_up_to(&file, &mut buffer[..wanted], offset).map_err(io_error("read", path))?;
            if read == 0 {
                break;
            }
            let chunk = &buffer[..read];
            whole_file.update(chunk);
            // The byte read past the signed size belongs to no chunk; the
            // size check below refuses the file for it.
            let in_signed_size = (expected.size.saturating_sub(offset)).min(read as u64) as usize;
            if in_signed_size > 0 {
                digests.push(Sha256Digest::of_bytes(&chunk[..in_signed_size]));
            }
            offset += read as u64;
            if read < wanted {
                break;
            }
        }
        check_file_contents(
            expected,
            Sha256Digest::from_aws_lc(whole_file.finish()),
            offset,
        )?;
        Ok(Self {
            file,
            size: expected.size,
            digests,
        })
    }

    /// The stored file, open read-only.
    pub(crate) fn file(&self) -> &File {
        &self.file
    }

    /// The verified size of the file in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    pub fn chunk_count(&self) -> u64 {
        self.digests.len() as u64
    }

    /// The bytes this form holds besides the stored file: one chunk's
    /// buffer and the digest list, for a file of `file_bytes` bytes.
    pub fn memory_bytes_for(file_bytes: u64) -> u64 {
        let digest_bytes = std::mem::size_of::<Sha256Digest>() as u64;
        VERIFIED_CHUNK_BYTES + chunk_count(file_bytes) * digest_bytes
    }

    /// Reads chunk `index` whole into `buffer` and returns only if its
    /// digest is the one recorded at verification.
    pub fn read_chunk(&self, index: u64, buffer: &mut Vec<u8>) -> Result<(), ChunkReadError> {
        let expected = self
            .digests
            .get(index as usize)
            .ok_or(ChunkReadError::OutOfRange { index })?;
        let start = index * VERIFIED_CHUNK_BYTES;
        let length = (self.size - start).min(VERIFIED_CHUNK_BYTES) as usize;
        buffer.resize(length, 0);
        self.file
            .read_exact_at(buffer, start)
            .map_err(|source| match source.kind() {
                std::io::ErrorKind::UnexpectedEof => ChunkReadError::Changed { index },
                _ => ChunkReadError::Unreadable { index, source },
            })?;
        if Sha256Digest::of_bytes(buffer) != *expected {
            return Err(ChunkReadError::Changed { index });
        }
        Ok(())
    }

    /// A reader over the verified bytes from the start of the file.
    pub fn reader(&self) -> VerifiedChunkReader<'_> {
        VerifiedChunkReader {
            chunks: self,
            position: 0,
            current: None,
            buffer: Vec::new(),
            failure: None,
        }
    }
}

fn chunk_count(file_bytes: u64) -> u64 {
    file_bytes.div_ceil(VERIFIED_CHUNK_BYTES)
}

/// Fills `buffer` from `offset` until it is full or the file ends.
fn read_up_to(file: &File, buffer: &mut [u8], offset: u64) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < buffer.len() {
        match file.read_at(&mut buffer[filled..], offset + filled as u64) {
            Ok(0) => break,
            Ok(count) => filled += count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(filled)
}

/// Reads and seeks over the verified bytes, serving every read from a whole
/// chunk that was checked against its digest (CVL-2). The first chunk that
/// fails is kept, so a caller that only sees an I/O error can learn which.
#[derive(Debug)]
pub struct VerifiedChunkReader<'chunks> {
    chunks: &'chunks VerifiedChunks,
    position: u64,
    current: Option<u64>,
    buffer: Vec<u8>,
    failure: Option<ChunkReadError>,
}

impl VerifiedChunkReader<'_> {
    /// The first chunk that could not be served, if any.
    pub fn take_failure(&mut self) -> Option<ChunkReadError> {
        self.failure.take()
    }

    pub fn position(&self) -> u64 {
        self.position
    }

    pub fn size(&self) -> u64 {
        self.chunks.size
    }
}

impl Read for VerifiedChunkReader<'_> {
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        if output.is_empty() || self.position >= self.chunks.size {
            return Ok(0);
        }
        let index = self.position / VERIFIED_CHUNK_BYTES;
        if self.current != Some(index) {
            self.current = None;
            if let Err(failure) = self.chunks.read_chunk(index, &mut self.buffer) {
                let error = std::io::Error::other(failure.to_string());
                self.failure.get_or_insert(failure);
                return Err(error);
            }
            self.current = Some(index);
        }
        let within = (self.position - index * VERIFIED_CHUNK_BYTES) as usize;
        let count = output.len().min(self.buffer.len() - within);
        output[..count].copy_from_slice(&self.buffer[within..within + count]);
        self.position += count as u64;
        Ok(count)
    }
}

impl Seek for VerifiedChunkReader<'_> {
    fn seek(&mut self, target: SeekFrom) -> std::io::Result<u64> {
        let position = match target {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::Current(delta) => self.position.checked_add_signed(delta),
            SeekFrom::End(delta) => self.chunks.size.checked_add_signed(delta),
        };
        let position = position.ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "a seek before the start of the verified model file",
            )
        })?;
        self.position = position;
        Ok(position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    struct Fixture {
        _directory: tempfile::TempDir,
        path: std::path::PathBuf,
        bytes: Vec<u8>,
    }

    fn fixture(size: usize) -> Fixture {
        let directory = anet_test_support::private_temp_dir();
        let path = directory.path().join("model.gguf");
        let bytes: Vec<u8> = (0..size).map(|index| (index * 7 % 251) as u8).collect();
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&bytes)
            .unwrap();
        Fixture {
            _directory: directory,
            path,
            bytes,
        }
    }

    fn entry_for(bytes: &[u8]) -> FileEntry {
        FileEntry {
            name: "model.gguf".to_string(),
            size: bytes.len() as u64,
            sha256: Sha256Digest::of_bytes(bytes),
        }
    }

    fn verify(fixture: &Fixture) -> Result<VerifiedChunks, StoreError> {
        let file = File::open(&fixture.path).unwrap();
        VerifiedChunks::verify(&fixture.path, file, &entry_for(&fixture.bytes))
    }

    const CHUNK: usize = VERIFIED_CHUNK_BYTES as usize;

    #[test]
    fn a_file_is_recorded_as_whole_chunks_and_a_short_last_one() {
        for (size, chunks) in [
            (0, 0),
            (1, 1),
            (CHUNK, 1),
            (CHUNK + 1, 2),
            (3 * CHUNK - 5, 3),
        ] {
            let fixture = fixture(size);
            let verified = verify(&fixture).unwrap();
            assert_eq!(verified.size(), size as u64);
            assert_eq!(verified.chunk_count(), chunks, "size {size}");
            let mut all = Vec::new();
            verified.reader().read_to_end(&mut all).unwrap();
            assert_eq!(all, fixture.bytes, "size {size}");
        }
    }

    #[test]
    fn a_file_that_differs_from_its_entry_is_refused_as_before() {
        let fixture = fixture(CHUNK + 10);
        let file = File::open(&fixture.path).unwrap();
        let mut wrong_digest = entry_for(&fixture.bytes);
        wrong_digest.sha256 = Sha256Digest::of_bytes(b"other");
        assert!(matches!(
            VerifiedChunks::verify(&fixture.path, file, &wrong_digest),
            Err(StoreError::FileDigestMismatch { .. })
        ));
        let file = File::open(&fixture.path).unwrap();
        let mut too_short = entry_for(&fixture.bytes);
        too_short.size -= 1;
        assert!(matches!(
            VerifiedChunks::verify(&fixture.path, file, &too_short),
            Err(StoreError::FileSizeMismatch { .. })
        ));
    }

    #[test]
    fn reads_across_chunk_edges_return_the_files_bytes() {
        let fixture = fixture(3 * CHUNK + 123);
        let verified = verify(&fixture).unwrap();
        let mut reader = verified.reader();
        for (start, length) in [
            (0usize, 10usize),
            (CHUNK - 3, 7),
            (2 * CHUNK - 1, CHUNK + 2),
            (3 * CHUNK + 100, 23),
            (5, 3 * CHUNK),
        ] {
            reader.seek(SeekFrom::Start(start as u64)).unwrap();
            let mut read = vec![0u8; length];
            reader.read_exact(&mut read).unwrap();
            assert_eq!(
                read,
                fixture.bytes[start..start + length],
                "{start}+{length}"
            );
        }
        assert_eq!(
            reader.seek(SeekFrom::End(0)).unwrap(),
            fixture.bytes.len() as u64
        );
        let mut past_end = [0u8; 4];
        assert_eq!(reader.read(&mut past_end).unwrap(), 0);
        assert!(
            reader
                .seek(SeekFrom::Current(-(fixture.bytes.len() as i64) - 1))
                .is_err()
        );
    }

    #[test]
    fn a_byte_changed_after_verification_fails_its_chunk() {
        let fixture = fixture(3 * CHUNK);
        let verified = verify(&fixture).unwrap();
        let changed_at = 2 * CHUNK + 17;
        let writer = std::fs::OpenOptions::new()
            .write(true)
            .open(&fixture.path)
            .unwrap();
        writer
            .write_all_at(&[fixture.bytes[changed_at] ^ 0xff], changed_at as u64)
            .unwrap();

        let mut reader = verified.reader();
        let mut first_two = vec![0u8; 2 * CHUNK];
        reader.read_exact(&mut first_two).unwrap();
        assert_eq!(first_two, fixture.bytes[..2 * CHUNK]);
        let mut rest = Vec::new();
        assert!(reader.read_to_end(&mut rest).is_err());
        let failure = reader.take_failure().expect("the failed chunk is kept");
        assert!(
            matches!(failure, ChunkReadError::Changed { index: 2 }),
            "{failure:?}"
        );
        assert_eq!(failure.chunk_index(), 2);
    }

    #[test]
    fn a_file_cut_short_after_verification_fails_its_chunk() {
        let fixture = fixture(2 * CHUNK + 50);
        let verified = verify(&fixture).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&fixture.path)
            .unwrap()
            .set_len((CHUNK + 10) as u64)
            .unwrap();
        let mut chunk = Vec::new();
        assert!(matches!(
            verified.read_chunk(1, &mut chunk),
            Err(ChunkReadError::Changed { index: 1 })
        ));
        assert!(matches!(
            verified.read_chunk(9, &mut chunk),
            Err(ChunkReadError::OutOfRange { index: 9 })
        ));
    }

    /// specs/0137, CVL-9: the kernel will not release the pages of a memory
    /// file sealed against writes, so a sealed copy cannot be freed as it is
    /// read; this is why the chunk-verified form exists.
    #[test]
    fn a_write_sealed_memory_file_cannot_have_its_pages_released() {
        use rustix::fs::{
            FallocateFlags, MemfdFlags, SealFlags, fallocate, fcntl_add_seals, memfd_create,
        };
        let memory_file =
            File::from(memfd_create("sealed-probe", MemfdFlags::ALLOW_SEALING).unwrap());
        memory_file.write_all_at(&vec![7u8; 4 * 4096], 0).unwrap();
        fallocate(
            &memory_file,
            FallocateFlags::PUNCH_HOLE | FallocateFlags::KEEP_SIZE,
            0,
            4096,
        )
        .expect("an unsealed memory file releases a punched page");
        fcntl_add_seals(&memory_file, SealFlags::WRITE).unwrap();
        let refused = fallocate(
            &memory_file,
            FallocateFlags::PUNCH_HOLE | FallocateFlags::KEEP_SIZE,
            4096,
            4096,
        );
        assert_eq!(refused, Err(rustix::io::Errno::PERM));
    }

    #[test]
    fn the_forms_memory_is_one_chunk_and_the_digest_list() {
        assert_eq!(
            VerifiedChunks::memory_bytes_for(4_844_678_368),
            VERIFIED_CHUNK_BYTES + 4_621 * 32
        );
    }
}
