//! The start of a model file as it was read, for the process that measures
//! what the model takes (specs/0191, MSR-8).

use std::fmt;
use std::io::{self, Read};
use std::sync::{Arc, OnceLock};

/// A file up to its weights, and the size of all of it. Copies share the
/// bytes.
#[derive(Clone)]
pub struct HeaderFile(Arc<Shared>);

struct Shared {
    bytes: Vec<u8>,
    file_bytes: u64,
    digest: OnceLock<[u8; 32]>,
}

impl HeaderFile {
    pub fn new(mut bytes: Vec<u8>, file_bytes: u64) -> Self {
        bytes.shrink_to_fit();
        Self(Arc::new(Shared {
            bytes,
            file_bytes,
            digest: OnceLock::new(),
        }))
    }

    pub fn bytes(&self) -> &[u8] {
        &self.0.bytes
    }

    pub fn file_bytes(&self) -> u64 {
        self.0.file_bytes
    }

    /// The digest `compute` gives for the bytes, computed once for all
    /// copies. Every caller must use the same function.
    pub fn digest(&self, compute: impl FnOnce(&[u8]) -> [u8; 32]) -> [u8; 32] {
        *self.0.digest.get_or_init(|| compute(&self.0.bytes))
    }
}

impl PartialEq for HeaderFile {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.file_bytes == other.0.file_bytes && self.0.bytes == other.0.bytes)
    }
}

impl Eq for HeaderFile {}

impl fmt::Debug for HeaderFile {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HeaderFile")
            .field("bytes", &self.0.bytes.len())
            .field("file_bytes", &self.0.file_bytes)
            .finish()
    }
}

/// Keeps what is read through it.
pub(crate) struct KeepingReader<R> {
    reader: R,
    kept: Vec<u8>,
}

impl<R> KeepingReader<R> {
    pub(crate) fn new(reader: R) -> Self {
        Self {
            reader,
            kept: Vec::new(),
        }
    }

    pub(crate) fn take_kept(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.kept)
    }
}

impl<R: Read> Read for KeepingReader<R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let read = self.reader.read(buffer)?;
        self.kept.extend_from_slice(&buffer[..read]);
        Ok(read)
    }
}

#[cfg(test)]
mod tests {
    use crate::{TensorType, test_support};

    /// specs/0191, MSR-8: what is kept is the file up to its weights, byte
    /// for byte.
    #[test]
    fn the_header_keeps_the_file_up_to_its_weights() {
        let mut keys = Vec::new();
        test_support::key_string(&mut keys, "general.architecture", "llama");
        let file = test_support::file(
            &keys,
            1,
            &[test_support::Tensor {
                name: "token_embd.weight",
                dims: &[32, 4],
                anet_type: TensorType::F32,
            }],
        );
        let header = crate::parse(&file).unwrap();
        let [kept] = &header.files[..] else {
            panic!("one file was read");
        };
        assert_eq!(kept.bytes(), &file[..header.data_offset as usize]);
        assert_eq!(kept.file_bytes(), file.len() as u64);
        let read = crate::read_reader(file.as_slice(), file.len() as u64).unwrap();
        assert_eq!(read.files, header.files);
        assert_eq!(kept.digest(|_| [1; 32]), kept.clone().digest(|_| [2; 32]));
    }
}
