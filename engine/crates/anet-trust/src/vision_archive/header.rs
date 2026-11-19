//! One ustar header in the only form a vision archive uses: every field is
//! written one way, so a header that parses is re-encoded and must match
//! byte for byte.

use super::{
    ArchiveEntry, ArchiveKind, DIRECTORY_MODE, EXECUTABLE_MODE, LINK_MODE, PLAIN_FILE_MODE,
};

pub const BLOCK_BYTES: usize = 512;

const NAME: (usize, usize) = (0, 100);
const MODE: (usize, usize) = (100, 8);
const OWNER: (usize, usize) = (108, 8);
const GROUP: (usize, usize) = (116, 8);
const SIZE: (usize, usize) = (124, 12);
const TIME: (usize, usize) = (136, 12);
const CHECKSUM: (usize, usize) = (148, 8);
const TYPE: usize = 156;
const LINK_NAME: (usize, usize) = (157, 100);
const MAGIC: (usize, usize) = (257, 8);
const DEVICE_MAJOR: (usize, usize) = (329, 8);
const DEVICE_MINOR: (usize, usize) = (337, 8);
const PREFIX: (usize, usize) = (345, 155);

const USTAR_MAGIC: &[u8; 8] = b"ustar\x0000";
const FILE_TYPE: u8 = b'0';
const LINK_TYPE: u8 = b'2';
const DIRECTORY_TYPE: u8 = b'5';

/// ustar's size field holds eleven octal digits.
const MAX_SIZE: u64 = 0o77777777777;

pub struct Header;

impl Header {
    pub fn encode(entry: &ArchiveEntry) -> Result<[u8; BLOCK_BYTES], String> {
        let mut block = [0u8; BLOCK_BYTES];
        let (prefix, name) = split_path(&entry.path)?;
        put(&mut block, NAME, name.as_bytes());
        put(&mut block, PREFIX, prefix.as_bytes());
        put(
            &mut block,
            MODE,
            format!("{:07o}\0", entry.mode()).as_bytes(),
        );
        put(&mut block, OWNER, b"0000000\0");
        put(&mut block, GROUP, b"0000000\0");
        let size = entry.content_size();
        if size > MAX_SIZE {
            return Err(format!("{size} bytes do not fit a ustar header"));
        }
        put(&mut block, SIZE, format!("{size:011o}\0").as_bytes());
        put(&mut block, TIME, b"00000000000\0");
        put(&mut block, DEVICE_MAJOR, b"0000000\0");
        put(&mut block, DEVICE_MINOR, b"0000000\0");
        put(&mut block, MAGIC, USTAR_MAGIC);
        block[TYPE] = match &entry.kind {
            ArchiveKind::Directory => DIRECTORY_TYPE,
            ArchiveKind::File { .. } => FILE_TYPE,
            ArchiveKind::Link { target } => {
                if target.len() > LINK_NAME.1 {
                    return Err(format!(
                        "the link target is longer than {} bytes",
                        LINK_NAME.1
                    ));
                }
                put(&mut block, LINK_NAME, target.as_bytes());
                LINK_TYPE
            }
        };
        let checksum = checksum(&block);
        put(
            &mut block,
            CHECKSUM,
            format!("{checksum:06o}\0 ").as_bytes(),
        );
        Ok(block)
    }

    pub fn parse(block: &[u8; BLOCK_BYTES]) -> Result<ArchiveEntry, String> {
        if &block[MAGIC.0..MAGIC.0 + MAGIC.1] != USTAR_MAGIC {
            return Err("the header is not a POSIX ustar header".to_string());
        }
        let recorded =
            octal(field(block, CHECKSUM)).ok_or("the header's checksum field is not octal")?;
        if recorded != checksum(block) {
            return Err("the header's checksum does not match".to_string());
        }
        let name = text(field(block, NAME))?;
        let prefix = text(field(block, PREFIX))?;
        let path = if prefix.is_empty() {
            name.to_string()
        } else {
            format!("{prefix}/{name}")
        };
        let mode = octal(field(block, MODE)).ok_or("the mode is not octal")?;
        let size = octal(field(block, SIZE)).ok_or("the size is not octal")?;
        let kind = match block[TYPE] {
            DIRECTORY_TYPE => ArchiveKind::Directory,
            LINK_TYPE => ArchiveKind::Link {
                target: text(field(block, LINK_NAME))?.to_string(),
            },
            FILE_TYPE => {
                let executable = match mode as u32 {
                    EXECUTABLE_MODE => true,
                    PLAIN_FILE_MODE => false,
                    other => return Err(format!("a file's mode is {other:o}, not 755 or 644")),
                };
                ArchiveKind::File { executable, size }
            }
            other => {
                return Err(format!(
                    "the entry is of type {:?}; only directories, files and links are read",
                    other as char
                ));
            }
        };
        let expected_mode = match kind {
            ArchiveKind::Directory => DIRECTORY_MODE,
            ArchiveKind::Link { .. } => LINK_MODE,
            ArchiveKind::File { .. } => mode as u32,
        };
        if mode as u32 != expected_mode || mode > u64::from(u32::MAX) {
            return Err(format!("the mode {mode:o} is not this kind's"));
        }
        if !matches!(kind, ArchiveKind::File { .. }) && size != 0 {
            return Err("a directory or link has a size".to_string());
        }
        let entry = ArchiveEntry { path, kind };
        if Header::encode(&entry)? != *block {
            return Err(
                "the header is not in the one form a vision archive is written in".to_string(),
            );
        }
        Ok(entry)
    }
}

/// Paths up to 100 bytes go in the name; longer ones are split at the first
/// `/` that leaves at most 100 bytes for the name, and the part before it
/// must fit the 155-byte prefix.
fn split_path(path: &str) -> Result<(&str, &str), String> {
    if path.len() <= NAME.1 {
        return Ok(("", path));
    }
    for (index, byte) in path.bytes().enumerate() {
        if byte == b'/' && path.len() - index - 1 <= NAME.1 {
            let (prefix, name) = (&path[..index], &path[index + 1..]);
            if prefix.len() > PREFIX.1 || name.is_empty() {
                break;
            }
            return Ok((prefix, name));
        }
    }
    Err(format!(
        "the path is {} bytes, longer than ustar can hold",
        path.len()
    ))
}

fn put(block: &mut [u8; BLOCK_BYTES], (start, length): (usize, usize), bytes: &[u8]) {
    block[start..start + bytes.len().min(length)]
        .copy_from_slice(&bytes[..bytes.len().min(length)]);
}

fn field(block: &[u8; BLOCK_BYTES], (start, length): (usize, usize)) -> &[u8] {
    &block[start..start + length]
}

fn text(bytes: &[u8]) -> Result<&str, String> {
    let end = bytes
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).map_err(|_| "a name is not UTF-8".to_string())
}

fn octal(bytes: &[u8]) -> Option<u64> {
    let digits: &[u8] = match bytes.iter().position(|byte| *byte == 0 || *byte == b' ') {
        Some(end) => &bytes[..end],
        None => bytes,
    };
    if digits.is_empty() || !digits.iter().all(|byte| (b'0'..=b'7').contains(byte)) {
        return None;
    }
    let mut value = 0u64;
    for digit in digits {
        value = value.checked_mul(8)?.checked_add(u64::from(digit - b'0'))?;
    }
    Some(value)
}

/// The sum of the header's bytes with the checksum field read as spaces.
fn checksum(block: &[u8; BLOCK_BYTES]) -> u64 {
    block
        .iter()
        .enumerate()
        .map(|(index, byte)| {
            if (CHECKSUM.0..CHECKSUM.0 + CHECKSUM.1).contains(&index) {
                u64::from(b' ')
            } else {
                u64::from(*byte)
            }
        })
        .sum()
}
