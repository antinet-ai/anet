//! Passwords of people (ACC-6, ACC-7, ACC-9, ACC-12): the NIST SP
//! 800-63B-4 rules, the compiled-in blocklist and Argon2id at the OWASP
//! minimum, peppered with a key derived from the site key.

use crate::errors::AccessError;
use argon2::password_hash::phc::{Output, ParamsString, PasswordHash, Salt};
use argon2::{Algorithm, Argon2, Block, Params, Version};
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use std::sync::{Mutex, OnceLock, PoisonError};
use unicode_normalization::UnicodeNormalization;
use zeroize::{Zeroize, Zeroizing};

pub const MIN_PASSWORD_CHARS: usize = 15;
pub const MAX_PASSWORD_CHARS: usize = 256;
pub const ARGON2_MEMORY_KIB: u32 = 19 * 1024;
pub const ARGON2_ITERATIONS: u32 = 2;
pub const ARGON2_LANES: u32 = 1;
const SALT_BYTES: usize = 16;
const OUTPUT_BYTES: usize = 32;
const PRODUCT_WORDS: [&str; 2] = ["antinet", "anet"];

static BLOCKLIST_TEXT: &str = include_str!(concat!(env!("OUT_DIR"), "/password-blocklist.txt"));
static BLOCKLIST: OnceLock<Vec<&'static str>> = OnceLock::new();

/// One verification at a time per process, so the memory Argon2id takes
/// counts once in the engine's budget (ACC-9).
static HASHING: Mutex<()> = Mutex::new(());

/// A password as a caller gives it. It is zeroised when dropped and never
/// printed.
#[derive(Clone)]
pub struct Password(Zeroizing<String>);

impl Password {
    pub fn new(text: impl Into<String>) -> Self {
        Self(Zeroizing::new(text.into()))
    }

    /// The text, for a client that sends it to the service over the
    /// local connection (specs/0015, SRV-6).
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl PartialEq for Password {
    fn eq(&self, other: &Self) -> bool {
        self.0.as_bytes() == other.0.as_bytes()
    }
}

impl Eq for Password {}

impl std::fmt::Debug for Password {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("Password(..)")
    }
}

fn blocklist() -> &'static [&'static str] {
    BLOCKLIST.get_or_init(|| BLOCKLIST_TEXT.lines().collect())
}

/// NFC-normalises the password; the normalised form is what is counted,
/// checked and hashed.
pub(crate) fn normalise(password: &Password) -> Zeroizing<String> {
    Zeroizing::new(password.as_str().nfc().collect())
}

/// The rules of ACC-6 for a password `principal_name` is choosing.
pub(crate) fn check_rules(principal_name: &str, normalised: &str) -> Result<(), AccessError> {
    let chars = normalised.chars().count();
    if !(MIN_PASSWORD_CHARS..=MAX_PASSWORD_CHARS).contains(&chars) {
        return Err(AccessError::PasswordLength {
            chars,
            min: MIN_PASSWORD_CHARS,
            max: MAX_PASSWORD_CHARS,
        });
    }
    let lowered = Zeroizing::new(normalised.to_lowercase());
    if blocklist().binary_search(&lowered.as_str()).is_ok() {
        return Err(AccessError::PasswordBlocked {
            reason: "it is one of the most common passwords",
        });
    }
    let lowered_name = principal_name.nfc().collect::<String>().to_lowercase();
    if *lowered == lowered_name {
        return Err(AccessError::PasswordBlocked {
            reason: "it is the principal's own name",
        });
    }
    if PRODUCT_WORDS.iter().any(|word| lowered.contains(word)) {
        return Err(AccessError::PasswordBlocked {
            reason: "it contains the product's name",
        });
    }
    Ok(())
}

fn params() -> Result<Params, AccessError> {
    Params::new(
        ARGON2_MEMORY_KIB,
        ARGON2_ITERATIONS,
        ARGON2_LANES,
        Some(OUTPUT_BYTES),
    )
    .map_err(hashing_error)
}

fn hashing_error(error: impl std::fmt::Display) -> AccessError {
    AccessError::PasswordHashing(error.to_string())
}

/// The memory one hash works in, mapped from the operating system and
/// zeroised and unmapped right after. The allocator's cache would keep a
/// freed block of this size: macOS holds freed large blocks for reuse, so
/// the engine's next measurement of its own memory growth (specs/0013,
/// SEN-15) found nothing to measure after a login. Mapping it directly
/// also means no password-derived data outlives the hash.
struct MappedBlocks {
    start: *mut Block,
    count: usize,
    bytes: usize,
}

impl MappedBlocks {
    fn map(count: usize) -> Result<Self, AccessError> {
        let bytes = count
            .checked_mul(std::mem::size_of::<Block>())
            .ok_or_else(|| hashing_error("the hash's memory size overflows"))?;
        let start = map_zeroed_pages(bytes)?.cast::<Block>();
        Ok(Self {
            start,
            count,
            bytes,
        })
    }

    fn blocks(&mut self) -> &mut [Block] {
        // The mapping is page-aligned, zero-filled, `bytes` long and owned
        // by this value alone, and a `Block` is plain integers, so any
        // contents are a valid `Block`.
        unsafe { std::slice::from_raw_parts_mut(self.start, self.count) }
    }
}

impl Drop for MappedBlocks {
    fn drop(&mut self) {
        // Same mapping as above, wiped as the 64-bit words its blocks are
        // made of: a write cannot be merged with the next, so wiping byte
        // by byte costs eight times as many, inside the login's lock.
        let words = unsafe {
            std::slice::from_raw_parts_mut(
                self.start.cast::<u64>(),
                self.bytes / std::mem::size_of::<u64>(),
            )
        };
        words.zeroize();
        unmap_pages(self.start.cast::<std::ffi::c_void>(), self.bytes);
    }
}

#[cfg(unix)]
fn map_zeroed_pages(bytes: usize) -> Result<*mut std::ffi::c_void, AccessError> {
    use rustix::mm::{MapFlags, ProtFlags, mmap_anonymous};
    // An anonymous private mapping with no address hint is always sound to
    // request; the kernel hands back zero-filled pages or an error.
    unsafe {
        mmap_anonymous(
            std::ptr::null_mut(),
            bytes,
            ProtFlags::READ | ProtFlags::WRITE,
            MapFlags::PRIVATE,
        )
    }
    .map_err(|errno| hashing_error(format!("could not map {bytes} bytes for the hash: {errno}")))
}

#[cfg(unix)]
fn unmap_pages(start: *mut std::ffi::c_void, bytes: usize) {
    // The mapping was made by `map_zeroed_pages` with these bounds and is
    // used by nothing else; an unmap can only fail for a mapping that does
    // not exist, which would have failed at `map`.
    let _ = unsafe { rustix::mm::munmap(start, bytes) };
}

#[cfg(windows)]
fn map_zeroed_pages(bytes: usize) -> Result<*mut std::ffi::c_void, AccessError> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    // Committed pages come back zero-filled; a null result is the error.
    let start = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            bytes,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        )
    };
    if start.is_null() {
        return Err(hashing_error(format!(
            "could not map {bytes} bytes for the hash: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(start)
}

#[cfg(windows)]
fn unmap_pages(start: *mut std::ffi::c_void, _bytes: usize) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    // Releasing the whole reservation made by `map_zeroed_pages`; the size
    // must be zero for `MEM_RELEASE`.
    let _ = unsafe { VirtualFree(start, 0, MEM_RELEASE) };
}

#[cfg(not(any(unix, windows)))]
fn map_zeroed_pages(bytes: usize) -> Result<*mut std::ffi::c_void, AccessError> {
    Err(hashing_error(format!(
        "the engine cannot map {bytes} bytes for a hash on {}",
        std::env::consts::OS
    )))
}

#[cfg(not(any(unix, windows)))]
fn unmap_pages(_start: *mut std::ffi::c_void, _bytes: usize) {}

#[cfg(test)]
thread_local! {
    /// The hashes this thread computed, for the test that a locked login
    /// computes none.
    pub(super) static HASHES_COMPUTED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Runs Argon2id over a password in mapped memory and writes `output`.
fn compute(
    pepper: &[u8],
    algorithm: Algorithm,
    version: Version,
    params: &Params,
    normalised: &str,
    salt: &[u8],
    output: &mut [u8],
) -> Result<(), AccessError> {
    let argon2 = Argon2::new_with_secret(pepper, algorithm, version, params.clone())
        .map_err(hashing_error)?;
    let _one_at_a_time = HASHING.lock().unwrap_or_else(PoisonError::into_inner);
    #[cfg(test)]
    HASHES_COMPUTED.set(HASHES_COMPUTED.get() + 1);
    let mut memory = MappedBlocks::map(params.block_count())?;
    argon2
        .hash_password_into_with_memory(normalised.as_bytes(), salt, output, memory.blocks())
        .map_err(hashing_error)
}

/// Hashes a normalised password into a PHC string with a fresh salt.
pub(crate) fn hash(pepper: &[u8], normalised: &str) -> Result<String, AccessError> {
    let mut salt = [0u8; SALT_BYTES];
    SystemRandom::new()
        .fill(&mut salt)
        .map_err(|_| AccessError::Random)?;
    let params = params()?;
    let mut output = Zeroizing::new([0u8; OUTPUT_BYTES]);
    compute(
        pepper,
        Algorithm::Argon2id,
        Version::V0x13,
        &params,
        normalised,
        &salt,
        output.as_mut(),
    )?;
    let phc = PasswordHash {
        algorithm: Algorithm::Argon2id.ident(),
        version: Some(u32::from(Version::V0x13)),
        params: ParamsString::try_from(&params).map_err(hashing_error)?,
        salt: Some(Salt::new(&salt).map_err(hashing_error)?),
        hash: Some(Output::new(output.as_ref()).map_err(hashing_error)?),
    };
    Ok(phc.to_string())
}

/// Whether a normalised password matches a stored PHC string, computed
/// with the parameters the string carries. A string that does not parse
/// is a store fault, not a wrong password.
pub(crate) fn verify(pepper: &[u8], normalised: &str, phc: &str) -> Result<bool, AccessError> {
    let parsed = PasswordHash::new(phc)
        .map_err(|error| hashing_error(format!("stored hash is unusable: {error}")))?;
    let (Some(salt), Some(expected)) = (&parsed.salt, &parsed.hash) else {
        return Err(hashing_error("stored hash has no salt or no hash"));
    };
    let algorithm = Algorithm::try_from(parsed.algorithm.as_str()).map_err(hashing_error)?;
    let version = parsed
        .version
        .map(Version::try_from)
        .transpose()
        .map_err(hashing_error)?
        .unwrap_or_default();
    let params = Params::try_from(&parsed).map_err(hashing_error)?;
    let mut output = Zeroizing::new(vec![0u8; expected.len()]);
    compute(
        pepper,
        algorithm,
        version,
        &params,
        normalised,
        salt.as_ref(),
        output.as_mut(),
    )?;
    let computed = Output::new(output.as_ref()).map_err(hashing_error)?;
    // `Output` compares in constant time.
    Ok(computed == *expected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocklist_is_sorted_lower_case_and_large() {
        let list = blocklist();
        assert!(list.len() >= 90_000, "{} entries", list.len());
        assert!(list.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(list.iter().all(|entry| *entry == entry.to_lowercase()));
        assert!(list.binary_search(&"password").is_ok());
    }

    #[test]
    fn hash_round_trips_under_the_same_pepper_only() {
        let pepper = [7u8; 32];
        let phc = hash(&pepper, "factory floor seven lamps").unwrap();
        assert!(phc.starts_with("$argon2id$v=19$m=19456,t=2,p=1$"));
        assert!(verify(&pepper, "factory floor seven lamps", &phc).unwrap());
        assert!(!verify(&pepper, "factory floor seven lamp", &phc).unwrap());
        assert!(!verify(&[8u8; 32], "factory floor seven lamps", &phc).unwrap());
    }
}

#[cfg(test)]
mod serialisation_tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    /// ACC-9: while one verification holds the hashing lock, no other
    /// finishes.
    #[test]
    fn password_verification_is_serialised() {
        let pepper = [3u8; 32];
        let phc = hash(&pepper, "factory floor seven lamps").unwrap();
        let finished = Arc::new(AtomicUsize::new(0));
        let held = HASHING.lock().unwrap_or_else(PoisonError::into_inner);
        let workers: Vec<_> = (0..4)
            .map(|_| {
                let phc = phc.clone();
                let finished = Arc::clone(&finished);
                std::thread::spawn(move || {
                    assert!(verify(&pepper, "factory floor seven lamps", &phc).unwrap());
                    finished.fetch_add(1, Ordering::SeqCst);
                })
            })
            .collect();
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(finished.load(Ordering::SeqCst), 0);
        drop(held);
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(finished.load(Ordering::SeqCst), 4);
    }
}
