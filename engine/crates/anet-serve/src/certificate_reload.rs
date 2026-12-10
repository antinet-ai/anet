//! The network listener's server identity and its reload (specs/0119): the
//! certificate chain and key every new handshake presents, and the check
//! that takes a replaced pair into use while the listener runs.

use anet_trust::{SecurityEvent, SecurityEventKind, SecurityLog, Sha256Digest};
use std::path::{Path, PathBuf};
use std::sync::{Arc, PoisonError, RwLock};
use std::time::{Duration, SystemTime};
use tokio_rustls::rustls::crypto::CryptoProvider;
use tokio_rustls::rustls::pki_types::pem::PemObject;
use tokio_rustls::rustls::pki_types::{CertificateDer, PrivateKeyDer};
use tokio_rustls::rustls::server::{ClientHello, ResolvesServerCert};
use tokio_rustls::rustls::sign::CertifiedKey;

const SOURCE: &str = env!("CARGO_PKG_NAME");

/// How often `anet serve` checks its certificate files (CRL-1). It is not
/// a site setting.
pub const CERTIFICATE_CHECK_INTERVAL: Duration = Duration::from_secs(60);

/// The files a running listener takes a replaced certificate and key from.
pub struct CertificateFiles {
    pub certificate_chain: PathBuf,
    pub key: PathBuf,
    pub check_every: Duration,
}

/// The identity the listener presents: rustls asks for it on every
/// handshake, so replacing it changes new connections and no open one.
#[derive(Debug)]
pub struct ServerIdentity {
    in_use: RwLock<Arc<CertifiedKey>>,
}

impl ServerIdentity {
    pub fn new(certified: CertifiedKey) -> Self {
        Self {
            in_use: RwLock::new(Arc::new(certified)),
        }
    }

    fn current(&self) -> Arc<CertifiedKey> {
        Arc::clone(&self.in_use.read().unwrap_or_else(PoisonError::into_inner))
    }

    fn replace(&self, certified: CertifiedKey) {
        *self.in_use.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(certified);
    }
}

impl ResolvesServerCert for ServerIdentity {
    fn resolve(&self, _client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        Some(self.current())
    }
}

/// A PEM certificate chain and its PEM key as a server identity, with the
/// leaf certificate's SHA-256. The key must match the leaf (NET-2).
pub fn certified_key(
    certificate_chain: &[u8],
    key: &[u8],
    provider: &CryptoProvider,
) -> Result<(CertifiedKey, Sha256Digest), String> {
    let chain: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(certificate_chain)
        .collect::<Result<_, _>>()
        .map_err(|error| format!("the certificate chain is not PEM: {error}"))?;
    let Some(leaf) = chain.first() else {
        return Err("the certificate file holds no certificate".to_string());
    };
    let leaf_digest = Sha256Digest::of_bytes(leaf);
    let key = PrivateKeyDer::from_pem_slice(key)
        .map_err(|error| format!("the key file holds no private key: {error}"))?;
    let certified = CertifiedKey::from_der(chain, key, provider).map_err(|error| {
        format!("the certificate and key do not form a server identity: {error}")
    })?;
    Ok((certified, leaf_digest))
}

/// The fuzz entry point for the certificate and key files (specs/0119): one
/// input is read as both, as a PEM file that holds a chain and a key.
#[cfg(fuzzing)]
#[doc(hidden)]
pub fn fuzz_certificate_files(data: &[u8]) {
    static PROVIDER: std::sync::LazyLock<CryptoProvider> =
        std::sync::LazyLock::new(tokio_rustls::rustls::crypto::aws_lc_rs::default_provider);
    let _ = certified_key(data, data, &PROVIDER);
}

/// What tells one file on disk from its replacement without reading it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    length: u64,
    modified: SystemTime,
    identity: FileIdentity,
}

/// The device and the inode.
#[cfg(unix)]
type FileIdentity = (u64, u64);

/// The creation time, which a file renamed into place brings with it.
#[cfg(windows)]
type FileIdentity = u64;

#[cfg(unix)]
fn file_identity(metadata: &std::fs::Metadata) -> FileIdentity {
    use std::os::unix::fs::MetadataExt;
    (metadata.dev(), metadata.ino())
}

#[cfg(windows)]
fn file_identity(metadata: &std::fs::Metadata) -> FileIdentity {
    use std::os::windows::fs::MetadataExt;
    metadata.creation_time()
}

fn file_stamp(path: &Path) -> Result<FileStamp, String> {
    let inspect = |error: std::io::Error| format!("cannot inspect {}: {error}", path.display());
    let metadata = std::fs::metadata(path).map_err(inspect)?;
    Ok(FileStamp {
        length: metadata.len(),
        modified: metadata.modified().map_err(inspect)?,
        identity: file_identity(&metadata),
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PairStamp {
    certificate_chain: FileStamp,
    key: FileStamp,
}

#[derive(PartialEq, Eq)]
struct Refusal {
    stamp: Option<PairStamp>,
    reason: String,
}

struct Watcher {
    files: CertificateFiles,
    identity: Arc<ServerIdentity>,
    provider: Arc<CryptoProvider>,
    log: Arc<SecurityLog>,
    /// The files the identity in use was last matched with. `None` until
    /// the first check, because the pair read at start may have been
    /// replaced before this watcher first looked.
    matched: Option<PairStamp>,
    /// The last refusal recorded, so files that stay bad are checked at
    /// every interval (CRL-3) and recorded once.
    recorded_refusal: Option<Refusal>,
}

impl Watcher {
    fn check(&mut self) {
        let stamp = match self.pair_stamp() {
            Ok(stamp) => stamp,
            Err(reason) => {
                return self.refuse(Refusal {
                    stamp: None,
                    reason,
                });
            }
        };
        if self.matched == Some(stamp) {
            return;
        }
        let (certified, leaf_digest) = match self.read_identity() {
            Ok(read) => read,
            Err(reason) => {
                return self.refuse(Refusal {
                    stamp: Some(stamp),
                    reason,
                });
            }
        };
        if certified.cert != self.identity.current().cert {
            // A reload the log cannot hold does not take effect, and the
            // files stay unmatched so the next check tries it again
            // (specs/0144, LCF-22).
            let recorded = self.log.record(
                SecurityEvent::new(SecurityEventKind::NetworkCertificateReloaded, SOURCE)
                    .field("certificate", leaf_digest),
            );
            if let Err(error) = recorded {
                tracing::error!(%error, "the certificate reload could not be recorded, so the certificate in use is kept");
                return;
            }
            self.identity.replace(certified);
        }
        self.matched = Some(stamp);
        self.recorded_refusal = None;
    }

    fn pair_stamp(&self) -> Result<PairStamp, String> {
        Ok(PairStamp {
            certificate_chain: file_stamp(&self.files.certificate_chain)?,
            key: file_stamp(&self.files.key)?,
        })
    }

    /// Reads the pair under the checks of the start: a private key file
    /// (NET-1) and a key that matches the leaf (NET-2).
    fn read_identity(&self) -> Result<(CertifiedKey, Sha256Digest), String> {
        let key_path = &self.files.key;
        anet_trust::store::ensure_private_path(key_path).map_err(|error| {
            format!(
                "{} must belong to this account and be readable by it alone: {error}",
                key_path.display()
            )
        })?;
        let read = |path: &Path| {
            std::fs::read(path).map_err(|error| format!("cannot read {}: {error}", path.display()))
        };
        let certificate_chain = read(&self.files.certificate_chain)?;
        let key = zeroize::Zeroizing::new(read(key_path)?);
        certified_key(&certificate_chain, &key, &self.provider)
    }

    fn refuse(&mut self, refusal: Refusal) {
        if self.recorded_refusal.as_ref() == Some(&refusal) {
            return;
        }
        self.record(
            SecurityEvent::new(SecurityEventKind::NetworkCertificateRefused, SOURCE)
                .field("reason", refusal.reason.clone()),
        );
        self.recorded_refusal = Some(refusal);
    }

    fn record(&self, event: SecurityEvent) {
        if let Err(error) = self.log.record(event) {
            tracing::error!(%error, "could not record a certificate reload");
        }
    }
}

/// Checks the files at every interval for as long as the task runs, and
/// swaps `identity` when they hold a new valid pair (CRL-1 to CRL-4).
pub fn watch_certificate_files(
    files: CertificateFiles,
    identity: Arc<ServerIdentity>,
    provider: Arc<CryptoProvider>,
    log: Arc<SecurityLog>,
) -> tokio::task::JoinHandle<()> {
    let check_every = files.check_every;
    let mut watcher = Watcher {
        files,
        identity,
        provider,
        log,
        matched: None,
        recorded_refusal: None,
    };
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(check_every).await;
            let checked = tokio::task::spawn_blocking(move || {
                watcher.check();
                watcher
            });
            watcher = match checked.await {
                Ok(watcher) => watcher,
                Err(error) => match error.try_into_panic() {
                    // The check panicked: the panic carries on into this
                    // task, where the service reports it when it stops.
                    Ok(panic) => std::panic::resume_unwind(panic),
                    // The runtime is shutting down.
                    Err(_cancelled) => return,
                },
            };
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tls");

    fn fixture(name: &str) -> Vec<u8> {
        std::fs::read(std::path::Path::new(FIXTURES).join(name)).unwrap()
    }

    /// The files are read again whenever they change, so a pair cut short
    /// or damaged at any byte must be read without a panic, and a key that
    /// does not match the leaf must be refused.
    #[test]
    fn damaged_certificate_files_are_refused_without_a_panic() {
        let provider = tokio_rustls::rustls::crypto::aws_lc_rs::default_provider();
        let chain = fixture("server.pem");
        let key = fixture("server.key");
        assert!(certified_key(&chain, &key, &provider).is_ok());
        assert!(certified_key(&chain, &fixture("other.key"), &provider).is_err());
        assert!(certified_key(&key, &chain, &provider).is_err());

        for length in 0..chain.len() {
            let _ = certified_key(&chain[..length], &key, &provider);
        }
        for length in 0..key.len() {
            let _ = certified_key(&chain, &key[..length], &provider);
        }
        for position in 0..chain.len() {
            let mut damaged = chain.clone();
            damaged[position] ^= 0x55;
            let _ = certified_key(&damaged, &key, &provider);
        }
        for position in 0..key.len() {
            let mut damaged = key.clone();
            damaged[position] ^= 0x55;
            let _ = certified_key(&chain, &damaged, &provider);
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_reload_the_log_cannot_record_does_not_take_effect() {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        let provider = Arc::new(tokio_rustls::rustls::crypto::aws_lc_rs::default_provider());
        let workspace = anet_test_support::private_temp_dir();
        let log_directory = workspace.path().join("security-log");
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&log_directory)
            .unwrap();
        let (log, _key) =
            anet_trust::SecurityLog::create(anet_trust::SecurityLogConfig::new(&log_directory))
                .unwrap();
        let files = CertificateFiles {
            certificate_chain: workspace.path().join("server.pem"),
            key: workspace.path().join("server.key"),
            check_every: CERTIFICATE_CHECK_INTERVAL,
        };
        let chain_path = files.certificate_chain.clone();
        let key_path = files.key.clone();
        let write_pair = |chain: &str, key: &str| {
            std::fs::write(&chain_path, fixture(chain)).unwrap();
            std::fs::write(&key_path, fixture(key)).unwrap();
            std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        };
        write_pair("server.pem", "server.key");
        let (started, _) =
            certified_key(&fixture("server.pem"), &fixture("server.key"), &provider).unwrap();
        let started_chain = started.cert.clone();
        let identity = Arc::new(ServerIdentity::new(started));
        let mut watcher = Watcher {
            files,
            identity: Arc::clone(&identity),
            provider,
            log,
            matched: None,
            recorded_refusal: None,
        };
        write_pair("renewed-server.pem", "renewed-server.key");
        // A directory where the key state's temporary file goes stops the
        // log's key from evolving, so every record fails.
        std::fs::create_dir(log_directory.join("key.state.tmp")).unwrap();

        watcher.check();

        assert!(identity.current().cert == started_chain);
        assert!(watcher.matched.is_none());
    }
}
