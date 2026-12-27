//! Writes and verifies the signed CycloneDX 1.7 bill of materials of a
//! release (specs/0006): the engine build, every crate compiled into it and
//! every signed bundle shipped with it.

mod accelerators_lock;
mod bundled_deps;
mod bundles;
mod cuda;
mod document;
mod graph;
mod licence_expression;
mod licence_texts;
mod licences;
mod rust_notices;

use anet_trust::envelope::{sign_envelope, verify_envelope};
use anet_trust::errors::{KeyError, SignError, VerifyError};
use anet_trust::{
    BundleKind, SBOM_PAYLOAD_TYPE, SignerKeyPair, SignerPublicKeys, TrustAnchor, TrustAnchors,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "usage:
  anet-sbom write --engine <engine directory> --target <triple> --release-version <version>
                  --source-commit <commit> --repository <url> --timestamp <RFC 3339>
                  --key <signing-key.json> --anchors <public-key.json> [--bundle <signed bundle directory>]...
                  [--accelerators-lock <externals.lock> --accelerators-line <npu-card-5|npu-card-4>]
                  [--cuda-toolkit <version> --cuda-driver-minimum <CUDA version>] --out <file>
  anet-sbom verify <file> --anchors <public-key.json>
  anet-sbom licences --licence <LICENSE> --engine <engine directory> [--engine-features <features>]
                  --typed <typed directory> --typed-features <features> --target <triple>
                  --rust-notices <COPYRIGHT-library.html> --out <file>";

const ENVELOPE_SUFFIX: &str = ".dsse.json";

/// The one program of `typed/` a release carries.
const TYPED_PROGRAM: &str = "anet-typed";

/// The name under which the vendor's public keys are trusted; both the
/// bundles and the SBOM are signed by the vendor.
const VENDOR_SIGNER_NAME: &str = "vendor";

#[derive(Debug, thiserror::Error)]
pub enum CliError {
    #[error("{0}\n\n{USAGE}")]
    Usage(String),
    #[error(transparent)]
    Key(#[from] KeyError),
    #[error(transparent)]
    Sign(#[from] SignError),
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error(transparent)]
    Graph(#[from] graph::GraphError),
    #[error(transparent)]
    Bundle(#[from] bundles::BundleError),
    #[error(transparent)]
    BundledDeps(#[from] bundled_deps::BundledDepsError),
    #[error(transparent)]
    AcceleratorsLock(#[from] accelerators_lock::AcceleratorsLockError),
    #[error(transparent)]
    Cuda(#[from] cuda::CudaError),
    #[error(transparent)]
    Licences(#[from] licences::LicencesError),
    #[error("Could not serialise the bill of materials: {0}")]
    Serialize(#[source] serde_json::Error),
    #[error("{path} is not a bill of materials this tool wrote: {reason}")]
    NotABom { path: PathBuf, reason: String },
    #[error("The envelope {path} does not verify: {source}")]
    EnvelopeRejected {
        path: PathBuf,
        #[source]
        source: VerifyError,
    },
    #[error("The envelope {envelope} signs a different document than {document}")]
    DocumentMismatch {
        envelope: PathBuf,
        document: PathBuf,
    },
    #[error("{commit}; then the previous document could not be put back: {restore}")]
    PairNotRestored {
        commit: Box<CliError>,
        restore: Box<CliError>,
    },
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("anet-sbom: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: &[String]) -> Result<(), CliError> {
    match arguments {
        [command, options @ ..] if command == "write" => write(&WriteOptions::parse(options)?),
        [command, file, options @ ..] if command == "verify" => {
            verify(Path::new(file), &VerifyOptions::parse(options)?)
        }
        [command, options @ ..] if command == "licences" => {
            write_licences(&LicencesOptions::parse(options)?)
        }
        _ => Err(CliError::Usage(
            "unknown command or wrong arguments".to_string(),
        )),
    }
}

struct WriteOptions {
    engine: PathBuf,
    target: String,
    release_version: String,
    source_commit: String,
    repository: String,
    timestamp: String,
    key_path: PathBuf,
    anchors_path: PathBuf,
    bundles: Vec<PathBuf>,
    accelerators: Option<(PathBuf, String)>,
    cuda: Option<cuda::CudaRelease>,
    out: PathBuf,
}

impl WriteOptions {
    fn parse(options: &[String]) -> Result<Self, CliError> {
        let mut engine = None;
        let mut target = None;
        let mut release_version = None;
        let mut source_commit = None;
        let mut repository = None;
        let mut timestamp = None;
        let mut key_path = None;
        let mut anchors_path = None;
        let mut bundles = Vec::new();
        let mut accelerators_lock = None;
        let mut accelerators_line = None;
        let mut cuda_toolkit = None;
        let mut cuda_driver_minimum = None;
        let mut out = None;
        for (flag, value) in option_pairs(options)? {
            let duplicate = || CliError::Usage(format!("{flag} was given twice"));
            match flag.as_str() {
                "--engine" => set_once(&mut engine, PathBuf::from(value), duplicate)?,
                "--target" => set_once(&mut target, value.clone(), duplicate)?,
                "--release-version" => set_once(&mut release_version, value.clone(), duplicate)?,
                "--source-commit" => set_once(&mut source_commit, value.clone(), duplicate)?,
                "--repository" => set_once(&mut repository, value.clone(), duplicate)?,
                "--timestamp" => set_once(&mut timestamp, value.clone(), duplicate)?,
                "--key" => set_once(&mut key_path, PathBuf::from(value), duplicate)?,
                "--anchors" => set_once(&mut anchors_path, PathBuf::from(value), duplicate)?,
                "--bundle" => bundles.push(PathBuf::from(value)),
                "--accelerators-lock" => {
                    set_once(&mut accelerators_lock, PathBuf::from(value), duplicate)?
                }
                "--accelerators-line" => {
                    set_once(&mut accelerators_line, value.clone(), duplicate)?
                }
                "--cuda-toolkit" => set_once(&mut cuda_toolkit, value.clone(), duplicate)?,
                "--cuda-driver-minimum" => {
                    set_once(&mut cuda_driver_minimum, value.clone(), duplicate)?
                }
                "--out" => set_once(&mut out, PathBuf::from(value), duplicate)?,
                unknown => return Err(CliError::Usage(format!("unknown option {unknown}"))),
            }
        }
        let timestamp = required(timestamp, "--timestamp")?;
        chrono::DateTime::parse_from_rfc3339(&timestamp).map_err(|error| {
            CliError::Usage(format!(
                "--timestamp {timestamp:?} is not RFC 3339: {error}"
            ))
        })?;
        let not_blank = |value: String, flag: &str| {
            if value.trim().is_empty() {
                return Err(CliError::Usage(format!("{flag} must not be blank")));
            }
            Ok(value)
        };
        Ok(Self {
            engine: required(engine, "--engine")?,
            target: not_blank(required(target, "--target")?, "--target")?,
            release_version: not_blank(
                required(release_version, "--release-version")?,
                "--release-version",
            )?,
            source_commit: not_blank(
                required(source_commit, "--source-commit")?,
                "--source-commit",
            )?,
            repository: not_blank(required(repository, "--repository")?, "--repository")?,
            timestamp,
            key_path: required(key_path, "--key")?,
            anchors_path: required(anchors_path, "--anchors")?,
            bundles,
            accelerators: match (accelerators_lock, accelerators_line) {
                (Some(lock), Some(line)) => Some((lock, not_blank(line, "--accelerators-line")?)),
                (None, None) => None,
                _ => {
                    return Err(CliError::Usage(
                        "--accelerators-lock and --accelerators-line are given together"
                            .to_string(),
                    ));
                }
            },
            cuda: match (cuda_toolkit, cuda_driver_minimum) {
                (Some(toolkit), Some(minimum)) => {
                    Some(cuda::CudaRelease::parse(&toolkit, &minimum)?)
                }
                (None, None) => None,
                _ => {
                    return Err(CliError::Usage(
                        "--cuda-toolkit and --cuda-driver-minimum are given together".to_string(),
                    ));
                }
            },
            out: required(out, "--out")?,
        })
    }
}

struct VerifyOptions {
    anchors_path: PathBuf,
}

impl VerifyOptions {
    fn parse(options: &[String]) -> Result<Self, CliError> {
        let mut anchors_path = None;
        for (flag, value) in option_pairs(options)? {
            let duplicate = || CliError::Usage(format!("{flag} was given twice"));
            match flag.as_str() {
                "--anchors" => set_once(&mut anchors_path, PathBuf::from(value), duplicate)?,
                unknown => return Err(CliError::Usage(format!("unknown option {unknown}"))),
            }
        }
        Ok(Self {
            anchors_path: anchors_path
                .ok_or_else(|| CliError::Usage("--anchors is required".to_string()))?,
        })
    }
}

fn write(options: &WriteOptions) -> Result<(), CliError> {
    let signer_json = fs::read(&options.key_path).map_err(io_error("read", &options.key_path))?;
    let signer = SignerKeyPair::from_secret_json(&signer_json)?;
    let anchors = read_anchors(&options.anchors_path)?;

    let release = document::Release {
        version: options.release_version.clone(),
        source_commit: options.source_commit.clone(),
        repository: options.repository.clone(),
        target: options.target.clone(),
        timestamp: options.timestamp.clone(),
    };
    let crates = graph::resolved_crates(&options.engine, &options.target)?;
    let mut bundle_components = Vec::with_capacity(options.bundles.len());
    for directory in &options.bundles {
        bundle_components.push(bundles::bundle_component(directory, &anchors)?);
    }
    let bundled_libraries = bundled_deps::runtime_libraries(&options.engine)?;
    let accelerator_items = match &options.accelerators {
        Some((lock, line)) => Some(accelerators_lock::shipped_items(lock, line)?),
        None => None,
    };
    let bytes = document::write_bom(
        &release,
        &crates,
        &bundle_components,
        &bundled_libraries,
        accelerator_items.as_ref(),
        options.cuda.as_ref(),
    )
    .map_err(CliError::Serialize)?;
    let envelope = sign_envelope(SBOM_PAYLOAD_TYPE, &bytes, &signer)?;

    write_signed_pair(
        &options.out,
        &bytes,
        &envelope_path(&options.out),
        &envelope,
    )
}

/// Writes the document and its envelope so the previous pair stays whole
/// until the new one is. Both go to temporary names first; the document is
/// renamed into place, then the envelope. The envelope's rename is the one
/// commit point: `verify` takes a document only when its envelope signs those
/// exact bytes, so a reader between the two renames is refused rather than
/// shown a new document as signed, and when the envelope's rename fails the
/// previous document is put back.
fn write_signed_pair(
    document: &Path,
    document_bytes: &[u8],
    envelope: &Path,
    envelope_bytes: &[u8],
) -> Result<(), CliError> {
    let document_temporary = temporary_path(document, "tmp");
    let envelope_temporary = temporary_path(envelope, "tmp");
    let previous_document = temporary_path(document, "previous");
    let written = write_synced(&document_temporary, document_bytes)
        .and_then(|()| write_synced(&envelope_temporary, envelope_bytes))
        .and_then(|()| keep_previous(document, &previous_document));
    let kept = match written {
        Ok(kept) => kept,
        Err(error) => {
            remove_left_over(&[&document_temporary, &envelope_temporary, &previous_document]);
            return Err(error);
        }
    };
    if let Err(error) =
        fs::rename(&document_temporary, document).map_err(io_error("rename into place", document))
    {
        remove_left_over(&[&document_temporary, &envelope_temporary, &previous_document]);
        return Err(error);
    }
    if let Err(commit) =
        fs::rename(&envelope_temporary, envelope).map_err(io_error("rename into place", envelope))
    {
        remove_left_over(&[&envelope_temporary]);
        let restored = match kept {
            PreviousDocument::Kept => fs::rename(&previous_document, document)
                .map_err(io_error("put back the previous document at", document)),
            PreviousDocument::NoneExisted => {
                fs::remove_file(document).map_err(io_error("remove the new document", document))
            }
        };
        return Err(match restored {
            Ok(()) => commit,
            Err(restore) => CliError::PairNotRestored {
                commit: Box::new(commit),
                restore: Box::new(restore),
            },
        });
    }
    match kept {
        PreviousDocument::Kept => fs::remove_file(&previous_document).map_err(io_error(
            "remove the previous document's copy",
            &previous_document,
        )),
        PreviousDocument::NoneExisted => Ok(()),
    }
}

enum PreviousDocument {
    Kept,
    NoneExisted,
}

/// Copies the document now in place to `copy`, so it can be put back; the
/// original stays where it is, so a reader never finds no document.
fn keep_previous(document: &Path, copy: &Path) -> Result<PreviousDocument, CliError> {
    match fs::copy(document, copy) {
        Ok(_) => Ok(PreviousDocument::Kept),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            Ok(PreviousDocument::NoneExisted)
        }
        Err(error) => Err(io_error("copy the previous document", document)(error)),
    }
}

fn write_synced(path: &Path, bytes: &[u8]) -> Result<(), CliError> {
    let mut file = fs::File::create(path).map_err(io_error("create", path))?;
    std::io::Write::write_all(&mut file, bytes).map_err(io_error("write", path))?;
    file.sync_all().map_err(io_error("flush to disk", path))
}

fn remove_left_over(paths: &[&PathBuf]) {
    for path in paths {
        // Best effort: the error being reported is the one that matters.
        let _ = fs::remove_file(path);
    }
}

fn verify(document_path: &Path, options: &VerifyOptions) -> Result<(), CliError> {
    let anchors = read_anchors(&options.anchors_path)?;
    let document = fs::read(document_path).map_err(io_error("read", document_path))?;
    let envelope_path = envelope_path(document_path);
    let envelope = fs::read(&envelope_path).map_err(io_error("read", &envelope_path))?;
    let verified = verify_envelope(&envelope, SBOM_PAYLOAD_TYPE, &anchors).map_err(|source| {
        CliError::EnvelopeRejected {
            path: envelope_path.clone(),
            source,
        }
    })?;
    if verified.payload != document {
        return Err(CliError::DocumentMismatch {
            envelope: envelope_path,
            document: document_path.to_path_buf(),
        });
    }
    let summary = document::summary(&document).map_err(|reason| CliError::NotABom {
        path: document_path.to_path_buf(),
        reason,
    })?;
    println!(
        "verified {} signed by {}: {} release {} for {}, {} components",
        summary.serial_number,
        verified.signer.name(),
        summary.name,
        summary.version,
        summary.target,
        summary.component_count
    );
    Ok(())
}

struct LicencesOptions {
    licence: PathBuf,
    engine: PathBuf,
    engine_features: Option<String>,
    typed: PathBuf,
    typed_features: String,
    target: String,
    rust_notices: PathBuf,
    out: PathBuf,
}

impl LicencesOptions {
    fn parse(options: &[String]) -> Result<Self, CliError> {
        let mut licence = None;
        let mut engine = None;
        let mut engine_features = None;
        let mut typed = None;
        let mut typed_features = None;
        let mut target = None;
        let mut rust_notices = None;
        let mut out = None;
        for (flag, value) in option_pairs(options)? {
            let duplicate = || CliError::Usage(format!("{flag} was given twice"));
            match flag.as_str() {
                "--licence" => set_once(&mut licence, PathBuf::from(value), duplicate)?,
                "--engine" => set_once(&mut engine, PathBuf::from(value), duplicate)?,
                "--engine-features" => set_once(&mut engine_features, value.clone(), duplicate)?,
                "--typed" => set_once(&mut typed, PathBuf::from(value), duplicate)?,
                "--typed-features" => set_once(&mut typed_features, value.clone(), duplicate)?,
                "--target" => set_once(&mut target, value.clone(), duplicate)?,
                "--rust-notices" => set_once(&mut rust_notices, PathBuf::from(value), duplicate)?,
                "--out" => set_once(&mut out, PathBuf::from(value), duplicate)?,
                unknown => return Err(CliError::Usage(format!("unknown option {unknown}"))),
            }
        }
        Ok(Self {
            licence: required(licence, "--licence")?,
            engine: required(engine, "--engine")?,
            engine_features,
            typed: required(typed, "--typed")?,
            typed_features: required(typed_features, "--typed-features")?,
            target: required(target, "--target")?,
            rust_notices: required(rust_notices, "--rust-notices")?,
            out: required(out, "--out")?,
        })
    }
}

fn write_licences(options: &LicencesOptions) -> Result<(), CliError> {
    let licence = fs::read(&options.licence).map_err(io_error("read", &options.licence))?;
    let notices_page = fs::read_to_string(&options.rust_notices).map_err(io_error(
        "read the toolchain's notices at",
        &options.rust_notices,
    ))?;
    let mut crates = graph::registry_crates(
        &options.engine,
        &options.target,
        graph::Programs::Released {
            features: options.engine_features.as_deref(),
        },
    )?;
    crates.extend(graph::registry_crates(
        &options.typed,
        &options.target,
        graph::Programs::Member {
            name: TYPED_PROGRAM,
            features: &options.typed_features,
        },
    )?);
    let document = licences::document(&licence, crates, &notices_page)?;
    let temporary = temporary_path(&options.out, "tmp");
    let written = write_synced(&temporary, &document).and_then(|()| {
        fs::rename(&temporary, &options.out).map_err(io_error("rename into place", &options.out))
    });
    if written.is_err() {
        remove_left_over(&[&temporary]);
    }
    written
}

fn read_anchors(path: &Path) -> Result<TrustAnchors, CliError> {
    let json = fs::read(path).map_err(io_error("read", path))?;
    let keys = SignerPublicKeys::from_json(&json)?;
    let anchor = TrustAnchor::new(
        VENDOR_SIGNER_NAME,
        keys,
        [BundleKind::Base, BundleKind::Adapter],
        anet_trust::RolePatterns::every_role(),
    )?;
    Ok(TrustAnchors::new(vec![anchor])?)
}

fn envelope_path(document: &Path) -> PathBuf {
    let mut name = document.as_os_str().to_os_string();
    name.push(ENVELOPE_SUFFIX);
    PathBuf::from(name)
}

fn temporary_path(path: &Path, purpose: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(".{purpose}-{}", std::process::id()));
    PathBuf::from(name)
}

fn required<T>(slot: Option<T>, flag: &str) -> Result<T, CliError> {
    slot.ok_or_else(|| CliError::Usage(format!("{flag} is required")))
}

fn option_pairs(options: &[String]) -> Result<Vec<(&String, &String)>, CliError> {
    let mut pairs = Vec::new();
    let mut remaining = options.iter();
    while let Some(flag) = remaining.next() {
        let value = remaining
            .next()
            .ok_or_else(|| CliError::Usage(format!("{flag} needs a value")))?;
        pairs.push((flag, value));
    }
    Ok(pairs)
}

fn set_once<T>(
    slot: &mut Option<T>,
    value: T,
    duplicate: impl FnOnce() -> CliError,
) -> Result<(), CliError> {
    if slot.is_some() {
        return Err(duplicate());
    }
    *slot = Some(value);
    Ok(())
}

pub(crate) fn io_error(
    action: &'static str,
    path: &Path,
) -> impl FnOnce(std::io::Error) -> CliError {
    let path = path.to_path_buf();
    move |source| CliError::Io {
        action,
        path,
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names_in(directory: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(directory)
            .expect("Failed to list the folder")
            .map(|entry| {
                entry
                    .expect("Failed to read an entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        names
    }

    #[test]
    fn a_pair_whose_envelope_cannot_be_committed_leaves_the_previous_document() {
        let folder = anet_test_support::private_temp_dir();
        let document = folder.path().join("sbom.cdx.json");
        let envelope = envelope_path(&document);
        fs::write(&document, b"previous document").expect("Failed to write");
        // A folder that is not empty cannot be replaced by a file, so the
        // commit point fails after the document was renamed into place.
        fs::create_dir(&envelope).expect("Failed to make a folder");
        fs::write(envelope.join("held"), b"").expect("Failed to write");

        let failed = write_signed_pair(&document, b"new document", &envelope, b"new envelope");

        assert!(matches!(failed, Err(CliError::Io { .. })), "{failed:?}");
        assert_eq!(
            fs::read(&document).expect("Failed to read"),
            b"previous document"
        );
        assert_eq!(
            names_in(folder.path()),
            vec!["sbom.cdx.json", "sbom.cdx.json.dsse.json"]
        );
    }

    #[test]
    fn a_new_pair_replaces_the_previous_one_and_leaves_nothing_else() {
        let folder = anet_test_support::private_temp_dir();
        let document = folder.path().join("sbom.cdx.json");
        let envelope = envelope_path(&document);
        write_signed_pair(&document, b"first document", &envelope, b"first envelope")
            .expect("Failed to write the first pair");
        write_signed_pair(&document, b"second document", &envelope, b"second envelope")
            .expect("Failed to write the second pair");
        assert_eq!(
            fs::read(&document).expect("Failed to read"),
            b"second document"
        );
        assert_eq!(
            fs::read(&envelope).expect("Failed to read"),
            b"second envelope"
        );
        assert_eq!(
            names_in(folder.path()),
            vec!["sbom.cdx.json", "sbom.cdx.json.dsse.json"]
        );
    }
}
