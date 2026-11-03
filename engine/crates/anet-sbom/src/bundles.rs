//! Signed bundles as bill-of-materials components (SBOM-6): the envelope is
//! verified, and every listed file is hashed again against the manifest, so
//! the document never describes a bundle that is not what was signed.

use anet_trust::envelope::verify_envelope;
use anet_trust::errors::{ManifestError, VerifyError};
use anet_trust::manifest::MANIFEST_PAYLOAD_TYPE;
use anet_trust::{BundleKind, ENVELOPE_FILE_NAME, Manifest, ModelRole, Sha256Digest, TrustAnchors};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum BundleError {
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("The bundle {directory} is not signed by a trusted key: {source}")]
    NotTrusted {
        directory: PathBuf,
        #[source]
        source: VerifyError,
    },
    #[error("The bundle {directory} has a manifest this tool cannot read: {source}")]
    Manifest {
        directory: PathBuf,
        #[source]
        source: ManifestError,
    },
    #[error("The bundle {directory} holds {name}, which its signed manifest does not list")]
    UnlistedFile { directory: PathBuf, name: String },
    #[error("The bundle {directory} lacks {name}, which its signed manifest lists")]
    MissingFile { directory: PathBuf, name: String },
    #[error(
        "The file {name} in bundle {directory} is {found} bytes, but its signed manifest says {expected}"
    )]
    SizeMismatch {
        directory: PathBuf,
        name: String,
        expected: u64,
        found: u64,
    },
    #[error(
        "The file {name} in bundle {directory} does not match the digest in its signed manifest"
    )]
    DigestMismatch { directory: PathBuf, name: String },
    #[error("The runtime bundle {directory} has a descriptor this tool cannot read: {reason}")]
    Descriptor { directory: PathBuf, reason: String },
}

/// A verified bundle, ready to be written as a component.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleComponent {
    pub role: ModelRole,
    pub role_name: String,
    pub kind: BundleKind,
    pub version: u64,
    pub digest: Sha256Digest,
    pub signer: String,
    pub base_bundle: Option<Sha256Digest>,
    pub openvino_version: Option<String>,
    pub files: Vec<BundleFile>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleFile {
    pub name: String,
    pub size: u64,
    pub sha256: Sha256Digest,
}

pub fn bundle_component(
    directory: &Path,
    anchors: &TrustAnchors,
) -> Result<BundleComponent, BundleError> {
    let envelope_path = directory.join(ENVELOPE_FILE_NAME);
    let envelope = std::fs::read(&envelope_path).map_err(io_error("read", &envelope_path))?;
    let verified =
        verify_envelope(&envelope, MANIFEST_PAYLOAD_TYPE, anchors).map_err(|source| {
            BundleError::NotTrusted {
                directory: directory.to_path_buf(),
                source,
            }
        })?;
    let manifest =
        Manifest::from_json(&verified.payload).map_err(|source| BundleError::Manifest {
            directory: directory.to_path_buf(),
            source,
        })?;
    let digest = Sha256Digest::of_bytes(&verified.payload);

    let listed: BTreeSet<&str> = manifest
        .files
        .iter()
        .map(|file| file.name.as_str())
        .chain([ENVELOPE_FILE_NAME])
        .collect();
    for entry in std::fs::read_dir(directory).map_err(io_error("list", directory))? {
        let entry = entry.map_err(io_error("list", directory))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if !listed.contains(name.as_str()) {
            return Err(BundleError::UnlistedFile {
                directory: directory.to_path_buf(),
                name,
            });
        }
    }

    let mut files = Vec::with_capacity(manifest.files.len());
    for expected in &manifest.files {
        let path = directory.join(&expected.name);
        let mut file = std::fs::File::open(&path).map_err(|source| {
            if source.kind() == std::io::ErrorKind::NotFound {
                BundleError::MissingFile {
                    directory: directory.to_path_buf(),
                    name: expected.name.clone(),
                }
            } else {
                io_error("open", &path)(source)
            }
        })?;
        let (sha256, size) = Sha256Digest::of_reader(&mut file, expected.size + 1)
            .map_err(io_error("read", &path))?;
        if size != expected.size {
            return Err(BundleError::SizeMismatch {
                directory: directory.to_path_buf(),
                name: expected.name.clone(),
                expected: expected.size,
                found: size,
            });
        }
        if sha256 != expected.sha256 {
            return Err(BundleError::DigestMismatch {
                directory: directory.to_path_buf(),
                name: expected.name.clone(),
            });
        }
        files.push(BundleFile {
            name: expected.name.clone(),
            size,
            sha256,
        });
    }
    files.sort_by(|left, right| left.name.cmp(&right.name));

    let openvino_version = if manifest.role == ModelRole::InferenceRuntime {
        Some(runtime_version(directory, &manifest.entry)?)
    } else {
        None
    };
    let role_name = serde_json::to_value(manifest.role)
        .ok()
        .and_then(|value| value.as_str().map(str::to_string))
        .ok_or_else(|| BundleError::Manifest {
            directory: directory.to_path_buf(),
            source: ManifestError::EntryNotListed(manifest.entry.clone()),
        })?;
    Ok(BundleComponent {
        role: manifest.role,
        role_name,
        kind: manifest.kind,
        version: manifest.version,
        digest,
        signer: verified.signer.name().to_string(),
        base_bundle: manifest.base_bundle,
        openvino_version,
        files,
    })
}

/// The `openvino_version` of a runtime bundle's descriptor (specs/0005).
fn runtime_version(directory: &Path, entry: &str) -> Result<String, BundleError> {
    let path = directory.join(entry);
    let bytes = std::fs::read(&path).map_err(io_error("read", &path))?;
    let descriptor: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|error| BundleError::Descriptor {
            directory: directory.to_path_buf(),
            reason: error.to_string(),
        })?;
    descriptor
        .get("openvino_version")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| BundleError::Descriptor {
            directory: directory.to_path_buf(),
            reason: "no openvino_version string".to_string(),
        })
}

fn io_error(action: &'static str, path: &Path) -> impl FnOnce(std::io::Error) -> BundleError {
    let path = path.to_path_buf();
    move |source| BundleError::Io {
        action,
        path,
        source,
    }
}
