use crate::ENVELOPE_FILE_NAME;
use crate::digest::{Sha256Digest, hash_reader};
use crate::envelope::sign_envelope;
use crate::errors::SignError;
use crate::keys::SignerKeyPair;
use crate::manifest::{
    BundleKind, FileEntry, MANIFEST_FORMAT_VERSION, MANIFEST_PAYLOAD_TYPE, Manifest, ModelRole,
    validate_file_name,
};
use std::fs;
use std::io::Write;
use std::path::Path;

/// What the signer states about a bundle; the file list and digests are
/// read from the bundle directory itself.
#[derive(Debug, Clone)]
pub struct BundleSpec {
    pub role: ModelRole,
    pub kind: BundleKind,
    pub version: u64,
    pub base_bundle: Option<Sha256Digest>,
    pub entry: String,
}

/// Hashes every file in `bundle_directory`, signs a manifest listing them
/// and writes the envelope next to them. Returns the bundle digest that the
/// store will file the bundle under.
pub fn sign_bundle_directory(
    bundle_directory: &Path,
    spec: &BundleSpec,
    signer: &SignerKeyPair,
) -> Result<Sha256Digest, SignError> {
    let envelope_path = bundle_directory.join(ENVELOPE_FILE_NAME);
    match fs::symlink_metadata(&envelope_path) {
        Ok(_) => return Err(SignError::EnvelopeExists(envelope_path)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => {
            return Err(SignError::Io {
                action: "inspect",
                path: envelope_path,
                source,
            });
        }
    }

    let mut files = Vec::new();
    let entries = fs::read_dir(bundle_directory).map_err(|source| SignError::Io {
        action: "list",
        path: bundle_directory.to_path_buf(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| SignError::Io {
            action: "list",
            path: bundle_directory.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        let file_type = entry.file_type().map_err(|source| SignError::Io {
            action: "inspect",
            path: path.clone(),
            source,
        })?;
        if !file_type.is_file() {
            return Err(SignError::NotARegularFile(path));
        }
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| SignError::NotARegularFile(path.clone()))?;
        validate_file_name(&name)?;
        files.push(hash_file_entry(&path, name)?);
    }
    files.sort_by(|left, right| left.name.cmp(&right.name));

    let manifest = Manifest {
        format_version: MANIFEST_FORMAT_VERSION,
        role: spec.role,
        kind: spec.kind,
        version: spec.version,
        base_bundle: spec.base_bundle,
        entry: spec.entry.clone(),
        files,
    };
    let payload = manifest.to_json()?;
    let envelope = sign_envelope(MANIFEST_PAYLOAD_TYPE, &payload, signer)?;

    let mut envelope_file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&envelope_path)
        .map_err(|source| SignError::Io {
            action: "create",
            path: envelope_path.clone(),
            source,
        })?;
    envelope_file
        .write_all(&envelope)
        .and_then(|()| envelope_file.sync_all())
        .map_err(|source| SignError::Io {
            action: "write",
            path: envelope_path,
            source,
        })?;

    Ok(Sha256Digest::of_bytes(&payload))
}

fn hash_file_entry(path: &Path, name: String) -> Result<FileEntry, SignError> {
    let io_error = |action: &'static str| {
        let path = path.to_path_buf();
        move |source| SignError::Io {
            action,
            path,
            source,
        }
    };
    let mut file = fs::File::open(path).map_err(io_error("open"))?;
    let (sha256, size) = hash_reader(&mut file, u64::MAX).map_err(io_error("read"))?;
    Ok(FileEntry { name, size, sha256 })
}
