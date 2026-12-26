use crate::ENVELOPE_FILE_NAME;
use crate::digest::{Sha256Digest, hash_reader};
use crate::envelope::sign_envelope;
use crate::errors::{ManifestError, SignError};
use crate::keys::SignerKeyPair;
use crate::manifest::{
    BundleKind, FileEntry, MANIFEST_FORMAT_VERSION, MANIFEST_PAYLOAD_TYPE, MAX_MODEL_PARTS,
    Manifest, ModelRole, validate_file_list, validate_file_name, validate_parts, validate_release,
};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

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

impl BundleSpec {
    fn validate(&self) -> Result<(), ManifestError> {
        validate_release(self.kind, self.version, self.base_bundle)?;
        validate_file_name(&self.entry)
    }
}

struct BundleFile {
    name: String,
    path: PathBuf,
}

/// Returns the bundle digest, which is the name the store files the bundle
/// under.
pub fn sign_bundle_directory(
    bundle_directory: &Path,
    spec: &BundleSpec,
    signer: &SignerKeyPair,
) -> Result<Sha256Digest, SignError> {
    sign_bundle_directory_with_digests(bundle_directory, spec, signer, &[])
}

/// `sign_bundle_directory` for a caller that already hashed some of the
/// files while writing them (specs/0147, TWI-5): those files are listed
/// with the digests given instead of being read again. A digest that does
/// not match its file is not trusted past this point: the store hashes
/// every file again as it copies it in and refuses the bundle.
pub fn sign_bundle_directory_with_digests(
    bundle_directory: &Path,
    spec: &BundleSpec,
    signer: &SignerKeyPair,
    hashed_files: &[FileEntry],
) -> Result<Sha256Digest, SignError> {
    sign_model_bundle(bundle_directory, spec, &[], &[], signer, hashed_files)
}

/// `sign_bundle_directory_with_digests` for a model published in several
/// files (specs/0154): `parts` names every part in order, the entry first,
/// and goes into the signed manifest.
pub fn sign_split_bundle_directory_with_digests(
    bundle_directory: &Path,
    spec: &BundleSpec,
    parts: &[String],
    signer: &SignerKeyPair,
    hashed_files: &[FileEntry],
) -> Result<Sha256Digest, SignError> {
    if parts.is_empty() {
        return Err(SignError::Manifest(ManifestError::PartCount {
            found: 0,
            limit: MAX_MODEL_PARTS,
        }));
    }
    sign_model_bundle(bundle_directory, spec, parts, &[], signer, hashed_files)
}

/// Signs the next version of the stored bundle `held`: its own files, which
/// stay in the store, and the further ones in `bundle_directory` (specs/0174,
/// DRM-22). `ModelStore::import_next_version` copies the held files and
/// hashes them again as it does.
pub fn sign_next_version(
    bundle_directory: &Path,
    held: &Manifest,
    version: u64,
    signer: &SignerKeyPair,
    hashed_files: &[FileEntry],
) -> Result<Sha256Digest, SignError> {
    let spec = BundleSpec {
        role: held.role.clone(),
        kind: held.kind,
        version,
        base_bundle: held.base_bundle,
        entry: held.entry.clone(),
    };
    sign_model_bundle(
        bundle_directory,
        &spec,
        &held.parts,
        &held.files,
        signer,
        hashed_files,
    )
}

fn sign_model_bundle(
    bundle_directory: &Path,
    spec: &BundleSpec,
    parts: &[String],
    held_files: &[FileEntry],
    signer: &SignerKeyPair,
    hashed_files: &[FileEntry],
) -> Result<Sha256Digest, SignError> {
    // Everything that can be checked without file contents is checked before
    // hashing starts, because hashing a model can take minutes.
    spec.validate()?;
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

    let bundle_files = list_bundle_files(bundle_directory)?;
    let file_names = bundle_files
        .iter()
        .map(|file| file.name.as_str())
        .chain(held_files.iter().map(|file| file.name.as_str()))
        .collect::<Vec<_>>();
    validate_file_list(file_names.iter().copied(), &spec.entry)?;
    validate_parts(parts, &spec.entry, &file_names)?;
    let mut files = bundle_files
        .into_iter()
        .map(
            |file| match hashed_files.iter().find(|hashed| hashed.name == file.name) {
                Some(hashed) => hashed_file_entry(&file.path, hashed),
                None => hash_file_entry(&file.path, file.name),
            },
        )
        .collect::<Result<Vec<_>, _>>()?;
    files.extend_from_slice(held_files);
    files.sort_by(|left, right| left.name.cmp(&right.name));

    let manifest = Manifest {
        format_version: MANIFEST_FORMAT_VERSION,
        role: spec.role.clone(),
        kind: spec.kind,
        version: spec.version,
        base_bundle: spec.base_bundle,
        entry: spec.entry.clone(),
        files,
        parts: parts.to_vec(),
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

fn list_bundle_files(bundle_directory: &Path) -> Result<Vec<BundleFile>, SignError> {
    let mut bundle_files = Vec::new();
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
        bundle_files.push(BundleFile { name, path });
    }
    Ok(bundle_files)
}

fn hashed_file_entry(path: &Path, hashed: &FileEntry) -> Result<FileEntry, SignError> {
    let size = fs::symlink_metadata(path)
        .map_err(|source| SignError::Io {
            action: "inspect",
            path: path.to_path_buf(),
            source,
        })?
        .len();
    if size != hashed.size {
        return Err(SignError::HashedSizeMismatch {
            path: path.to_path_buf(),
            hashed: hashed.size,
            found: size,
        });
    }
    Ok(hashed.clone())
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

#[cfg(test)]
mod tests {
    use super::*;

    fn base_spec() -> BundleSpec {
        BundleSpec {
            role: ModelRole::explanation(),
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry: "model.gguf".to_string(),
        }
    }

    #[test]
    fn invalid_spec_is_refused_before_the_directory_is_read() {
        let workspace = anet_test_support::private_temp_dir();
        let missing_directory = workspace.path().join("missing");
        let signer = SignerKeyPair::generate().unwrap();
        let spec = BundleSpec {
            version: 0,
            ..base_spec()
        };

        let result = sign_bundle_directory(&missing_directory, &spec, &signer);
        assert!(matches!(
            result,
            Err(SignError::Manifest(ManifestError::VersionZero))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn invalid_file_list_is_refused_before_any_file_is_read() {
        use std::os::unix::fs::PermissionsExt;
        let workspace = anet_test_support::private_temp_dir();
        let unreadable_model = workspace.path().join("model.gguf");
        fs::write(&unreadable_model, b"weights").unwrap();
        fs::set_permissions(&unreadable_model, fs::Permissions::from_mode(0o000)).unwrap();
        let signer = SignerKeyPair::generate().unwrap();
        let spec = BundleSpec {
            entry: "other.gguf".to_string(),
            ..base_spec()
        };

        let result = sign_bundle_directory(workspace.path(), &spec, &signer);
        assert!(matches!(
            result,
            Err(SignError::Manifest(ManifestError::EntryNotListed(_)))
        ));
    }

    #[test]
    fn windows_device_name_is_refused_when_signing() {
        let workspace = anet_test_support::private_temp_dir();
        fs::write(workspace.path().join("model.gguf"), b"weights").unwrap();
        fs::write(workspace.path().join("aux.json"), b"{}").unwrap();
        let signer = SignerKeyPair::generate().unwrap();

        let result = sign_bundle_directory(workspace.path(), &base_spec(), &signer);
        assert!(matches!(
            result,
            Err(SignError::Manifest(ManifestError::InvalidFileName { name, .. }))
                if name == "aux.json"
        ));
        assert!(!workspace.path().join(ENVELOPE_FILE_NAME).exists());
    }

    #[test]
    fn digests_taken_while_writing_sign_the_same_manifest_as_reading_the_files() {
        let read_workspace = anet_test_support::private_temp_dir();
        let given_workspace = anet_test_support::private_temp_dir();
        for workspace in [&read_workspace, &given_workspace] {
            fs::write(workspace.path().join("model.gguf"), b"weights").unwrap();
            fs::write(workspace.path().join("mmproj.gguf"), b"projector").unwrap();
        }
        let signer = SignerKeyPair::generate().unwrap();
        let read = sign_bundle_directory(read_workspace.path(), &base_spec(), &signer).unwrap();
        let mut stream = crate::digest::Sha256Stream::new();
        stream.update(b"weig");
        stream.update(b"hts");
        let (sha256, size) = stream.finish();
        let given = sign_bundle_directory_with_digests(
            given_workspace.path(),
            &base_spec(),
            &signer,
            &[FileEntry {
                name: "model.gguf".to_string(),
                size,
                sha256,
            }],
        )
        .unwrap();
        assert_eq!(read, given);
    }

    #[test]
    fn a_given_digest_whose_size_is_not_the_file_size_is_refused() {
        let workspace = anet_test_support::private_temp_dir();
        fs::write(workspace.path().join("model.gguf"), b"weights").unwrap();
        let signer = SignerKeyPair::generate().unwrap();
        let result = sign_bundle_directory_with_digests(
            workspace.path(),
            &base_spec(),
            &signer,
            &[FileEntry {
                name: "model.gguf".to_string(),
                size: 3,
                sha256: Sha256Digest::of_bytes(b"wei"),
            }],
        );
        assert!(matches!(
            result,
            Err(SignError::HashedSizeMismatch {
                hashed: 3,
                found: 7,
                ..
            })
        ));
        assert!(!workspace.path().join(ENVELOPE_FILE_NAME).exists());
    }
}
