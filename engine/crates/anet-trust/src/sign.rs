use crate::ENVELOPE_FILE_NAME;
use crate::digest::{Sha256Digest, hash_reader};
use crate::envelope::sign_envelope;
use crate::errors::{ManifestError, SignError};
use crate::keys::SignerKeyPair;
use crate::manifest::{
    BundleKind, FileEntry, MANIFEST_FORMAT_VERSION, MANIFEST_PAYLOAD_TYPE, Manifest, ModelRole,
    validate_file_list, validate_file_name, validate_release,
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

    let mut bundle_files = list_bundle_files(bundle_directory)?;
    bundle_files.sort_by(|left, right| left.name.cmp(&right.name));
    validate_file_list(
        bundle_files.iter().map(|file| file.name.as_str()),
        &spec.entry,
    )?;
    let files = bundle_files
        .into_iter()
        .map(|file| hash_file_entry(&file.path, file.name))
        .collect::<Result<Vec<_>, _>>()?;

    let manifest = Manifest {
        format_version: MANIFEST_FORMAT_VERSION,
        role: spec.role.clone(),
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
}
