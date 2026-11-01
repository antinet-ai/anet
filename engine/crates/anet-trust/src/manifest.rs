use crate::ENVELOPE_FILE_NAME;
use crate::digest::Sha256Digest;
use crate::errors::ManifestError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const MANIFEST_FORMAT_VERSION: u32 = 1;

/// DSSE payload type of a bundle manifest. Verification refuses any other
/// type, so a signature made for a different purpose can never be replayed
/// as a model bundle.
pub const MANIFEST_PAYLOAD_TYPE: &str = "application/vnd.antinet.bundle-manifest+json; version=1";

const MAX_FILE_NAME_LEN: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelRole {
    Explanation,
    AlarmDecision,
    SensorPattern,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BundleKind {
    /// A complete model shipped by the vendor.
    Base,
    /// A small per-site model trained on top of a base bundle.
    Adapter,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileEntry {
    pub name: String,
    pub size: u64,
    pub sha256: Sha256Digest,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub format_version: u32,
    pub role: ModelRole,
    pub kind: BundleKind,
    /// Raised by the signer for every release of this role and kind. Import
    /// refuses anything not above the highest version already imported.
    pub version: u64,
    /// The base bundle an adapter was trained on; present only for adapters.
    pub base_bundle: Option<Sha256Digest>,
    /// The file the runtime opens first, for example the GGUF file.
    pub entry: String,
    pub files: Vec<FileEntry>,
}

impl Manifest {
    pub fn from_json(payload: &[u8]) -> Result<Self, ManifestError> {
        let manifest: Manifest =
            serde_json::from_slice(payload).map_err(ManifestError::Malformed)?;
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn to_json(&self) -> Result<Vec<u8>, ManifestError> {
        self.validate()?;
        serde_json::to_vec(self).map_err(ManifestError::Malformed)
    }

    pub fn validate(&self) -> Result<(), ManifestError> {
        if self.format_version != MANIFEST_FORMAT_VERSION {
            return Err(ManifestError::UnsupportedFormatVersion(self.format_version));
        }
        if self.version == 0 {
            return Err(ManifestError::VersionZero);
        }
        match (self.kind, &self.base_bundle) {
            (BundleKind::Adapter, None) => return Err(ManifestError::AdapterWithoutBase),
            (BundleKind::Base, Some(_)) => return Err(ManifestError::BaseWithBaseBundle),
            _ => {}
        }
        if self.files.is_empty() {
            return Err(ManifestError::NoFiles);
        }

        let mut seen_names = BTreeSet::new();
        for file in &self.files {
            validate_file_name(&file.name)?;
            if !seen_names.insert(file.name.as_str()) {
                return Err(ManifestError::DuplicateFileName(file.name.clone()));
            }
        }
        if !seen_names.contains(self.entry.as_str()) {
            return Err(ManifestError::EntryNotListed(self.entry.clone()));
        }
        Ok(())
    }

    pub fn file(&self, name: &str) -> Option<&FileEntry> {
        self.files.iter().find(|file| file.name == name)
    }
}

/// Bundle files live directly inside the bundle directory. Names are limited
/// to a plain ASCII subset so a manifest can never point outside the bundle
/// (`..`, separators, drive letters) or hide a file (leading dot).
pub fn validate_file_name(name: &str) -> Result<(), ManifestError> {
    let invalid = || ManifestError::InvalidFileName(name.to_string());
    if name.is_empty() || name.len() > MAX_FILE_NAME_LEN || name.starts_with('.') {
        return Err(invalid());
    }
    let allowed_character =
        |character: char| character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-');
    if !name.chars().all(allowed_character) {
        return Err(invalid());
    }
    if name == ENVELOPE_FILE_NAME {
        return Err(invalid());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_manifest() -> Manifest {
        Manifest {
            format_version: MANIFEST_FORMAT_VERSION,
            role: ModelRole::Explanation,
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry: "model.gguf".to_string(),
            files: vec![FileEntry {
                name: "model.gguf".to_string(),
                size: 3,
                sha256: Sha256Digest::of_bytes(b"abc"),
            }],
        }
    }

    #[test]
    fn valid_manifest_round_trips() {
        let manifest = base_manifest();
        let json = manifest.to_json().unwrap();
        assert_eq!(Manifest::from_json(&json).unwrap(), manifest);
    }

    #[test]
    fn path_escaping_names_are_rejected() {
        for name in [
            "../model.gguf",
            "a/b",
            "a\\b",
            ".hidden",
            "C:model",
            "",
            "bundle.dsse.json",
        ] {
            let mut manifest = base_manifest();
            manifest.files[0].name = name.to_string();
            manifest.entry = name.to_string();
            assert!(manifest.validate().is_err(), "{name} was accepted");
        }
    }

    #[test]
    fn adapter_needs_base_and_base_must_not_have_one() {
        let mut adapter = base_manifest();
        adapter.kind = BundleKind::Adapter;
        assert!(matches!(
            adapter.validate(),
            Err(ManifestError::AdapterWithoutBase)
        ));

        let mut base = base_manifest();
        base.base_bundle = Some(Sha256Digest::of_bytes(b"other"));
        assert!(matches!(
            base.validate(),
            Err(ManifestError::BaseWithBaseBundle)
        ));
    }

    #[test]
    fn entry_must_be_listed_and_names_unique() {
        let mut manifest = base_manifest();
        manifest.entry = "other.gguf".to_string();
        assert!(matches!(
            manifest.validate(),
            Err(ManifestError::EntryNotListed(_))
        ));

        let mut manifest = base_manifest();
        manifest.files.push(manifest.files[0].clone());
        assert!(matches!(
            manifest.validate(),
            Err(ManifestError::DuplicateFileName(_))
        ));
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let mut value = serde_json::to_value(base_manifest()).unwrap();
        value["skip_verification"] = serde_json::Value::Bool(true);
        let json = serde_json::to_vec(&value).unwrap();
        assert!(matches!(
            Manifest::from_json(&json),
            Err(ManifestError::Malformed(_))
        ));
    }
}
