use crate::ENVELOPE_FILE_NAME;
use crate::digest::Sha256Digest;
use crate::errors::ManifestError;
use crate::store::{DRAFTER_FILE_NAME, PROJECTOR_FILE_NAME};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MANIFEST_FORMAT_VERSION: u32 = 1;

/// DSSE payload type of a bundle manifest. Verification refuses any other
/// type, so a signature made for a different purpose can never be replayed
/// as a model bundle.
pub const MANIFEST_PAYLOAD_TYPE: &str = "application/vnd.antinet.bundle-manifest+json; version=1";

const MAX_FILE_NAME_LEN: usize = 128;

/// Windows opens the device instead of a file for these names, with or
/// without an extension (`NUL.txt` is `NUL`).
const WINDOWS_DEVICE_NAMES: [&str; 24] = [
    "CON", "PRN", "AUX", "NUL", "COM0", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7",
    "COM8", "COM9", "LPT0", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

/// What a bundle is for, named by the vendor in kebab-case (specs/0010).
/// The engine knows two names: `explanation`, the language model, and
/// `inference-runtime`, the shared libraries a runtime executes, signed
/// like a model so no unverified code runs (specs/0005). Every other name
/// is an application's model, such as `alarm-decision` for the first one.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ModelRole(String);

const MAX_ROLE_LEN: usize = 64;

impl ModelRole {
    pub const EXPLANATION: &'static str = "explanation";
    pub const INFERENCE_RUNTIME: &'static str = "inference-runtime";
    /// A model that turns text into vectors (specs/0023, VEN-20).
    pub const EMBEDDING: &'static str = "embedding";
    /// A model that scores how well a document answers a query (specs/0149, RRK-1).
    pub const RERANKING: &'static str = "reranking";
    /// A model that turns speech into text (specs/0097).
    pub const TRANSCRIPTION: &'static str = "transcription";
    /// A chat model that runs on a microcontroller board plugged in over USB (specs/0073, DGW-1).
    pub const MICRO_CHAT: &'static str = "micro-chat";

    pub fn new(name: impl Into<String>) -> Result<Self, ManifestError> {
        let name = name.into();
        let well_formed = !name.is_empty()
            && name.len() <= MAX_ROLE_LEN
            && name
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
            && !name.starts_with('-')
            && !name.ends_with('-')
            && !name.contains("--");
        if !well_formed {
            return Err(ManifestError::InvalidRole(name));
        }
        Ok(Self(name))
    }

    pub fn explanation() -> Self {
        Self(Self::EXPLANATION.to_string())
    }

    pub fn inference_runtime() -> Self {
        Self(Self::INFERENCE_RUNTIME.to_string())
    }

    pub fn embedding() -> Self {
        Self(Self::EMBEDDING.to_string())
    }

    pub fn reranking() -> Self {
        Self(Self::RERANKING.to_string())
    }

    pub fn transcription() -> Self {
        Self(Self::TRANSCRIPTION.to_string())
    }

    pub fn micro_chat() -> Self {
        Self(Self::MICRO_CHAT.to_string())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn is_explanation(&self) -> bool {
        self.0 == Self::EXPLANATION
    }

    pub fn is_inference_runtime(&self) -> bool {
        self.0 == Self::INFERENCE_RUNTIME
    }

    pub fn is_embedding(&self) -> bool {
        self.0 == Self::EMBEDDING
    }

    pub fn is_reranking(&self) -> bool {
        self.0 == Self::RERANKING
    }

    /// A model read whole per input into one pooled output, a vector or a
    /// score, with no generation and no prefix store: embedding and
    /// reranking models.
    pub fn is_pooled(&self) -> bool {
        self.is_embedding() || self.is_reranking()
    }

    pub fn is_transcription(&self) -> bool {
        self.0 == Self::TRANSCRIPTION
    }

    pub fn is_micro_chat(&self) -> bool {
        self.0 == Self::MICRO_CHAT
    }

    /// Whether the chat runtime loads bundles of this role: explanation,
    /// embedding and reranking models are all GGUF files it reads (VEN-20,
    /// RRK-1).
    pub fn is_language_model(&self) -> bool {
        self.is_explanation() || self.is_pooled()
    }
}

impl TryFrom<String> for ModelRole {
    type Error = ManifestError;

    fn try_from(name: String) -> Result<Self, Self::Error> {
        Self::new(name)
    }
}

impl From<ModelRole> for String {
    fn from(role: ModelRole) -> Self {
        role.0
    }
}

impl std::fmt::Display for ModelRole {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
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
    pub base_bundle: Option<Sha256Digest>,
    /// The file the runtime opens first, for example the GGUF file.
    pub entry: String,
    pub files: Vec<FileEntry>,
    /// A model published in several files: every part in order, the entry
    /// first (specs/0154). Empty for a model in one file, and then left out
    /// of the JSON, so the manifests of one-file models keep their bytes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<String>,
}

/// The most parts a split model may have. Every part reaches a Linux
/// worker as a descriptor in one packet, which carries at most
/// `anet_worker_channel::MAX_DESCRIPTORS_PER_PACKET` (specs/0154, SPL-8).
pub const MAX_MODEL_PARTS: usize = 64;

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
        validate_release(self.kind, self.version, self.base_bundle)?;
        validate_file_list(
            self.files.iter().map(|file| file.name.as_str()),
            &self.entry,
        )?;
        let names = self
            .files
            .iter()
            .map(|file| file.name.as_str())
            .collect::<Vec<_>>();
        validate_parts(&self.parts, &self.entry, &names)
    }

    /// The model's weight files in order: the parts of a split model, or
    /// the entry alone.
    pub fn model_part_names(&self) -> Vec<&str> {
        if self.parts.is_empty() {
            return vec![self.entry.as_str()];
        }
        self.parts.iter().map(String::as_str).collect()
    }

    pub fn is_model_part(&self, name: &str) -> bool {
        self.model_part_names().contains(&name)
    }
}

/// The rules for a split model's parts (specs/0154, SPL-2), checked against
/// the names of the bundle's files.
pub fn validate_parts(
    parts: &[String],
    entry: &str,
    file_names: &[&str],
) -> Result<(), ManifestError> {
    if parts.is_empty() {
        return Ok(());
    }
    if parts.len() < 2 || parts.len() > MAX_MODEL_PARTS {
        return Err(ManifestError::PartCount {
            found: parts.len(),
            limit: MAX_MODEL_PARTS,
        });
    }
    if parts[0] != entry {
        return Err(ManifestError::FirstPartIsNotEntry {
            entry: entry.to_string(),
            first: parts[0].clone(),
        });
    }
    let mut seen = std::collections::BTreeSet::new();
    for part in parts {
        if part == PROJECTOR_FILE_NAME || part == DRAFTER_FILE_NAME {
            return Err(ManifestError::PartIsAnAddedFile(part.clone()));
        }
        if !file_names.contains(&part.as_str()) {
            return Err(ManifestError::PartNotListed(part.clone()));
        }
        if !seen.insert(part.as_str()) {
            return Err(ManifestError::DuplicatePart(part.clone()));
        }
    }
    Ok(())
}

/// The parts of a manifest the signer states, checked apart from the file
/// list so the signing tool can refuse them before hashing any file.
pub fn validate_release(
    kind: BundleKind,
    version: u64,
    base_bundle: Option<Sha256Digest>,
) -> Result<(), ManifestError> {
    if version == 0 {
        return Err(ManifestError::VersionZero);
    }
    match (kind, base_bundle) {
        (BundleKind::Adapter, None) => Err(ManifestError::AdapterWithoutBase),
        (BundleKind::Base, Some(_)) => Err(ManifestError::BaseWithBaseBundle),
        _ => Ok(()),
    }
}

/// Names are also compared without case, because two names that differ
/// only by case are one file on the default macOS and Windows filesystems,
/// so a bundle holding both could not be copied there intact.
pub fn validate_file_list<'name>(
    names: impl IntoIterator<Item = &'name str>,
    entry: &str,
) -> Result<(), ManifestError> {
    let mut names_by_lowercase: BTreeMap<String, &str> = BTreeMap::new();
    for name in names {
        validate_file_name(name)?;
        if let Some(earlier) = names_by_lowercase.insert(name.to_ascii_lowercase(), name) {
            if earlier == name {
                return Err(ManifestError::DuplicateFileName(name.to_string()));
            }
            return Err(ManifestError::FileNamesDifferOnlyByCase {
                first: earlier.to_string(),
                second: name.to_string(),
            });
        }
    }
    if names_by_lowercase.is_empty() {
        return Err(ManifestError::NoFiles);
    }
    if !names_by_lowercase.values().any(|name| *name == entry) {
        return Err(ManifestError::EntryNotListed(entry.to_string()));
    }
    Ok(())
}

/// Bundle files live directly inside the bundle directory. Names are limited
/// to a plain ASCII subset so a manifest can never point outside the bundle
/// (`..`, separators, drive letters) or hide a file (leading dot), and so
/// every name is an ordinary file on Linux, macOS and Windows alike.
pub fn validate_file_name(name: &str) -> Result<(), ManifestError> {
    let invalid = |reason: &str| ManifestError::InvalidFileName {
        name: name.to_string(),
        reason: reason.to_string(),
    };
    if name.is_empty() {
        return Err(invalid("it is empty"));
    }
    if name.len() > MAX_FILE_NAME_LEN {
        return Err(invalid(&format!(
            "it is longer than {MAX_FILE_NAME_LEN} characters"
        )));
    }
    let allowed_character =
        |character: char| character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-');
    if !name.chars().all(allowed_character) {
        return Err(invalid(
            "it may only use ASCII letters, digits, '.', '_' and '-'",
        ));
    }
    if name.starts_with('.') {
        return Err(invalid("it must not start with '.'"));
    }
    // Windows drops a trailing dot, so `model.` would become `model`.
    if name.ends_with('.') {
        return Err(invalid("it must not end with '.'"));
    }
    if name.eq_ignore_ascii_case(ENVELOPE_FILE_NAME) {
        return Err(invalid("it is the name of the signed envelope"));
    }
    let stem = name.split_once('.').map_or(name, |(stem, _)| stem);
    if WINDOWS_DEVICE_NAMES
        .iter()
        .any(|device| stem.eq_ignore_ascii_case(device))
    {
        return Err(invalid("Windows reserves it for a device"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_manifest() -> Manifest {
        Manifest {
            format_version: MANIFEST_FORMAT_VERSION,
            role: ModelRole::explanation(),
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry: "model.gguf".to_string(),
            files: vec![FileEntry {
                name: "model.gguf".to_string(),
                size: 3,
                sha256: Sha256Digest::of_bytes(b"abc"),
            }],
            parts: Vec::new(),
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
    fn names_that_break_on_windows_are_rejected() {
        for name in [
            "CON",
            "nul.gguf",
            "Com1.tar.gz",
            "lpt9",
            "AUX.",
            "model.",
            "model..",
            "BUNDLE.DSSE.JSON",
        ] {
            let mut manifest = base_manifest();
            manifest.files[0].name = name.to_string();
            manifest.entry = name.to_string();
            assert!(
                matches!(
                    manifest.validate(),
                    Err(ManifestError::InvalidFileName { .. })
                ),
                "{name} was accepted"
            );
        }
    }

    #[test]
    fn names_that_only_contain_a_device_name_are_accepted() {
        for name in ["console.gguf", "con-model.gguf", "model.con", "com10.gguf"] {
            let mut manifest = base_manifest();
            manifest.files[0].name = name.to_string();
            manifest.entry = name.to_string();
            assert!(manifest.validate().is_ok(), "{name} was rejected");
        }
    }

    #[test]
    fn names_that_differ_only_by_case_are_rejected() {
        let mut manifest = base_manifest();
        let mut upper_case = manifest.files[0].clone();
        upper_case.name = "Model.gguf".to_string();
        manifest.files.push(upper_case);
        assert!(matches!(
            manifest.validate(),
            Err(ManifestError::FileNamesDifferOnlyByCase { first, second })
                if first == "model.gguf" && second == "Model.gguf"
        ));
    }

    #[test]
    fn entry_must_match_the_listed_name_exactly() {
        let mut manifest = base_manifest();
        manifest.entry = "MODEL.gguf".to_string();
        assert!(matches!(
            manifest.validate(),
            Err(ManifestError::EntryNotListed(_))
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

    /// specs/0010, GEN-1: a role is a bounded kebab-case name.
    #[test]
    fn roles_are_bounded_kebab_case_names() {
        for good in [
            "explanation",
            "alarm-decision",
            "quality-check-2",
            "a",
            &"x".repeat(64),
        ] {
            assert_eq!(ModelRole::new(good).unwrap().as_str(), good);
        }
        for bad in [
            "",
            "Explanation",
            "-alarm",
            "alarm-",
            "alarm--decision",
            "alarm decision",
            "alarm_decision",
            &"x".repeat(65),
        ] {
            assert!(
                matches!(ModelRole::new(bad), Err(ManifestError::InvalidRole(text)) if text == bad),
                "{bad:?} was accepted"
            );
        }
        assert!(ModelRole::explanation().is_explanation());
        assert!(ModelRole::inference_runtime().is_inference_runtime());
        let reranking = ModelRole::new("reranking").unwrap();
        assert!(reranking.is_reranking() && reranking.is_pooled() && reranking.is_language_model());
        assert!(!reranking.is_embedding() && !ModelRole::explanation().is_pooled());
        assert!(!ModelRole::new("alarm-decision").unwrap().is_explanation());
        let parsed: ModelRole = serde_json::from_str("\"sensor-pattern\"").unwrap();
        assert_eq!(parsed.to_string(), "sensor-pattern");
        assert!(serde_json::from_str::<ModelRole>("\"Bad Role\"").is_err());
    }

    fn split_manifest(parts: &[&str]) -> Manifest {
        let mut manifest = base_manifest();
        manifest.files = [
            "model.gguf",
            "model-part-00002.gguf",
            "model-part-00003.gguf",
        ]
        .iter()
        .map(|name| FileEntry {
            name: name.to_string(),
            size: 3,
            sha256: Sha256Digest::of_bytes(name.as_bytes()),
        })
        .collect();
        manifest.parts = parts.iter().map(|part| part.to_string()).collect();
        manifest
    }

    /// specs/0154, SPL-2: a one-file manifest has no `parts` key, so its
    /// bytes and the digests of stored bundles are what they were.
    #[test]
    fn a_manifest_without_parts_keeps_its_bytes() {
        let json = String::from_utf8(base_manifest().to_json().unwrap()).unwrap();
        assert!(!json.contains("parts"), "{json}");
        assert_eq!(base_manifest().model_part_names(), vec!["model.gguf"]);
    }

    #[test]
    fn a_split_manifest_round_trips_with_its_parts_in_order() {
        let manifest = split_manifest(&[
            "model.gguf",
            "model-part-00002.gguf",
            "model-part-00003.gguf",
        ]);
        let json = manifest.to_json().unwrap();
        let read = Manifest::from_json(&json).unwrap();
        assert_eq!(read, manifest);
        assert_eq!(
            read.model_part_names(),
            vec![
                "model.gguf",
                "model-part-00002.gguf",
                "model-part-00003.gguf"
            ]
        );
        assert!(read.is_model_part("model-part-00003.gguf"));
    }

    #[test]
    fn each_parts_rule_is_enforced() {
        let refused = |parts: &[&str]| split_manifest(parts).validate().unwrap_err();
        assert!(matches!(
            refused(&["model.gguf"]),
            ManifestError::PartCount { found: 1, .. }
        ));
        assert!(matches!(
            refused(&["model-part-00002.gguf", "model.gguf"]),
            ManifestError::FirstPartIsNotEntry { .. }
        ));
        assert!(matches!(
            refused(&["model.gguf", "model-part-00009.gguf"]),
            ManifestError::PartNotListed(name) if name == "model-part-00009.gguf"
        ));
        assert!(matches!(
            refused(&["model.gguf", "model-part-00002.gguf", "model-part-00002.gguf"]),
            ManifestError::DuplicatePart(name) if name == "model-part-00002.gguf"
        ));
        let mut with_projector = split_manifest(&["model.gguf", PROJECTOR_FILE_NAME]);
        with_projector.files.push(FileEntry {
            name: PROJECTOR_FILE_NAME.to_string(),
            size: 3,
            sha256: Sha256Digest::of_bytes(b"projector"),
        });
        assert!(matches!(
            with_projector.validate().unwrap_err(),
            ManifestError::PartIsAnAddedFile(_)
        ));
        let too_many = (0..=MAX_MODEL_PARTS)
            .map(|index| format!("model-part-{index:05}.gguf"))
            .collect::<Vec<_>>();
        let mut over_limit = base_manifest();
        over_limit.parts = std::iter::once("model.gguf".to_string())
            .chain(too_many)
            .collect();
        assert!(matches!(
            over_limit.validate().unwrap_err(),
            ManifestError::PartCount { .. }
        ));
    }

    #[test]
    fn a_manifest_with_an_unknown_parts_shape_is_refused() {
        let mut value: serde_json::Value =
            serde_json::from_slice(&base_manifest().to_json().unwrap()).unwrap();
        value["parts"] = serde_json::json!("model.gguf");
        assert!(matches!(
            Manifest::from_json(&serde_json::to_vec(&value).unwrap()).unwrap_err(),
            ManifestError::Malformed(_)
        ));
    }
}
