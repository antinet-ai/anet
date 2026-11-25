//! The typed-decision bundle (specs/0047, TSV-1): a decision model that answers typed questions,
//! its graph, the graph's weight files, its tokenizer and its configuration, named by the entry
//! file `typed-model.json`.

use crate::manifest::{BundleKind, FileEntry, Manifest, ModelRole};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

pub const TYPED_ENTRY_FILE: &str = "typed-model.json";
pub const TYPED_FORMAT_VERSION: u32 = 1;
pub const TYPED_ENGINE_ONNX: &str = "onnx";
pub const MAX_TYPED_ENTRY_BYTES: u64 = 64 << 10;
pub const MAX_TYPED_MODEL_NAME_BYTES: usize = 128;
pub const MAX_TYPED_DESCRIPTION_BYTES: usize = 4096;
pub const MAX_TYPED_WEIGHT_FILES: usize = 16;

/// What `typed-model.json` says about the bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TypedModelEntry {
    pub format_version: u32,
    /// The name products ask for, such as `largha:v1`.
    pub name: String,
    pub engine: String,
    pub graph: String,
    /// The files the graph reads as external data, under the names the graph gives them.
    pub weights: Vec<String>,
    pub tokenizer: String,
    pub decision: String,
    #[serde(default)]
    pub calibration: Option<String>,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TypedBundleError {
    #[error("The bundle's role is {0}, not typed-decision")]
    Role(String),
    #[error("A typed-decision bundle must be a base bundle")]
    Kind,
    #[error("The bundle's entry is {0:?}, not {TYPED_ENTRY_FILE}")]
    Entry(String),
    #[error("{TYPED_ENTRY_FILE} holds {0} bytes; at most {MAX_TYPED_ENTRY_BYTES} are read")]
    EntryTooLarge(u64),
    #[error("{TYPED_ENTRY_FILE} is not valid JSON of the expected form: {0}")]
    Malformed(String),
    #[error("{TYPED_ENTRY_FILE}'s {field} is not valid: {reason}")]
    Invalid { field: &'static str, reason: String },
}

fn invalid(field: &'static str, reason: impl Into<String>) -> TypedBundleError {
    TypedBundleError::Invalid {
        field,
        reason: reason.into(),
    }
}

/// A typed model name: lowercase letters, digits, `.`, `_` and `-`, with at most one `:` between
/// two non-empty parts, each starting with a letter or a digit.
pub fn check_typed_model_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > MAX_TYPED_MODEL_NAME_BYTES {
        return Err(format!(
            "a model name is 1 to {MAX_TYPED_MODEL_NAME_BYTES} bytes"
        ));
    }
    let parts: Vec<&str> = name.split(':').collect();
    if parts.len() > 2 {
        return Err("a model name holds at most one ':'".to_string());
    }
    for part in parts {
        let starts_well = part
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit());
        let only_allowed = part.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'_' | b'-')
        });
        if !starts_well || !only_allowed {
            return Err(
                "a model name is lowercase letters, digits, '.', '_' and '-', each part starting with a letter or a digit"
                    .to_string(),
            );
        }
    }
    Ok(())
}

impl ModelRole {
    pub const TYPED_DECISION: &'static str = "typed-decision";

    pub fn typed_decision() -> Self {
        ModelRole::new(Self::TYPED_DECISION).expect("typed-decision is a well-formed role")
    }

    pub fn is_typed_decision(&self) -> bool {
        self.as_str() == Self::TYPED_DECISION
    }
}

impl TypedModelEntry {
    pub fn parse(bytes: &[u8]) -> Result<Self, TypedBundleError> {
        let length = bytes.len() as u64;
        if length > MAX_TYPED_ENTRY_BYTES {
            return Err(TypedBundleError::EntryTooLarge(length));
        }
        let entry: TypedModelEntry = serde_json::from_slice(bytes)
            .map_err(|error| TypedBundleError::Malformed(error.to_string()))?;
        entry.validate()?;
        Ok(entry)
    }

    fn validate(&self) -> Result<(), TypedBundleError> {
        if self.format_version != TYPED_FORMAT_VERSION {
            return Err(invalid(
                "format_version",
                format!(
                    "version {} is not supported; this engine reads {TYPED_FORMAT_VERSION}",
                    self.format_version
                ),
            ));
        }
        check_typed_model_name(&self.name).map_err(|reason| invalid("name", reason))?;
        if self.engine != TYPED_ENGINE_ONNX {
            return Err(invalid(
                "engine",
                format!(
                    "{:?} is not an engine this service runs; {TYPED_ENGINE_ONNX} is",
                    self.engine
                ),
            ));
        }
        if !self.graph.ends_with(".onnx") {
            return Err(invalid(
                "graph",
                format!("{:?} is not an .onnx file", self.graph),
            ));
        }
        if self.weights.len() > MAX_TYPED_WEIGHT_FILES {
            return Err(invalid(
                "weights",
                format!(
                    "at most {MAX_TYPED_WEIGHT_FILES} files, not {}",
                    self.weights.len()
                ),
            ));
        }
        if self.description.len() > MAX_TYPED_DESCRIPTION_BYTES {
            return Err(invalid(
                "description",
                format!("at most {MAX_TYPED_DESCRIPTION_BYTES} bytes"),
            ));
        }
        let mut seen = HashSet::new();
        for (field, name) in self.named_files() {
            if name == TYPED_ENTRY_FILE {
                return Err(invalid(field, "must not name the entry itself"));
            }
            if !seen.insert(name) {
                return Err(invalid(field, format!("{name:?} is named twice")));
            }
        }
        Ok(())
    }

    /// Every file the entry names, with the field that names it.
    fn named_files(&self) -> Vec<(&'static str, &str)> {
        let mut files = vec![
            ("graph", self.graph.as_str()),
            ("tokenizer", self.tokenizer.as_str()),
            ("decision", self.decision.as_str()),
        ];
        files.extend(self.weights.iter().map(|name| ("weights", name.as_str())));
        if let Some(calibration) = &self.calibration {
            files.push(("calibration", calibration.as_str()));
        }
        files
    }

    /// Every file the manifest lists is the entry or a file the entry names, and every file the
    /// entry names is listed.
    pub fn check_files(&self, listed: &[FileEntry]) -> Result<(), TypedBundleError> {
        let listed_names: HashSet<&str> = listed.iter().map(|file| file.name.as_str()).collect();
        for (field, name) in self.named_files() {
            if !listed_names.contains(name) {
                return Err(invalid(
                    field,
                    format!("{name:?} is not a file of the bundle"),
                ));
            }
        }
        let named: HashSet<&str> = self
            .named_files()
            .into_iter()
            .map(|(_, name)| name)
            .collect();
        if let Some(stray) = listed
            .iter()
            .map(|file| file.name.as_str())
            .find(|name| *name != TYPED_ENTRY_FILE && !named.contains(name))
        {
            return Err(invalid(
                "files",
                format!("the bundle lists {stray:?}, which the entry does not name"),
            ));
        }
        Ok(())
    }
}

fn check_shape(role: &ModelRole, kind: BundleKind, entry: &str) -> Result<(), TypedBundleError> {
    if !role.is_typed_decision() {
        return Err(TypedBundleError::Role(role.to_string()));
    }
    if kind != BundleKind::Base {
        return Err(TypedBundleError::Kind);
    }
    if entry != TYPED_ENTRY_FILE {
        return Err(TypedBundleError::Entry(entry.to_string()));
    }
    Ok(())
}

/// Checks a manifest and the bytes of its entry, as an import does before the bundle is stored.
pub fn check_typed_manifest(
    manifest: &Manifest,
    entry_bytes: &[u8],
) -> Result<TypedModelEntry, TypedBundleError> {
    check_shape(&manifest.role, manifest.kind, &manifest.entry)?;
    let entry = TypedModelEntry::parse(entry_bytes)?;
    entry.check_files(&manifest.files)?;
    Ok(entry)
}

/// The same check on a bundle the store verified, which is what the service hands to a runner.
pub fn check_typed_bundle(
    bundle: &crate::VerifiedBundle,
) -> Result<TypedModelEntry, TypedBundleError> {
    check_shape(&bundle.role(), bundle.kind(), bundle.entry_name())?;
    let bytes = bundle
        .read_file(TYPED_ENTRY_FILE)
        .map_err(|error| TypedBundleError::Malformed(error.to_string()))?;
    let entry = TypedModelEntry::parse(&bytes)?;
    entry.check_files(bundle.files())?;
    Ok(entry)
}

/// The ONNX Runtime library a typed-decision runner loads, as a signed bundle (specs/0048, TRF-1).
pub const TYPED_RUNTIME_ENTRY_FILE: &str = "typed-runtime.json";
pub const TYPED_RUNTIME_FORMAT_VERSION: u32 = 1;
pub const MAX_TYPED_RUNTIME_ENTRY_BYTES: u64 = 4 << 10;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TypedRuntimeEntry {
    pub format_version: u32,
    /// The platform the library is built for, as `Platform::name` gives it.
    pub platform: String,
    /// The ONNX Runtime release, `1.<minor>.<patch>`.
    pub version: String,
    /// The library file; without `cuda`, the bundle's only other file.
    pub library: String,
    /// The CUDA provider and the NVIDIA libraries a GPU build carries (specs/0111, GDR-1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda: Option<TypedRuntimeCuda>,
}

/// The files beside the library of ONNX Runtime's GPU build: its provider libraries, and the
/// NVIDIA libraries in the order the runner loads them (specs/0111, GDR-1 and GDR-5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TypedRuntimeCuda {
    pub providers: Vec<String>,
    pub libraries: Vec<String>,
}

fn is_plain_file_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains(['/', '\\', '\0', ':'])
        && !name.starts_with('.')
        && name != TYPED_RUNTIME_ENTRY_FILE
}

impl ModelRole {
    pub const TYPED_DECISION_RUNTIME: &'static str = "typed-decision-runtime";

    pub fn typed_decision_runtime() -> Self {
        ModelRole::new(Self::TYPED_DECISION_RUNTIME)
            .expect("typed-decision-runtime is a well-formed role")
    }

    pub fn is_typed_decision_runtime(&self) -> bool {
        self.as_str() == Self::TYPED_DECISION_RUNTIME
    }
}

fn is_release_version(version: &str) -> bool {
    let parts: Vec<&str> = version.split('.').collect();
    parts.len() == 3
        && parts[0] == "1"
        && parts[1..].iter().all(|part| {
            !part.is_empty() && part.len() <= 4 && part.bytes().all(|byte| byte.is_ascii_digit())
        })
}

impl TypedRuntimeEntry {
    pub fn parse(bytes: &[u8]) -> Result<Self, TypedBundleError> {
        let length = bytes.len() as u64;
        if length > MAX_TYPED_RUNTIME_ENTRY_BYTES {
            return Err(TypedBundleError::Malformed(format!(
                "{TYPED_RUNTIME_ENTRY_FILE} holds {length} bytes; at most {MAX_TYPED_RUNTIME_ENTRY_BYTES} are read"
            )));
        }
        let entry: TypedRuntimeEntry = serde_json::from_slice(bytes)
            .map_err(|error| TypedBundleError::Malformed(error.to_string()))?;
        if entry.format_version != TYPED_RUNTIME_FORMAT_VERSION {
            return Err(invalid(
                "format_version",
                format!(
                    "version {} is not supported; this engine reads {TYPED_RUNTIME_FORMAT_VERSION}",
                    entry.format_version
                ),
            ));
        }
        if crate::platform::Platform::parse(&entry.platform).is_none() {
            return Err(invalid(
                "platform",
                format!("{:?} is not a platform the engine runs on", entry.platform),
            ));
        }
        if !is_release_version(&entry.version) {
            return Err(invalid(
                "version",
                format!(
                    "{:?} is not an ONNX Runtime release such as 1.28.0",
                    entry.version
                ),
            ));
        }
        if !is_plain_file_name(&entry.library) {
            return Err(invalid(
                "library",
                format!("{:?} is not a plain file name", entry.library),
            ));
        }
        if let Some(cuda) = &entry.cuda {
            if cuda.providers.is_empty() || cuda.libraries.is_empty() {
                return Err(invalid(
                    "cuda",
                    "a CUDA runtime names its providers and its NVIDIA libraries".to_string(),
                ));
            }
            let mut seen = std::collections::BTreeSet::from([entry.library.as_str()]);
            for name in cuda.providers.iter().chain(&cuda.libraries) {
                if !is_plain_file_name(name) {
                    return Err(invalid(
                        "cuda",
                        format!("{name:?} is not a plain file name"),
                    ));
                }
                if !seen.insert(name.as_str()) {
                    return Err(invalid("cuda", format!("{name:?} is named twice")));
                }
            }
        }
        Ok(entry)
    }

    /// Every file the runner is handed: the library, then the CUDA files when the build has them.
    pub fn runtime_files(&self) -> Vec<&str> {
        let mut files = vec![self.library.as_str()];
        if let Some(cuda) = &self.cuda {
            files.extend(cuda.providers.iter().map(String::as_str));
            files.extend(cuda.libraries.iter().map(String::as_str));
        }
        files
    }

    /// The bundle lists exactly the entry and the runtime's files.
    pub fn check_files(&self, listed: &[FileEntry]) -> Result<(), TypedBundleError> {
        let mut names: Vec<&str> = listed.iter().map(|file| file.name.as_str()).collect();
        names.sort_unstable();
        let mut expected = self.runtime_files();
        expected.push(TYPED_RUNTIME_ENTRY_FILE);
        expected.sort_unstable();
        if names != expected {
            return Err(invalid(
                "files",
                format!("the bundle lists {names:?}; a runtime bundle holds exactly {expected:?}"),
            ));
        }
        Ok(())
    }
}

/// Checks a verified runtime bundle (TRF-1).
pub fn check_typed_runtime_bundle(
    bundle: &crate::VerifiedBundle,
) -> Result<TypedRuntimeEntry, TypedBundleError> {
    if !bundle.role().is_typed_decision_runtime() {
        return Err(TypedBundleError::Role(bundle.role().to_string()));
    }
    if bundle.kind() != BundleKind::Base {
        return Err(TypedBundleError::Kind);
    }
    if bundle.entry_name() != TYPED_RUNTIME_ENTRY_FILE {
        return Err(TypedBundleError::Entry(bundle.entry_name().to_string()));
    }
    let bytes = bundle
        .read_file(TYPED_RUNTIME_ENTRY_FILE)
        .map_err(|error| TypedBundleError::Malformed(error.to_string()))?;
    let entry = TypedRuntimeEntry::parse(&bytes)?;
    entry.check_files(bundle.files())?;
    Ok(entry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::digest::Sha256Digest;
    use serde_json::json;

    fn cuda_entry() -> serde_json::Value {
        json!({
            "format_version": 1,
            "platform": "linux-x86_64",
            "version": "1.28.0",
            "library": "libonnxruntime.so.1.28.0",
            "cuda": {
                "providers": ["libonnxruntime_providers_shared.so", "libonnxruntime_providers_cuda.so"],
                "libraries": ["libcudart.so.13", "libcublasLt.so.13", "libcublas.so.13"]
            }
        })
    }

    /// specs/0111 GDR-1: a CUDA runtime lists exactly its library, providers and NVIDIA
    /// libraries; repeated, pathed or missing names are refused.
    #[test]
    fn a_cuda_runtime_lists_exactly_its_files() {
        let entry = TypedRuntimeEntry::parse(&serde_json::to_vec(&cuda_entry()).unwrap()).unwrap();
        assert_eq!(entry.runtime_files().len(), 6);
        let mut names = entry.runtime_files();
        names.push(TYPED_RUNTIME_ENTRY_FILE);
        entry.check_files(&listed(&names)).unwrap();
        assert!(
            entry
                .check_files(&listed(&names[..names.len() - 2]))
                .is_err()
        );
        let mut repeated = cuda_entry();
        repeated["cuda"]["libraries"] = json!(["libcudart.so.13", "libcudart.so.13"]);
        assert!(TypedRuntimeEntry::parse(&serde_json::to_vec(&repeated).unwrap()).is_err());
        let mut pathed = cuda_entry();
        pathed["cuda"]["providers"] = json!(["../libonnxruntime_providers_cuda.so"]);
        assert!(TypedRuntimeEntry::parse(&serde_json::to_vec(&pathed).unwrap()).is_err());
        let mut empty = cuda_entry();
        empty["cuda"]["libraries"] = json!([]);
        assert!(TypedRuntimeEntry::parse(&serde_json::to_vec(&empty).unwrap()).is_err());
        let mut library_again = cuda_entry();
        library_again["cuda"]["libraries"] = json!(["libonnxruntime.so.1.28.0"]);
        assert!(TypedRuntimeEntry::parse(&serde_json::to_vec(&library_again).unwrap()).is_err());
    }

    fn listed(names: &[&str]) -> Vec<FileEntry> {
        names
            .iter()
            .map(|name| FileEntry {
                name: name.to_string(),
                size: 1,
                sha256: Sha256Digest::of_bytes(name.as_bytes()),
            })
            .collect()
    }

    fn entry_json() -> serde_json::Value {
        json!({
            "format_version": 1,
            "name": "largha:v1",
            "engine": "onnx",
            "graph": "model.onnx",
            "weights": ["sha256-weights"],
            "tokenizer": "tokenizer.json",
            "decision": "decision.json",
            "calibration": "calibration.json",
            "description": "A decision model.",
        })
    }

    fn all_files() -> Vec<FileEntry> {
        listed(&[
            TYPED_ENTRY_FILE,
            "model.onnx",
            "sha256-weights",
            "tokenizer.json",
            "decision.json",
            "calibration.json",
        ])
    }

    fn parsed(value: serde_json::Value) -> Result<TypedModelEntry, TypedBundleError> {
        TypedModelEntry::parse(&serde_json::to_vec(&value).unwrap())
    }

    #[test]
    fn a_valid_entry_names_every_file() {
        let entry = parsed(entry_json()).unwrap();
        assert_eq!(entry.name, "largha:v1");
        entry.check_files(&all_files()).unwrap();
    }

    #[test]
    fn missing_unknown_and_bad_fields_are_refused_by_name() {
        let mut missing = entry_json();
        missing.as_object_mut().unwrap().remove("tokenizer");
        assert!(
            matches!(parsed(missing), Err(TypedBundleError::Malformed(reason)) if reason.contains("tokenizer"))
        );
        let mut unknown = entry_json();
        unknown["device"] = json!("gpu");
        assert!(
            matches!(parsed(unknown), Err(TypedBundleError::Malformed(reason)) if reason.contains("device"))
        );
        let cases: [(&str, serde_json::Value, &str); 6] = [
            ("format_version", json!(2), "format_version"),
            ("name", json!("Largha"), "name"),
            ("name", json!("a:b:c"), "name"),
            ("engine", json!("gguf"), "engine"),
            ("graph", json!("model.bin"), "graph"),
            ("decision", json!("model.onnx"), "decision"),
        ];
        for (key, value, field) in cases {
            let mut changed = entry_json();
            changed[key] = value;
            assert!(
                matches!(parsed(changed.clone()), Err(TypedBundleError::Invalid { field: found, .. }) if found == field),
                "{changed}"
            );
        }
    }

    #[test]
    fn unlisted_and_stray_files_are_refused() {
        let entry = parsed(entry_json()).unwrap();
        let without_weights = listed(&[
            TYPED_ENTRY_FILE,
            "model.onnx",
            "tokenizer.json",
            "decision.json",
            "calibration.json",
        ]);
        assert!(matches!(
            entry.check_files(&without_weights),
            Err(TypedBundleError::Invalid {
                field: "weights",
                ..
            })
        ));
        let mut with_stray = all_files();
        with_stray.extend(listed(&["notes.txt"]));
        assert!(matches!(
            entry.check_files(&with_stray),
            Err(TypedBundleError::Invalid { field: "files", .. })
        ));
    }

    #[test]
    fn model_names() {
        for good in [
            "largha",
            "largha:v1",
            "laya:multilingual",
            "d3:0.8b",
            "a_b-c.d",
        ] {
            assert!(check_typed_model_name(good).is_ok(), "{good}");
        }
        for bad in [
            "",
            "Largha",
            "a::b",
            ":a",
            "a:",
            "-a",
            "a/b",
            "a b",
            &"x".repeat(129),
        ] {
            assert!(check_typed_model_name(bad).is_err(), "{bad:?}");
        }
    }

    fn runtime_json() -> serde_json::Value {
        json!({
            "format_version": 1,
            "platform": "macos-aarch64",
            "version": "1.28.0",
            "library": "libonnxruntime.1.28.0.dylib",
        })
    }

    fn parsed_runtime(value: serde_json::Value) -> Result<TypedRuntimeEntry, TypedBundleError> {
        TypedRuntimeEntry::parse(&serde_json::to_vec(&value).unwrap())
    }

    #[test]
    fn a_runtime_entry_names_its_one_library() {
        let entry = parsed_runtime(runtime_json()).unwrap();
        entry
            .check_files(&listed(&[
                TYPED_RUNTIME_ENTRY_FILE,
                "libonnxruntime.1.28.0.dylib",
            ]))
            .unwrap();
        let extra = listed(&[
            TYPED_RUNTIME_ENTRY_FILE,
            "libonnxruntime.1.28.0.dylib",
            "other.so",
        ]);
        assert!(matches!(
            entry.check_files(&extra),
            Err(TypedBundleError::Invalid { field: "files", .. })
        ));
        let missing = listed(&[TYPED_RUNTIME_ENTRY_FILE]);
        assert!(matches!(
            entry.check_files(&missing),
            Err(TypedBundleError::Invalid { field: "files", .. })
        ));
    }

    #[test]
    fn bad_runtime_entries_are_refused_by_name() {
        let mut unknown = runtime_json();
        unknown["providers"] = json!(["cuda"]);
        assert!(
            matches!(parsed_runtime(unknown), Err(TypedBundleError::Malformed(reason)) if reason.contains("providers"))
        );
        let mut missing = runtime_json();
        missing.as_object_mut().unwrap().remove("library");
        assert!(
            matches!(parsed_runtime(missing), Err(TypedBundleError::Malformed(reason)) if reason.contains("library"))
        );
        let cases: [(&str, serde_json::Value, &str); 7] = [
            ("format_version", json!(2), "format_version"),
            ("platform", json!("freebsd-x86_64"), "platform"),
            ("version", json!("2.0.0"), "version"),
            ("version", json!("1.28"), "version"),
            ("version", json!("1.28.0-rc1"), "version"),
            ("library", json!("../libonnxruntime.so"), "library"),
            ("library", json!(TYPED_RUNTIME_ENTRY_FILE), "library"),
        ];
        for (key, value, field) in cases {
            let mut changed = runtime_json();
            changed[key] = value;
            assert!(
                matches!(parsed_runtime(changed.clone()), Err(TypedBundleError::Invalid { field: found, .. }) if found == field),
                "{changed}"
            );
        }
    }
}
