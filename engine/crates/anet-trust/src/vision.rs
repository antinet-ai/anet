//! What a vision model bundle is (specs/0032, VMT-2): its role names the
//! model's algorithm code and the chip it was built for, and it holds the
//! model's `config.json`, one model file of that chip's format, the vendor's
//! change report and optionally its provenance. The service checks this
//! before a bundle is imported, activated or handed to the vision worker,
//! and the worker checks it again.

use crate::errors::VisionBundleError;
use crate::manifest::{BundleKind, FileEntry, Manifest, ModelRole};
use serde_json::Value;

pub const VISION_ROLE_PREFIX: &str = "vision-";
pub const VISION_CONFIG_FILE: &str = "config.json";
pub const VISION_CHANGE_REPORT_FILE: &str = "change-report.md";
pub const VISION_PROVENANCE_FILE: &str = "provenance.json";
pub const MAX_VISION_CONFIG_BYTES: u64 = 1 << 20;
pub const MAX_VISION_REPORT_BYTES: u64 = 64 << 10;
const MAX_ALGORITHM_CODE_DIGITS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum VisionChip {
    Bm1688,
    Cv186x,
    Rk3576,
    Rv1126b,
    X86,
}

impl VisionChip {
    pub const ALL: [VisionChip; 5] = [
        VisionChip::Bm1688,
        VisionChip::Cv186x,
        VisionChip::Rk3576,
        VisionChip::Rv1126b,
        VisionChip::X86,
    ];

    /// The name in roles, on the command line and in the worker's greeting.
    pub fn name(self) -> &'static str {
        match self {
            VisionChip::Bm1688 => "bm1688",
            VisionChip::Cv186x => "cv186x",
            VisionChip::Rk3576 => "rk3576",
            VisionChip::Rv1126b => "rv1126b",
            VisionChip::X86 => "x86",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|chip| chip.name() == name)
    }

    /// The `chip_type` a model's `config.json` names.
    pub fn config_chip_type(self) -> &'static str {
        match self {
            VisionChip::Bm1688 => "BM1688",
            VisionChip::Cv186x => "CV186X",
            VisionChip::Rk3576 => "RK3576",
            VisionChip::Rv1126b => "RV1126B",
            VisionChip::X86 => "X86",
        }
    }

    /// The extension of the model files this chip's backend loads.
    pub fn model_extension(self) -> &'static str {
        match self {
            VisionChip::Bm1688 | VisionChip::Cv186x => ".nn",
            VisionChip::Rk3576 | VisionChip::Rv1126b => ".rknn",
            VisionChip::X86 => ".onnx",
        }
    }
}

impl std::fmt::Display for VisionChip {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

/// A vision role taken apart: `vision-<algorithm code>-<chip>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionRole {
    algorithm_code: String,
    chip: VisionChip,
}

impl VisionRole {
    pub fn new(algorithm_code: &str, chip: VisionChip) -> Result<Self, VisionBundleError> {
        let well_formed = !algorithm_code.is_empty()
            && algorithm_code.len() <= MAX_ALGORITHM_CODE_DIGITS
            && algorithm_code.bytes().all(|byte| byte.is_ascii_digit());
        if !well_formed {
            return Err(VisionBundleError::AlgorithmCode(algorithm_code.to_string()));
        }
        Ok(Self {
            algorithm_code: algorithm_code.to_string(),
            chip,
        })
    }

    /// The vision role a bundle's role names, or `None` for a role that is
    /// not a vision role at all.
    pub fn of(role: &ModelRole) -> Option<Result<Self, VisionBundleError>> {
        let rest = role.as_str().strip_prefix(VISION_ROLE_PREFIX)?;
        let parsed = match rest.rsplit_once('-') {
            Some((code, chip_name)) => match VisionChip::from_name(chip_name) {
                Some(chip) => Self::new(code, chip),
                None => Err(VisionBundleError::Chip(chip_name.to_string())),
            },
            None => Err(VisionBundleError::Role(role.to_string())),
        };
        Some(parsed)
    }

    pub fn algorithm_code(&self) -> &str {
        &self.algorithm_code
    }

    pub fn chip(&self) -> VisionChip {
        self.chip
    }

    pub fn to_model_role(&self) -> ModelRole {
        ModelRole::new(format!(
            "{VISION_ROLE_PREFIX}{}-{}",
            self.algorithm_code,
            self.chip.name()
        ))
        .expect("a vision role is digits, a chip name and hyphens")
    }
}

/// The most data files one vision bundle holds (specs/0041, VMF-1).
pub const MAX_VISION_DATA_FILES: usize = 16;
const MAX_VISION_FILE_NAME_BYTES: usize = 128;

/// The files of a vision bundle, named by what they are: the primary
/// model file, which the backends load, and the other data files a model
/// reads beside it, in manifest order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionBundleFiles {
    pub role: VisionRole,
    pub model_file: String,
    pub model_bytes: u64,
    pub config_bytes: u64,
    pub other_files: Vec<(String, u64)>,
}

impl VisionBundleFiles {
    /// The bytes the worker holds for this model.
    pub fn handed_bytes(&self) -> u64 {
        self.other_files.iter().fold(
            self.model_bytes.saturating_add(self.config_bytes),
            |sum, (_, size)| sum.saturating_add(*size),
        )
    }

    fn holds(&self, name: &str) -> bool {
        name == self.model_file || self.other_files.iter().any(|(other, _)| other == name)
    }
}

/// Checks a manifest against the vision bundle shape. The bytes of
/// `config.json` are checked apart, by `check_vision_config`, once they are
/// at hand.
pub fn check_vision_manifest(manifest: &Manifest) -> Result<VisionBundleFiles, VisionBundleError> {
    check_vision_shape(
        &manifest.role,
        manifest.kind,
        &manifest.entry,
        &manifest.files,
    )
}

/// The same check on a bundle the store verified, which is what the
/// service hands to the worker.
pub fn check_vision_bundle(
    bundle: &crate::VerifiedBundle,
) -> Result<VisionBundleFiles, VisionBundleError> {
    check_vision_shape(
        &bundle.role(),
        bundle.kind(),
        bundle.entry_name(),
        bundle.files(),
    )
}

fn check_vision_shape(
    role: &ModelRole,
    kind: BundleKind,
    entry: &str,
    files: &[FileEntry],
) -> Result<VisionBundleFiles, VisionBundleError> {
    let role = VisionRole::of(role).ok_or_else(|| VisionBundleError::Role(role.to_string()))??;
    if kind != BundleKind::Base {
        return Err(VisionBundleError::Shape(
            "a vision model is a base bundle".to_string(),
        ));
    }
    if entry != VISION_CONFIG_FILE {
        return Err(VisionBundleError::Shape(format!(
            "its entry must be {VISION_CONFIG_FILE}"
        )));
    }
    let listed: Vec<(&str, u64)> = files
        .iter()
        .map(|file| (file.name.as_str(), file.size))
        .collect();
    check_vision_files(role, &listed, true)
}

fn is_data_file_name(name: &str) -> bool {
    (1..=MAX_VISION_FILE_NAME_BYTES).contains(&name.len())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_'))
        && !name.starts_with('.')
}

/// Sorts a vision model's files into the bundle's parts (VMF-1).
/// `report_required` is false only for a model directory not yet signed,
/// whose change report is given apart.
pub fn check_vision_files(
    role: VisionRole,
    files: &[(&str, u64)],
    report_required: bool,
) -> Result<VisionBundleFiles, VisionBundleError> {
    let shape = |reason: String| Err(VisionBundleError::Shape(reason));
    let mut config_bytes = None;
    let mut report_present = false;
    let mut data: Vec<(String, u64)> = Vec::new();
    for &(name, size) in files {
        match name {
            VISION_CONFIG_FILE => {
                if size > MAX_VISION_CONFIG_BYTES {
                    return shape(format!(
                        "{VISION_CONFIG_FILE} is larger than {MAX_VISION_CONFIG_BYTES} bytes"
                    ));
                }
                config_bytes = Some(size);
            }
            VISION_CHANGE_REPORT_FILE | VISION_PROVENANCE_FILE => {
                if size > MAX_VISION_REPORT_BYTES {
                    return shape(format!(
                        "{name} is larger than {MAX_VISION_REPORT_BYTES} bytes"
                    ));
                }
                report_present |= name == VISION_CHANGE_REPORT_FILE;
            }
            other if is_data_file_name(other) => data.push((other.to_string(), size)),
            other => {
                return shape(format!(
                    "{other:?} is not a plain file name of letters, digits, '.', '-' or '_'"
                ));
            }
        }
    }
    let config_bytes = match config_bytes {
        Some(bytes) => bytes,
        None => return shape(format!("{VISION_CONFIG_FILE} is missing")),
    };
    if report_required && !report_present {
        return shape(format!("{VISION_CHANGE_REPORT_FILE} is missing"));
    }
    if data.len() > MAX_VISION_DATA_FILES {
        return shape(format!(
            "it holds {} data files, more than {MAX_VISION_DATA_FILES}",
            data.len()
        ));
    }
    let extension = role.chip.model_extension();
    let models: Vec<usize> = data
        .iter()
        .enumerate()
        .filter(|(_, (name, _))| name.ends_with(extension))
        .map(|(index, _)| index)
        .collect();
    let primary_name = format!("model{extension}");
    let primary = match models.as_slice() {
        [] => return shape(format!("no {extension} model file is listed")),
        [only] => *only,
        _ => match data.iter().position(|(name, _)| *name == primary_name) {
            Some(index) => index,
            None => {
                return shape(format!(
                    "it holds several {extension} files, so the primary one must be named {primary_name}"
                ));
            }
        },
    };
    let (model_file, model_bytes) = data.remove(primary);
    Ok(VisionBundleFiles {
        role,
        model_file,
        model_bytes,
        config_bytes,
        other_files: data,
    })
}

/// Checks that a model's `config.json` agrees with its role and its files:
/// the same algorithm code and chip, at least one network, and every file
/// a network names among the bundle's data files (VMF-2), so the worker
/// never resolves a file outside the signed set.
pub fn check_vision_config(
    files: &VisionBundleFiles,
    config: &[u8],
) -> Result<(), VisionBundleError> {
    let role = &files.role;
    let config_error = |reason: String| Err(VisionBundleError::Config(reason));
    let document: Value = match serde_json::from_slice(config) {
        Ok(document) => document,
        Err(error) => return config_error(format!("it is not JSON: {error}")),
    };
    let text = |field: &str| document.get(field).and_then(Value::as_str);
    match text("algorithm_code") {
        Some(code) if code == role.algorithm_code => {}
        found => {
            return config_error(format!(
                "algorithm_code is {found:?}, the role names {}",
                role.algorithm_code
            ));
        }
    }
    match text("chip_type") {
        Some(chip) if chip == role.chip.config_chip_type() => {}
        found => {
            return config_error(format!(
                "chip_type is {found:?}, the role names {}",
                role.chip.config_chip_type()
            ));
        }
    }
    let networks = match document.get("models").and_then(Value::as_array) {
        Some(networks) if !networks.is_empty() => networks,
        _ => return config_error("it lists no networks".to_string()),
    };
    for network in networks {
        let named = [
            network.get("file_name"),
            network
                .get("params")
                .and_then(|params| params.get("character_table_file")),
        ];
        for value in named.into_iter().flatten() {
            match value {
                Value::String(name) if name.is_empty() || files.holds(name) => {}
                other => {
                    return config_error(format!(
                        "a network names {other}, which is not a data file of the bundle"
                    ));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::digest::Sha256Digest;
    use crate::manifest::MANIFEST_FORMAT_VERSION;

    fn entry(name: &str, size: u64) -> FileEntry {
        FileEntry {
            name: name.to_string(),
            size,
            sha256: Sha256Digest::of_bytes(name.as_bytes()),
        }
    }

    fn manifest(role: &str, files: Vec<FileEntry>) -> Manifest {
        Manifest {
            format_version: MANIFEST_FORMAT_VERSION,
            role: ModelRole::new(role).unwrap(),
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry: VISION_CONFIG_FILE.to_string(),
            files,
        }
    }

    fn standard_files() -> Vec<FileEntry> {
        vec![
            entry(VISION_CONFIG_FILE, 1470),
            entry("model.rknn", 2_139_966),
            entry(VISION_CHANGE_REPORT_FILE, 200),
        ]
    }

    #[test]
    fn roles_name_a_code_and_a_chip() {
        let role = ModelRole::new("vision-7982161-rv1126b").unwrap();
        let vision = VisionRole::of(&role).unwrap().unwrap();
        assert_eq!(vision.algorithm_code(), "7982161");
        assert_eq!(vision.chip(), VisionChip::Rv1126b);
        assert_eq!(vision.to_model_role(), role);
        assert!(VisionRole::of(&ModelRole::explanation()).is_none());
        for refused in [
            "vision-rv1126b",
            "vision-12345678901234567-x86",
            "vision-12a-x86",
            "vision-1-arm",
            "vision-1",
        ] {
            let role = ModelRole::new(refused).unwrap();
            assert!(
                matches!(VisionRole::of(&role), Some(Err(_))),
                "{refused} was accepted"
            );
        }
        assert!(VisionRole::new("", VisionChip::X86).is_err());
        assert!(VisionRole::new("1234567890123456", VisionChip::X86).is_ok());
    }

    #[test]
    fn the_shape_is_one_model_its_config_and_a_change_report() {
        let files =
            check_vision_manifest(&manifest("vision-7982161-rv1126b", standard_files())).unwrap();
        assert_eq!(files.model_file, "model.rknn");
        assert_eq!(files.model_bytes, 2_139_966);
        assert_eq!(files.config_bytes, 1470);
        let mut with_provenance = standard_files();
        with_provenance.push(entry(VISION_PROVENANCE_FILE, 10));
        assert!(
            check_vision_manifest(&manifest("vision-7982161-rv1126b", with_provenance)).is_ok()
        );

        let mut several = standard_files();
        several.push(entry("vision.rknn", 5));
        several.push(entry("tokenizer.json", 7));
        let files = check_vision_manifest(&manifest("vision-7982161-rv1126b", several)).unwrap();
        assert_eq!(files.model_file, "model.rknn");
        assert_eq!(
            files.other_files,
            vec![
                ("vision.rknn".to_string(), 5),
                ("tokenizer.json".to_string(), 7)
            ]
        );
        assert_eq!(files.handed_bytes(), 2_139_966 + 1470 + 12);

        type Change = Box<dyn Fn(&mut Manifest)>;
        let refused: Vec<(&str, Change)> = vec![
            ("an adapter", Box::new(|m| m.kind = BundleKind::Adapter)),
            (
                "another entry",
                Box::new(|m| m.entry = "model.rknn".to_string()),
            ),
            (
                "no config",
                Box::new(|m| m.files.retain(|f| f.name != VISION_CONFIG_FILE)),
            ),
            (
                "no change report",
                Box::new(|m| m.files.retain(|f| f.name != VISION_CHANGE_REPORT_FILE)),
            ),
            (
                "no model",
                Box::new(|m| m.files.retain(|f| f.name != "model.rknn")),
            ),
            (
                "two models, neither named model.rknn",
                Box::new(|m| {
                    m.files[1].name = "first.rknn".to_string();
                    m.files.push(entry("second.rknn", 1));
                }),
            ),
            (
                "a path as a name",
                Box::new(|m| m.files.push(entry("a/b.json", 1))),
            ),
            (
                "a hidden name",
                Box::new(|m| m.files.push(entry(".env", 1))),
            ),
            (
                "more data files than allowed",
                Box::new(|m| {
                    for index in 0..MAX_VISION_DATA_FILES {
                        m.files.push(entry(&format!("part{index}.bin"), 1));
                    }
                }),
            ),
            (
                "only a model of another chip",
                Box::new(|m| m.files[1].name = "model.nn".to_string()),
            ),
            (
                "an oversized report",
                Box::new(|m| m.files[2].size = MAX_VISION_REPORT_BYTES + 1),
            ),
            (
                "an oversized config",
                Box::new(|m| m.files[0].size = MAX_VISION_CONFIG_BYTES + 1),
            ),
            (
                "a role that is not a vision role",
                Box::new(|m| m.role = ModelRole::explanation()),
            ),
        ];
        for (what, change) in refused {
            let mut refused = manifest("vision-7982161-rv1126b", standard_files());
            change(&mut refused);
            assert!(
                check_vision_manifest(&refused).is_err(),
                "{what} was accepted"
            );
        }
    }

    #[test]
    fn the_config_must_agree_with_the_role_and_name_only_its_files() {
        let role = VisionRole::new("7982161", VisionChip::Rv1126b).unwrap();
        let files = check_vision_files(
            role,
            &[
                (VISION_CONFIG_FILE, 10),
                ("model.rknn", 10),
                ("head.rknn", 10),
                ("table.txt", 10),
            ],
            false,
        )
        .unwrap();
        let config = |code: &str, chip: &str, networks: &str| {
            format!(r#"{{"algorithm_code":"{code}","chip_type":"{chip}","models":[{networks}]}}"#)
        };
        for accepted in [
            r#"{"name":"helmet","file_name":""}"#,
            r#"{"name":"a"}"#,
            r#"{"file_name":"model.rknn"},{"file_name":"head.rknn","params":{"character_table_file":"table.txt"}}"#,
        ] {
            assert!(
                check_vision_config(&files, config("7982161", "RV1126B", accepted).as_bytes())
                    .is_ok(),
                "{accepted}"
            );
        }
        let network = r#"{"name":"helmet","file_name":""}"#;
        for (what, refused) in [
            ("another code", config("9275710", "RV1126B", network)),
            ("another chip", config("7982161", "RK3576", network)),
            ("no network", config("7982161", "RV1126B", "")),
            (
                "a file outside the bundle",
                config("7982161", "RV1126B", r#"{"file_name":"other.rknn"}"#),
            ),
            (
                "a table outside the bundle",
                config(
                    "7982161",
                    "RV1126B",
                    r#"{"params":{"character_table_file":"../etc/passwd"}}"#,
                ),
            ),
            ("not JSON", "{".to_string()),
            (
                "a number as the code",
                r#"{"algorithm_code":7982161}"#.to_string(),
            ),
        ] {
            assert!(
                check_vision_config(&files, refused.as_bytes()).is_err(),
                "{what} was accepted"
            );
        }
    }
}
