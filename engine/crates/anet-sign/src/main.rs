mod cuda_runtime;
mod micro_model;

use anet_trust::TypedRuntimeEntry;
use anet_trust::errors::{DigestError, KeyError, SignError, VisionBundleError};
use anet_trust::sign::{BundleSpec, sign_bundle_directory};
use anet_trust::{BundleKind, ModelRole, Sha256Digest, SignerKeyPair};
use serde::de::DeserializeOwned;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "usage:
  anet-sign keygen <new key directory>
  anet-sign bundle <bundle directory> --key <signing-key.json> --role <kebab-case name: explanation, inference-runtime or an application's>
                   --kind <base|adapter> --version <number> --entry <file name> [--base <bundle digest>]
  anet-sign runtime <unpacked OpenVINO archive> --platform <linux-x86_64|linux-aarch64|macos-aarch64|windows-x86_64> [--devices cpu,gpu,npu]
                    --out <new bundle directory> --key <signing-key.json> --version <number>
  anet-sign typed-runtime <unpacked ONNX Runtime archive> --platform <linux-x86_64|linux-aarch64|macos-aarch64|windows-x86_64>
                          --out <new bundle directory> --key <signing-key.json> --version <number>
                          [--cuda-libraries <folder of the NVIDIA libraries, files under their SONAMEs>]
  anet-sign vision <model directory with config.json and one model file> --key <signing-key.json> --version <number>
                   --change-report <file> [--provenance <file>] --out <new bundle directory>
  anet-sign vision-archive <vision install directory> <new archive file>
  anet-sign micro-model <model file> --key <signing-key.json> --out <new signature file> [--public-out <new device key file>]";

const SIGNING_KEY_FILE: &str = "signing-key.json";
const PUBLIC_KEY_FILE: &str = "public-key.json";

#[derive(Debug, thiserror::Error)]
enum CliError {
    #[error("{0}\n\n{USAGE}")]
    Usage(String),
    #[error(transparent)]
    Key(#[from] KeyError),
    #[error(transparent)]
    Sign(#[from] SignError),
    #[error(transparent)]
    Digest(#[from] DigestError),
    #[error(transparent)]
    Package(#[from] anet_decide::package::PackageError),
    #[error(transparent)]
    Vision(#[from] VisionBundleError),
    #[error(transparent)]
    Manifest(#[from] anet_trust::errors::ManifestError),
    #[error(transparent)]
    Verify(#[from] anet_trust::errors::VerifyError),
    #[error(transparent)]
    VisionArchive(#[from] anet_trust::vision_archive::VisionArchiveError),
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("anet-sign: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: &[String]) -> Result<(), CliError> {
    match arguments {
        [command, key_directory] if command == "keygen" => generate_key(Path::new(key_directory)),
        [command, bundle_directory, options @ ..] if command == "bundle" => {
            sign_bundle(Path::new(bundle_directory), options)
        }
        [command, archive, options @ ..] if command == "runtime" => {
            package_runtime(Path::new(archive), options)
        }
        [command, archive, options @ ..] if command == "typed-runtime" => {
            package_typed_runtime(Path::new(archive), options)
        }
        [command, model_directory, options @ ..] if command == "vision" => {
            sign_vision_model(Path::new(model_directory), options)
        }
        [command, model, options @ ..] if command == "micro-model" => {
            micro_model::sign(Path::new(model), options)
        }
        [command, install_directory, archive] if command == "vision-archive" => {
            write_vision_archive(Path::new(install_directory), Path::new(archive))
        }
        _ => Err(CliError::Usage(
            "unknown command or wrong arguments".to_string(),
        )),
    }
}

/// The vision tier's install tree as the archive an engine release carries
/// (specs/0036, VRL-3). The archive is a new file; one that fails is removed,
/// so nothing half written is left to be signed.
#[cfg(not(unix))]
fn write_vision_archive(_install_directory: &Path, _archive: &Path) -> Result<(), CliError> {
    Err(CliError::Usage(
        "vision-archive runs on Linux and macOS only: the vision tier is built and installed there"
            .to_string(),
    ))
}

#[cfg(unix)]
fn write_vision_archive(install_directory: &Path, archive: &Path) -> Result<(), CliError> {
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(archive)
        .map_err(|source| CliError::Io {
            action: "create",
            path: archive.to_path_buf(),
            source,
        })?;
    let mut writer = std::io::BufWriter::new(file);
    let written = anet_trust::vision_archive::write_archive(install_directory, &mut writer)
        .map_err(CliError::from)
        .and_then(|()| {
            writer
                .into_inner()
                .map_err(|error| CliError::Io {
                    action: "write",
                    path: archive.to_path_buf(),
                    source: error.into_error(),
                })?
                .sync_all()
                .map_err(|source| CliError::Io {
                    action: "sync",
                    path: archive.to_path_buf(),
                    source,
                })
        });
    if let Err(error) = written {
        fs::remove_file(archive).map_err(|source| CliError::Io {
            action: "remove the partial archive",
            path: archive.to_path_buf(),
            source,
        })?;
        return Err(error);
    }
    println!("{}", archive.display());
    Ok(())
}

/// Writes a new signer into a directory that must not exist yet, so an
/// existing key can never be overwritten by mistake. Both files are written
/// in a private folder beside it, which is renamed into place whole: a run
/// cut off part-way leaves no half-written key directory that a retry would
/// refuse, only that folder, which the next run replaces (specs/0144,
/// LCF-26).
fn generate_key(key_directory: &Path) -> Result<(), CliError> {
    let key_pair = SignerKeyPair::generate()?;
    let secret_json = key_pair.to_secret_json()?;
    let public_json = key_pair.public_keys()?.to_json()?;

    if path_exists(key_directory)? {
        return Err(CliError::Io {
            action: "create",
            path: key_directory.to_path_buf(),
            source: std::io::Error::from(std::io::ErrorKind::AlreadyExists),
        });
    }
    let staging = key_staging_directory(key_directory)?;
    if path_exists(&staging)? {
        fs::remove_dir_all(&staging)
            .map_err(io_error("remove the cut-off key folder", &staging))?;
    }
    create_key_directory(&staging)?;
    let written = write_new_file(&staging.join(SIGNING_KEY_FILE), &secret_json, 0o600)
        .and_then(|()| write_new_file(&staging.join(PUBLIC_KEY_FILE), &public_json, 0o644))
        .and_then(|()| {
            fs::rename(&staging, key_directory).map_err(io_error("move into place", key_directory))
        });
    if let Err(error) = written {
        fs::remove_dir_all(&staging)
            .map_err(io_error("remove the partial key folder", &staging))?;
        return Err(error);
    }
    println!("{}", key_directory.join(PUBLIC_KEY_FILE).display());
    Ok(())
}

/// The folder a key directory is written in before it is moved into
/// place: beside it, so the move is a rename on one file system.
fn key_staging_directory(key_directory: &Path) -> Result<PathBuf, CliError> {
    let name = key_directory.file_name().ok_or_else(|| {
        CliError::Usage(format!(
            "{} names no folder for the key",
            key_directory.display()
        ))
    })?;
    let mut staging_name = std::ffi::OsString::from(".");
    staging_name.push(name);
    staging_name.push(".keygen-partial");
    Ok(key_directory.with_file_name(staging_name))
}

fn path_exists(path: &Path) -> Result<bool, CliError> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(io_error("inspect", path)(source)),
    }
}

fn sign_bundle(bundle_directory: &Path, options: &[String]) -> Result<(), CliError> {
    let options = BundleOptions::parse(options)?;
    let secret_json = fs::read(&options.key_path).map_err(|source| CliError::Io {
        action: "read",
        path: options.key_path.clone(),
        source,
    })?;
    let signer = SignerKeyPair::from_secret_json(&secret_json)?;
    let digest = sign_bundle_directory(bundle_directory, &options.spec, &signer)?;
    println!("{digest}");
    Ok(())
}

/// The ONNX Runtime library a platform's loader opens, as Microsoft's archive names it under
/// `lib/` (specs/0048, TRF-2).
fn typed_runtime_library(platform: anet_decide::Platform, version: &str) -> String {
    match platform {
        anet_decide::Platform::LinuxX86_64 | anet_decide::Platform::LinuxAarch64 => {
            format!("libonnxruntime.so.{version}")
        }
        anet_decide::Platform::MacosAarch64 => format!("libonnxruntime.{version}.dylib"),
        anet_decide::Platform::WindowsX86_64 => "onnxruntime.dll".to_string(),
    }
}

/// Packages an official ONNX Runtime archive into a typed-decision runtime bundle and signs it
/// (specs/0048, TRF-2): the one library the platform loads, copied as a regular file, and the
/// entry naming it.
fn package_typed_runtime(archive: &Path, options: &[String]) -> Result<(), CliError> {
    if options.iter().any(|option| option == "--devices") {
        return Err(CliError::Usage(
            "the typed-decision runtime runs on the CPU and takes no --devices".to_string(),
        ));
    }
    let (cuda_libraries, options) = cuda_runtime::take_cuda_libraries(options)?;
    let options = RuntimeOptions::parse(&options)?;
    let version_path = archive.join("VERSION_NUMBER");
    let version = fs::read_to_string(&version_path)
        .map_err(io_error("read", &version_path))?
        .trim()
        .to_string();
    let library = typed_runtime_library(options.platform, &version);
    let source = archive.join("lib").join(&library);
    let metadata = fs::symlink_metadata(&source).map_err(io_error("inspect", &source))?;
    if !metadata.is_file() {
        return Err(CliError::Usage(format!(
            "{} is not a regular file; the bundle takes the library itself, never a link",
            source.display()
        )));
    }
    let (cuda, cuda_files) = match &cuda_libraries {
        None => (None, Vec::new()),
        Some(folder) => {
            if options.platform != anet_decide::Platform::LinuxX86_64 {
                return Err(CliError::Usage(format!(
                    "a CUDA typed-decision runtime is packaged for linux-x86_64 only, not {}",
                    options.platform
                )));
            }
            let (cuda, files) = cuda_runtime::cuda_files(&archive.join("lib"), folder)?;
            (Some(cuda), files)
        }
    };
    let entry = TypedRuntimeEntry {
        format_version: anet_trust::typed::TYPED_RUNTIME_FORMAT_VERSION,
        platform: options.platform.name().to_string(),
        version,
        library: library.clone(),
        cuda,
    };
    let entry_bytes = serde_json::to_vec_pretty(&entry)
        .map_err(|error| CliError::Usage(format!("the entry could not be written: {error}")))?;
    TypedRuntimeEntry::parse(&entry_bytes)
        .map_err(|error| CliError::Usage(format!("{}: {error}", version_path.display())))?;
    let secret_json = fs::read(&options.key_path).map_err(io_error("read", &options.key_path))?;
    let signer = SignerKeyPair::from_secret_json(&secret_json)?;
    fs::create_dir(&options.out).map_err(io_error("create", &options.out))?;
    let packaged = (|| {
        fs::copy(&source, options.out.join(&library)).map_err(io_error("copy", &source))?;
        for file in &cuda_files {
            fs::copy(&file.source, options.out.join(&file.name))
                .map_err(io_error("copy", &file.source))?;
        }
        let entry_path = options
            .out
            .join(anet_trust::typed::TYPED_RUNTIME_ENTRY_FILE);
        fs::write(&entry_path, &entry_bytes).map_err(io_error("write", &entry_path))?;
        Ok::<_, CliError>(sign_bundle_directory(
            &options.out,
            &BundleSpec {
                role: ModelRole::typed_decision_runtime(),
                kind: BundleKind::Base,
                version: options.version,
                base_bundle: None,
                entry: anet_trust::typed::TYPED_RUNTIME_ENTRY_FILE.to_string(),
            },
            &signer,
        )?)
    })();
    let digest = match packaged {
        Ok(digest) => digest,
        Err(error) => {
            // The directory was made by this run, so nothing of the user's is lost; the
            // packaging error is what gets reported.
            let _ = fs::remove_dir_all(&options.out);
            return Err(error);
        }
    };
    println!(
        "{digest} ONNX Runtime {} for {}",
        entry.version, options.platform
    );
    Ok(())
}

/// Packages an OpenVINO archive into a runtime bundle and signs it as a
/// base `inference-runtime` bundle (specs/0007).
fn package_runtime(archive: &Path, options: &[String]) -> Result<(), CliError> {
    let options = RuntimeOptions::parse(options)?;
    let secret_json = fs::read(&options.key_path).map_err(io_error("read", &options.key_path))?;
    let signer = SignerKeyPair::from_secret_json(&secret_json)?;
    let packaged = anet_decide::write_runtime_bundle(
        archive,
        options.platform,
        options.devices,
        &options.out,
    )?;
    let spec = BundleSpec {
        role: ModelRole::inference_runtime(),
        kind: BundleKind::Base,
        version: options.version,
        base_bundle: None,
        entry: anet_decide::package::DESCRIPTOR_FILE_NAME.to_string(),
    };
    let signed = sign_bundle_directory(&options.out, &spec, &signer);
    let digest = match signed {
        Ok(digest) => digest,
        Err(error) => {
            // The directory was made by this run, so nothing of the user's
            // is lost; the signing error is what gets reported.
            let _ = fs::remove_dir_all(&options.out);
            return Err(error.into());
        }
    };
    println!(
        "{digest} OpenVINO {} for {}",
        packaged.version.version, options.platform
    );
    Ok(())
}

/// Makes a vision model bundle (specs/0032, VMT-3): the model directory's
/// `config.json` and its one model file, with the vendor's change report and
/// provenance, signed for the role its `config.json` names. A bundle that
/// fails the vision bundle shape is removed again, so nothing half made is
/// left to ship.
fn sign_vision_model(model_directory: &Path, options: &[String]) -> Result<(), CliError> {
    use anet_trust::vision::{
        VISION_CHANGE_REPORT_FILE, VISION_CONFIG_FILE, VISION_PROVENANCE_FILE, VisionChip,
        VisionRole, check_vision_config, check_vision_manifest,
    };
    let options = VisionOptions::parse(options)?;
    let secret_json = fs::read(&options.key_path).map_err(io_error("read", &options.key_path))?;
    let signer = SignerKeyPair::from_secret_json(&secret_json)?;

    let config_path = model_directory.join(VISION_CONFIG_FILE);
    let config = fs::read(&config_path).map_err(io_error("read", &config_path))?;
    let document: serde_json::Value = serde_json::from_slice(&config).map_err(|error| {
        VisionBundleError::Config(format!("{} is not JSON: {error}", config_path.display()))
    })?;
    let field = |name: &str| {
        document
            .get(name)
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| VisionBundleError::Config(format!("it names no {name}")))
    };
    let chip_type = field("chip_type")?;
    let chip = VisionChip::ALL
        .into_iter()
        .find(|chip| chip.config_chip_type() == chip_type)
        .ok_or_else(|| VisionBundleError::Chip(chip_type.to_string()))?;
    let role = VisionRole::new(field("algorithm_code")?, chip)?;

    // Every file of the directory is a file of the bundle (specs/0041,
    // VMF-3); anything that is not a plain file is refused.
    let mut listed: Vec<(String, u64)> = Vec::new();
    for entry in fs::read_dir(model_directory).map_err(io_error("list", model_directory))? {
        let entry = entry.map_err(io_error("list", model_directory))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let kind = entry
            .file_type()
            .map_err(io_error("inspect", &entry.path()))?;
        if !kind.is_file() {
            return Err(VisionBundleError::Shape(format!(
                "{} holds {name}, which is not a plain file",
                model_directory.display()
            ))
            .into());
        }
        let size = entry
            .metadata()
            .map_err(io_error("inspect", &entry.path()))?
            .len();
        listed.push((name, size));
    }
    listed.sort();
    let names: Vec<(&str, u64)> = listed
        .iter()
        .map(|(name, size)| (name.as_str(), *size))
        .collect();
    let files = anet_trust::vision::check_vision_files(role.clone(), &names, false)?;
    check_vision_config(&files, &config)?;

    fs::create_dir(&options.out).map_err(io_error("create", &options.out))?;
    let made = (|| -> Result<Sha256Digest, CliError> {
        let copy = |from: &Path, name: &str| -> Result<(), CliError> {
            let to = options.out.join(name);
            fs::copy(from, &to).map_err(io_error("copy", from))?;
            Ok(())
        };
        copy(&config_path, VISION_CONFIG_FILE)?;
        for (name, _) in &listed {
            if name != VISION_CONFIG_FILE {
                copy(&model_directory.join(name), name)?;
            }
        }
        copy(&options.change_report, VISION_CHANGE_REPORT_FILE)?;
        if let Some(provenance) = &options.provenance {
            copy(provenance, VISION_PROVENANCE_FILE)?;
        }
        let spec = BundleSpec {
            role: role.to_model_role(),
            kind: BundleKind::Base,
            version: options.version,
            base_bundle: None,
            entry: VISION_CONFIG_FILE.to_string(),
        };
        let digest = sign_bundle_directory(&options.out, &spec, &signer)?;
        let envelope_path = options.out.join(anet_trust::ENVELOPE_FILE_NAME);
        let envelope = fs::read(&envelope_path).map_err(io_error("read", &envelope_path))?;
        let payload = anet_trust::envelope::verify_envelope_with_keys(
            &envelope,
            anet_trust::manifest::MANIFEST_PAYLOAD_TYPE,
            &signer.public_keys()?,
        )?;
        check_vision_manifest(&anet_trust::Manifest::from_json(&payload)?)?;
        Ok(digest)
    })();
    match made {
        Ok(digest) => {
            println!("{digest} {}", role.to_model_role());
            Ok(())
        }
        Err(error) => {
            // The directory was made by this run, so nothing of the user's
            // is lost; the reason it was refused is what gets reported.
            let _ = fs::remove_dir_all(&options.out);
            Err(error)
        }
    }
}

struct VisionOptions {
    key_path: PathBuf,
    version: u64,
    change_report: PathBuf,
    provenance: Option<PathBuf>,
    out: PathBuf,
}

impl VisionOptions {
    fn parse(options: &[String]) -> Result<Self, CliError> {
        let mut key_path = None;
        let mut version = None;
        let mut change_report = None;
        let mut provenance = None;
        let mut out = None;
        let mut remaining = options.iter();
        while let Some(flag) = remaining.next() {
            let value = remaining
                .next()
                .ok_or_else(|| CliError::Usage(format!("{flag} needs a value")))?;
            let duplicate = || CliError::Usage(format!("{flag} is given twice"));
            match flag.as_str() {
                "--key" => set_once(&mut key_path, PathBuf::from(value), duplicate)?,
                "--version" => {
                    let parsed = value.parse::<u64>().map_err(|_| {
                        CliError::Usage(format!("--version {value:?} is not a whole number"))
                    })?;
                    set_once(&mut version, parsed, duplicate)?;
                }
                "--change-report" => set_once(&mut change_report, PathBuf::from(value), duplicate)?,
                "--provenance" => set_once(&mut provenance, PathBuf::from(value), duplicate)?,
                "--out" => set_once(&mut out, PathBuf::from(value), duplicate)?,
                unknown => return Err(CliError::Usage(format!("unknown option {unknown}"))),
            }
        }
        let missing = |flag: &str| CliError::Usage(format!("{flag} is required"));
        Ok(Self {
            key_path: key_path.ok_or_else(|| missing("--key"))?,
            version: version.ok_or_else(|| missing("--version"))?,
            change_report: change_report.ok_or_else(|| missing("--change-report"))?,
            provenance,
            out: out.ok_or_else(|| missing("--out"))?,
        })
    }
}

struct RuntimeOptions {
    platform: anet_decide::Platform,
    out: PathBuf,
    key_path: PathBuf,
    version: u64,
    devices: anet_decide::DeviceSet,
}

impl RuntimeOptions {
    fn parse(options: &[String]) -> Result<Self, CliError> {
        let mut platform = None;
        let mut out = None;
        let mut key_path = None;
        let mut version = None;
        let mut devices = None;
        let mut remaining = options.iter();
        while let Some(flag) = remaining.next() {
            let value = remaining
                .next()
                .ok_or_else(|| CliError::Usage(format!("{flag} needs a value")))?;
            let duplicate = || CliError::Usage(format!("{flag} is given twice"));
            match flag.as_str() {
                "--platform" => {
                    let parsed = anet_decide::Platform::parse(value).ok_or_else(|| {
                        CliError::Usage(format!("--platform {value:?} is not a known platform"))
                    })?;
                    set_once(&mut platform, parsed, duplicate)?;
                }
                "--out" => set_once(&mut out, PathBuf::from(value), duplicate)?,
                "--key" => set_once(&mut key_path, PathBuf::from(value), duplicate)?,
                "--version" => {
                    let parsed = value.parse::<u64>().map_err(|_| {
                        CliError::Usage(format!("--version {value:?} is not a whole number"))
                    })?;
                    set_once(&mut version, parsed, duplicate)?;
                }
                "--devices" => {
                    let parsed = anet_decide::DeviceSet::parse(value)
                        .map_err(|error| CliError::Usage(format!("--devices: {error}")))?;
                    set_once(&mut devices, parsed, duplicate)?;
                }
                unknown => return Err(CliError::Usage(format!("unknown option {unknown}"))),
            }
        }
        let missing = |flag: &str| CliError::Usage(format!("{flag} is required"));
        Ok(Self {
            platform: platform.ok_or_else(|| missing("--platform"))?,
            out: out.ok_or_else(|| missing("--out"))?,
            key_path: key_path.ok_or_else(|| missing("--key"))?,
            version: version.ok_or_else(|| missing("--version"))?,
            devices: devices.unwrap_or(anet_decide::DeviceSet::CPU_ONLY),
        })
    }
}

struct BundleOptions {
    key_path: PathBuf,
    spec: BundleSpec,
}

impl BundleOptions {
    fn parse(options: &[String]) -> Result<Self, CliError> {
        let mut key_path = None;
        let mut role = None;
        let mut kind = None;
        let mut version = None;
        let mut entry = None;
        let mut base_bundle = None;

        let mut remaining = options.iter();
        while let Some(flag) = remaining.next() {
            let value = remaining
                .next()
                .ok_or_else(|| CliError::Usage(format!("{flag} needs a value")))?;
            let duplicate = || CliError::Usage(format!("{flag} is given twice"));
            match flag.as_str() {
                "--key" => set_once(&mut key_path, PathBuf::from(value), duplicate)?,
                "--role" => set_once(
                    &mut role,
                    parse_kebab_case::<ModelRole>(flag, value)?,
                    duplicate,
                )?,
                "--kind" => set_once(
                    &mut kind,
                    parse_kebab_case::<BundleKind>(flag, value)?,
                    duplicate,
                )?,
                "--version" => {
                    let parsed = value.parse::<u64>().map_err(|_| {
                        CliError::Usage(format!("--version {value:?} is not a whole number"))
                    })?;
                    set_once(&mut version, parsed, duplicate)?;
                }
                "--entry" => set_once(&mut entry, value.clone(), duplicate)?,
                "--base" => set_once(&mut base_bundle, value.parse::<Sha256Digest>()?, duplicate)?,
                unknown => return Err(CliError::Usage(format!("unknown option {unknown}"))),
            }
        }

        let missing = |flag: &str| CliError::Usage(format!("{flag} is required"));
        Ok(Self {
            key_path: key_path.ok_or_else(|| missing("--key"))?,
            spec: BundleSpec {
                role: role.ok_or_else(|| missing("--role"))?,
                kind: kind.ok_or_else(|| missing("--kind"))?,
                version: version.ok_or_else(|| missing("--version"))?,
                base_bundle,
                entry: entry.ok_or_else(|| missing("--entry"))?,
            },
        })
    }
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

/// Parses a role or kind with the same kebab-case names the manifest uses,
/// so the command line and the signed manifest cannot drift apart.
fn parse_kebab_case<T: DeserializeOwned>(flag: &str, value: &str) -> Result<T, CliError> {
    serde_json::from_value(serde_json::Value::String(value.to_string()))
        .map_err(|_| CliError::Usage(format!("{flag} {value:?} is not a known value")))
}

fn write_new_file(path: &Path, bytes: &[u8], unix_mode: u32) -> Result<(), CliError> {
    let mut file = create_new_file(path, unix_mode)?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(io_error("write", path))
}

#[cfg(not(windows))]
fn create_key_directory(key_directory: &Path) -> Result<(), CliError> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder
        .create(key_directory)
        .map_err(io_error("create", key_directory))
}

#[cfg(not(windows))]
fn create_new_file(path: &Path, unix_mode: u32) -> Result<fs::File, CliError> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    set_unix_mode(&mut options, unix_mode);
    options.open(path).map_err(io_error("create", path))
}

#[cfg(unix)]
fn set_unix_mode(options: &mut fs::OpenOptions, unix_mode: u32) {
    use std::os::unix::fs::OpenOptionsExt;
    options.mode(unix_mode);
}

#[cfg(not(any(unix, windows)))]
fn set_unix_mode(_options: &mut fs::OpenOptions, _unix_mode: u32) {}

/// The key directory and both key files get a protected DACL for the
/// account running `anet-sign` alone, matching the owner-only modes used on
/// Unix (specs/0002, WIN-11).
#[cfg(windows)]
fn create_key_directory(key_directory: &Path) -> Result<(), CliError> {
    let account = current_account(key_directory)?;
    anet_trust::windows_security::create_directory_for_accounts(key_directory, &[&account])
        .map_err(io_error("create", key_directory))
}

#[cfg(windows)]
fn create_new_file(path: &Path, _unix_mode: u32) -> Result<fs::File, CliError> {
    let account = current_account(path)?;
    anet_trust::windows_security::create_new_file_for_accounts(path, &[&account])
        .map_err(io_error("create", path))
}

#[cfg(windows)]
fn current_account(path: &Path) -> Result<String, CliError> {
    anet_trust::windows_security::current_account_sid()
        .map_err(io_error("find the account that will own", path))
}

fn io_error(action: &'static str, path: &Path) -> impl FnOnce(std::io::Error) -> CliError {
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

    #[cfg(unix)]
    #[test]
    fn a_vision_archive_is_a_new_file_and_never_replaces_one() {
        let work = anet_test_support::private_temp_dir();
        let install = work.path().join("install");
        fs::create_dir_all(install.join("bin")).unwrap();
        fs::write(install.join("bin/anet-vision"), b"worker").unwrap();
        let archive = work.path().join("anet-vision.tar");
        let path = |path: &Path| path.to_str().unwrap().to_string();
        run(&["vision-archive".to_string(), path(&install), path(&archive)]).unwrap();
        let written = fs::read(&archive).unwrap();
        let entries = anet_trust::vision_archive::read_archive(
            &written[..],
            |_: &anet_trust::vision_archive::ArchiveEntry, _: &mut dyn std::io::Read| {
                Ok::<(), anet_trust::vision_archive::VisionArchiveError>(())
            },
        )
        .unwrap();
        assert_eq!(entries.len(), 2);
        let again = run(&["vision-archive".to_string(), path(&install), path(&archive)]);
        assert!(matches!(
            again,
            Err(CliError::Io {
                action: "create",
                ..
            })
        ));
        assert_eq!(fs::read(&archive).unwrap(), written);

        std::os::unix::fs::symlink("/etc/passwd", install.join("bin/escape")).unwrap();
        let refused = work.path().join("refused.tar");
        assert!(run(&["vision-archive".to_string(), path(&install), path(&refused)]).is_err());
        assert!(!refused.exists(), "a refused archive leaves no file behind");
    }

    fn strings(arguments: &[&str]) -> Vec<String> {
        arguments
            .iter()
            .map(|argument| argument.to_string())
            .collect()
    }

    #[test]
    fn keygen_then_bundle_produces_a_signed_bundle() {
        let workspace = anet_test_support::private_temp_dir();
        let key_directory = workspace.path().join("keys");
        let bundle_directory = workspace.path().join("bundle");
        fs::create_dir(&bundle_directory).unwrap();
        fs::write(bundle_directory.join("model.gguf"), b"weights").unwrap();

        run(&strings(&["keygen", key_directory.to_str().unwrap()])).unwrap();
        run(&strings(&[
            "bundle",
            bundle_directory.to_str().unwrap(),
            "--key",
            key_directory.join(SIGNING_KEY_FILE).to_str().unwrap(),
            "--role",
            "explanation",
            "--kind",
            "base",
            "--version",
            "1",
            "--entry",
            "model.gguf",
        ]))
        .unwrap();

        assert!(
            bundle_directory
                .join(anet_trust::ENVELOPE_FILE_NAME)
                .is_file()
        );
    }

    fn vision_model_directory(root: &Path, extra: Option<&str>) -> PathBuf {
        let directory = root.join("prod_RV1126B_7982161_helmet_V1.0.0");
        fs::create_dir(&directory).unwrap();
        fs::write(
            directory.join("config.json"),
            br#"{"algorithm_code":"7982161","chip_type":"RV1126B","models":[{"name":"helmet","file_name":""}]}"#,
        )
        .unwrap();
        fs::write(directory.join("model.rknn"), b"weights").unwrap();
        if let Some(extra) = extra {
            fs::write(directory.join(extra), b"stray").unwrap();
        }
        directory
    }

    fn sign_vision(root: &Path, model: &Path, out: &Path) -> Result<(), CliError> {
        let key_directory = root.join("keys");
        if !key_directory.exists() {
            run(&strings(&["keygen", key_directory.to_str().unwrap()])).unwrap();
        }
        let report = root.join("report.md");
        fs::write(
            &report,
            b"Version 1: first release. Tests: 100 of 100 passed.",
        )
        .unwrap();
        run(&strings(&[
            "vision",
            model.to_str().unwrap(),
            "--key",
            key_directory.join(SIGNING_KEY_FILE).to_str().unwrap(),
            "--version",
            "1",
            "--change-report",
            report.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ]))
    }

    #[test]
    fn a_vision_model_directory_becomes_a_bundle_for_its_code_and_chip() {
        let workspace = anet_test_support::private_temp_dir();
        let model = vision_model_directory(workspace.path(), None);
        let out = workspace.path().join("bundle");
        sign_vision(workspace.path(), &model, &out).unwrap();

        let envelope = fs::read(out.join(anet_trust::ENVELOPE_FILE_NAME)).unwrap();
        let public = anet_trust::SignerPublicKeys::from_json(
            &fs::read(workspace.path().join("keys").join(PUBLIC_KEY_FILE)).unwrap(),
        )
        .unwrap();
        let payload = anet_trust::envelope::verify_envelope_with_keys(
            &envelope,
            anet_trust::manifest::MANIFEST_PAYLOAD_TYPE,
            &public,
        )
        .unwrap();
        let manifest = anet_trust::Manifest::from_json(&payload).unwrap();
        assert_eq!(manifest.role.as_str(), "vision-7982161-rv1126b");
        assert_eq!(manifest.entry, "config.json");
        let names: Vec<&str> = manifest
            .files
            .iter()
            .map(|file| file.name.as_str())
            .collect();
        assert_eq!(names, ["change-report.md", "config.json", "model.rknn"]);
    }

    #[test]
    fn a_vision_model_directory_of_several_files_becomes_one_bundle() {
        let workspace = anet_test_support::private_temp_dir();
        let model = vision_model_directory(workspace.path(), Some("tokenizer.json"));
        fs::write(model.join("vision.rknn"), b"encoder").unwrap();
        fs::write(
            model.join("config.json"),
            br#"{"algorithm_code":"7982161","chip_type":"RV1126B","models":[{"file_name":"model.rknn"},{"file_name":"vision.rknn"}]}"#,
        )
        .unwrap();
        let out = workspace.path().join("bundle");
        sign_vision(workspace.path(), &model, &out).unwrap();
        let envelope = fs::read(out.join(anet_trust::ENVELOPE_FILE_NAME)).unwrap();
        let manifest = anet_trust::envelope::unverified_manifest(&envelope).unwrap();
        let files = anet_trust::vision::check_vision_manifest(&manifest).unwrap();
        assert_eq!(files.model_file, "model.rknn");
        let mut others: Vec<&str> = files
            .other_files
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        others.sort_unstable();
        assert_eq!(others, ["tokenizer.json", "vision.rknn"]);
    }

    #[test]
    fn a_vision_model_directory_of_another_shape_is_refused_and_leaves_nothing() {
        let workspace = anet_test_support::private_temp_dir();
        let model = vision_model_directory(workspace.path(), None);
        let out = workspace.path().join("bundle");
        fs::create_dir(model.join("heads")).unwrap();
        let error = sign_vision(workspace.path(), &model, &out).unwrap_err();
        assert!(error.to_string().contains("heads"), "{error}");
        assert!(!out.exists());
        fs::remove_dir(model.join("heads")).unwrap();

        fs::write(model.join("a name"), b"stray").unwrap();
        assert!(sign_vision(workspace.path(), &model, &out).is_err());
        assert!(!out.exists());
        fs::remove_file(model.join("a name")).unwrap();

        fs::write(
            model.join("config.json"),
            br#"{"algorithm_code":"79a","chip_type":"RV1126B","models":[{}]}"#,
        )
        .unwrap();
        assert!(sign_vision(workspace.path(), &model, &out).is_err());
        assert!(!out.exists());

        fs::write(
            model.join("config.json"),
            br#"{"algorithm_code":"7982161","chip_type":"RV1126B","models":[{"file_name":"missing.rknn"}]}"#,
        )
        .unwrap();
        assert!(sign_vision(workspace.path(), &model, &out).is_err());
        assert!(!out.exists());
    }

    #[test]
    fn keygen_refuses_an_existing_directory() {
        let workspace = anet_test_support::private_temp_dir();
        let result = run(&strings(&["keygen", workspace.path().to_str().unwrap()]));
        assert!(matches!(
            result,
            Err(CliError::Io {
                action: "create",
                ..
            })
        ));
    }

    /// specs/0144, LCF-26: a key folder left by a cut-off run is replaced
    /// by the next run, which leaves only the finished key directory.
    #[test]
    fn keygen_replaces_the_folder_a_cut_off_run_left() {
        let workspace = anet_test_support::private_temp_dir();
        let key_directory = workspace.path().join("keys");
        let staging = key_staging_directory(&key_directory).unwrap();
        fs::create_dir(&staging).unwrap();
        fs::write(staging.join(SIGNING_KEY_FILE), b"half a key").unwrap();

        run(&strings(&["keygen", key_directory.to_str().unwrap()])).unwrap();

        assert!(!staging.exists());
        let secret_json = fs::read(key_directory.join(SIGNING_KEY_FILE)).unwrap();
        SignerKeyPair::from_secret_json(&secret_json).unwrap();
        assert!(key_directory.join(PUBLIC_KEY_FILE).is_file());
        let names: Vec<_> = fs::read_dir(workspace.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(names, vec![std::ffi::OsString::from("keys")]);
    }

    #[cfg(unix)]
    #[test]
    fn signing_key_is_readable_only_by_its_owner() {
        use std::os::unix::fs::PermissionsExt;
        let workspace = anet_test_support::private_temp_dir();
        let key_directory = workspace.path().join("keys");
        run(&strings(&["keygen", key_directory.to_str().unwrap()])).unwrap();

        let mode = fs::metadata(key_directory.join(SIGNING_KEY_FILE))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    /// specs/0002, WIN-11. SDDL prints an ordinary account by its SID, so
    /// this expects to run as an ordinary user, not as SYSTEM.
    #[cfg(windows)]
    #[test]
    fn key_files_are_reachable_only_by_the_account_that_made_them() {
        use anet_trust::windows_security::{current_account_sid, dacl_sddl};
        let workspace = anet_test_support::private_temp_dir();
        let key_directory = workspace.path().join("keys");
        run(&strings(&["keygen", key_directory.to_str().unwrap()])).unwrap();

        // SDDL writes well-known accounts by their alias: LocalSystem as SY,
        // Local Service as LS, Network Service as NS.
        let account = match current_account_sid().unwrap().as_str() {
            "S-1-5-18" => "SY".to_string(),
            "S-1-5-19" => "LS".to_string(),
            "S-1-5-20" => "NS".to_string(),
            other => other.to_string(),
        };
        for (path, entry) in [
            (key_directory.clone(), format!("(A;OICI;FA;;;{account})")),
            (
                key_directory.join(SIGNING_KEY_FILE),
                format!("(A;;FA;;;{account})"),
            ),
            (
                key_directory.join(PUBLIC_KEY_FILE),
                format!("(A;;FA;;;{account})"),
            ),
        ] {
            let sddl = dacl_sddl(&path).unwrap();
            let body = sddl.strip_prefix("D:").unwrap();
            let entries_start = body.find('(').unwrap();
            assert!(
                body[..entries_start].contains('P'),
                "{} is not protected: {sddl}",
                path.display()
            );
            assert_eq!(
                &body[entries_start..],
                entry,
                "{} has {sddl}",
                path.display()
            );
        }
    }

    #[test]
    fn missing_and_unknown_options_are_reported() {
        let missing = BundleOptions::parse(&strings(&["--role", "explanation"]));
        assert!(matches!(missing, Err(CliError::Usage(message)) if message.contains("--key")));

        let unknown_role = BundleOptions::parse(&strings(&["--role", "safety"]));
        assert!(matches!(unknown_role, Err(CliError::Usage(_))));

        let repeated = BundleOptions::parse(&strings(&["--version", "1", "--version", "2"]));
        assert!(matches!(repeated, Err(CliError::Usage(message)) if message.contains("twice")));
    }

    /// specs/0048, TRF-2: a synthetic archive of each platform's layout is packaged and signed as
    /// a typed-decision runtime bundle that lists the entry and the library; a link, a missing
    /// library and a malformed version are refused and leave no directory.
    #[test]
    fn typed_runtime_packages_each_layout_and_refuses_bad_archives() {
        use anet_trust::envelope::unverified_manifest;
        let workspace = anet_test_support::private_temp_dir();
        let key_directory = workspace.path().join("keys");
        run(&strings(&["keygen", key_directory.to_str().unwrap()])).unwrap();
        let key = key_directory.join(SIGNING_KEY_FILE);
        let package = |archive: &Path, platform: &str, out: &Path| {
            run(&strings(&[
                "typed-runtime",
                archive.to_str().unwrap(),
                "--platform",
                platform,
                "--out",
                out.to_str().unwrap(),
                "--key",
                key.to_str().unwrap(),
                "--version",
                "1",
            ]))
        };
        for platform in anet_decide::Platform::ALL {
            let archive = workspace.path().join(format!("archive-{platform}"));
            fs::create_dir_all(archive.join("lib")).unwrap();
            fs::write(archive.join("VERSION_NUMBER"), "1.28.0\n").unwrap();
            let library = typed_runtime_library(platform, "1.28.0");
            fs::write(archive.join("lib").join(&library), b"library bytes").unwrap();
            let out = workspace.path().join(format!("bundle-{platform}"));
            package(&archive, platform.name(), &out).unwrap();
            let envelope = fs::read(out.join(anet_trust::ENVELOPE_FILE_NAME)).unwrap();
            let manifest = unverified_manifest(&envelope).unwrap();
            assert_eq!(manifest.role, ModelRole::typed_decision_runtime());
            let mut names: Vec<String> = manifest
                .files
                .iter()
                .map(|file| file.name.clone())
                .collect();
            names.sort();
            let mut expected = vec![library.clone(), "typed-runtime.json".to_string()];
            expected.sort();
            assert_eq!(names, expected);
            let entry: TypedRuntimeEntry =
                serde_json::from_slice(&fs::read(out.join("typed-runtime.json")).unwrap()).unwrap();
            assert_eq!(entry.platform, platform.name());
            assert_eq!(entry.version, "1.28.0");
        }
        #[cfg(unix)]
        {
            let archive = workspace.path().join("archive-link");
            fs::create_dir_all(archive.join("lib")).unwrap();
            fs::write(archive.join("VERSION_NUMBER"), "1.28.0").unwrap();
            fs::write(archive.join("lib/real.so"), b"x").unwrap();
            std::os::unix::fs::symlink("real.so", archive.join("lib/libonnxruntime.so.1.28.0"))
                .unwrap();
            let out = workspace.path().join("bundle-link");
            let error = package(&archive, "linux-x86_64", &out)
                .unwrap_err()
                .to_string();
            assert!(error.contains("never a link"), "{error}");
            assert!(!out.exists());
        }
        let archive = workspace.path().join("archive-missing");
        fs::create_dir_all(archive.join("lib")).unwrap();
        fs::write(archive.join("VERSION_NUMBER"), "1.28.0").unwrap();
        assert!(
            package(
                &archive,
                "linux-x86_64",
                &workspace.path().join("bundle-missing")
            )
            .is_err()
        );
        let archive = workspace.path().join("archive-version");
        fs::create_dir_all(archive.join("lib")).unwrap();
        fs::write(archive.join("VERSION_NUMBER"), "nightly").unwrap();
        fs::write(archive.join("lib/libonnxruntime.so.nightly"), b"x").unwrap();
        let out = workspace.path().join("bundle-version");
        let error = package(&archive, "linux-x86_64", &out)
            .unwrap_err()
            .to_string();
        assert!(error.contains("not an ONNX Runtime release"), "{error}");
        assert!(!out.exists());
        let error = run(&strings(&["typed-runtime", "x", "--devices", "gpu"]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("no --devices"), "{error}");
    }

    /// specs/0007, PKG-5: a synthetic archive with the host's layout is
    /// packaged and signed as a base inference-runtime bundle whose
    /// envelope verifies and whose manifest lists the eight files
    /// (specs/0024, FMT-9).
    #[test]
    fn runtime_packages_and_signs_an_archive() {
        use anet_decide::package::{ArchiveLayout, ArchiveVersion, read_archive_version};
        use anet_trust::envelope::verify_envelope;
        use anet_trust::manifest::MANIFEST_PAYLOAD_TYPE;
        use anet_trust::{Manifest, SignerPublicKeys, TrustAnchor, TrustAnchors};

        let platform = anet_decide::Platform::host().expect("a supported host");
        let workspace = anet_test_support::private_temp_dir();
        let key_directory = workspace.path().join("keys");
        run(&strings(&["keygen", key_directory.to_str().unwrap()])).unwrap();

        let archive = workspace.path().join("archive");
        let version_path = archive.join("runtime/version.txt");
        fs::create_dir_all(version_path.parent().unwrap()).unwrap();
        fs::write(&version_path, "2026.4.1-22982-07f9c262b05-releases/2026/4").unwrap();
        let version: ArchiveVersion = read_archive_version(&archive).unwrap();
        let layout = ArchiveLayout::for_platform(platform, &version);
        for (directory, name) in [
            (layout.tbb_dir, layout.tbb.as_str()),
            (layout.library_dir, layout.core.as_str()),
            (layout.library_dir, layout.c_api.as_str()),
            (layout.library_dir, layout.ir_frontend.as_str()),
            (layout.library_dir, layout.onnx_frontend.as_str()),
            (layout.library_dir, layout.cpu_plugin.as_str()),
        ] {
            let path = archive.join(directory).join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, name).unwrap();
        }

        let out = workspace.path().join("runtime-bundle");
        run(&strings(&[
            "runtime",
            archive.to_str().unwrap(),
            "--platform",
            platform.name(),
            "--out",
            out.to_str().unwrap(),
            "--key",
            key_directory.join(SIGNING_KEY_FILE).to_str().unwrap(),
            "--version",
            "3",
        ]))
        .unwrap();

        let public = fs::read(key_directory.join(PUBLIC_KEY_FILE)).unwrap();
        let anchor = TrustAnchor::new(
            "vendor",
            SignerPublicKeys::from_json(&public).unwrap(),
            [BundleKind::Base],
            anet_trust::RolePatterns::every_role(),
        )
        .unwrap();
        let anchors = TrustAnchors::new(vec![anchor]).unwrap();
        let envelope = fs::read(out.join(anet_trust::ENVELOPE_FILE_NAME)).unwrap();
        let verified = verify_envelope(&envelope, MANIFEST_PAYLOAD_TYPE, &anchors).unwrap();
        let manifest = Manifest::from_json(&verified.payload).unwrap();
        assert_eq!(manifest.role, ModelRole::inference_runtime());
        assert_eq!(manifest.kind, BundleKind::Base);
        assert_eq!(manifest.version, 3);
        assert_eq!(manifest.entry, "runtime.json");
        assert_eq!(manifest.files.len(), 8);

        let again = run(&strings(&[
            "runtime",
            archive.to_str().unwrap(),
            "--platform",
            platform.name(),
            "--out",
            out.to_str().unwrap(),
            "--key",
            key_directory.join(SIGNING_KEY_FILE).to_str().unwrap(),
            "--version",
            "4",
        ]));
        assert!(
            matches!(
                again,
                Err(CliError::Package(
                    anet_decide::package::PackageError::OutputExists(_)
                ))
            ),
            "{again:?}"
        );
        let unknown = run(&strings(&[
            "runtime",
            archive.to_str().unwrap(),
            "--platform",
            "amiga",
        ]));
        assert!(matches!(unknown, Err(CliError::Usage(_))));
    }

    /// specs/0025 DEV-6: `--devices` packages the GPU and NPU plugin files
    /// of a Linux x86-64 archive and the manifest lists all fifteen files.
    #[test]
    fn runtime_packages_the_devices_asked_for() {
        use anet_decide::package::{
            ArchiveLayout, ArchiveVersion, DeviceSet, read_archive_version,
        };
        use anet_trust::envelope::verify_envelope;
        use anet_trust::manifest::MANIFEST_PAYLOAD_TYPE;
        use anet_trust::{Manifest, SignerPublicKeys, TrustAnchor, TrustAnchors};

        let platform = anet_decide::Platform::LinuxX86_64;
        let workspace = anet_test_support::private_temp_dir();
        let key_directory = workspace.path().join("keys");
        run(&strings(&["keygen", key_directory.to_str().unwrap()])).unwrap();
        let archive = workspace.path().join("archive");
        let version_path = archive.join("runtime/version.txt");
        fs::create_dir_all(version_path.parent().unwrap()).unwrap();
        fs::write(&version_path, "2026.4.1-22982-07f9c262b05-releases/2026/4").unwrap();
        let version: ArchiveVersion = read_archive_version(&archive).unwrap();
        let layout = ArchiveLayout::for_platform(platform, &version);
        let all = DeviceSet {
            gpu: true,
            npu: true,
        };
        for (_, directory, name) in layout.copies(all).unwrap() {
            let path = archive.join(directory).join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, name).unwrap();
        }
        let out = workspace.path().join("runtime-bundle");
        run(&strings(&[
            "runtime",
            archive.to_str().unwrap(),
            "--platform",
            platform.name(),
            "--devices",
            "cpu,gpu,npu",
            "--out",
            out.to_str().unwrap(),
            "--key",
            key_directory.join(SIGNING_KEY_FILE).to_str().unwrap(),
            "--version",
            "1",
        ]))
        .unwrap();
        let public = fs::read(key_directory.join(PUBLIC_KEY_FILE)).unwrap();
        let anchor = TrustAnchor::new(
            "vendor",
            SignerPublicKeys::from_json(&public).unwrap(),
            [BundleKind::Base],
            anet_trust::RolePatterns::every_role(),
        )
        .unwrap();
        let anchors = TrustAnchors::new(vec![anchor]).unwrap();
        let envelope = fs::read(out.join(anet_trust::ENVELOPE_FILE_NAME)).unwrap();
        let verified = verify_envelope(&envelope, MANIFEST_PAYLOAD_TYPE, &anchors).unwrap();
        let manifest = Manifest::from_json(&verified.payload).unwrap();
        assert_eq!(manifest.files.len(), 6 + 2 + 5 + 2);
        let registry = fs::read_to_string(out.join("plugins.xml")).unwrap();
        assert!(
            registry.contains("name=\"GPU\"") && registry.contains("name=\"NPU\""),
            "{registry}"
        );
        let refused = run(&strings(&[
            "runtime",
            archive.to_str().unwrap(),
            "--platform",
            platform.name(),
            "--devices",
            "cpu,tpu",
            "--out",
            workspace.path().join("other").to_str().unwrap(),
            "--key",
            key_directory.join(SIGNING_KEY_FILE).to_str().unwrap(),
            "--version",
            "1",
        ]));
        assert!(matches!(refused, Err(CliError::Usage(message)) if message.contains("tpu")));
    }
}
