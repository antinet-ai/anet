mod cuda_runtime;
mod micro_model;

use anet_trust::TypedRuntimeEntry;
use anet_trust::errors::{DigestError, KeyError, SignError};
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
    Manifest(#[from] anet_trust::errors::ManifestError),
    #[error(transparent)]
    Verify(#[from] anet_trust::errors::VerifyError),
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
        [command, model, options @ ..] if command == "micro-model" => {
            micro_model::sign(Path::new(model), options)
        }
        _ => Err(CliError::Usage(
            "unknown command or wrong arguments".to_string(),
        )),
    }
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
