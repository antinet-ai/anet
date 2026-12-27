//! Signed engine releases (specs/0054): the release anchor compiled into
//! this binary, the check of a release folder, and its verified install.

#[cfg(any(target_os = "linux", windows, test))]
mod install;

#[cfg(any(target_os = "linux", windows, test))]
pub use install::{install_release, installed_releases, release_folder};

#[cfg(any(target_os = "linux", windows, test))]
pub use install::{ReleaseState, take_back_install};

use anet_trust::envelope::verify_envelope;
use anet_trust::manifest::MANIFEST_PAYLOAD_TYPE;
use anet_trust::platform::Platform;
use anet_trust::{
    BundleKind, ENVELOPE_FILE_NAME, FileEntry, Manifest, RolePatterns, Sha256Digest,
    SignerPublicKeys, TrustAnchor, TrustAnchors,
};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const EMBEDDED_RELEASE_KEYS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/release-keys.json"));
const RELEASE_ANCHOR_NAME: &str = "antinet-release";
const RELEASE_ROLES: &str = "engine-*";
/// The verifier refuses envelopes above 1 MiB; reading stops there too.
const MAX_ENVELOPE_BYTES: u64 = 1 << 20;

/// The executables every release carries, without the Windows suffix
/// (specs/0060 RLC-1, which replaced REL-2).
pub const EXECUTABLES: [&str; 5] = [
    "anet",
    "anet-worker",
    "anet-typed",
    "anet-access",
    "anet-audit",
];
/// The privileged host helper, which only Linux releases carry (specs/0039,
/// HHL-7).
pub const LINUX_EXECUTABLES: [&str; 1] = ["anet-host-helper"];
const SBOM_FILES: [&str; 2] = ["sbom.cdx.json", "sbom.cdx.json.dsse.json"];
/// The licences of the code a release holds (specs/0181, OPR-1).
const LICENCES_FILE: &str = "LICENSES.txt";
/// The C interface's headers, from `sdk/cpp/include` (specs/0060, RLC-1).
pub const HEADERS: [&str; 2] = ["anet_client.h", "anet_client.hpp"];

#[derive(Debug, thiserror::Error)]
pub enum ReleaseError {
    #[error(
        "This anet is a development build and carries no release key, so it installs and updates no engine; a site runs signed releases only, and `anet serve` runs this build by hand"
    )]
    DevelopmentBuild,
    #[error("The release key compiled into this anet does not parse: {0}")]
    EmbeddedKey(#[source] anet_trust::errors::KeyError),
    #[error("This machine's platform ({0}) has no engine releases")]
    UnsupportedPlatform(String),
    #[error("{folder} is not a signed release: {reason}")]
    NotARelease { folder: PathBuf, reason: String },
    #[error("{name} in {folder} does not match its release: {reason}")]
    FileMismatch {
        folder: PathBuf,
        name: String,
        reason: String,
    },
    #[cfg(any(target_os = "linux", windows, test))]
    #[error(
        "Release {offered} is older than release {installed}, the highest this machine has installed; an older engine is never installed again"
    )]
    Older { offered: u64, installed: u64 },
    #[cfg(any(target_os = "linux", windows, test))]
    #[error(
        "Release {number} was installed before with different contents (digest {installed}, not {offered}); one release number never names two engines"
    )]
    Reused {
        number: u64,
        installed: Sha256Digest,
        offered: Sha256Digest,
    },
    #[cfg(any(target_os = "linux", windows, test))]
    #[error(
        "{0} is missing while releases are installed beside it, so this machine no longer knows which releases are too old; restore it before installing"
    )]
    RecordMissing(PathBuf),
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

pub fn io_error(action: &'static str, path: &Path) -> impl FnOnce(std::io::Error) -> ReleaseError {
    let path = path.to_path_buf();
    move |source| ReleaseError::Io {
        action,
        path,
        source,
    }
}

/// A release folder whose envelope verified and whose file list is the one
/// REL-2 names; its files' bytes are checked when they are copied or read.
#[derive(Debug, Clone)]
pub struct Release {
    pub number: u64,
    pub digest: Sha256Digest,
    pub folder: PathBuf,
    pub files: Vec<FileEntry>,
    #[cfg(any(target_os = "linux", windows, test))]
    /// The envelope's bytes as they were verified, so an install writes
    /// these and never a later read of the folder's file.
    pub envelope: Vec<u8>,
}

/// The release anchor compiled into this binary (REL-1): it may sign
/// `engine-*` base bundles and nothing else.
pub fn release_anchors() -> Result<TrustAnchors, ReleaseError> {
    anchors_from_keys(EMBEDDED_RELEASE_KEYS)
}

fn anchors_from_keys(keys: &[u8]) -> Result<TrustAnchors, ReleaseError> {
    if keys.is_empty() {
        return Err(ReleaseError::DevelopmentBuild);
    }
    let keys = SignerPublicKeys::from_json(keys).map_err(ReleaseError::EmbeddedKey)?;
    let roles = RolePatterns::parse(RELEASE_ROLES).map_err(ReleaseError::EmbeddedKey)?;
    let anchor = TrustAnchor::new(RELEASE_ANCHOR_NAME, keys, [BundleKind::Base], roles)
        .map_err(ReleaseError::EmbeddedKey)?;
    TrustAnchors::new(vec![anchor]).map_err(ReleaseError::EmbeddedKey)
}

pub const fn is_release_build() -> bool {
    !EMBEDDED_RELEASE_KEYS.is_empty()
}

/// The key ids of the release anchor, or `None` for a development build.
pub fn release_key_ids() -> Result<Option<(String, String)>, ReleaseError> {
    if EMBEDDED_RELEASE_KEYS.is_empty() {
        return Ok(None);
    }
    let keys =
        SignerPublicKeys::from_json(EMBEDDED_RELEASE_KEYS).map_err(ReleaseError::EmbeddedKey)?;
    Ok(Some((keys.ed25519_key_id(), keys.ml_dsa_65_key_id())))
}

pub fn host_platform() -> Result<Platform, ReleaseError> {
    Platform::host().ok_or_else(|| {
        ReleaseError::UnsupportedPlatform(format!(
            "{}-{}",
            std::env::consts::OS,
            std::env::consts::ARCH
        ))
    })
}

pub fn file_name(executable: &str, platform: Platform) -> String {
    match platform {
        Platform::WindowsX86_64 => format!("{executable}.exe"),
        _ => executable.to_string(),
    }
}

/// The C library of the Rust SDK as cargo names it on each platform; on
/// Windows its import library comes with it, which MSVC links against
/// (specs/0060, RLC-1).
pub fn library_files(platform: Platform) -> &'static [&'static str] {
    match platform {
        Platform::LinuxX86_64 | Platform::LinuxAarch64 => &["libanet_client.so"],
        Platform::MacosAarch64 => &["libanet_client.dylib"],
        Platform::WindowsX86_64 => &["anet_client.dll", "anet_client.dll.lib"],
    }
}

pub fn release_files(platform: Platform) -> BTreeSet<String> {
    EXECUTABLES
        .iter()
        .map(|executable| file_name(executable, platform))
        .chain(SBOM_FILES.iter().map(|name| name.to_string()))
        .chain(std::iter::once(LICENCES_FILE.to_string()))
        .chain(HEADERS.iter().map(|name| name.to_string()))
        .chain(library_files(platform).iter().map(|name| name.to_string()))
        .chain(
            LINUX_EXECUTABLES
                .iter()
                .filter(|_| matches!(platform, Platform::LinuxX86_64 | Platform::LinuxAarch64))
                .map(|name| name.to_string()),
        )
        .collect()
}

/// Which build of the engine a release carries (specs/0106, CRL-1): the
/// CPU and Vulkan build, the CUDA build, or the CUDA build for Jetson Orin
/// on JetPack 6.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineVariant {
    Cpu,
    Cuda,
    CudaJetpack6,
}

impl EngineVariant {
    /// The variant this binary was built as.
    pub const fn of_this_build() -> Self {
        if cfg!(feature = "jetpack6") {
            Self::CudaJetpack6
        } else if cfg!(feature = "cuda") {
            Self::Cuda
        } else {
            Self::Cpu
        }
    }

    /// What the release role carries after the platform; nothing for the
    /// CPU build, whose roles are older than variants.
    fn role_suffix(self) -> &'static str {
        match self {
            Self::Cpu => "",
            Self::Cuda => "-cuda",
            Self::CudaJetpack6 => "-cuda-jetpack6",
        }
    }
}

/// `engine-`, the platform's name in kebab case and the variant, as roles
/// are written (`engine-linux-x86-64`, `engine-linux-aarch64-cuda`;
/// specs/0106, CRL-2).
pub fn role(platform: Platform, variant: EngineVariant) -> String {
    format!(
        "engine-{}{}",
        platform.name().replace('_', "-"),
        variant.role_suffix()
    )
}

/// REL-3: the envelope verifies against `anchors`, names this platform's
/// role and the kind `base`, and the folder holds exactly the release's
/// files and the envelope.
#[cfg(any(target_os = "linux", windows, test))]
pub fn check_release(
    folder: &Path,
    anchors: &TrustAnchors,
    platform: Platform,
) -> Result<Release, ReleaseError> {
    check_release_folder(folder, anchors, platform, EngineVariant::of_this_build())
}

/// REL-3 for a release folder.
fn check_release_folder(
    folder: &Path,
    anchors: &TrustAnchors,
    platform: Platform,
    variant: EngineVariant,
) -> Result<Release, ReleaseError> {
    let refused = |reason: String| ReleaseError::NotARelease {
        folder: folder.to_path_buf(),
        reason,
    };
    let envelope_path = folder.join(ENVELOPE_FILE_NAME);
    let envelope = read_bounded(&envelope_path, MAX_ENVELOPE_BYTES)?;
    let verified = verify_envelope(&envelope, MANIFEST_PAYLOAD_TYPE, anchors)
        .map_err(|error| refused(error.to_string()))?;
    let manifest =
        Manifest::from_json(&verified.payload).map_err(|error| refused(error.to_string()))?;
    if !verified.signer.may_sign(manifest.kind) || manifest.kind != BundleKind::Base {
        return Err(refused(format!(
            "it is a {:?} bundle, not a base release",
            manifest.kind
        )));
    }
    let expected_role = role(platform, variant);
    if manifest.role.as_str() != expected_role || !verified.signer.may_sign_role(&manifest.role) {
        return Err(refused(format!(
            "its role is {}, and this machine takes {expected_role}",
            manifest.role
        )));
    }
    let expected_entry = file_name("anet", platform);
    if manifest.entry != expected_entry {
        return Err(refused(format!(
            "its entry is {}, not {expected_entry}",
            manifest.entry
        )));
    }
    let listed: BTreeSet<String> = manifest
        .files
        .iter()
        .map(|file| file.name.clone())
        .collect();
    let expected = release_files(platform);
    if listed != expected {
        return Err(refused(format!(
            "it lists {listed:?}; a release lists exactly {expected:?}"
        )));
    }
    let mut present = BTreeSet::new();
    for entry in std::fs::read_dir(folder).map_err(io_error("list", folder))? {
        let entry = entry.map_err(io_error("list", folder))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let kind = entry
            .file_type()
            .map_err(io_error("inspect", &entry.path()))?;
        if !kind.is_file() {
            return Err(refused(format!("{name} is not a regular file")));
        }
        present.insert(name);
    }
    present.remove(ENVELOPE_FILE_NAME);
    if present != expected {
        return Err(refused(format!(
            "it holds {present:?}; a release holds exactly {expected:?} and its envelope"
        )));
    }
    Ok(Release {
        number: manifest.version,
        digest: Sha256Digest::of_bytes(&verified.payload),
        folder: folder.to_path_buf(),
        files: manifest.files,
        #[cfg(any(target_os = "linux", windows, test))]
        envelope,
    })
}

/// Hashes every file of a checked release where it lies (REL-9).
pub fn verify_files_in_place(release: &Release) -> Result<(), ReleaseError> {
    for file in &release.files {
        let path = release.folder.join(&file.name);
        let mut reader = std::fs::File::open(&path).map_err(io_error("open", &path))?;
        let (digest, size) = Sha256Digest::of_reader(&mut reader, file.size.saturating_add(1))
            .map_err(io_error("read", &path))?;
        check_file(&release.folder, file, digest, size)?;
    }
    Ok(())
}

fn check_file(
    folder: &Path,
    file: &FileEntry,
    digest: Sha256Digest,
    size: u64,
) -> Result<(), ReleaseError> {
    if size != file.size || digest != file.sha256 {
        return Err(ReleaseError::FileMismatch {
            folder: folder.to_path_buf(),
            name: file.name.clone(),
            reason: format!(
                "{size} bytes with digest {digest}, where the release lists {} bytes with digest {}",
                file.size, file.sha256
            ),
        });
    }
    Ok(())
}

fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, ReleaseError> {
    use std::io::Read;
    let file = std::fs::File::open(path).map_err(io_error("open", path))?;
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(io_error("read", path))?;
    if bytes.len() as u64 > limit {
        return Err(ReleaseError::NotARelease {
            folder: path.parent().unwrap_or(path).to_path_buf(),
            reason: format!("its envelope is larger than {limit} bytes"),
        });
    }
    Ok(bytes)
}

/// The release this executable was installed from, when its folder holds
/// one (REL-9): verified with this binary's own anchor, every file hashed.
pub fn running_release() -> Result<Option<Release>, ReleaseError> {
    let executable = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .map_err(io_error("find", Path::new("this executable")))?;
    let folder = executable
        .parent()
        .ok_or_else(|| ReleaseError::NotARelease {
            folder: executable.clone(),
            reason: "the executable has no folder".to_string(),
        })?;
    match std::fs::symlink_metadata(folder.join(ENVELOPE_FILE_NAME)) {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(io_error("inspect", &folder.join(ENVELOPE_FILE_NAME))(
                source,
            ));
        }
    }
    let release = check_release_folder(
        folder,
        &release_anchors()?,
        host_platform()?,
        EngineVariant::of_this_build(),
    )?;
    verify_files_in_place(&release)?;
    Ok(Some(release))
}

#[cfg(test)]
mod tests;
