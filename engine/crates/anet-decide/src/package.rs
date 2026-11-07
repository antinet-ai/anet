//! Turns an unpacked official OpenVINO archive into the flat runtime bundle
//! directory the engine loads (specs/0007), choosing the files and the
//! names the platform's loader and OpenVINO look for from the archive's own
//! version. Signing is the vendor tool's job (`anet-sign runtime`).

use crate::runtime::DESCRIPTOR_FORMAT_VERSION;
use std::fmt;
use std::path::{Path, PathBuf};

pub const REGISTRY_FILE_NAME: &str = "plugins.xml";
pub const DESCRIPTOR_FILE_NAME: &str = "runtime.json";
const VERSION_FILE: &str = "runtime/version.txt";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    LinuxX86_64,
    LinuxAarch64,
    MacosAarch64,
    WindowsX86_64,
}

impl Platform {
    pub const ALL: [Platform; 4] = [
        Platform::LinuxX86_64,
        Platform::LinuxAarch64,
        Platform::MacosAarch64,
        Platform::WindowsX86_64,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::LinuxX86_64 => "linux-x86_64",
            Self::LinuxAarch64 => "linux-aarch64",
            Self::MacosAarch64 => "macos-aarch64",
            Self::WindowsX86_64 => "windows-x86_64",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|platform| platform.name() == name)
    }

    /// The platform this binary runs on, where the engine supports one.
    pub fn host() -> Option<Self> {
        match (std::env::consts::OS, std::env::consts::ARCH) {
            ("linux", "x86_64") => Some(Self::LinuxX86_64),
            ("linux", "aarch64") => Some(Self::LinuxAarch64),
            ("macos", "aarch64") => Some(Self::MacosAarch64),
            ("windows", "x86_64") => Some(Self::WindowsX86_64),
            _ => None,
        }
    }
}

impl fmt::Display for Platform {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum PackageError {
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{path} does not start with an OpenVINO version such as 2026.4.1: {text:?}")]
    MalformedVersion { path: PathBuf, text: String },
    #[error("{0:?} is not a device; the devices are cpu, gpu and npu")]
    UnknownDevice(String),
    #[error(
        "The archive for this platform ships no {description}; only Linux x86-64 and Windows carry the GPU and NPU plugins"
    )]
    DeviceNotOnPlatform { description: &'static str },
    #[error("The archive has no {description} at {path} for {platform}")]
    FileMissing {
        description: &'static str,
        path: PathBuf,
        platform: Platform,
    },
    #[error("The output directory {0} already exists")]
    OutputExists(PathBuf),
}

/// The archive's version, `2026.4.1`, and the library version suffix
/// OpenVINO derives from it, `2641` (major, minor and patch joined, with
/// the leading `20` removed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveVersion {
    pub version: String,
    pub soversion: String,
}

impl ArchiveVersion {
    fn parse(path: &Path, text: &str) -> Result<Self, PackageError> {
        let malformed = || PackageError::MalformedVersion {
            path: path.to_path_buf(),
            text: text.trim().to_string(),
        };
        let version = text.trim().split('-').next().ok_or_else(malformed)?;
        let parts: Vec<&str> = version.split('.').collect();
        if parts.len() != 3
            || parts
                .iter()
                .any(|part| part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()))
        {
            return Err(malformed());
        }
        let joined = parts.concat();
        let soversion = joined.strip_prefix("20").unwrap_or(&joined).to_string();
        Ok(Self {
            version: version.to_string(),
            soversion,
        })
    }
}

/// The devices a runtime bundle carries plugins for (specs/0025, DEV-5):
/// the CPU always, the GPU and the NPU when the vendor chooses them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DeviceSet {
    pub gpu: bool,
    pub npu: bool,
}

impl DeviceSet {
    pub const CPU_ONLY: DeviceSet = DeviceSet {
        gpu: false,
        npu: false,
    };

    /// Parses `cpu,gpu,npu` in any order; `cpu` may be named or not.
    pub fn parse(text: &str) -> Result<Self, PackageError> {
        let mut set = Self::default();
        for name in text.split(',').map(str::trim) {
            match name {
                "cpu" => {}
                "gpu" => set.gpu = true,
                "npu" => set.npu = true,
                other => {
                    return Err(PackageError::UnknownDevice(other.to_string()));
                }
            }
        }
        Ok(set)
    }

    /// The registry names, in the order the registry lists them.
    pub fn names(self) -> Vec<&'static str> {
        let mut names = vec!["CPU"];
        if self.gpu {
            names.push("GPU");
        }
        if self.npu {
            names.push("NPU");
        }
        names
    }
}

/// The files one device's plugin needs beside it: the plugin first, then
/// what it reads or loads from next to itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginFiles {
    pub plugin: String,
    /// `(directory under the archive, file name)` for every file beside the
    /// plugin, the plugin included.
    pub files: Vec<(&'static str, String)>,
}

/// Where the files sit in the archive and what the bundle calls them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveLayout {
    pub library_dir: &'static str,
    pub tbb_dir: &'static str,
    pub tbb: String,
    pub core: String,
    pub c_api: String,
    pub ir_frontend: String,
    pub onnx_frontend: String,
    pub cpu_plugin: String,
    /// The GPU plugin and its kernel cache, on the platforms whose archive
    /// ships them (specs/0025, DEV-5).
    pub gpu: Option<PluginFiles>,
    /// The NPU plugin with its compiler, compiler loader, VM runtime and
    /// the compiler version file.
    pub npu: Option<PluginFiles>,
}

impl ArchiveLayout {
    pub fn for_platform(platform: Platform, version: &ArchiveVersion) -> Self {
        let so = &version.soversion;
        match platform {
            Platform::LinuxX86_64 | Platform::LinuxAarch64 => Self {
                library_dir: if platform == Platform::LinuxX86_64 {
                    "runtime/lib/intel64"
                } else {
                    "runtime/lib/aarch64"
                },
                tbb_dir: "runtime/3rdparty/tbb/lib",
                tbb: "libtbb.so.12".to_string(),
                core: format!("libopenvino.so.{so}"),
                c_api: format!("libopenvino_c.so.{so}"),
                ir_frontend: format!("libopenvino_ir_frontend.so.{so}"),
                onnx_frontend: format!("libopenvino_onnx_frontend.so.{so}"),
                cpu_plugin: if platform == Platform::LinuxX86_64 {
                    "libopenvino_intel_cpu_plugin.so".to_string()
                } else {
                    "libopenvino_arm_cpu_plugin.so".to_string()
                },
                gpu: (platform == Platform::LinuxX86_64).then(|| PluginFiles {
                    plugin: "libopenvino_intel_gpu_plugin.so".to_string(),
                    files: vec![
                        (
                            "runtime/lib/intel64",
                            "libopenvino_intel_gpu_plugin.so".to_string(),
                        ),
                        ("runtime/lib/intel64", "cache.json".to_string()),
                    ],
                }),
                npu: (platform == Platform::LinuxX86_64).then(|| PluginFiles {
                    plugin: "libopenvino_intel_npu_plugin.so".to_string(),
                    files: vec![
                        (
                            "runtime/lib/intel64",
                            "libopenvino_intel_npu_plugin.so".to_string(),
                        ),
                        (
                            "runtime/lib/intel64",
                            "libopenvino_intel_npu_compiler.so".to_string(),
                        ),
                        (
                            "runtime/lib/intel64",
                            "libopenvino_intel_npu_compiler_loader.so".to_string(),
                        ),
                        (
                            "runtime/lib/intel64",
                            "libopenvino_intel_npu_vm_runtime.so".to_string(),
                        ),
                        ("runtime", "npu_compiler_version.txt".to_string()),
                    ],
                }),
            },
            Platform::MacosAarch64 => Self {
                library_dir: "runtime/lib/arm64/Release",
                tbb_dir: "runtime/3rdparty/tbb/lib",
                tbb: "libtbb.12.dylib".to_string(),
                core: format!("libopenvino.{so}.dylib"),
                c_api: format!("libopenvino_c.{so}.dylib"),
                ir_frontend: format!("libopenvino_ir_frontend.{so}.dylib"),
                onnx_frontend: format!("libopenvino_onnx_frontend.{so}.dylib"),
                cpu_plugin: "libopenvino_arm_cpu_plugin.so".to_string(),
                gpu: None,
                npu: None,
            },
            Platform::WindowsX86_64 => Self {
                library_dir: "runtime/bin/intel64/Release",
                tbb_dir: "runtime/3rdparty/tbb/bin",
                tbb: "tbb12.dll".to_string(),
                core: "openvino.dll".to_string(),
                c_api: "openvino_c.dll".to_string(),
                ir_frontend: "openvino_ir_frontend.dll".to_string(),
                onnx_frontend: "openvino_onnx_frontend.dll".to_string(),
                cpu_plugin: "openvino_intel_cpu_plugin.dll".to_string(),
                gpu: Some(PluginFiles {
                    plugin: "openvino_intel_gpu_plugin.dll".to_string(),
                    files: vec![
                        (
                            "runtime/bin/intel64/Release",
                            "openvino_intel_gpu_plugin.dll".to_string(),
                        ),
                        ("runtime/bin/intel64/Release", "cache.json".to_string()),
                    ],
                }),
                npu: Some(PluginFiles {
                    plugin: "openvino_intel_npu_plugin.dll".to_string(),
                    files: vec![
                        (
                            "runtime/bin/intel64/Release",
                            "openvino_intel_npu_plugin.dll".to_string(),
                        ),
                        (
                            "runtime/bin/intel64/Release",
                            "openvino_intel_npu_compiler.dll".to_string(),
                        ),
                        (
                            "runtime/bin/intel64/Release",
                            "openvino_intel_npu_compiler_loader.dll".to_string(),
                        ),
                        (
                            "runtime/bin/intel64/Release",
                            "openvino_intel_npu_vm_runtime.dll".to_string(),
                        ),
                        ("runtime", "npu_compiler_version.txt".to_string()),
                    ],
                }),
            },
        }
    }

    /// The libraries the engine opens itself, in the order they depend on
    /// each other, ending with the C API (specs/0005).
    pub fn load_order(&self) -> [&str; 3] {
        [&self.tbb, &self.core, &self.c_api]
    }

    /// The files a bundle for `devices` copies: the six of specs/0024 and
    /// each chosen device's plugin files.
    pub fn copies(
        &self,
        devices: DeviceSet,
    ) -> Result<Vec<(&'static str, &'static str, &str)>, PackageError> {
        let mut copies: Vec<(&'static str, &'static str, &str)> = vec![
            ("TBB library", self.tbb_dir, &self.tbb),
            ("core library", self.library_dir, &self.core),
            ("C API library", self.library_dir, &self.c_api),
            ("IR frontend", self.library_dir, &self.ir_frontend),
            ("ONNX frontend", self.library_dir, &self.onnx_frontend),
            ("CPU plugin", self.library_dir, &self.cpu_plugin),
        ];
        for (wanted, description, plugin) in [
            (devices.gpu, "GPU plugin files", &self.gpu),
            (devices.npu, "NPU plugin files", &self.npu),
        ] {
            if !wanted {
                continue;
            }
            let plugin = plugin
                .as_ref()
                .ok_or(PackageError::DeviceNotOnPlatform { description })?;
            for (directory, name) in &plugin.files {
                copies.push((description, directory, name));
            }
        }
        Ok(copies)
    }

    /// `plugins.xml` for the devices carried (specs/0025, DEV-5).
    pub fn registry(&self, devices: DeviceSet) -> Result<String, PackageError> {
        let mut entries = vec![("CPU", self.cpu_plugin.as_str())];
        for (wanted, name, description, plugin) in [
            (devices.gpu, "GPU", "GPU plugin files", &self.gpu),
            (devices.npu, "NPU", "NPU plugin files", &self.npu),
        ] {
            if !wanted {
                continue;
            }
            let plugin = plugin
                .as_ref()
                .ok_or(PackageError::DeviceNotOnPlatform { description })?;
            entries.push((name, plugin.plugin.as_str()));
        }
        let mut registry = String::from("<ie><plugins>");
        for (name, location) in entries {
            registry.push_str(&format!(
                "<plugin name=\"{name}\" location=\"{location}\"/>"
            ));
        }
        registry.push_str("</plugins></ie>\n");
        Ok(registry)
    }
}

/// What was written, for the caller to sign or inspect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackagedRuntime {
    pub version: ArchiveVersion,
    pub layout: ArchiveLayout,
    pub files: Vec<String>,
}

pub fn read_archive_version(archive: &Path) -> Result<ArchiveVersion, PackageError> {
    let path = archive.join(VERSION_FILE);
    let text = std::fs::read_to_string(&path).map_err(io_error("read", &path))?;
    ArchiveVersion::parse(&path, &text)
}

/// Writes the bundle directory `out`, which must not exist, and removes it
/// again if anything fails on the way.
pub fn write_runtime_bundle(
    archive: &Path,
    platform: Platform,
    devices: DeviceSet,
    out: &Path,
) -> Result<PackagedRuntime, PackageError> {
    let version = read_archive_version(archive)?;
    let layout = ArchiveLayout::for_platform(platform, &version);
    let copies = layout.copies(devices)?;
    let registry = layout.registry(devices)?;
    for (description, directory, name) in &copies {
        let source = archive.join(directory).join(name);
        if !source.is_file() {
            return Err(PackageError::FileMissing {
                description,
                path: source,
                platform,
            });
        }
    }
    if out.exists() {
        return Err(PackageError::OutputExists(out.to_path_buf()));
    }
    std::fs::create_dir(out).map_err(io_error("create", out))?;
    let written = write_files(archive, &layout, &version, &copies, &registry, out);
    if written.is_err() {
        // Best effort: the error being reported is the one that matters.
        let _ = std::fs::remove_dir_all(out);
    }
    written
}

fn write_files(
    archive: &Path,
    layout: &ArchiveLayout,
    version: &ArchiveVersion,
    copies: &[(&'static str, &'static str, &str)],
    registry: &str,
    out: &Path,
) -> Result<PackagedRuntime, PackageError> {
    let mut files = Vec::with_capacity(copies.len() + 2);
    for (_, directory, name) in copies {
        let source = archive.join(directory).join(name);
        let destination = out.join(name);
        std::fs::copy(&source, &destination).map_err(io_error("copy", &source))?;
        files.push((*name).to_string());
    }
    let registry_path = out.join(REGISTRY_FILE_NAME);
    std::fs::write(&registry_path, registry).map_err(io_error("write", &registry_path))?;
    files.push(REGISTRY_FILE_NAME.to_string());

    let descriptor = serde_json::json!({
        "format_version": DESCRIPTOR_FORMAT_VERSION,
        "openvino_version": version.version,
        "load_order": layout.load_order(),
        "plugins_registry": REGISTRY_FILE_NAME,
    });
    let descriptor_path = out.join(DESCRIPTOR_FILE_NAME);
    let descriptor_bytes = serde_json::to_vec_pretty(&descriptor)
        .map_err(|error| io_error("encode", &descriptor_path)(std::io::Error::other(error)))?;
    std::fs::write(&descriptor_path, descriptor_bytes)
        .map_err(io_error("write", &descriptor_path))?;
    files.push(DESCRIPTOR_FILE_NAME.to_string());

    Ok(PackagedRuntime {
        version: version.clone(),
        layout: layout.clone(),
        files,
    })
}

fn io_error(action: &'static str, path: &Path) -> impl FnOnce(std::io::Error) -> PackageError {
    let path = path.to_path_buf();
    move |source| PackageError::Io {
        action,
        path,
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An archive tree with the documented layout for a platform, holding
    /// placeholder files, so every platform's names can be checked here.
    fn synthetic_archive(platform: Platform, version_text: &str) -> tempfile::TempDir {
        let archive = tempfile::tempdir().unwrap();
        let version_path = archive.path().join(VERSION_FILE);
        std::fs::create_dir_all(version_path.parent().unwrap()).unwrap();
        std::fs::write(&version_path, version_text).unwrap();
        let version = ArchiveVersion::parse(&version_path, version_text).unwrap();
        let layout = ArchiveLayout::for_platform(platform, &version);
        let every_device = DeviceSet {
            gpu: layout.gpu.is_some(),
            npu: layout.npu.is_some(),
        };
        for (_, directory, name) in layout.copies(every_device).unwrap() {
            let path = archive.path().join(directory).join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, format!("{platform} {name}")).unwrap();
        }
        archive
    }

    fn listed_names(directory: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(directory)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn version_is_read_from_the_archive_text() {
        let path = Path::new("runtime/version.txt");
        let parsed =
            ArchiveVersion::parse(path, "2026.4.1-22982-07f9c262b05-releases/2026/4\n").unwrap();
        assert_eq!(parsed.version, "2026.4.1");
        assert_eq!(parsed.soversion, "2641");
        let future = ArchiveVersion::parse(path, "2027.0.0-1-abc").unwrap();
        assert_eq!(future.soversion, "2700");
        for bad in ["", "2026.4", "v2026.4.1", "2026.4.x-1", "nonsense"] {
            assert!(
                matches!(
                    ArchiveVersion::parse(path, bad),
                    Err(PackageError::MalformedVersion { .. })
                ),
                "{bad:?} was accepted"
            );
        }
    }

    /// PKG-2 and specs/0024 FMT-9 for every platform, on synthetic archives.
    #[test]
    fn every_platform_gets_its_six_files_the_registry_and_the_descriptor() {
        let expected_names: [(Platform, [&str; 6]); 4] = [
            (
                Platform::LinuxX86_64,
                [
                    "libtbb.so.12",
                    "libopenvino.so.2641",
                    "libopenvino_c.so.2641",
                    "libopenvino_ir_frontend.so.2641",
                    "libopenvino_onnx_frontend.so.2641",
                    "libopenvino_intel_cpu_plugin.so",
                ],
            ),
            (
                Platform::LinuxAarch64,
                [
                    "libtbb.so.12",
                    "libopenvino.so.2641",
                    "libopenvino_c.so.2641",
                    "libopenvino_ir_frontend.so.2641",
                    "libopenvino_onnx_frontend.so.2641",
                    "libopenvino_arm_cpu_plugin.so",
                ],
            ),
            (
                Platform::MacosAarch64,
                [
                    "libtbb.12.dylib",
                    "libopenvino.2641.dylib",
                    "libopenvino_c.2641.dylib",
                    "libopenvino_ir_frontend.2641.dylib",
                    "libopenvino_onnx_frontend.2641.dylib",
                    "libopenvino_arm_cpu_plugin.so",
                ],
            ),
            (
                Platform::WindowsX86_64,
                [
                    "tbb12.dll",
                    "openvino.dll",
                    "openvino_c.dll",
                    "openvino_ir_frontend.dll",
                    "openvino_onnx_frontend.dll",
                    "openvino_intel_cpu_plugin.dll",
                ],
            ),
        ];
        for (platform, names) in expected_names {
            let archive = synthetic_archive(platform, "2026.4.1-22982-07f9c262b05-releases/2026/4");
            let out = archive.path().join("bundle");
            let packaged =
                write_runtime_bundle(archive.path(), platform, DeviceSet::CPU_ONLY, &out).unwrap();
            let mut expected: Vec<String> = names.iter().map(|name| name.to_string()).collect();
            expected.push(REGISTRY_FILE_NAME.to_string());
            expected.push(DESCRIPTOR_FILE_NAME.to_string());
            expected.sort();
            assert_eq!(listed_names(&out), expected, "{platform}");
            assert_eq!(packaged.files.len(), 8);
            assert_eq!(
                std::fs::read_to_string(out.join(names[1])).unwrap(),
                format!("{platform} {}", names[1])
            );
            let registry = std::fs::read_to_string(out.join(REGISTRY_FILE_NAME)).unwrap();
            assert_eq!(
                registry,
                format!(
                    "<ie><plugins><plugin name=\"CPU\" location=\"{}\"/></plugins></ie>\n",
                    names[5]
                )
            );
            let bundle_files: Vec<_> = std::fs::read_dir(&out)
                .unwrap()
                .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
                .collect();
            assert!(
                !bundle_files
                    .iter()
                    .any(|name| name.contains("gpu") || name.contains("npu")),
                "{platform}: a CPU-only bundle carries a device plugin: {bundle_files:?}"
            );
            let descriptor: serde_json::Value =
                serde_json::from_slice(&std::fs::read(out.join(DESCRIPTOR_FILE_NAME)).unwrap())
                    .unwrap();
            assert_eq!(descriptor["format_version"], 1);
            assert_eq!(descriptor["openvino_version"], "2026.4.1");
            assert_eq!(
                descriptor["load_order"],
                serde_json::json!([names[0], names[1], names[2]])
            );
            assert_eq!(descriptor["plugins_registry"], REGISTRY_FILE_NAME);
            let parsed: crate::RuntimeDescriptor = serde_json::from_value(descriptor).unwrap();
            assert_eq!(parsed.load_order.len(), 3);
        }
    }

    /// PKG-3: a missing or broken version, or any missing library, refuses
    /// and leaves nothing.
    #[test]
    fn missing_inputs_are_refused_without_output() {
        let platform = Platform::LinuxX86_64;
        let good = "2026.4.1-22982-07f9c262b05-releases/2026/4";
        let archive = synthetic_archive(platform, good);
        let out = archive.path().join("bundle");

        std::fs::write(archive.path().join(VERSION_FILE), "broken").unwrap();
        assert!(matches!(
            write_runtime_bundle(archive.path(), platform, DeviceSet::CPU_ONLY, &out),
            Err(PackageError::MalformedVersion { .. })
        ));
        assert!(!out.exists());
        std::fs::remove_file(archive.path().join(VERSION_FILE)).unwrap();
        assert!(matches!(
            write_runtime_bundle(archive.path(), platform, DeviceSet::CPU_ONLY, &out),
            Err(PackageError::Io { action: "read", .. })
        ));
        assert!(!out.exists());
        std::fs::write(archive.path().join(VERSION_FILE), good).unwrap();

        let version = read_archive_version(archive.path()).unwrap();
        let layout = ArchiveLayout::for_platform(platform, &version);
        for (description, directory, name) in layout.copies(DeviceSet::CPU_ONLY).unwrap() {
            let path = archive.path().join(directory).join(name);
            let bytes = std::fs::read(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            let result = write_runtime_bundle(archive.path(), platform, DeviceSet::CPU_ONLY, &out);
            assert!(
                matches!(&result, Err(PackageError::FileMissing { description: found, path: missing, .. })
                    if *found == description && *missing == path),
                "{description}: {result:?}"
            );
            assert!(!out.exists(), "{description} left an output directory");
            std::fs::write(&path, bytes).unwrap();
        }

        let wrong_platform = write_runtime_bundle(
            archive.path(),
            Platform::MacosAarch64,
            DeviceSet::CPU_ONLY,
            &out,
        );
        assert!(matches!(
            wrong_platform,
            Err(PackageError::FileMissing {
                platform: Platform::MacosAarch64,
                ..
            })
        ));
        assert!(!out.exists());
    }

    /// PKG-4: an existing output directory is left alone.
    #[test]
    fn existing_output_is_refused_untouched() {
        let platform = Platform::WindowsX86_64;
        let archive = synthetic_archive(platform, "2026.4.1-1-a");
        let out = archive.path().join("bundle");
        std::fs::create_dir(&out).unwrap();
        std::fs::write(out.join("keep.txt"), "mine").unwrap();
        assert!(matches!(
            write_runtime_bundle(archive.path(), platform, DeviceSet::CPU_ONLY, &out),
            Err(PackageError::OutputExists(_))
        ));
        assert_eq!(listed_names(&out), ["keep.txt"]);
    }

    #[test]
    fn platform_names_round_trip() {
        for platform in Platform::ALL {
            assert_eq!(Platform::parse(platform.name()), Some(platform));
        }
        assert_eq!(Platform::parse("linux"), None);
    }

    /// specs/0025 DEV-5: the GPU and NPU plugin files on the platforms
    /// whose archives ship them, the registry naming the devices carried.
    #[test]
    fn gpu_and_npu_plugins_are_packaged_where_the_archive_ships_them() {
        let all = DeviceSet {
            gpu: true,
            npu: true,
        };
        for (platform, gpu_files, npu_files) in [
            (
                Platform::LinuxX86_64,
                vec!["libopenvino_intel_gpu_plugin.so", "cache.json"],
                vec![
                    "libopenvino_intel_npu_plugin.so",
                    "libopenvino_intel_npu_compiler.so",
                    "libopenvino_intel_npu_compiler_loader.so",
                    "libopenvino_intel_npu_vm_runtime.so",
                    "npu_compiler_version.txt",
                ],
            ),
            (
                Platform::WindowsX86_64,
                vec!["openvino_intel_gpu_plugin.dll", "cache.json"],
                vec![
                    "openvino_intel_npu_plugin.dll",
                    "openvino_intel_npu_compiler.dll",
                    "openvino_intel_npu_compiler_loader.dll",
                    "openvino_intel_npu_vm_runtime.dll",
                    "npu_compiler_version.txt",
                ],
            ),
        ] {
            let archive = synthetic_archive(platform, "2026.4.1-22982-07f9c262b05-releases/2026/4");
            let out = archive.path().join("bundle");
            let packaged = write_runtime_bundle(archive.path(), platform, all, &out).unwrap();
            assert_eq!(packaged.files.len(), 6 + 2 + 5 + 2, "{platform}");
            let listed = listed_names(&out);
            for name in gpu_files.iter().chain(npu_files.iter()) {
                assert!(
                    listed.contains(&(*name).to_string()),
                    "{platform}: {name} missing"
                );
            }
            let registry = std::fs::read_to_string(out.join(REGISTRY_FILE_NAME)).unwrap();
            assert_eq!(
                registry,
                format!(
                    "<ie><plugins><plugin name=\"CPU\" location=\"{}\"/><plugin name=\"GPU\" location=\"{}\"/><plugin name=\"NPU\" location=\"{}\"/></plugins></ie>\n",
                    packaged.layout.cpu_plugin, gpu_files[0], npu_files[0]
                )
            );
            let gpu_only = archive.path().join("gpu-bundle");
            let packaged = write_runtime_bundle(
                archive.path(),
                platform,
                DeviceSet {
                    gpu: true,
                    npu: false,
                },
                &gpu_only,
            )
            .unwrap();
            assert_eq!(packaged.files.len(), 6 + 2 + 2, "{platform}");
            let registry = std::fs::read_to_string(gpu_only.join(REGISTRY_FILE_NAME)).unwrap();
            assert!(
                registry.contains("name=\"GPU\"") && !registry.contains("NPU"),
                "{registry}"
            );
            let without_npu = archive
                .path()
                .join(packaged.layout.library_dir)
                .join(npu_files[1]);
            std::fs::remove_file(&without_npu).unwrap();
            let refused = write_runtime_bundle(
                archive.path(),
                platform,
                all,
                &archive.path().join("npu-bundle"),
            );
            assert!(
                matches!(
                    &refused,
                    Err(PackageError::FileMissing {
                        description: "NPU plugin files",
                        ..
                    })
                ),
                "{refused:?}"
            );
        }
        for platform in [Platform::MacosAarch64, Platform::LinuxAarch64] {
            let archive = synthetic_archive(platform, "2026.4.1-22982-07f9c262b05-releases/2026/4");
            let out = archive.path().join("bundle");
            for devices in [
                DeviceSet {
                    gpu: true,
                    npu: false,
                },
                DeviceSet {
                    gpu: false,
                    npu: true,
                },
            ] {
                let refused = write_runtime_bundle(archive.path(), platform, devices, &out);
                assert!(
                    matches!(&refused, Err(PackageError::DeviceNotOnPlatform { .. })),
                    "{platform}: {refused:?}"
                );
                assert!(!out.exists());
            }
        }
    }

    #[test]
    fn device_sets_parse_and_name_their_registry_entries() {
        assert_eq!(DeviceSet::parse("cpu").unwrap(), DeviceSet::CPU_ONLY);
        assert_eq!(
            DeviceSet::parse("npu, gpu").unwrap(),
            DeviceSet {
                gpu: true,
                npu: true
            }
        );
        assert_eq!(DeviceSet::parse("cpu,gpu").unwrap().names(), ["CPU", "GPU"]);
        assert!(matches!(
            DeviceSet::parse("cpu,tpu"),
            Err(PackageError::UnknownDevice(name)) if name == "tpu"
        ));
    }
}
