use crate::errors::ServeError;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct VisionConfig {
    pub executable: PathBuf,
    pub data_directory: PathBuf,
    pub install_directory: PathBuf,
    pub memory_bytes: u64,
    pub cpu_cores: f64,
    pub cgroup_directory: PathBuf,
    /// The chip the installed `anet-vision` is built for; only vision
    /// bundles for it are imported, activated or handed over (specs/0032,
    /// VMT-4).
    pub chip: anet_trust::VisionChip,
    /// The privileged host helper's socket (specs/0039, HHL-5); without it
    /// every host change the worker asks for is refused.
    pub host_helper: Option<PathBuf>,
}

enum Expected {
    File,
    Directory,
}

impl VisionConfig {
    pub(crate) fn check(&self) -> Result<(), ServeError> {
        if !cfg!(target_os = "linux") {
            return Err(ServeError::VisionConfig(format!(
                "the vision worker runs on Linux only, not on {}",
                std::env::consts::OS
            )));
        }
        check_path("--vision", &self.executable, Expected::File)?;
        check_path("--vision-data", &self.data_directory, Expected::Directory)?;
        check_path(
            "--vision-install",
            &self.install_directory,
            Expected::Directory,
        )?;
        check_path(
            "--vision-cgroup",
            &self.cgroup_directory,
            Expected::Directory,
        )?;
        let machine_memory = machine_memory_bytes()?;
        if self.memory_bytes == 0 || self.memory_bytes > machine_memory {
            return Err(ServeError::VisionConfig(format!(
                "--vision-memory must be between 1 byte and the machine's {machine_memory} bytes"
            )));
        }
        let machine_cores = std::thread::available_parallelism()
            .map_err(|error| {
                ServeError::VisionConfig(format!("the machine's cores cannot be read: {error}"))
            })?
            .get();
        if !self.cpu_cores.is_finite()
            || self.cpu_cores <= 0.0
            || self.cpu_cores > machine_cores as f64
        {
            return Err(ServeError::VisionConfig(format!(
                "--vision-cpus must be above 0 and at most the machine's {machine_cores} cores"
            )));
        }
        Ok(())
    }

    #[cfg(unix)]
    pub(crate) fn library_directory(&self) -> PathBuf {
        self.install_directory.join("lib")
    }

    #[cfg(unix)]
    pub(crate) fn working_directory(&self) -> Result<&Path, ServeError> {
        self.executable
            .parent()
            .ok_or_else(|| ServeError::VisionConfig("--vision names no directory".to_string()))
    }
}

fn check_path(setting: &str, path: &Path, expected: Expected) -> Result<(), ServeError> {
    if !path.is_absolute() {
        return Err(ServeError::VisionConfig(format!(
            "{setting} {} is not an absolute path",
            path.display()
        )));
    }
    let metadata = std::fs::symlink_metadata(path).map_err(|error| {
        ServeError::VisionConfig(format!(
            "{setting} {} cannot be inspected: {error}",
            path.display()
        ))
    })?;
    let fits = match expected {
        Expected::File => metadata.is_file(),
        Expected::Directory => metadata.is_dir(),
    };
    if !fits {
        let wanted = match expected {
            Expected::File => "a regular file",
            Expected::Directory => "a directory",
        };
        return Err(ServeError::VisionConfig(format!(
            "{setting} {} is not {wanted}{}",
            path.display(),
            if metadata.file_type().is_symlink() {
                " but a symbolic link"
            } else {
                ""
            }
        )));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn machine_memory_bytes() -> Result<u64, ServeError> {
    let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
    let page_bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if pages <= 0 || page_bytes <= 0 {
        return Err(ServeError::VisionConfig(
            "the machine's memory cannot be read".to_string(),
        ));
    }
    Ok((pages as u64).saturating_mul(page_bytes as u64))
}

#[cfg(not(target_os = "linux"))]
fn machine_memory_bytes() -> Result<u64, ServeError> {
    Err(ServeError::VisionConfig(
        "the vision worker runs on Linux only".to_string(),
    ))
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    fn valid(root: &Path) -> VisionConfig {
        let install = root.join("install");
        std::fs::create_dir_all(install.join("bin")).unwrap();
        std::fs::create_dir_all(root.join("data")).unwrap();
        std::fs::create_dir_all(root.join("cgroup")).unwrap();
        let executable = install.join("bin/anet-vision");
        std::fs::write(&executable, b"#!/bin/sh\n").unwrap();
        VisionConfig {
            executable,
            data_directory: root.join("data"),
            install_directory: install,
            memory_bytes: 1 << 30,
            cpu_cores: 1.0,
            cgroup_directory: root.join("cgroup"),
            chip: anet_trust::VisionChip::Rv1126b,
            host_helper: None,
        }
    }

    #[test]
    fn every_setting_is_checked() {
        let root = anet_test_support::private_temp_dir();
        let config = valid(root.path());
        config.check().unwrap();

        let refused = |change: &dyn Fn(&mut VisionConfig), named: &str| {
            let mut config = valid(root.path());
            change(&mut config);
            let error = config.check().unwrap_err().to_string();
            assert!(error.contains(named), "{error} does not name {named}");
        };
        refused(
            &|config| config.executable = "bin/anet-vision".into(),
            "--vision ",
        );
        refused(
            &|config| config.executable = config.install_directory.clone(),
            "--vision ",
        );
        let link = root.path().join("link");
        std::os::unix::fs::symlink(&config.executable, &link).unwrap();
        refused(&|config| config.executable = link.clone(), "symbolic link");
        refused(
            &|config| config.data_directory = config.executable.clone(),
            "--vision-data",
        );
        refused(
            &|config| config.install_directory = "relative".into(),
            "--vision-install",
        );
        refused(
            &|config| config.cgroup_directory = root.path().join("missing"),
            "--vision-cgroup",
        );
        refused(&|config| config.memory_bytes = 0, "--vision-memory");
        refused(&|config| config.memory_bytes = u64::MAX, "--vision-memory");
        refused(&|config| config.cpu_cores = 0.0, "--vision-cpus");
        refused(&|config| config.cpu_cores = f64::NAN, "--vision-cpus");
        refused(&|config| config.cpu_cores = 1.0e6, "--vision-cpus");
    }
}

#[cfg(all(test, not(target_os = "linux")))]
mod tests {
    use super::*;

    #[test]
    fn other_platforms_are_refused() {
        let config = VisionConfig {
            executable: "/opt/anet/vision/bin/anet-vision".into(),
            data_directory: "/var/lib/anet/vision".into(),
            install_directory: "/opt/anet/vision".into(),
            memory_bytes: 1 << 30,
            cpu_cores: 1.0,
            cgroup_directory: "/sys/fs/cgroup/anet".into(),
            chip: anet_trust::VisionChip::X86,
            host_helper: None,
        };
        let error = config.check().unwrap_err().to_string();
        assert!(error.contains("Linux only"), "{error}");
    }
}
