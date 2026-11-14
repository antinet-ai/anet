//! The operating system's cap on a worker's memory (specs/0028, WRK-12)
//! and, for the vision worker, its CPU (specs/0031, VW-2): a job object on
//! Windows, and on Linux a cgroup under a directory the site delegated to
//! the engine's account. Where neither applies the language-model worker
//! runs uncapped and its start record says so.

use crate::errors::ServeError;
use std::path::Path;
use std::process::Child;

pub(crate) struct AppliedCap {
    description: String,
    _guard: platform::CapGuard,
}

impl AppliedCap {
    /// What `worker_started` records.
    pub(crate) fn description(&self) -> &str {
        &self.description
    }
}

/// Refuses a setting this platform cannot honour, before any worker runs.
pub(crate) fn check_configuration(cgroup_directory: Option<&Path>) -> Result<(), ServeError> {
    platform::check_configuration(cgroup_directory)
}

/// Caps `worker`, which must not have been told to do anything yet.
pub(crate) fn apply(
    worker: &Child,
    memory_bytes: u64,
    cpu_cores: Option<f64>,
    cgroup_directory: Option<&Path>,
    group_prefix: &'static str,
) -> Result<AppliedCap, ServeError> {
    let (description, guard) = platform::apply(
        worker,
        memory_bytes,
        cpu_cores,
        cgroup_directory,
        group_prefix,
    )?;
    Ok(AppliedCap {
        description,
        _guard: guard,
    })
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod platform {
    use crate::errors::ServeError;
    use std::path::{Path, PathBuf};
    use std::process::Child;

    const MEMORY_LIMIT_FILE: &str = "memory.max";
    const SWAP_LIMIT_FILE: &str = "memory.swap.max";
    const CPU_LIMIT_FILE: &str = "cpu.max";
    const MEMBERS_FILE: &str = "cgroup.procs";
    const CPU_PERIOD_MICROSECONDS: u64 = 100_000;
    const CPU_MIN_QUOTA_MICROSECONDS: u64 = 1_000;

    pub(super) struct CapGuard {
        cgroup: Option<PathBuf>,
    }

    impl Drop for CapGuard {
        fn drop(&mut self) {
            if let Some(cgroup) = &self.cgroup
                && let Err(error) = std::fs::remove_dir(cgroup)
            {
                tracing::warn!(cgroup = %cgroup.display(), %error, "the worker's cgroup was not removed");
            }
        }
    }

    /// Writes a control file the kernel made; a file it did not make is
    /// reported as missing, never created.
    fn write_control(file: &Path, value: &str) -> std::io::Result<()> {
        use std::io::Write;
        std::fs::OpenOptions::new()
            .write(true)
            .open(file)?
            .write_all(value.as_bytes())
    }

    pub(super) fn check_configuration(cgroup_directory: Option<&Path>) -> Result<(), ServeError> {
        match cgroup_directory {
            Some(directory) if !directory.is_absolute() => Err(ServeError::WorkerConfig(format!(
                "the worker's cgroup directory {} is not an absolute path",
                directory.display()
            ))),
            _ => Ok(()),
        }
    }

    pub(super) fn apply(
        worker: &Child,
        memory_bytes: u64,
        cpu_cores: Option<f64>,
        cgroup_directory: Option<&Path>,
        group_prefix: &'static str,
    ) -> Result<(String, CapGuard), ServeError> {
        let Some(directory) = cgroup_directory else {
            if cpu_cores.is_some() {
                return Err(ServeError::VisionConfig(
                    "a CPU cap needs a cgroup directory".to_string(),
                ));
            }
            return Ok(("none".to_string(), CapGuard { cgroup: None }));
        };
        let cgroup = directory.join(format!("{group_prefix}-{}", worker.id()));
        let failed = |file: &Path| {
            let file = file.to_path_buf();
            move |source| ServeError::WorkerCap { file, source }
        };
        // A group of the same name can only be left from a worker with the
        // same process ID whose service ended before removing it; an empty
        // group is removable, and one that still has members is an error.
        match std::fs::remove_dir(&cgroup) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(failed(&cgroup)(error)),
        }
        std::fs::create_dir(&cgroup).map_err(failed(&cgroup))?;
        let guard = CapGuard {
            cgroup: Some(cgroup.clone()),
        };
        let limit_file = cgroup.join(MEMORY_LIMIT_FILE);
        write_control(&limit_file, &memory_bytes.to_string()).map_err(failed(&limit_file))?;
        // A worker over its limit must end, not swap: swapping would slow
        // the machine the cap is there to protect. The file is absent
        // where the kernel accounts no swap.
        let swap_file = cgroup.join(SWAP_LIMIT_FILE);
        match write_control(&swap_file, "0") {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(failed(&swap_file)(error)),
        }
        let mut description = format!(
            "cgroup {} {MEMORY_LIMIT_FILE} {memory_bytes}",
            cgroup.display()
        );
        if let Some(cores) = cpu_cores {
            let quota = ((cores * CPU_PERIOD_MICROSECONDS as f64).ceil() as u64)
                .max(CPU_MIN_QUOTA_MICROSECONDS);
            let value = format!("{quota} {CPU_PERIOD_MICROSECONDS}");
            let cpu_file = cgroup.join(CPU_LIMIT_FILE);
            write_control(&cpu_file, &value).map_err(failed(&cpu_file))?;
            description.push_str(&format!(" {CPU_LIMIT_FILE} {value}"));
        }
        let members_file = cgroup.join(MEMBERS_FILE);
        write_control(&members_file, &worker.id().to_string()).map_err(failed(&members_file))?;
        Ok((description, guard))
    }
}

#[cfg(windows)]
mod platform {
    use crate::errors::ServeError;
    use std::os::windows::io::AsRawHandle;
    use std::path::{Path, PathBuf};
    use std::process::Child;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_JOB_MEMORY,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JobObjectExtendedLimitInformation, SetInformationJobObject,
    };

    pub(super) struct CapGuard {
        job: HANDLE,
    }

    // SAFETY: a job handle is a kernel object reference that any thread of
    // the process may close.
    unsafe impl Send for CapGuard {}

    impl Drop for CapGuard {
        fn drop(&mut self) {
            // Closing the last handle ends whatever is still in the job.
            unsafe { CloseHandle(self.job) };
        }
    }

    pub(super) fn check_configuration(cgroup_directory: Option<&Path>) -> Result<(), ServeError> {
        match cgroup_directory {
            Some(_) => Err(ServeError::WorkerConfig(
                "a cgroup directory is a Linux setting; on Windows the worker is capped by a job object"
                    .to_string(),
            )),
            None => Ok(()),
        }
    }

    fn failed(step: &'static str) -> ServeError {
        ServeError::WorkerCap {
            file: PathBuf::from(step),
            source: std::io::Error::last_os_error(),
        }
    }

    pub(super) fn apply(
        worker: &Child,
        memory_bytes: u64,
        cpu_cores: Option<f64>,
        _cgroup_directory: Option<&Path>,
        _group_prefix: &'static str,
    ) -> Result<(String, CapGuard), ServeError> {
        if cpu_cores.is_some() {
            return Err(ServeError::VisionConfig(
                "a CPU cap is a Linux cgroup setting".to_string(),
            ));
        }
        let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if job.is_null() {
            return Err(failed("the worker's job object (create)"));
        }
        let guard = CapGuard { job };
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        limits.BasicLimitInformation.LimitFlags =
            JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        limits.JobMemoryLimit = usize::try_from(memory_bytes).unwrap_or(usize::MAX);
        let limits_bytes =
            u32::try_from(std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>())
                .expect("the limit structure is a few hundred bytes");
        if unsafe {
            SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                std::ptr::from_ref(&limits).cast(),
                limits_bytes,
            )
        } == 0
        {
            return Err(failed("the worker's job object (set the memory limit)"));
        }
        if unsafe { AssignProcessToJobObject(job, worker.as_raw_handle() as HANDLE) } == 0 {
            return Err(failed("the worker's job object (assign the worker)"));
        }
        Ok((format!("job_object memory {memory_bytes}"), guard))
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
mod platform {
    use crate::errors::ServeError;
    use std::path::Path;
    use std::process::Child;

    pub(super) struct CapGuard;

    pub(super) fn check_configuration(cgroup_directory: Option<&Path>) -> Result<(), ServeError> {
        match cgroup_directory {
            Some(_) => Err(ServeError::WorkerConfig(format!(
                "a cgroup directory is a Linux setting, and {} has no cap for the worker",
                std::env::consts::OS
            ))),
            None => Ok(()),
        }
    }

    pub(super) fn apply(
        _worker: &Child,
        _memory_bytes: u64,
        cpu_cores: Option<f64>,
        _cgroup_directory: Option<&Path>,
        _group_prefix: &'static str,
    ) -> Result<(String, CapGuard), ServeError> {
        if cpu_cores.is_some() {
            return Err(ServeError::VisionConfig(format!(
                "a CPU cap is a Linux cgroup setting, and {} has none",
                std::env::consts::OS
            )));
        }
        Ok(("none".to_string(), CapGuard))
    }
}
