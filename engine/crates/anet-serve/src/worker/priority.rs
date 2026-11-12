//! The worker's scheduling priority class on Windows (specs/0029). The
//! service creates the worker in the idle class, so every thread the worker
//! has, whoever creates it, runs below the vendor's normal-priority threads,
//! and it ends a worker it finds in any other class (PRI-1, PRI-7). Linux
//! and Android place the worker's threads in the idle scheduling class of
//! specs/0004 instead, thread by thread.

#[cfg(windows)]
pub(crate) use platform::{RECORDED_CLASS, configure, require_idle};

#[cfg(windows)]
mod platform {
    use std::os::windows::io::AsRawHandle;
    use std::os::windows::process::CommandExt;
    use std::process::{Child, Command};
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Threading::{
        ABOVE_NORMAL_PRIORITY_CLASS, BELOW_NORMAL_PRIORITY_CLASS, GetPriorityClass,
        HIGH_PRIORITY_CLASS, IDLE_PRIORITY_CLASS, NORMAL_PRIORITY_CLASS, REALTIME_PRIORITY_CLASS,
    };

    /// What `worker_started` records (PRI-3).
    pub(crate) const RECORDED_CLASS: &str = "IDLE_PRIORITY_CLASS";

    /// Makes the worker start in the idle class, from its first
    /// instruction (PRI-1).
    pub(crate) fn configure(command: &mut Command) {
        command.creation_flags(IDLE_PRIORITY_CLASS);
    }

    /// Reads the worker's class and refuses any but the idle class, naming
    /// the class read (PRI-1, PRI-7).
    pub(crate) fn require_idle(worker: &Child) -> Result<(), String> {
        let class = unsafe { GetPriorityClass(worker.as_raw_handle() as HANDLE) };
        if class == 0 {
            return Err(format!(
                "the worker's priority class could not be read: {}",
                std::io::Error::last_os_error()
            ));
        }
        judge(class)
    }

    fn judge(class: u32) -> Result<(), String> {
        if class == IDLE_PRIORITY_CLASS {
            return Ok(());
        }
        Err(format!(
            "the worker runs in {}, not in {RECORDED_CLASS}",
            class_name(class)
        ))
    }

    fn class_name(class: u32) -> String {
        let name = match class {
            IDLE_PRIORITY_CLASS => "IDLE_PRIORITY_CLASS",
            BELOW_NORMAL_PRIORITY_CLASS => "BELOW_NORMAL_PRIORITY_CLASS",
            NORMAL_PRIORITY_CLASS => "NORMAL_PRIORITY_CLASS",
            ABOVE_NORMAL_PRIORITY_CLASS => "ABOVE_NORMAL_PRIORITY_CLASS",
            HIGH_PRIORITY_CLASS => "HIGH_PRIORITY_CLASS",
            REALTIME_PRIORITY_CLASS => "REALTIME_PRIORITY_CLASS",
            other => return format!("an unknown priority class {other:#x}"),
        };
        name.to_string()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn only_the_idle_class_is_accepted() {
            assert!(judge(IDLE_PRIORITY_CLASS).is_ok());
            for (class, name) in [
                (NORMAL_PRIORITY_CLASS, "NORMAL_PRIORITY_CLASS"),
                (BELOW_NORMAL_PRIORITY_CLASS, "BELOW_NORMAL_PRIORITY_CLASS"),
                (HIGH_PRIORITY_CLASS, "HIGH_PRIORITY_CLASS"),
                (REALTIME_PRIORITY_CLASS, "REALTIME_PRIORITY_CLASS"),
            ] {
                let refusal = judge(class).unwrap_err();
                assert!(refusal.contains(name), "{refusal}");
            }
            assert!(
                judge(0x1234)
                    .unwrap_err()
                    .contains("unknown priority class 0x1234")
            );
        }
    }
}
