//! The worker's scheduling priority class on Windows (specs/0029). The
//! service creates the worker in the idle class, so every thread the worker
//! has, whoever creates it, runs below the vendor's normal-priority threads,
//! and it ends a worker it finds in any other class than the one it set
//! (PRI-1, PRI-7). Before each load the service sets the class the site's
//! `compute_priority` names, idle or normal (specs/0077, EFM-12). Linux
//! and Android place the worker's threads in the idle scheduling class of
//! specs/0004 instead, thread by thread.

#[cfg(windows)]
pub(crate) use platform::{RECORDED_CLASS, class_for, configure, require_class, set_class};

#[cfg(windows)]
mod platform {
    use crate::worker::protocol::WirePriority;
    use std::os::windows::io::AsRawHandle;
    use std::os::windows::process::CommandExt;
    use std::process::{Child, Command};
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Threading::{
        ABOVE_NORMAL_PRIORITY_CLASS, BELOW_NORMAL_PRIORITY_CLASS, GetPriorityClass,
        HIGH_PRIORITY_CLASS, IDLE_PRIORITY_CLASS, NORMAL_PRIORITY_CLASS, REALTIME_PRIORITY_CLASS,
        SetPriorityClass,
    };

    /// What `worker_started` records (PRI-3): the class a worker starts in.
    pub(crate) const RECORDED_CLASS: &str = "IDLE_PRIORITY_CLASS";

    /// Makes the worker start in the idle class, from its first
    /// instruction (PRI-1).
    pub(crate) fn configure(command: &mut Command) {
        command.creation_flags(IDLE_PRIORITY_CLASS);
    }

    /// The class the site's priority names (specs/0077, EFM-12).
    pub(crate) fn class_for(priority: WirePriority) -> u32 {
        match priority {
            WirePriority::Idle => IDLE_PRIORITY_CLASS,
            WirePriority::Normal => NORMAL_PRIORITY_CLASS,
        }
    }

    /// Puts the worker in `class` and reads it back.
    pub(crate) fn set_class(worker: &Child, class: u32) -> Result<(), String> {
        if unsafe { SetPriorityClass(worker.as_raw_handle() as HANDLE, class) } == 0 {
            return Err(format!(
                "the worker could not be put in {}: {}",
                class_name(class),
                std::io::Error::last_os_error()
            ));
        }
        require_class(worker, class)
    }

    /// Reads the worker's class and refuses any but `expected`, naming the
    /// class read (PRI-1, PRI-7).
    pub(crate) fn require_class(worker: &Child, expected: u32) -> Result<(), String> {
        let class = unsafe { GetPriorityClass(worker.as_raw_handle() as HANDLE) };
        if class == 0 {
            return Err(format!(
                "the worker's priority class could not be read: {}",
                std::io::Error::last_os_error()
            ));
        }
        judge(class, expected)
    }

    fn judge(class: u32, expected: u32) -> Result<(), String> {
        if class == expected {
            return Ok(());
        }
        Err(format!(
            "the worker runs in {}, not in {}",
            class_name(class),
            class_name(expected)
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
        fn only_the_expected_class_is_accepted() {
            assert!(judge(IDLE_PRIORITY_CLASS, IDLE_PRIORITY_CLASS).is_ok());
            assert!(judge(NORMAL_PRIORITY_CLASS, NORMAL_PRIORITY_CLASS).is_ok());
            for (class, name) in [
                (NORMAL_PRIORITY_CLASS, "NORMAL_PRIORITY_CLASS"),
                (BELOW_NORMAL_PRIORITY_CLASS, "BELOW_NORMAL_PRIORITY_CLASS"),
                (HIGH_PRIORITY_CLASS, "HIGH_PRIORITY_CLASS"),
                (REALTIME_PRIORITY_CLASS, "REALTIME_PRIORITY_CLASS"),
            ] {
                let refusal = judge(class, IDLE_PRIORITY_CLASS).unwrap_err();
                assert!(refusal.contains(name), "{refusal}");
                assert!(refusal.contains("not in IDLE_PRIORITY_CLASS"), "{refusal}");
            }
            let refusal = judge(IDLE_PRIORITY_CLASS, NORMAL_PRIORITY_CLASS).unwrap_err();
            assert!(
                refusal.contains("not in NORMAL_PRIORITY_CLASS"),
                "{refusal}"
            );
            assert!(
                judge(0x1234, IDLE_PRIORITY_CLASS)
                    .unwrap_err()
                    .contains("unknown priority class 0x1234")
            );
        }

        #[test]
        fn the_site_priority_names_the_class() {
            assert_eq!(class_for(WirePriority::Idle), IDLE_PRIORITY_CLASS);
            assert_eq!(class_for(WirePriority::Normal), NORMAL_PRIORITY_CLASS);
        }
    }
}
