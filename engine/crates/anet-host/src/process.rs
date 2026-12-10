//! A process named exactly, and a watch on its exit (specs/0028, WRK-14).
//! A process ID alone names whichever process holds it now, so an identity
//! pairs it with the operating system's creation stamp for that process.

use std::io;
use std::time::Instant;

#[derive(Debug, thiserror::Error)]
pub enum ProcessWatchError {
    #[error(
        "A process identity needs a nonzero process ID and creation stamp, got {process_id} and {creation_stamp}"
    )]
    InvalidIdentity {
        process_id: u32,
        creation_stamp: u64,
    },
    #[error(
        "No process {process_id} with creation stamp {creation_stamp} is running: it has exited, or the ID now names another process"
    )]
    Stale {
        process_id: u32,
        creation_stamp: u64,
    },
    #[error("This machine cannot watch a process exactly ({operation}): {source}")]
    Unsupported {
        operation: &'static str,
        #[source]
        source: io::Error,
    },
    #[error("Could not {operation}: {source}")]
    Observation {
        operation: &'static str,
        #[source]
        source: io::Error,
    },
    #[error(
        "The watch on process {process_id} failed in an earlier wait, which may have taken its exit notice with it; make a new watch"
    )]
    Spent { process_id: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProcessIdentity {
    process_id: u32,
    creation_stamp: u64,
}

impl ProcessIdentity {
    pub fn new(process_id: u32, creation_stamp: u64) -> Result<Self, ProcessWatchError> {
        if process_id == 0 || creation_stamp == 0 {
            return Err(ProcessWatchError::InvalidIdentity {
                process_id,
                creation_stamp,
            });
        }
        Ok(Self {
            process_id,
            creation_stamp,
        })
    }

    pub fn current() -> Result<Self, ProcessWatchError> {
        Self::of_running(std::process::id())
    }

    /// The identity of the process that holds `process_id` now. Exact for
    /// the caller's own process and for a child it has not waited for,
    /// whose ID cannot be reused yet.
    pub fn of_running(process_id: u32) -> Result<Self, ProcessWatchError> {
        match platform::read_stamp(process_id)? {
            Some(stamp) => Self::new(process_id, stamp.value),
            None => Err(ProcessWatchError::Stale {
                process_id,
                creation_stamp: 0,
            }),
        }
    }

    pub fn process_id(&self) -> u32 {
        self.process_id
    }

    pub fn creation_stamp(&self) -> u64 {
        self.creation_stamp
    }

    fn stale(&self) -> ProcessWatchError {
        ProcessWatchError::Stale {
            process_id: self.process_id,
            creation_stamp: self.creation_stamp,
        }
    }

    fn ensure_still_named(&self) -> Result<(), ProcessWatchError> {
        match platform::read_stamp(self.process_id)? {
            Some(stamp) if stamp.value == self.creation_stamp && !stamp.unobservable => Ok(()),
            _ => Err(self.stale()),
        }
    }
}

/// Reports the exit of one identity from the operating system's own
/// notification. A stale identity is refused when the watch is made and is
/// never reported as an exit that was seen.
#[derive(Debug)]
pub struct ProcessWatch {
    identity: ProcessIdentity,
    observer: platform::Observer,
    state: WatchState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WatchState {
    Watching,
    Exited,
    /// A wait failed after the notice may have been taken: the macOS queue
    /// delivers its one-shot exit event once, even when it carries an error,
    /// so a later wait could never see the exit and would report a running
    /// process.
    Spent,
}

impl WatchState {
    fn wait_until(
        &mut self,
        identity: ProcessIdentity,
        deadline: Instant,
        mut observe: impl FnMut(Instant) -> Result<bool, ProcessWatchError>,
    ) -> Result<bool, ProcessWatchError> {
        loop {
            match self {
                Self::Exited => return Ok(true),
                Self::Spent => {
                    return Err(ProcessWatchError::Spent {
                        process_id: identity.process_id,
                    });
                }
                Self::Watching => {}
            }
            match observe(deadline) {
                Ok(true) => {
                    *self = Self::Exited;
                    return Ok(true);
                }
                Ok(false) if Instant::now() >= deadline => return Ok(false),
                Ok(false) => {}
                Err(error) => {
                    *self = Self::Spent;
                    return Err(error);
                }
            }
        }
    }
}

impl ProcessWatch {
    pub fn new(identity: ProcessIdentity) -> Result<Self, ProcessWatchError> {
        identity.ensure_still_named()?;
        let observer =
            platform::Observer::open(identity.process_id)?.ok_or_else(|| identity.stale())?;
        // The process may have exited and its ID been reused between the
        // first read and the observer, which would bind the observer to the
        // successor; the stamp read after acquiring it rules that out.
        identity.ensure_still_named()?;
        Ok(Self {
            identity,
            observer,
            state: WatchState::Watching,
        })
    }

    pub fn identity(&self) -> ProcessIdentity {
        self.identity
    }

    pub fn has_exited(&mut self) -> Result<bool, ProcessWatchError> {
        self.wait_until(Instant::now())
    }

    /// Whether the exit was seen by `deadline`; `false` means only that the
    /// deadline passed first. After a wait that failed, every later wait is
    /// refused as [`ProcessWatchError::Spent`].
    pub fn wait_until(&mut self, deadline: Instant) -> Result<bool, ProcessWatchError> {
        let observer = &self.observer;
        self.state
            .wait_until(self.identity, deadline, |deadline| observer.wait(deadline))
    }
}

struct CreationStamp {
    value: u64,
    /// The process still has an entry but can no longer be registered for
    /// an exit notification, so a watch must not be made on it.
    unobservable: bool,
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod platform {
    use super::{CreationStamp, ProcessWatchError};
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::time::Instant;

    const STAT_START_TIME_FIELD: usize = 22;
    const STAT_FIRST_FIELD_AFTER_NAME: usize = 3;

    fn observation(operation: &'static str, source: io::Error) -> ProcessWatchError {
        ProcessWatchError::Observation { operation, source }
    }

    pub(super) fn read_stamp(process_id: u32) -> Result<Option<CreationStamp>, ProcessWatchError> {
        let path = format!("/proc/{process_id}/stat");
        let stat = match std::fs::read_to_string(&path) {
            Ok(stat) => stat,
            Err(error)
                if error.kind() == io::ErrorKind::NotFound
                    || error.raw_os_error() == Some(libc::ESRCH) =>
            {
                return Ok(None);
            }
            Err(error) => return Err(observation("read /proc/<pid>/stat", error)),
        };
        let value = parse_start_time(&stat).ok_or_else(|| {
            observation(
                "read the start time in /proc/<pid>/stat",
                io::Error::new(io::ErrorKind::InvalidData, "the record is malformed"),
            )
        })?;
        Ok(Some(CreationStamp {
            value,
            unobservable: false,
        }))
    }

    /// The second field is the process's name in parentheses, and a name
    /// may itself hold spaces and parentheses, so the fixed fields are
    /// counted from after the last closing parenthesis.
    pub(super) fn parse_start_time(stat: &str) -> Option<u64> {
        let after_name = &stat[stat.rfind(')')? + 1..];
        let start_time = after_name
            .split_ascii_whitespace()
            .nth(STAT_START_TIME_FIELD - STAT_FIRST_FIELD_AFTER_NAME)?
            .parse::<u64>()
            .ok()?;
        (start_time != 0).then_some(start_time)
    }

    #[derive(Debug)]
    pub(super) struct Observer {
        process_descriptor: OwnedFd,
    }

    impl Observer {
        pub(super) fn open(process_id: u32) -> Result<Option<Self>, ProcessWatchError> {
            let process_id = libc::pid_t::try_from(process_id).map_err(|_| {
                observation(
                    "open a process descriptor",
                    io::Error::new(io::ErrorKind::InvalidInput, "the process ID is too large"),
                )
            })?;
            let descriptor = unsafe { libc::syscall(libc::SYS_pidfd_open, process_id, 0) };
            if descriptor < 0 {
                let error = io::Error::last_os_error();
                return match error.raw_os_error() {
                    Some(libc::ESRCH) => Ok(None),
                    Some(libc::ENOSYS) => Err(ProcessWatchError::Unsupported {
                        operation: "pidfd_open needs Linux 5.3 or later",
                        source: error,
                    }),
                    _ => Err(observation("open a process descriptor", error)),
                };
            }
            let descriptor = libc::c_int::try_from(descriptor).map_err(|_| {
                observation(
                    "open a process descriptor",
                    io::Error::new(io::ErrorKind::InvalidData, "the descriptor is out of range"),
                )
            })?;
            Ok(Some(Self {
                process_descriptor: unsafe { OwnedFd::from_raw_fd(descriptor) },
            }))
        }

        pub(super) fn wait(&self, deadline: Instant) -> Result<bool, ProcessWatchError> {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let timeout = libc::c_int::try_from(remaining.as_millis().saturating_add(1))
                .unwrap_or(libc::c_int::MAX);
            let timeout = if remaining.is_zero() { 0 } else { timeout };
            let mut event = libc::pollfd {
                fd: self.process_descriptor.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            let ready = unsafe { libc::poll(&mut event, 1, timeout) };
            if ready < 0 {
                let error = io::Error::last_os_error();
                if error.kind() == io::ErrorKind::Interrupted {
                    return Ok(false);
                }
                return Err(observation("wait on the process descriptor", error));
            }
            if event.revents & (libc::POLLERR | libc::POLLNVAL) != 0 {
                return Err(observation(
                    "wait on the process descriptor",
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "the descriptor is not a process",
                    ),
                ));
            }
            Ok(event.revents & (libc::POLLIN | libc::POLLHUP) != 0)
        }
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use super::{CreationStamp, ProcessWatchError};
    use std::io;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::time::Instant;

    const MICROSECONDS_PER_SECOND: u64 = 1_000_000;

    fn observation(operation: &'static str, source: io::Error) -> ProcessWatchError {
        ProcessWatchError::Observation { operation, source }
    }

    pub(super) fn read_stamp(process_id: u32) -> Result<Option<CreationStamp>, ProcessWatchError> {
        let process_id = libc::c_int::try_from(process_id).map_err(|_| {
            observation(
                "read the process's start time",
                io::Error::new(io::ErrorKind::InvalidInput, "the process ID is too large"),
            )
        })?;
        let mut info = std::mem::MaybeUninit::<libc::proc_bsdinfo>::zeroed();
        let size = libc::c_int::try_from(std::mem::size_of::<libc::proc_bsdinfo>())
            .expect("proc_bsdinfo is a few hundred bytes");
        let written = unsafe {
            libc::proc_pidinfo(
                process_id,
                libc::PROC_PIDTBSDINFO,
                0,
                info.as_mut_ptr().cast::<libc::c_void>(),
                size,
            )
        };
        if written != size {
            let error = io::Error::last_os_error();
            if written == 0 && error.raw_os_error() == Some(libc::ESRCH) {
                return Ok(None);
            }
            return Err(observation("read the process's start time", error));
        }
        let info = unsafe { info.assume_init() };
        let value = info
            .pbi_start_tvsec
            .checked_mul(MICROSECONDS_PER_SECOND)
            .and_then(|microseconds| microseconds.checked_add(info.pbi_start_tvusec))
            .filter(|value| *value != 0)
            .ok_or_else(|| {
                observation(
                    "read the process's start time",
                    io::Error::new(io::ErrorKind::InvalidData, "the start time is out of range"),
                )
            })?;
        Ok(Some(CreationStamp {
            value,
            // An exit notification is delivered once, when the process
            // exits; a process that already has cannot be registered for it.
            unobservable: info.pbi_status == libc::SZOMB,
        }))
    }

    #[derive(Debug)]
    pub(super) struct Observer {
        queue: OwnedFd,
    }

    impl Observer {
        pub(super) fn open(process_id: u32) -> Result<Option<Self>, ProcessWatchError> {
            let raw_queue = unsafe { libc::kqueue() };
            if raw_queue < 0 {
                return Err(observation(
                    "create a kernel event queue",
                    io::Error::last_os_error(),
                ));
            }
            let queue = unsafe { OwnedFd::from_raw_fd(raw_queue) };
            if unsafe { libc::fcntl(queue.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
                return Err(observation(
                    "mark the kernel event queue close-on-exec",
                    io::Error::last_os_error(),
                ));
            }
            let registration = libc::kevent {
                ident: process_id as libc::uintptr_t,
                filter: libc::EVFILT_PROC,
                flags: libc::EV_ADD | libc::EV_ONESHOT,
                fflags: libc::NOTE_EXIT,
                data: 0,
                udata: std::ptr::null_mut(),
            };
            let registered = unsafe {
                libc::kevent(
                    queue.as_raw_fd(),
                    &registration,
                    1,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                )
            };
            if registered < 0 {
                let error = io::Error::last_os_error();
                if error.raw_os_error() == Some(libc::ESRCH) {
                    return Ok(None);
                }
                return Err(observation("register for the process's exit", error));
            }
            Ok(Some(Self { queue }))
        }

        pub(super) fn wait(&self, deadline: Instant) -> Result<bool, ProcessWatchError> {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let timeout = libc::timespec {
                tv_sec: libc::time_t::try_from(remaining.as_secs()).unwrap_or(libc::time_t::MAX),
                tv_nsec: libc::c_long::from(remaining.subsec_nanos()),
            };
            let mut event = std::mem::MaybeUninit::<libc::kevent>::zeroed();
            let received = unsafe {
                libc::kevent(
                    self.queue.as_raw_fd(),
                    std::ptr::null(),
                    0,
                    event.as_mut_ptr(),
                    1,
                    &timeout,
                )
            };
            if received < 0 {
                let error = io::Error::last_os_error();
                if error.kind() == io::ErrorKind::Interrupted {
                    return Ok(false);
                }
                return Err(observation("wait for the process's exit", error));
            }
            if received == 0 {
                return Ok(false);
            }
            let event = unsafe { event.assume_init() };
            if event.flags & libc::EV_ERROR != 0 {
                let code = i32::try_from(event.data).unwrap_or(libc::EIO);
                return Err(observation(
                    "wait for the process's exit",
                    io::Error::from_raw_os_error(code),
                ));
            }
            if event.filter != libc::EVFILT_PROC || event.fflags & libc::NOTE_EXIT == 0 {
                return Err(observation(
                    "wait for the process's exit",
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "the queue reported another event",
                    ),
                ));
            }
            Ok(true)
        }
    }
}

#[cfg(windows)]
mod platform {
    use super::{CreationStamp, ProcessWatchError};
    use std::io;
    use std::time::Instant;
    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_INVALID_PARAMETER, FILETIME, HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT,
    };
    use windows_sys::Win32::System::Threading::{
        GetProcessTimes, INFINITE, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        PROCESS_SYNCHRONIZE, WaitForSingleObject,
    };

    fn observation(operation: &'static str, source: io::Error) -> ProcessWatchError {
        ProcessWatchError::Observation { operation, source }
    }

    struct ProcessHandle(HANDLE);

    // SAFETY: a process handle is a kernel object reference that any thread
    // of the process may use and close.
    unsafe impl Send for ProcessHandle {}

    impl Drop for ProcessHandle {
        fn drop(&mut self) {
            unsafe { CloseHandle(self.0) };
        }
    }

    impl ProcessHandle {
        fn open(
            process_id: u32,
            access: u32,
            operation: &'static str,
        ) -> Result<Option<Self>, ProcessWatchError> {
            let handle = unsafe { OpenProcess(access, 0, process_id) };
            if handle.is_null() {
                let error = io::Error::last_os_error();
                // OpenProcess answers an ID that names no process with
                // ERROR_INVALID_PARAMETER.
                if error.raw_os_error() == i32::try_from(ERROR_INVALID_PARAMETER).ok() {
                    return Ok(None);
                }
                return Err(observation(operation, error));
            }
            Ok(Some(Self(handle)))
        }

        fn creation_time(&self) -> Result<u64, ProcessWatchError> {
            let empty = FILETIME {
                dwLowDateTime: 0,
                dwHighDateTime: 0,
            };
            let (mut creation, mut exit, mut kernel, mut user) = (empty, empty, empty, empty);
            if unsafe { GetProcessTimes(self.0, &mut creation, &mut exit, &mut kernel, &mut user) }
                == 0
            {
                return Err(observation(
                    "read the process's creation time",
                    io::Error::last_os_error(),
                ));
            }
            Ok((u64::from(creation.dwHighDateTime) << 32) | u64::from(creation.dwLowDateTime))
        }
    }

    pub(super) fn read_stamp(process_id: u32) -> Result<Option<CreationStamp>, ProcessWatchError> {
        let Some(process) = ProcessHandle::open(
            process_id,
            PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE,
            "open the process to read its creation time",
        )?
        else {
            return Ok(None);
        };
        // A process that has exited stays open, with its creation time,
        // while any handle to it is held (its parent's, until the parent
        // drops it). It names no running process, so it is stale (WRK-14).
        match unsafe { WaitForSingleObject(process.0, 0) } {
            WAIT_OBJECT_0 => return Ok(None),
            WAIT_TIMEOUT => {}
            _ => {
                return Err(observation(
                    "check whether the process has exited",
                    io::Error::last_os_error(),
                ));
            }
        }
        Ok(Some(CreationStamp {
            value: process.creation_time()?,
            unobservable: false,
        }))
    }

    pub(super) struct Observer {
        process: ProcessHandle,
    }

    impl std::fmt::Debug for Observer {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.debug_struct("Observer").finish_non_exhaustive()
        }
    }

    impl Observer {
        pub(super) fn open(process_id: u32) -> Result<Option<Self>, ProcessWatchError> {
            Ok(ProcessHandle::open(
                process_id,
                PROCESS_SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION,
                "open the process to wait for its exit",
            )?
            .map(|process| Self { process }))
        }

        pub(super) fn wait(&self, deadline: Instant) -> Result<bool, ProcessWatchError> {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let milliseconds = u32::try_from(remaining.as_millis())
                .unwrap_or(INFINITE - 1)
                .min(INFINITE - 1);
            match unsafe { WaitForSingleObject(self.process.0, milliseconds) } {
                WAIT_OBJECT_0 => Ok(true),
                WAIT_TIMEOUT => Ok(false),
                _ => Err(observation(
                    "wait for the process's exit",
                    io::Error::last_os_error(),
                )),
            }
        }
    }
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    windows
)))]
mod platform {
    use super::{CreationStamp, ProcessWatchError};
    use std::io;
    use std::time::Instant;

    fn unsupported() -> ProcessWatchError {
        ProcessWatchError::Unsupported {
            operation: "this operating system has no exact process watch in the engine",
            source: io::Error::from(io::ErrorKind::Unsupported),
        }
    }

    pub(super) fn read_stamp(_process_id: u32) -> Result<Option<CreationStamp>, ProcessWatchError> {
        Err(unsupported())
    }

    #[derive(Debug)]
    pub(super) struct Observer;

    impl Observer {
        pub(super) fn open(_process_id: u32) -> Result<Option<Self>, ProcessWatchError> {
            Err(unsupported())
        }

        pub(super) fn wait(&self, _deadline: Instant) -> Result<bool, ProcessWatchError> {
            Err(unsupported())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::{Child, Command, Stdio};
    use std::time::Duration;

    fn long_running_child() -> Child {
        #[cfg(unix)]
        let mut command = {
            let mut command = Command::new("sleep");
            command.arg("60");
            command
        };
        #[cfg(windows)]
        let mut command = {
            let mut command = Command::new("ping");
            command.args(["-n", "60", "127.0.0.1"]);
            command
        };
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("Failed to start a child process")
    }

    #[test]
    fn the_current_process_has_one_identity() {
        let first = ProcessIdentity::current().expect("Failed to read the current identity");
        let second = ProcessIdentity::current().expect("Failed to read the current identity");
        assert_eq!(first, second);
        assert_eq!(first.process_id(), std::process::id());
        assert_ne!(first.creation_stamp(), 0);
        assert_eq!(
            ProcessIdentity::of_running(std::process::id()).expect("Failed to read by ID"),
            first
        );
    }

    #[test]
    fn an_identity_needs_both_parts() {
        for (process_id, creation_stamp) in [(0, 1), (1, 0), (0, 0)] {
            assert!(matches!(
                ProcessIdentity::new(process_id, creation_stamp),
                Err(ProcessWatchError::InvalidIdentity { .. })
            ));
        }
    }

    #[test]
    fn a_watch_sees_nothing_while_the_process_runs_and_its_exit_after() {
        let mut child = long_running_child();
        let identity = ProcessIdentity::of_running(child.id()).expect("Failed to read the child");
        let mut watch = ProcessWatch::new(identity).expect("Failed to watch the child");
        assert_eq!(watch.identity(), identity);
        assert!(!watch.has_exited().expect("Failed to poll the watch"));
        let started = Instant::now();
        assert!(
            !watch
                .wait_until(started + Duration::from_millis(100))
                .expect("Failed to wait on the watch")
        );
        assert!(started.elapsed() >= Duration::from_millis(100));

        child.kill().expect("Failed to kill the child");
        assert!(
            watch
                .wait_until(Instant::now() + Duration::from_secs(10))
                .expect("Failed to wait on the watch")
        );
        assert!(watch.has_exited().expect("Failed to poll the watch"));
        child.wait().expect("Failed to reap the child");
    }

    #[test]
    fn a_wait_after_a_failed_wait_is_refused_not_reported_as_running() {
        let identity = ProcessIdentity::new(4242, 7).expect("Failed to build an identity");
        let mut state = WatchState::Watching;
        let deadline = Instant::now();
        let failed = state.wait_until(identity, deadline, |_| {
            Err(ProcessWatchError::Observation {
                operation: "wait for the process's exit",
                source: io::Error::from_raw_os_error(5),
            })
        });
        assert!(matches!(failed, Err(ProcessWatchError::Observation { .. })));
        let mut observed_again = false;
        let later = state.wait_until(identity, deadline, |_| {
            observed_again = true;
            Ok(false)
        });
        assert!(matches!(
            later,
            Err(ProcessWatchError::Spent { process_id: 4242 })
        ));
        assert!(!observed_again);
    }

    #[test]
    fn a_wrong_creation_stamp_is_stale() {
        let mut child = long_running_child();
        let identity = ProcessIdentity::of_running(child.id()).expect("Failed to read the child");
        let other = ProcessIdentity::new(identity.process_id(), identity.creation_stamp() + 1)
            .expect("Failed to build an identity");
        assert!(matches!(
            ProcessWatch::new(other),
            Err(ProcessWatchError::Stale { .. })
        ));
        child.kill().expect("Failed to kill the child");
        child.wait().expect("Failed to reap the child");
    }

    #[test]
    fn a_reaped_process_is_stale() {
        let mut child = long_running_child();
        let identity = ProcessIdentity::of_running(child.id()).expect("Failed to read the child");
        child.kill().expect("Failed to kill the child");
        child.wait().expect("Failed to reap the child");
        assert!(matches!(
            ProcessWatch::new(identity),
            Err(ProcessWatchError::Stale { .. })
        ));
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn the_start_time_is_read_after_a_name_with_spaces_and_parentheses() {
        let stat = "4242 (a) b (c)) S 1 4242 4242 0 -1 4194560 100 0 0 0 1 2 0 0 20 0 3 0 987654 1000 10 18446744073709551615";
        assert_eq!(super::platform::parse_start_time(stat), Some(987_654));
        assert_eq!(
            super::platform::parse_start_time("4242 (short) S 1 2"),
            None
        );
        assert_eq!(super::platform::parse_start_time("no parenthesis"), None);
    }
}
