//! Starts the background service on Windows with its log as the only handle
//! it takes over from this command (specs/0168, WSC-4). Windows otherwise
//! gives a new process every inheritable handle its parent holds, those of
//! a script that started the command included, and that script then waits
//! until the service ends.

use std::ffi::OsStr;
use std::fs::File;
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::os::windows::process::ExitStatusExt;
use std::path::Path;
use std::process::ExitStatus;
use std::ptr::{null, null_mut};
use windows_sys::Win32::Foundation::{
    HANDLE, HANDLE_FLAG_INHERIT, SetHandleInformation, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows_sys::Win32::System::Threading::{
    CREATE_NEW_PROCESS_GROUP, CREATE_UNICODE_ENVIRONMENT, CreateProcessW, DETACHED_PROCESS,
    DeleteProcThreadAttributeList, EXTENDED_STARTUPINFO_PRESENT, GetExitCodeProcess,
    InitializeProcThreadAttributeList, LPPROC_THREAD_ATTRIBUTE_LIST,
    PROC_THREAD_ATTRIBUTE_HANDLE_LIST, PROCESS_INFORMATION, STARTF_USESTDHANDLES, STARTUPINFOEXW,
    UpdateProcThreadAttribute, WaitForSingleObject,
};

pub struct DetachedProcess {
    process: OwnedHandle,
}

impl DetachedProcess {
    /// How the process ended, or `None` while it runs.
    pub fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        match unsafe { WaitForSingleObject(self.process.as_raw_handle(), 0) } {
            WAIT_TIMEOUT => return Ok(None),
            WAIT_OBJECT_0 => {}
            _ => return Err(io::Error::last_os_error()),
        }
        let mut code = 0u32;
        succeeded(unsafe { GetExitCodeProcess(self.process.as_raw_handle(), &mut code) })?;
        Ok(Some(ExitStatus::from_raw(code)))
    }
}

/// Runs `program` without a console and in a process group of its own, with
/// `log` as its output and errors.
pub fn start(program: &Path, arguments: &[&OsStr], log: &File) -> io::Result<DetachedProcess> {
    let no_input = File::open("NUL")?;
    let mut handed_over: [HANDLE; 2] = [no_input.as_raw_handle(), log.as_raw_handle()];
    for handle in handed_over {
        succeeded(unsafe {
            SetHandleInformation(handle, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT)
        })?;
    }
    let mut attributes = AttributeList::with_one_place()?;
    succeeded(unsafe {
        UpdateProcThreadAttribute(
            attributes.as_ptr(),
            0,
            PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
            handed_over.as_mut_ptr().cast(),
            size_of_val(&handed_over),
            null_mut(),
            null(),
        )
    })?;

    let mut startup = STARTUPINFOEXW::default();
    startup.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput = no_input.as_raw_handle();
    startup.StartupInfo.hStdOutput = log.as_raw_handle();
    startup.StartupInfo.hStdError = log.as_raw_handle();
    startup.lpAttributeList = attributes.as_ptr();

    let program_name = wide(program.as_os_str())?;
    let mut command_line = command_line(program.as_os_str(), arguments)?;
    let mut started = PROCESS_INFORMATION::default();
    succeeded(unsafe {
        CreateProcessW(
            program_name.as_ptr(),
            command_line.as_mut_ptr(),
            null(),
            null(),
            1,
            DETACHED_PROCESS
                | CREATE_NEW_PROCESS_GROUP
                | CREATE_UNICODE_ENVIRONMENT
                | EXTENDED_STARTUPINFO_PRESENT,
            null(),
            null(),
            (&raw const startup).cast(),
            &mut started,
        )
    })?;
    drop(unsafe { OwnedHandle::from_raw_handle(started.hThread) });
    Ok(DetachedProcess {
        process: unsafe { OwnedHandle::from_raw_handle(started.hProcess) },
    })
}

struct AttributeList {
    // u64 elements keep the list aligned.
    storage: Vec<u64>,
}

impl AttributeList {
    fn with_one_place() -> io::Result<Self> {
        let mut bytes = 0usize;
        // The first call only reports the size, and always as a failure.
        unsafe { InitializeProcThreadAttributeList(null_mut(), 1, 0, &mut bytes) };
        if bytes == 0 {
            return Err(io::Error::last_os_error());
        }
        let mut storage = vec![0u64; bytes.div_ceil(size_of::<u64>())];
        succeeded(unsafe {
            InitializeProcThreadAttributeList(storage.as_mut_ptr().cast(), 1, 0, &mut bytes)
        })?;
        Ok(Self { storage })
    }

    fn as_ptr(&mut self) -> LPPROC_THREAD_ATTRIBUTE_LIST {
        self.storage.as_mut_ptr().cast()
    }
}

impl Drop for AttributeList {
    fn drop(&mut self) {
        unsafe { DeleteProcThreadAttributeList(self.as_ptr()) };
    }
}

fn succeeded(result: i32) -> io::Result<()> {
    match result {
        0 => Err(io::Error::last_os_error()),
        _ => Ok(()),
    }
}

fn wide(text: &OsStr) -> io::Result<Vec<u16>> {
    let mut units: Vec<u16> = text.encode_wide().collect();
    if units.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a program or argument holds a NUL character",
        ));
    }
    units.push(0);
    Ok(units)
}

fn command_line(program: &OsStr, arguments: &[&OsStr]) -> io::Result<Vec<u16>> {
    let mut line = Vec::new();
    for (index, argument) in std::iter::once(&program).chain(arguments).enumerate() {
        if index > 0 {
            line.push(u16::from(b' '));
        }
        let mut units = wide(argument)?;
        units.pop();
        push_quoted(&mut line, &units);
    }
    line.push(0);
    Ok(line)
}

/// Windows programs read a backslash as itself unless a quote follows, so
/// the backslashes before a quote, the closing one included, are doubled.
fn push_quoted(line: &mut Vec<u16>, argument: &[u16]) {
    const QUOTE: u16 = b'"' as u16;
    const BACKSLASH: u16 = b'\\' as u16;
    line.push(QUOTE);
    let mut backslashes = 0usize;
    for &unit in argument {
        if unit == QUOTE {
            line.extend(std::iter::repeat_n(BACKSLASH, backslashes + 1));
        }
        backslashes = if unit == BACKSLASH {
            backslashes + 1
        } else {
            0
        };
        line.push(unit);
    }
    line.extend(std::iter::repeat_n(BACKSLASH, backslashes));
    line.push(QUOTE);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::time::{Duration, Instant};

    fn system_program(name: &str) -> std::path::PathBuf {
        Path::new(&std::env::var_os("SystemRoot").expect("SystemRoot is set"))
            .join("System32")
            .join(name)
    }

    fn quoted(argument: &str) -> String {
        let units: Vec<u16> = argument.encode_utf16().collect();
        let mut line = Vec::new();
        push_quoted(&mut line, &units);
        String::from_utf16(&line).unwrap()
    }

    #[test]
    fn arguments_are_quoted_the_way_windows_programs_read_them() {
        assert_eq!(quoted(r"C:\my site"), r#""C:\my site""#);
        assert_eq!(quoted(r"C:\my site\"), r#""C:\my site\\""#);
        assert_eq!(quoted(r#"a "b" \"c"#), r#""a \"b\" \\\"c""#);
    }

    #[test]
    fn the_output_reaches_the_log_and_the_end_is_reported() {
        let folder = tempfile::tempdir().unwrap();
        let log_path = folder.path().join("service.log");
        let log = File::create(&log_path).unwrap();
        let mut process = start(
            &system_program("where.exe"),
            &["no-such-program-anywhere"].map(OsStr::new),
            &log,
        )
        .unwrap();
        let begun = Instant::now();
        let status = loop {
            if let Some(status) = process.try_wait().unwrap() {
                break status;
            }
            assert!(begun.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(20));
        };
        assert_eq!(status.code(), Some(1));
        assert!(std::fs::metadata(&log_path).unwrap().len() > 0);
    }

    #[test]
    fn a_pipe_of_the_caller_is_not_handed_over() {
        let folder = tempfile::tempdir().unwrap();
        let log = File::create(folder.path().join("service.log")).unwrap();
        let (mut reader, writer) = io::pipe().unwrap();
        succeeded(unsafe {
            SetHandleInformation(
                writer.as_raw_handle(),
                HANDLE_FLAG_INHERIT,
                HANDLE_FLAG_INHERIT,
            )
        })
        .unwrap();
        let mut process = start(
            &system_program("ping.exe"),
            &["-n", "4", "127.0.0.1"].map(OsStr::new),
            &log,
        )
        .unwrap();
        drop(writer);
        let mut received = Vec::new();
        reader.read_to_end(&mut received).unwrap();
        assert!(
            process.try_wait().unwrap().is_none(),
            "the pipe stayed open until the process ended"
        );
    }
}
