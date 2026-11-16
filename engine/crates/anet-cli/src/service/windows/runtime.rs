//! `anet serve --service` under the Windows service manager (specs/0053,
//! SVC-11, SVC-12, SVC-14): Stop and Preshutdown end the service as Ctrl-C
//! does, the manager hears StartPending, Running and Stopped, and the
//! process caps itself with a job object.

use super::super::ACCOUNT;
use std::ffi::OsString;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;
use windows_service::service::{
    ServiceControl, ServiceControlAccept, ServiceExitCode, ServiceState, ServiceStatus, ServiceType,
};
use windows_service::service_control_handler::{self, ServiceControlHandlerResult};
use windows_service::service_dispatcher;
use windows_sys::Win32::Foundation::CloseHandle;
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_CPU_RATE_CONTROL_ENABLE,
    JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP, JOB_OBJECT_LIMIT_JOB_MEMORY,
    JOBOBJECT_CPU_RATE_CONTROL_INFORMATION, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JobObjectCpuRateControlInformation, JobObjectExtendedLimitInformation, SetInformationJobObject,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// The command line of `anet serve --service`, handed to the service's
/// main function, which the dispatcher calls without it.
static ARGUMENTS: OnceLock<Vec<String>> = OnceLock::new();
const PENDING_HINT: Duration = Duration::from_secs(30);

windows_service::define_windows_service!(ffi_service_main, service_main);

/// Hands this process to the service manager; returns when the service has
/// stopped.
pub fn run_as_service(arguments: Vec<String>) -> Result<(), windows_service::Error> {
    // Set once, before the dispatcher starts the only service main.
    let _ = ARGUMENTS.set(arguments);
    service_dispatcher::start(ACCOUNT, ffi_service_main)
}

fn status(state: ServiceState, exit_code: ServiceExitCode, checkpoint: u32) -> ServiceStatus {
    let pending = matches!(
        state,
        ServiceState::StartPending | ServiceState::StopPending
    );
    ServiceStatus {
        service_type: ServiceType::OWN_PROCESS,
        current_state: state,
        controls_accepted: match state {
            ServiceState::Running => ServiceControlAccept::STOP | ServiceControlAccept::PRESHUTDOWN,
            _ => ServiceControlAccept::empty(),
        },
        exit_code,
        checkpoint,
        wait_hint: if pending {
            PENDING_HINT
        } else {
            Duration::ZERO
        },
        process_id: None,
    }
}

fn service_main(_service_arguments: Vec<OsString>) {
    // `run_as_service` is reached only for `anet serve ... --service`, so the
    // first argument is `serve`.
    let serve_arguments: Vec<String> = ARGUMENTS
        .get()
        .and_then(|arguments| arguments.get(1..))
        .map(<[String]>::to_vec)
        .unwrap_or_default();
    let (stop_sender, stop_receiver) = tokio::sync::oneshot::channel::<()>();
    let stop_sender = Mutex::new(Some(stop_sender));
    let handler = move |control| match control {
        ServiceControl::Stop | ServiceControl::Preshutdown => {
            if let Ok(mut sender) = stop_sender.lock()
                && let Some(sender) = sender.take()
            {
                let _ = sender.send(());
            }
            ServiceControlHandlerResult::NoError
        }
        ServiceControl::Interrogate => ServiceControlHandlerResult::NoError,
        _ => ServiceControlHandlerResult::NotImplemented,
    };
    let Ok(status_handle) = service_control_handler::register(ACCOUNT, handler) else {
        return;
    };
    let report = |state, exit_code, checkpoint| {
        if let Err(error) = status_handle.set_service_status(status(state, exit_code, checkpoint)) {
            eprintln!("anet: could not report the service's state: {error}");
        }
    };
    report(ServiceState::StartPending, ServiceExitCode::Win32(0), 1);
    let served = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|error| error.to_string())
        .and_then(|runtime| {
            runtime
                .block_on(crate::serve_until(
                    &serve_arguments,
                    async move {
                        let _ = stop_receiver.await;
                    },
                    || report(ServiceState::Running, ServiceExitCode::Win32(0), 0),
                ))
                .map_err(|error| error.to_string())
        });
    let exit_code = match served {
        Ok(()) => ServiceExitCode::Win32(0),
        Err(error) => {
            eprintln!("anet: {error}");
            ServiceExitCode::ServiceSpecific(1)
        }
    };
    report(ServiceState::Stopped, exit_code, 0);
}

/// Places this process in a job object capped at `memory_bytes` and at
/// `threads` cores' share of the machine's CPU time (SVC-14). The process
/// stays in the job when the handle closes, so the limits last its life.
pub fn cap_this_process(memory_bytes: u64, threads: u32) -> std::io::Result<()> {
    let cores = std::thread::available_parallelism()?.get() as u64;
    // CpuRate is in hundredths of a percent of the whole machine.
    let rate = (u64::from(threads) * 10_000 / cores).clamp(1, 10_000) as u32;
    // SAFETY: null attributes and name create an anonymous job.
    let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    if job.is_null() {
        return Err(std::io::Error::last_os_error());
    }
    let result = (|| {
        // SAFETY: plain-data structures, zeroed then filled.
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_JOB_MEMORY;
        limits.JobMemoryLimit = usize::try_from(memory_bytes).unwrap_or(usize::MAX);
        set_information(job, JobObjectExtendedLimitInformation, &limits)?;
        let mut cpu: JOBOBJECT_CPU_RATE_CONTROL_INFORMATION = unsafe { std::mem::zeroed() };
        cpu.ControlFlags =
            JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP;
        cpu.Anonymous.CpuRate = rate;
        set_information(job, JobObjectCpuRateControlInformation, &cpu)?;
        // SAFETY: both handles are valid; the pseudo-handle needs no close.
        if unsafe { AssignProcessToJobObject(job, GetCurrentProcess()) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    })();
    // SAFETY: the job handle was opened above and is closed once.
    unsafe { CloseHandle(job) };
    result
}

fn set_information<T>(
    job: windows_sys::Win32::Foundation::HANDLE,
    class: windows_sys::Win32::System::JobObjects::JOBOBJECTINFOCLASS,
    information: &T,
) -> std::io::Result<()> {
    let size = u32::try_from(std::mem::size_of::<T>()).map_err(std::io::Error::other)?;
    // SAFETY: `information` is a valid structure of `size` bytes for `class`.
    if unsafe { SetInformationJobObject(job, class, std::ptr::from_ref(information).cast(), size) }
        == 0
    {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}
