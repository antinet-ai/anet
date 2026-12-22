//! The service on Windows (specs/0053, SVC-13, SVC-14) and the release
//! switch under it (specs/0054, REL-6 to REL-8): the release folder is
//! named by the service's executable path, which an update changes.

mod acl;

pub(crate) use acl::account_sid;
mod runtime;

pub use runtime::{cap_this_process, run_as_service};

use super::{ACCOUNT, Budget, ServiceError, io_error, wait_for_health};
use crate::release::{self, install_release, release_folder};
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::Duration;
use windows_service::service::{
    ServiceAccess, ServiceAction, ServiceActionType, ServiceErrorControl, ServiceFailureActions,
    ServiceFailureResetPeriod, ServiceInfo, ServiceSidType, ServiceStartType, ServiceState,
    ServiceType,
};
use windows_service::service_manager::{ServiceManager, ServiceManagerAccess};

pub const LOG_COMMAND: &str = "Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='Service Control Manager'} -MaxEvents 20";
const PIPE: &str = r"\\.\pipe\anet";
const VIRTUAL_ACCOUNT: &str = r"NT SERVICE\anet";
const BUDGET_FILE: &str = "service.json";
const ERROR_ACCESS_DENIED: i32 = 5;
const ERROR_SERVICE_DOES_NOT_EXIST: i32 = 1060;
const STOP_WAIT: Duration = Duration::from_secs(60);

fn known_folder(variable: &str) -> Result<PathBuf, ServiceError> {
    std::env::var_os(variable)
        .map(PathBuf::from)
        .ok_or_else(|| ServiceError::Io {
            action: "find",
            path: PathBuf::from(format!("%{variable}%")),
            source: std::io::Error::from(std::io::ErrorKind::NotFound),
        })
}

pub fn prefix() -> Result<PathBuf, ServiceError> {
    Ok(known_folder("ProgramFiles")?.join(ACCOUNT))
}

fn site_home() -> Result<PathBuf, ServiceError> {
    Ok(known_folder("ProgramData")?.join(ACCOUNT))
}

pub fn socket() -> PathBuf {
    PathBuf::from(PIPE)
}

fn manager_error(command: &'static str) -> impl FnOnce(windows_service::Error) -> ServiceError {
    move |error| match &error {
        windows_service::Error::Winapi(source)
            if source.raw_os_error() == Some(ERROR_ACCESS_DENIED) =>
        {
            ServiceError::NotAdministrator(command)
        }
        windows_service::Error::Winapi(source)
            if source.raw_os_error() == Some(ERROR_SERVICE_DOES_NOT_EXIST) =>
        {
            ServiceError::NotInstalled
        }
        _ => ServiceError::Command {
            command: command.to_string(),
            detail: error.to_string(),
        },
    }
}

fn manager(command: &'static str) -> Result<ServiceManager, ServiceError> {
    ServiceManager::local_computer(
        None::<&str>,
        ServiceManagerAccess::CONNECT | ServiceManagerAccess::CREATE_SERVICE,
    )
    .map_err(manager_error(command))
}

const SERVICE_ACCESS: ServiceAccess = ServiceAccess::QUERY_CONFIG
    .union(ServiceAccess::CHANGE_CONFIG)
    .union(ServiceAccess::QUERY_STATUS)
    .union(ServiceAccess::START)
    .union(ServiceAccess::STOP)
    .union(ServiceAccess::DELETE);

fn open_service(command: &'static str) -> Result<windows_service::service::Service, ServiceError> {
    manager(command)?
        .open_service(ACCOUNT, SERVICE_ACCESS)
        .map_err(manager_error(command))
}

pub fn require_administrator(command: &'static str) -> Result<(), ServiceError> {
    manager(command).map(drop)
}

pub fn require_installed() -> Result<(), ServiceError> {
    open_service("anet").map(drop)
}

fn service_info(number: u64, budget: Budget) -> Result<ServiceInfo, ServiceError> {
    let folder = release_folder(&prefix()?, number);
    Ok(ServiceInfo {
        name: OsString::from(ACCOUNT),
        display_name: OsString::from("Antinet engine"),
        service_type: ServiceType::OWN_PROCESS,
        start_type: ServiceStartType::AutoStart,
        error_control: ServiceErrorControl::Normal,
        executable_path: folder.join("anet.exe"),
        launch_arguments: vec![
            OsString::from("serve"),
            OsString::from("--service"),
            OsString::from("--home"),
            site_home()?.into_os_string(),
            OsString::from("--typed-runner"),
            folder.join("anet-typed.exe").into_os_string(),
            OsString::from("--memory-mib"),
            OsString::from(budget.memory_mib.to_string()),
            OsString::from("--threads"),
            OsString::from(budget.threads.to_string()),
        ],
        dependencies: Vec::new(),
        account_name: Some(OsString::from(VIRTUAL_ACCOUNT)),
        account_password: None,
    })
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredBudget {
    memory_mib: u64,
    threads: u32,
}

fn read_budget() -> Result<Budget, ServiceError> {
    let path = prefix()?.join(BUDGET_FILE);
    let bytes = std::fs::read(&path).map_err(io_error("read", &path))?;
    let stored: StoredBudget = serde_json::from_slice(&bytes)
        .map_err(|error| io_error("read", &path)(std::io::Error::other(error)))?;
    Ok(Budget {
        memory_mib: stored.memory_mib,
        threads: stored.threads,
    })
}

fn write_budget(budget: Budget) -> Result<(), ServiceError> {
    let path = prefix()?.join(BUDGET_FILE);
    let bytes = serde_json::to_vec_pretty(&StoredBudget {
        memory_mib: budget.memory_mib,
        threads: budget.threads,
    })
    .map_err(|error| io_error("write", &path)(std::io::Error::other(error)))?;
    std::fs::write(&path, bytes).map_err(io_error("write", &path))
}

pub async fn install(budget: Budget, admin: Option<&str>) -> Result<(), ServiceError> {
    let manager = manager("anet service install")?;
    let release = release::running_release()?.ok_or(ServiceError::NotFromRelease)?;
    if manager
        .open_service(ACCOUNT, ServiceAccess::QUERY_CONFIG)
        .is_ok()
    {
        return Err(ServiceError::AlreadyInstalled);
    }
    install_release(&release, &prefix()?)?;
    write_budget(budget)?;
    let service = manager
        .create_service(&service_info(release.number, budget)?, SERVICE_ACCESS)
        .map_err(manager_error("anet service install"))?;
    let restart = |delay| ServiceAction {
        action_type: ServiceActionType::Restart,
        delay,
    };
    service
        .update_failure_actions(ServiceFailureActions {
            reset_period: ServiceFailureResetPeriod::After(Duration::from_secs(15 * 60)),
            reboot_msg: None,
            command: None,
            actions: Some(vec![
                restart(Duration::from_secs(3)),
                restart(Duration::from_secs(30)),
                restart(Duration::from_secs(10 * 60)),
            ]),
        })
        .and_then(|()| service.set_failure_actions_on_non_crash_failures(true))
        .and_then(|()| service.set_config_service_sid_info(ServiceSidType::Unrestricted))
        .map_err(manager_error("anet service install"))?;
    let home = site_home()?;
    if !home.exists() {
        set_up_site(&release_folder(&prefix()?, release.number), &home, admin)?;
    } else {
        eprintln!("anet: keeping the site already in {}", home.display());
    }
    service
        .start::<&str>(&[])
        .map_err(manager_error("anet service install"))?;
    wait_for_health(&socket(), LOG_COMMAND).await?;
    eprintln!(
        "anet: release {} runs as the service {ACCOUNT} under {VIRTUAL_ACCOUNT}.\n\
         Programs reach it at {PIPE} once `anet program add <name> --account <account>` names their account.\n\
         The site's data is in {}.",
        release.number,
        home.display()
    );
    Ok(())
}

fn set_up_site(folder: &Path, home: &Path, admin: Option<&str>) -> Result<(), ServiceError> {
    let mut command = std::process::Command::new(folder.join("anet.exe"));
    command
        .arg("setup")
        .arg("--enterprise")
        .arg("--home")
        .arg(home);
    if let Some(admin) = admin {
        command.args(["--admin", admin]);
    }
    let status = command
        .status()
        .map_err(io_error("run the setup of", home))?;
    if !status.success() {
        return Err(ServiceError::SetupFailed);
    }
    let service_sid = acl::account_sid(VIRTUAL_ACCOUNT).map_err(io_error(
        "look up the account of",
        Path::new(VIRTUAL_ACCOUNT),
    ))?;
    acl::hand_to_service(home, &service_sid).map_err(io_error("hand to the service", home))
}

pub fn uninstall() -> Result<(), ServiceError> {
    let service = open_service("anet service uninstall")?;
    stop_and_wait(&service)?;
    service
        .delete()
        .map_err(manager_error("anet service uninstall"))?;
    let prefix = prefix()?;
    move_running_program_out_of(&prefix)?;
    std::fs::remove_dir_all(&prefix).map_err(io_error("remove", &prefix))?;
    eprintln!(
        "anet: the service is removed. The site's data stays in {}.",
        site_home()?.display()
    );
    Ok(())
}

/// Windows does not delete a program that is running, but it renames one,
/// so an uninstall run from the install folder first moves its own program
/// beside that folder, to be removed when Windows starts next (WSC-3).
fn move_running_program_out_of(prefix: &Path) -> Result<(), ServiceError> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::{MOVEFILE_DELAY_UNTIL_REBOOT, MoveFileExW};
    let program = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .map_err(io_error("find the running program for", prefix))?;
    let installed = std::fs::canonicalize(prefix).map_err(io_error("resolve", prefix))?;
    if !program.starts_with(&installed) {
        return Ok(());
    }
    let aside = prefix.with_file_name(format!("anet-uninstalled-{}.exe", std::process::id()));
    std::fs::rename(&program, &aside).map_err(io_error("move", &program))?;
    let wide: Vec<u16> = aside.as_os_str().encode_wide().chain([0]).collect();
    if unsafe { MoveFileExW(wide.as_ptr(), std::ptr::null(), MOVEFILE_DELAY_UNTIL_REBOOT) } == 0 {
        return Err(io_error("have Windows remove", &aside)(
            std::io::Error::last_os_error(),
        ));
    }
    eprintln!(
        "anet: the program that is still running, {}, is removed when Windows starts next",
        aside.display()
    );
    Ok(())
}

fn stop_and_wait(service: &windows_service::service::Service) -> Result<(), ServiceError> {
    let status = service
        .query_status()
        .map_err(manager_error("stop the service"))?;
    if status.current_state == ServiceState::Stopped {
        return Ok(());
    }
    if status.current_state != ServiceState::StopPending {
        service.stop().map_err(manager_error("stop the service"))?;
    }
    let deadline = std::time::Instant::now() + STOP_WAIT;
    while std::time::Instant::now() < deadline {
        let state = service
            .query_status()
            .map_err(manager_error("stop the service"))?
            .current_state;
        if state == ServiceState::Stopped {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    Err(ServiceError::Command {
        command: "stop the service".to_string(),
        detail: format!("it did not stop within {} s", STOP_WAIT.as_secs()),
    })
}

/// The release the service's executable path names.
pub fn current_release() -> Result<u64, ServiceError> {
    let config = open_service("anet")?
        .query_config()
        .map_err(manager_error("read the service's configuration"))?;
    let command_line = config.executable_path.to_string_lossy().into_owned();
    let executable = match command_line.strip_prefix('"') {
        Some(rest) => rest.split('"').next().unwrap_or_default(),
        None => command_line.split(' ').next().unwrap_or_default(),
    };
    Path::new(executable)
        .parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .and_then(|name| name.parse().ok())
        .ok_or_else(|| ServiceError::Command {
            command: "read the service's release".to_string(),
            detail: format!("its command line {command_line:?} names no release folder"),
        })
}

/// Points the service's executable path at the release (REL-6).
pub fn point_at(number: u64) -> Result<(), ServiceError> {
    open_service("anet")?
        .change_config(&service_info(number, read_budget()?)?)
        .map_err(manager_error("point the service at the release"))
}

pub async fn restart() -> Result<(), ServiceError> {
    let service = open_service("anet")?;
    stop_and_wait(&service)?;
    service
        .start::<&str>(&[])
        .map_err(manager_error("start the service"))?;
    wait_for_health(&socket(), LOG_COMMAND).await
}
