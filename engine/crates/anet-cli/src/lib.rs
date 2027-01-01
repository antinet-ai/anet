//! `anet`: the command line of the local service (specs/0015, SRV-21).
//! `serve` runs the service in this process; every other command is a
//! client of the socket or pipe, so the service's rules apply to the
//! person at the keyboard exactly as to a program.

mod accounts;
mod budget;
mod change_question;
mod changes;
mod chat;
mod code;
mod command_lock;
mod connected_programs;
mod connections;
mod editor;
mod editor_settings;
mod help;
mod home;
mod local_store;
mod models;
mod output;
mod personal;
mod private_folders;
#[cfg(any(windows, test))]
mod published_pipe;
mod pull;
mod release;
mod screen;
#[cfg(any(target_os = "linux", windows))]
mod service;
mod service_control;
mod setup;
mod site_home;

use anet_access::terminal;
use anet_serve::{
    ConnectionsConfig, NetworkConfig, ServeConfig, Service, TaskRegistration, WorkerConfig,
};
use anet_trust::{BundleKind, RolePatterns, SignerPublicKeys, TrustAnchor};
use antinet::{AntinetError, Client, ConnectOptions, RerankRequest};
use output::print_line;
use site_home::SiteHome;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// A vendor public key file holds two public keys in JSON; anything far
/// larger is not one.
const MAX_VENDOR_KEY_FILE_BYTES: u64 = 64 << 10;

/// The shell's own statuses for a command that was used wrongly, ended by
/// Ctrl-C, or left writing to a closed pipe (specs/0156, CMD-3, CMD-5).
const EXIT_USAGE: u8 = 2;
const EXIT_INTERRUPTED: u8 = 130;
const EXIT_OUTPUT_CLOSED: u8 = 141;

#[derive(Debug, thiserror::Error)]
enum CliError {
    /// The arguments are wrong; `main` adds where the command's help is.
    #[error("{0}")]
    Usage(String),
    /// The command was understood and could not be done.
    #[error("{0}")]
    Failed(String),
    /// The reader of standard output closed it, as `head` does (CMD-5).
    #[error("standard output was closed")]
    OutputClosed,
    /// Ctrl-C ended the command; the shell's convention for it is exit 130.
    #[error("interrupted")]
    Interrupted,
    /// A program this command ran for the person has ended, and this
    /// command ends as it did (specs/0171, CDA-6).
    #[error("the program ended")]
    Ended(i32),
    #[error(transparent)]
    PipedMessage(#[from] chat::PipedMessageError),
    #[error(transparent)]
    Client(#[from] AntinetError),
    #[error(transparent)]
    Pull(#[from] anet_pull::PullError),
    #[error(transparent)]
    Catalog(#[from] anet_catalog::CatalogError),
    #[error(transparent)]
    Serve(#[from] anet_serve::ServeError),
    #[error(transparent)]
    Terminal(#[from] terminal::TerminalError),
    #[error(transparent)]
    SiteKey(#[from] anet_access::site_key::SiteKeyError),
    #[error(transparent)]
    Key(#[from] anet_trust::errors::KeyError),
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error(transparent)]
    Home(#[from] site_home::HomeError),
    #[error(transparent)]
    Release(#[from] release::ReleaseError),
    #[cfg(any(target_os = "linux", windows))]
    #[error(transparent)]
    Service(#[from] service::ServiceError),
    #[error(transparent)]
    Store(#[from] anet_trust::errors::StoreError),
    #[error(transparent)]
    Access(#[from] anet_trust::errors::AccessError),
    #[error(transparent)]
    SecurityLog(#[from] anet_trust::errors::SecurityLogError),
    #[error(transparent)]
    Records(#[from] anet_records::RecordsError),
    #[error("{0} already holds files; a site is set up in an empty or new folder")]
    SiteExists(PathBuf),
    #[error("No site is set up at {0}; run `anet setup` first, with the same --home or ANET_HOME")]
    NoSite(PathBuf),
    #[error("{}", setup_failure_message(source, left_behind))]
    SetupFailed {
        source: Box<CliError>,
        left_behind: Vec<(PathBuf, std::io::Error)>,
    },
}

fn setup_failure_message(source: &CliError, left_behind: &[(PathBuf, std::io::Error)]) -> String {
    if left_behind.is_empty() {
        return format!("Setup failed and removed what it had created: {source}");
    }
    let paths: Vec<String> = left_behind
        .iter()
        .map(|(path, error)| format!("{} ({error})", path.display()))
        .collect();
    format!(
        "Setup failed ({source}), and these could not be removed and must be removed by hand: {}",
        paths.join(", ")
    )
}

/// The whole of the `anet` command: the arguments of this process run to
/// their end, and the status the shell is given.
pub fn run_command_line() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    #[cfg(windows)]
    if arguments.first().map(String::as_str) == Some("serve")
        && arguments.iter().any(|argument| argument == "--service")
    {
        return match service::windows::run_as_service(arguments) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("anet: could not start under the service manager: {error}");
                ExitCode::FAILURE
            }
        };
    }
    // Before anything starts a thread: the process confines itself first
    // (specs/0170, CNX-10).
    if let [command] = arguments.as_slice()
        && command == connections::READ_DATABASE_COMMAND
    {
        return match anet_connections::run_database_reader() {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("anet: could not read the database: {error}");
                ExitCode::FAILURE
            }
        };
    }
    // The same for the process that reads one document (specs/0200, FIL-9).
    if let [command] = arguments.as_slice()
        && command == connections::READ_DOCUMENT_COMMAND
    {
        return match anet_connections::run_document_reader() {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("anet: could not read the document: {error}");
                ExitCode::FAILURE
            }
        };
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    if arguments
        .first()
        .is_some_and(|command| command == connections::KEEP_PROGRAM_COMMAND)
    {
        return anet_connections::run_program_keeper();
    }
    if let [command] = arguments.as_slice()
        && command == anet_serve::measuring::MEASURE_COMMAND
    {
        return anet_serve::measuring::run_measuring_process();
    }
    if let [command] = arguments.as_slice()
        && command == anet_serve::measuring::PROJECTOR_COMMAND
    {
        return anet_serve::measuring::run_projector_process();
    }
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("anet: could not start the runtime: {error}");
            return ExitCode::FAILURE;
        }
    };
    match runtime.block_on(run(&arguments)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(CliError::Interrupted) => ExitCode::from(EXIT_INTERRUPTED),
        Err(CliError::Ended(code)) => std::process::exit(code),
        Err(CliError::OutputClosed) => ExitCode::from(EXIT_OUTPUT_CLOSED),
        Err(CliError::Usage(mistake)) => {
            let about = arguments
                .first()
                .and_then(|name| help::command(name))
                .map_or(String::new(), |command| format!(" {}", command.name));
            let mistake = screen::printable(&mistake);
            eprintln!("anet: {mistake}\nSee `anet help{about}`.");
            ExitCode::from(EXIT_USAGE)
        }
        Err(error) => {
            // A reason can quote a file's name, a model or a connected program.
            eprintln!("anet: {}", screen::printable(&error.to_string()));
            ExitCode::FAILURE
        }
    }
}

async fn run(arguments: &[String]) -> Result<(), CliError> {
    let Some((command, rest)) = arguments.split_first() else {
        return if home::is_at_a_terminal() {
            home::run(arguments).await
        } else {
            start_screen()
        };
    };
    // The screen as a person of an enterprise site (specs/0199, TSC-16).
    if command == "--as" && home::is_at_a_terminal() {
        return home::run(arguments).await;
    }
    // What follows `--` is another program's (specs/0171, CDA-1).
    let mut own_arguments = rest.iter().take_while(|argument| *argument != "--");
    if own_arguments.any(|argument| is_help_option(argument)) {
        return command_help(command);
    }
    match command.as_str() {
        "setup" => setup::setup(rest),
        "service" => service_command(rest).await,
        "update" => update_command(rest).await,
        "version" | "--version" | "-V" => version(rest),
        "serve" => serve(rest).await,
        "run" | "chat" => chat::chat(rest).await,
        "help" => help(rest),
        option if is_help_option(option) => help(rest),
        "list" => models::list(rest).await,
        "show" => models::show(rest).await,
        "ps" => models::ps(rest).await,
        "rm" => models::rm(rest).await,
        "load" => models::load(rest).await,
        "stop" => models::stop(rest).await,
        "status" => models::status(rest).await,
        "code" => code::code(rest).await,
        "connect" => connections::connect(rest).await,
        "connections" => connections::connections(rest).await,
        "approve" => connected_programs::approve(rest).await,
        "disconnect" => connections::disconnect(rest).await,
        "changes" => changes::changes(rest).await,
        "undo" => changes::undo(rest).await,
        "editor" => editor::editor(rest).await,
        "rerank" => rerank(rest).await,
        "board" => board(rest).await,
        "import" => import(rest).await,
        "pull" => pull::pull(rest).await,
        "person" => accounts::person(rest).await,
        "program" => accounts::program(rest).await,
        "audit" => audit(rest),
        "typed" => typed(rest).await,
        unknown => Err(CliError::Usage(help::unknown_command(unknown))),
    }
}

fn is_help_option(argument: &str) -> bool {
    matches!(argument, "--help" | "-h")
}

/// `anet help`, and a bare `anet` through a pipe (specs/0153, TCH-1, TCH-18).
fn start_screen() -> Result<(), CliError> {
    let output = screen::Output::of_stdout();
    let facts = screen::ScreenFacts {
        machine: screen::machine_line(),
    };
    let columns = output.terminal.then(screen::stdout_columns).flatten();
    screen::write_start_screen(
        &mut std::io::stdout().lock(),
        &facts,
        columns,
        output.styled,
    )
    .map_err(output::stdout_error)
}

/// `anet help` shows the start screen, `anet help <command>` one command
/// and `anet help --all` every command (specs/0156, CMD-1).
fn help(arguments: &[String]) -> Result<(), CliError> {
    match arguments {
        [] => start_screen(),
        [all] if all == "--all" => output::print_line(help::every_command_text().trim_end()),
        [command] => command_help(command),
        _ => Err(CliError::Usage(
            "anet help takes one command, or --all".to_string(),
        )),
    }
}

fn command_help(name: &str) -> Result<(), CliError> {
    let command =
        help::command(name).ok_or_else(|| CliError::Usage(help::unknown_command(name)))?;
    output::print_line(help::command_text(command).trim_end())
}

/// The options every command shares, with the positional arguments left
/// over in order.
#[derive(Default)]
struct Options {
    positional: Vec<String>,
    socket: Option<PathBuf>,
    person: Option<String>,
    /// The password a person gave the screen once, handed to the chat the
    /// screen opens so that it is not asked for again (specs/0199, TSC-40).
    /// No option of the command line sets it.
    password_given: Option<std::sync::Arc<zeroize::Zeroizing<String>>>,
    system: Option<String>,
    max_tokens: Option<u32>,
    think: bool,
    name: Option<String>,
    /// `anet rerank --model`: the reranker, when the site holds several.
    model: Option<String>,
    version: Option<u64>,
    role: Option<String>,
    projector: Option<PathBuf>,
    /// An explanation model's block drafter (specs/0146, BDS-3).
    drafter: Option<PathBuf>,
    /// `anet pull` brings the model alone (specs/0174, DRM-21).
    no_drafter: bool,
    /// `anet pull` brings no projector (specs/0178, WPM-19).
    no_projector: bool,
    /// The model runs on a board as a task's model (specs/0133 BDG-12).
    for_board: bool,
    ports: Option<PathBuf>,
    store: Option<PathBuf>,
    records: Option<PathBuf>,
    access: Option<PathBuf>,
    log_dir: Option<PathBuf>,
    site_key_file: Option<PathBuf>,
    vendor_keys: Vec<(PathBuf, RolePatterns)>,
    memory_mib: Option<u64>,
    threads: Option<u32>,
    worker: Option<PathBuf>,
    worker_cgroup: Option<PathBuf>,
    with_host_helper: bool,
    host_network: Option<String>,
    host_interfaces: Vec<String>,
    host_time: bool,
    host_reboot: bool,
    host_outputs: Vec<u32>,
    listen: Option<std::net::SocketAddr>,
    tls_certificate: Option<PathBuf>,
    tls_key: Option<PathBuf>,
    tls_client_authority: Option<PathBuf>,
    console: Option<PathBuf>,
    typed_runner: Option<PathBuf>,
    npu_card_worker: Option<PathBuf>,
    npu_card_cgroup: Option<PathBuf>,
    lm_worker: Option<PathBuf>,
    lm_cgroup: Option<PathBuf>,
    npu_lm_worker: Option<PathBuf>,
    npu_lm_cgroup: Option<PathBuf>,
    description: Option<String>,
    home: Option<PathBuf>,
    admin: Option<String>,
    /// `anet program add --account`: the computer account the program runs as.
    account: Option<String>,
    /// `anet connect --for`: who may use the connection.
    users: Vec<String>,
    /// `anet connect --may-change`: answers may prepare changes to it.
    may_change: bool,
    /// `anet connections --for-apps`: whether apps on the local address read
    /// the connections.
    for_apps: Option<bool>,
    /// Folders a connected program may read, with `anet connect`.
    reads: Vec<PathBuf>,
    /// Approves without asking, for `anet approve` in a script.
    yes: bool,
    /// `anet editor --port`: where on this machine editors are answered.
    port: Option<u16>,
    /// `anet editor --new-key`
    new_key: bool,
    /// `anet editor --off`
    off: bool,
    socket_group: Option<String>,
    board_port: Option<String>,
    service: bool,
    /// Given by a command that starts a personal site's service in the
    /// background, which another build may then replace (specs/0156,
    /// CMD-14).
    started_by_command: bool,
    /// `anet setup --enterprise`: today's site with an administrator and
    /// password, or the step from a personal site to one (specs/0147).
    enterprise: bool,
    /// `anet import --from-ollama` (specs/0147, TWI-11).
    from_local_store: bool,
}

impl Options {
    fn parse(arguments: &[String]) -> Result<Self, CliError> {
        let mut options = Self::default();
        let mut iter = arguments.iter();
        while let Some(argument) = iter.next() {
            let mut value = |name: &str| -> Result<String, CliError> {
                iter.next()
                    .cloned()
                    .ok_or_else(|| CliError::Usage(format!("{name} needs a value")))
            };
            match argument.as_str() {
                "--socket" => options.socket = Some(PathBuf::from(value("--socket")?)),
                "--as" => options.person = Some(value("--as")?),
                "--system" => options.system = Some(value("--system")?),
                "--max-tokens" => {
                    options.max_tokens =
                        Some(parse_number("--max-tokens", &value("--max-tokens")?)?)
                }
                "--think" => options.think = true,
                "--name" => options.name = Some(value("--name")?),
                "--model" => options.model = Some(value("--model")?),
                "--version" => {
                    options.version = Some(parse_number("--version", &value("--version")?)?)
                }
                "--role" => options.role = Some(value("--role")?),
                "--projector" => options.projector = Some(PathBuf::from(value("--projector")?)),
                "--drafter" => options.drafter = Some(PathBuf::from(value("--drafter")?)),
                "--no-drafter" => options.no_drafter = true,
                "--no-projector" => options.no_projector = true,
                "--for-board" => options.for_board = true,
                "--ports" => options.ports = Some(PathBuf::from(value("--ports")?)),
                "--store" => options.store = Some(PathBuf::from(value("--store")?)),
                "--records" => options.records = Some(PathBuf::from(value("--records")?)),
                "--access" => options.access = Some(PathBuf::from(value("--access")?)),
                "--log-dir" => options.log_dir = Some(PathBuf::from(value("--log-dir")?)),
                "--site-key-file" => {
                    options.site_key_file = Some(PathBuf::from(value("--site-key-file")?))
                }
                "--vendor-keys" => options
                    .vendor_keys
                    .push(parse_vendor_keys(&value("--vendor-keys")?)?),
                "--memory-mib" => {
                    options.memory_mib =
                        Some(parse_number("--memory-mib", &value("--memory-mib")?)?)
                }
                "--threads" => {
                    options.threads = Some(parse_number("--threads", &value("--threads")?)?)
                }
                "--worker" => options.worker = Some(PathBuf::from(value("--worker")?)),
                "--worker-cgroup" => {
                    options.worker_cgroup = Some(PathBuf::from(value("--worker-cgroup")?))
                }
                "--listen" => {
                    let text = value("--listen")?;
                    options.listen = Some(text.parse().map_err(|_| {
                        CliError::Usage(format!("--listen takes an ip:port, not {text}"))
                    })?)
                }
                "--tls-certificate" => {
                    options.tls_certificate = Some(PathBuf::from(value("--tls-certificate")?))
                }
                "--tls-key" => options.tls_key = Some(PathBuf::from(value("--tls-key")?)),
                "--tls-client-authority" => {
                    options.tls_client_authority =
                        Some(PathBuf::from(value("--tls-client-authority")?))
                }
                "--console" => options.console = Some(PathBuf::from(value("--console")?)),
                "--typed-runner" => {
                    options.typed_runner = Some(PathBuf::from(value("--typed-runner")?))
                }
                "--npu-card-worker" => {
                    options.npu_card_worker = Some(PathBuf::from(value("--npu-card-worker")?))
                }
                "--npu-card-cgroup" => {
                    options.npu_card_cgroup = Some(PathBuf::from(value("--npu-card-cgroup")?))
                }
                "--lm-worker" => options.lm_worker = Some(PathBuf::from(value("--lm-worker")?)),
                "--lm-cgroup" => options.lm_cgroup = Some(PathBuf::from(value("--lm-cgroup")?)),
                "--npu-lm-worker" => {
                    options.npu_lm_worker = Some(PathBuf::from(value("--npu-lm-worker")?))
                }
                "--npu-lm-cgroup" => {
                    options.npu_lm_cgroup = Some(PathBuf::from(value("--npu-lm-cgroup")?))
                }
                "--description" => options.description = Some(value("--description")?),
                "--home" => options.home = Some(PathBuf::from(value("--home")?)),
                "--admin" => options.admin = Some(value("--admin")?),
                "--for" => options.users.push(value("--for")?),
                "--may-change" => options.may_change = true,
                "--for-apps" => {
                    options.for_apps = Some(match value("--for-apps")?.as_str() {
                        "on" => true,
                        "off" => false,
                        other => {
                            return Err(CliError::Usage(format!(
                                "--for-apps is `on` or `off`, not `{other}`"
                            )));
                        }
                    });
                }
                "--read" => options.reads.push(PathBuf::from(value("--read")?)),
                "--yes" => options.yes = true,
                "--port" => options.port = Some(parse_number("--port", &value("--port")?)?),
                "--new-key" => options.new_key = true,
                "--off" => options.off = true,
                "--account" => options.account = Some(value("--account")?),
                "--socket-group" => options.socket_group = Some(value("--socket-group")?),
                "--board-port" => options.board_port = Some(value("--board-port")?),
                "--service" => options.service = true,
                "--started-by-command" => options.started_by_command = true,
                "--enterprise" => options.enterprise = true,
                "--from-ollama" => options.from_local_store = true,
                "--with-host-helper" => options.with_host_helper = true,
                "--host-network" => options.host_network = Some(value("--host-network")?),
                "--host-interface" => options.host_interfaces.push(value("--host-interface")?),
                "--host-time" => options.host_time = true,
                "--host-reboot" => options.host_reboot = true,
                "--host-output" => options
                    .host_outputs
                    .push(parse_number("--host-output", &value("--host-output")?)?),
                other if other.starts_with("--") => {
                    return Err(CliError::Usage(format!("unknown option {other}")));
                }
                positional => options.positional.push(positional.to_string()),
            }
        }
        Ok(options)
    }

    fn socket(&self) -> Result<PathBuf, CliError> {
        if let Some(socket) = &self.socket {
            return Ok(socket.clone());
        }
        if let Some(socket) = std::env::var_os("ANET_SOCKET") {
            return Ok(PathBuf::from(socket));
        }
        // A personal site's service listens in its own home (specs/0147);
        // with no personal site, the system service's socket is meant.
        if let Some(home) = self.personal_home()? {
            return personal::socket_path(&home);
        }
        Ok(PathBuf::from(antinet::DEFAULT_SOCKET))
    }

    /// The personal site this command works with, if the account has one.
    fn personal_home(&self) -> Result<Option<SiteHome>, CliError> {
        match SiteHome::find(self.home.as_deref()) {
            Ok(home) if personal::is_personal(&home) => Ok(Some(home)),
            Ok(_) | Err(site_home::HomeError::NotFound) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    fn required<'a, T>(&self, value: &'a Option<T>, name: &str) -> Result<&'a T, CliError> {
        value
            .as_ref()
            .ok_or_else(|| CliError::Usage(format!("{name} is required")))
    }
}

/// `<public key file>=<roles>`: the roles are required, so no vendor key is
/// trusted for every role by omission (specs/0032, VMT-1).
fn parse_vendor_keys(value: &str) -> Result<(PathBuf, RolePatterns), CliError> {
    let (path, roles) = value.rsplit_once('=').ok_or_else(|| {
        CliError::Usage(format!(
            "--vendor-keys {value} names no roles; write <public key file>=<roles>, such as keys.json=detector-*"
        ))
    })?;
    if path.is_empty() {
        return Err(CliError::Usage(
            "--vendor-keys names no public key file".to_string(),
        ));
    }
    let roles = RolePatterns::parse(roles)
        .map_err(|error| CliError::Usage(format!("--vendor-keys {path}: {error}")))?;
    Ok((PathBuf::from(path), roles))
}

fn parse_number<T: std::str::FromStr>(name: &str, text: &str) -> Result<T, CliError> {
    text.parse()
        .map_err(|_| CliError::Usage(format!("{name} must be a number, not {text:?}")))
}

/// Where the service finds the site: the home's layout when no folder option
/// is given, the folders one by one otherwise (specs/0049, SET-8).
#[derive(Debug, PartialEq, Eq)]
struct SiteFolders {
    /// The folder that holds all the others, when one does.
    home: Option<PathBuf>,
    store: PathBuf,
    access: PathBuf,
    security_log: PathBuf,
    site_key_file: PathBuf,
    records: Option<PathBuf>,
}

impl SiteFolders {
    fn from_options(options: &Options) -> Result<Self, CliError> {
        let folder_given = [
            ("--store", options.store.is_some()),
            ("--access", options.access.is_some()),
            ("--log-dir", options.log_dir.is_some()),
            ("--site-key-file", options.site_key_file.is_some()),
            ("--records", options.records.is_some()),
        ]
        .into_iter()
        .find(|(_, given)| *given);
        if let Some((flag, _)) = folder_given {
            if options.home.is_some() {
                return Err(CliError::Usage(format!(
                    "--home and {flag} cannot be given together; the home holds every folder"
                )));
            }
            return Ok(Self {
                home: None,
                store: options.required(&options.store, "--store")?.clone(),
                access: options.required(&options.access, "--access")?.clone(),
                security_log: options.required(&options.log_dir, "--log-dir")?.clone(),
                site_key_file: options
                    .required(&options.site_key_file, "--site-key-file")?
                    .clone(),
                records: options.records.clone(),
            });
        }
        let home = SiteHome::find(options.home.as_deref())?;
        match std::fs::symlink_metadata(home.root()) {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(CliError::NoSite(home.root().to_path_buf()));
            }
            Err(source) => {
                return Err(CliError::Io {
                    action: "inspect",
                    path: home.root().to_path_buf(),
                    source,
                });
            }
        }
        Ok(Self {
            home: Some(home.root().to_path_buf()),
            store: home.models(),
            access: home.access(),
            security_log: home.security_log(),
            site_key_file: home.site_key_file(),
            records: Some(home.records()),
        })
    }
}

fn io_error(action: &'static str, path: &Path) -> impl FnOnce(std::io::Error) -> CliError {
    let path = path.to_path_buf();
    move |source| CliError::Io {
        action,
        path,
        source,
    }
}

/// A connected client, logged in as a person when `--as` was given.
/// A signed-in connection to a service that runs. A command that starts the
/// service where none does uses `service_control::connect_to_service`.
async fn connect(options: &Options) -> Result<Client, CliError> {
    sign_in(open_connection(options).await?, options).await
}

async fn open_connection(options: &Options) -> Result<Client, CliError> {
    let connected = Client::connect(&ConnectOptions {
        socket: Some(options.socket()?),
        ..ConnectOptions::default()
    })
    .await;
    match connected {
        Ok(client) => Ok(client),
        Err(AntinetError::Connect { .. }) if service_control::no_site_here(options)? => {
            Err(CliError::Failed(
                "no site is set up for this account and no system service answers; `anet pull <model>` sets up a personal site and downloads a model into it".to_string(),
            ))
        }
        Err(error) => Err(error.into()),
    }
}

async fn sign_in(mut client: Client, options: &Options) -> Result<Client, CliError> {
    if let Some(person) = &options.person {
        match &options.password_given {
            Some(password) => client.login(person, password.as_str()).await?,
            None => {
                let password = terminal::read_password(&format!("Password of {person}"))?;
                client.login(person, password.as_str()).await?
            }
        };
    }
    Ok(client)
}

/// The network listener, all three options or none (specs/0035, NET-1).
/// The key file passes the site key file's owner and mode check, and so
/// does a client authority, since whoever can replace it chooses which
/// certificates are a program (specs/0118, PCC-2).
fn network_config(options: &Options) -> Result<Option<NetworkConfig>, CliError> {
    let client_authority = match &options.tls_client_authority {
        None => None,
        Some(_) if options.listen.is_none() => {
            return Err(CliError::Usage(
                "--tls-client-authority is given with --listen only".to_string(),
            ));
        }
        Some(path) => {
            anet_trust::store::ensure_private_path(path).map_err(|error| {
                CliError::Failed(format!(
                    "{} must belong to this account and be readable by it alone: {error}",
                    path.display()
                ))
            })?;
            Some(std::fs::read(path).map_err(io_error("read", path))?)
        }
    };
    match (&options.listen, &options.tls_certificate, &options.tls_key) {
        (None, None, None) => Ok(None),
        (Some(address), Some(certificate), Some(key)) => {
            anet_trust::store::ensure_private_path(key).map_err(|error| {
                CliError::Failed(format!(
                    "{} must belong to this account and be readable by it alone: {error}",
                    key.display()
                ))
            })?;
            Ok(Some(NetworkConfig {
                address: *address,
                certificate_chain: std::fs::read(certificate)
                    .map_err(io_error("read", certificate))?,
                key: zeroize::Zeroizing::new(std::fs::read(key).map_err(io_error("read", key))?),
                client_authority,
                reload_from: Some(anet_serve::CertificateFiles {
                    certificate_chain: certificate.clone(),
                    key: key.clone(),
                    check_every: anet_serve::CERTIFICATE_CHECK_INTERVAL,
                }),
            }))
        }
        _ => Err(CliError::Usage(
            "--listen, --tls-certificate and --tls-key are given together or not at all"
                .to_string(),
        )),
    }
}

async fn serve(arguments: &[String]) -> Result<(), CliError> {
    let shutdown = stop_signal()?;
    serve_until(arguments, shutdown, ready_for_service_manager).await
}

/// `anet serve` until `shutdown` resolves, calling `ready` once it can be
/// reached (specs/0053, SVC-11, SVC-12).
async fn serve_until(
    arguments: &[String],
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
    ready: impl FnOnce(),
) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    #[cfg(not(windows))]
    if options.service {
        return Err(CliError::Usage(
            "--service runs anet under the Windows service manager and exists on Windows only"
                .to_string(),
        ));
    }
    let folders = SiteFolders::from_options(&options)?;
    #[cfg(windows)]
    let listener = options.socket()?;
    #[cfg(windows)]
    let personal_pipe = match options.personal_home()? {
        // `--access` and the other folder options can open another site
        // than the account's personal one, whose file must then stay.
        Some(home) if home.access() == folders.access => {
            Some((home, published_pipe::checked_name(&listener)?))
        }
        _ => None,
    };
    #[cfg(windows)]
    if options.service {
        let memory_mib =
            budget::memory_mib(options.memory_mib, options.personal_home()?.is_some())?;
        let threads = budget::threads(options.threads, options.personal_home()?.is_some())?.get();
        service::windows::cap_this_process(
            (memory_mib + service::MEMORY_ALLOWANCE_MIB) << 20,
            threads,
        )
        .map_err(io_error("cap", Path::new("this service's job object")))?;
    }
    let running_release = release::running_release()?;
    let release = running_release.map(|release| anet_serve::RunningRelease {
        number: release.number,
        digest: release.digest,
    });
    // Colour codes only for a person's terminal, never in a service's journal.
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stderr()))
        .with_writer(std::io::stderr)
        .init();
    let site_key = anet_access::site_key::read_site_key(&folders.site_key_file)?;
    let mut vendor_anchors = Vec::with_capacity(options.vendor_keys.len());
    for (path, roles) in &options.vendor_keys {
        let keys = SignerPublicKeys::from_json(&anet_trust::protected_file::read_protected_file(
            path,
            MAX_VENDOR_KEY_FILE_BYTES,
        )?)?;
        let name = path
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_else(|| "vendor".to_string());
        vendor_anchors.push(TrustAnchor::new(
            name,
            keys,
            [BundleKind::Base, BundleKind::Adapter],
            roles.clone(),
        )?);
    }
    // The folder options can open another site than the account's personal
    // one, and that site has to ask for the only core (specs/0194, OCS-4).
    let serves_the_personal_site = options
        .personal_home()?
        .is_some_and(|home| home.access() == folders.access);
    let threads = budget::threads(options.threads, serves_the_personal_site)?;
    let worker = match (&options.worker, &options.worker_cgroup) {
        (Some(executable), cgroup_directory) => Some(WorkerConfig {
            executable: executable.clone(),
            cgroup_directory: cgroup_directory.clone(),
        }),
        (None, Some(_)) => {
            return Err(CliError::Usage(
                "--worker-cgroup needs --worker".to_string(),
            ));
        }
        (None, None) => None,
    };
    // specs/0088 NPC-8: every card worker is capped in a group of its own, so the worker needs the
    // delegated cgroup directory.
    let npu_card = worker_and_cgroup(
        &options.npu_card_worker,
        &options.npu_card_cgroup,
        "--npu-card-worker",
        "--npu-card-cgroup",
    )?
    .map(|(executable, cgroup_directory)| anet_serve::NpuCardConfig {
        executable,
        cgroup_directory,
    });
    let lm_worker = worker_and_cgroup(
        &options.lm_worker,
        &options.lm_cgroup,
        "--lm-worker",
        "--lm-cgroup",
    )?
    .map(
        |(executable, cgroup_directory)| anet_serve::LmWorkerConfig {
            executable,
            cgroup_directory,
        },
    );
    let npu_lm_worker = worker_and_cgroup(
        &options.npu_lm_worker,
        &options.npu_lm_cgroup,
        "--npu-lm-worker",
        "--npu-lm-cgroup",
    )?
    .map(
        |(executable, cgroup_directory)| anet_serve::LmWorkerConfig {
            executable,
            cgroup_directory,
        },
    );
    let site_files = folders
        .home
        .iter()
        .chain([&folders.site_key_file])
        .cloned()
        .collect();
    let memory_bytes =
        budget::memory_mib(options.memory_mib, options.personal_home()?.is_some())? << 20;
    let config = ServeConfig {
        listener_path: options.socket()?,
        store_root: folders.store,
        access_directory: folders.access,
        security_log_directory: folders.security_log,
        records_directory: folders.records,
        site_key,
        vendor_anchors,
        memory_bytes,
        threads,
        // The product's assembly names the application tasks it serves
        // (specs/0023, VEN-1, VEN-10).
        tasks: vec![
            TaskRegistration::of::<anet_sensors::PatternTask>(),
            TaskRegistration::of::<anet_objects::DetectionTask>(),
        ],
        worker,
        measuring: Some(
            anet_serve::MeasuringProgram::this_one()
                .map_err(io_error("find", Path::new("the anet executable")))?,
        ),
        network: network_config(&options)?,
        // A personal site answers the apps that expect a local model
        // service on loopback, where the kernel can name each caller's
        // account (specs/0147, TWI-7).
        local_api: match options.personal_home()? {
            Some(_) if anet_serve::loopback::SUPPORTED => {
                Some(anet_serve::loopback::LOOPBACK_ADDRESS)
            }
            Some(_) => {
                eprintln!(
                    "anet: this system does not say whose a connection is, so there is no local address for apps; programs reach this site over its socket"
                );
                None
            }
            None => None,
        },
        console: options.console.clone(),
        typed_runner: options.typed_runner.clone(),
        npu_card,
        lm_worker,
        npu_lm_worker,
        socket_group: options.socket_group.clone(),
        board_port: options.board_port.clone(),
        release,
    };
    // Without a vendor key the site signing key is the only anchor, which
    // `Service::open` adds from the access store; a site with neither has
    // nothing it could ever load, and the trust anchors say so.
    let mut service = Service::open(config)?.with_connections(ConnectionsConfig {
        database_reader: connections::database_reader()?,
        document_reader: connections::document_reader()?,
        program_keeper: connections::program_keeper()?,
        program_cap: match options.personal_home()? {
            Some(_) => connections::program_cap(memory_bytes),
            None => None,
        },
        site_files,
    })?;
    if options.started_by_command {
        service = service.in_background();
    }
    // The open site is this service's alone, and nothing answers on the
    // pipe yet, so a client that finds the service finds the file.
    #[cfg(windows)]
    if let Some((home, name)) = &personal_pipe {
        published_pipe::publish(home, name)?;
    }
    eprintln!("anet: serving on {}", options.socket()?.display());
    service.run_with_ready(shutdown, ready).await?;
    eprintln!("anet: stopped");
    Ok(())
}

/// The first of Ctrl-C and SIGTERM, which a service manager sends to stop
/// the service (SVC-11).
fn stop_signal() -> Result<impl std::future::Future<Output = ()> + Send + 'static, CliError> {
    #[cfg(unix)]
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .map_err(io_error("listen for", Path::new("SIGTERM")))?;
    Ok(async move {
        #[cfg(unix)]
        tokio::select! {
            interrupted = tokio::signal::ctrl_c() => {
                if let Err(error) = interrupted {
                    tracing::error!(%error, "could not listen for Ctrl-C");
                }
            }
            _ = terminate.recv() => {}
        }
        #[cfg(not(unix))]
        if let Err(error) = tokio::signal::ctrl_c().await {
            tracing::error!(%error, "could not listen for Ctrl-C");
        }
    })
}

fn ready_for_service_manager() {
    #[cfg(target_os = "linux")]
    if let Err(error) = service::notify::ready() {
        tracing::error!(%error, "could not tell systemd the service is ready");
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
async fn service_command(_arguments: &[String]) -> Result<(), CliError> {
    Err(no_service_here())
}

#[cfg(not(any(target_os = "linux", windows)))]
async fn update_command(_arguments: &[String]) -> Result<(), CliError> {
    Err(no_service_here())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn no_service_here() -> CliError {
    CliError::Failed(format!(
        "anet service and anet update exist on Linux and Windows; on {} run `anet serve` by hand",
        std::env::consts::OS
    ))
}

#[cfg(any(target_os = "linux", windows))]
async fn service_command(arguments: &[String]) -> Result<(), CliError> {
    match arguments.split_first() {
        Some((command, rest)) if command == "install" => {
            let options = Options::parse(rest)?;
            let budget = service::Budget {
                memory_mib: budget::system_service_memory_mib(options.memory_mib)?,
                threads: budget::system_service_threads(options.threads)?.get(),
            };
            let named = options.host_network.is_some()
                || !options.host_interfaces.is_empty()
                || options.host_time
                || options.host_reboot
                || !options.host_outputs.is_empty();
            if named && !options.with_host_helper {
                return Err(CliError::Usage(
                    "--host-network, --host-interface, --host-time, --host-reboot and --host-output need --with-host-helper".to_string(),
                ));
            }
            #[cfg(target_os = "linux")]
            let choice = service::host_helper::HostHelperChoice {
                network: options.host_network.clone(),
                interfaces: options.host_interfaces.clone(),
                time: options.host_time,
                reboot: options.host_reboot,
                outputs: options.host_outputs.clone(),
            };
            // The choice is checked before anything is installed.
            #[cfg(target_os = "linux")]
            if options.with_host_helper {
                choice.config()?;
            }
            #[cfg(not(target_os = "linux"))]
            if options.with_host_helper {
                return Err(CliError::Usage(
                    "--with-host-helper is for Linux, where the vision tier runs".to_string(),
                ));
            }
            service::install(budget, options.admin.as_deref()).await?;
            // The helper is the install's last step: when it fails, the
            // service just installed is removed again (specs/0144, LCF-15).
            #[cfg(target_os = "linux")]
            if options.with_host_helper
                && let Err(cause) = service::host_helper::install(
                    &choice,
                    &std::path::Path::new(service::INSTALL_PREFIX).join("current"),
                )
            {
                return Err(match service::uninstall() {
                    Ok(()) => cause,
                    Err(undo) => service::ServiceError::UndoFailed {
                        cause: Box::new(cause),
                        left: format!("the service ({undo})"),
                    },
                }
                .into());
            }
            Ok(())
        }
        Some((command, rest)) if command == "uninstall" && rest.is_empty() => {
            Ok(service::uninstall()?)
        }
        _ => Err(CliError::Usage(
            "anet service takes install or uninstall".to_string(),
        )),
    }
}

#[cfg(any(target_os = "linux", windows))]
async fn update_command(arguments: &[String]) -> Result<(), CliError> {
    match arguments {
        [command] if command == "rollback" => Ok(service::rollback().await?),
        [folder] if !folder.starts_with("--") => Ok(service::update(Path::new(folder)).await?),
        _ => Err(CliError::Usage(
            "anet update takes a release folder, or rollback".to_string(),
        )),
    }
}

/// The package version, the release this runs from and the release key
/// it trusts (specs/0054, REL-10).
fn version(arguments: &[String]) -> Result<(), CliError> {
    if let Some(extra) = arguments.first() {
        return Err(CliError::Usage(format!(
            "anet version takes no argument {extra:?}"
        )));
    }
    print_line(format!("anet {}", env!("CARGO_PKG_VERSION")))?;
    match release::running_release() {
        Ok(Some(running)) => {
            print_line(format!("release {} ({})", running.number, running.digest))?
        }
        Ok(None) | Err(release::ReleaseError::DevelopmentBuild) => {
            print_line("release development")?
        }
        Err(error) => return Err(error.into()),
    }
    match release::release_key_ids()? {
        Some((ed25519, ml_dsa_65)) => print_line(format!("release key {ed25519} {ml_dsa_65}")),
        None => print_line("release key none (development build)"),
    }
}

/// `anet rerank` (specs/0149, RRK-14): each document's score against the
/// query, best first, with the site's one reranker unless `--model` names
/// another.
async fn rerank(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let Some((query, documents)) = options.positional.split_first() else {
        return Err(CliError::Usage(
            "anet rerank needs a query and at least one document".to_string(),
        ));
    };
    if documents.is_empty() {
        return Err(CliError::Usage(
            "anet rerank needs at least one document after the query".to_string(),
        ));
    }
    let mut request = RerankRequest::new(query.clone(), documents.to_vec());
    if let Some(model) = &options.model {
        request = request.model(model.clone());
    }
    let mut client = service_control::connect_to_service(&options).await?;
    let reranked = client.rerank(&request).await?;
    for result in &reranked.results {
        let document = documents.get(result.index as usize).ok_or_else(|| {
            AntinetError::Answer(format!(
                "the service answered for document {}, which was not sent",
                result.index
            ))
        })?;
        print_line(format!(
            "{:.4}  [{}]{}  {}",
            result.relevance_score,
            result.index,
            if result.truncated {
                " (cut to fit)"
            } else {
                ""
            },
            document
        ))?;
    }
    Ok(())
}

/// `anet board key <file>` (specs/0073, DGW-2): writes the site's 32-byte device key, which the
/// board firmware is built with (`micro/scripts/run-esp32s3-suite --chat <file>`).
async fn board(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let [command, file] = options.positional.as_slice() else {
        return Err(CliError::Usage("anet board takes `key <file>`".to_string()));
    };
    if command != "key" {
        return Err(CliError::Usage(format!(
            "anet board takes `key <file>`, not {command:?}"
        )));
    }
    let mut client = connect(&options).await?;
    let body = client.request_json("GET", "/v1/board/key", None).await?;
    let hex = body["device_key"]
        .as_str()
        .ok_or_else(|| AntinetError::Answer(format!("the answer names no device key: {body}")))?;
    let key = (0..hex.len())
        .step_by(2)
        .map(|at| {
            hex.get(at..at + 2)
                .and_then(|pair| u8::from_str_radix(pair, 16).ok())
        })
        .collect::<Option<Vec<u8>>>()
        .filter(|key| key.len() == 32)
        .ok_or_else(|| {
            AntinetError::Answer(format!("the device key {hex:?} is not 32 bytes of hex"))
        })?;
    std::fs::write(file, &key).map_err(|source| CliError::Io {
        action: "write",
        path: PathBuf::from(file),
        source,
    })?;
    print_line(format!("wrote the site's device key to {file}"))?;
    Ok(())
}

/// Sends a signed bundle as the service reads it: the envelope, then each
/// file in the order its manifest lists them (specs/0086 PSM-7).
async fn send_signed_bundle(
    options: &Options,
    directory: &Path,
    route: &str,
) -> Result<(), CliError> {
    let envelope_path = directory.join(anet_trust::ENVELOPE_FILE_NAME);
    let envelope = std::fs::read(&envelope_path).map_err(io_error("read", &envelope_path))?;
    let manifest = anet_trust::envelope::unverified_manifest(&envelope).map_err(|error| {
        CliError::Failed(format!(
            "{} is not a bundle envelope: {error}",
            envelope_path.display()
        ))
    })?;
    let mut body = envelope.clone();
    for file in &manifest.files {
        let path = directory.join(&file.name);
        let bytes = std::fs::read(&path).map_err(io_error("read", &path))?;
        if bytes.len() as u64 != file.size {
            return Err(CliError::Failed(format!(
                "{} holds {} bytes; its manifest lists {}",
                path.display(),
                bytes.len(),
                file.size
            )));
        }
        body.extend_from_slice(&bytes);
    }
    let mut client = service_control::connect_to_service(options).await?;
    let envelope_bytes = envelope.len().to_string();
    let answer = client
        .request_bytes(
            "POST",
            route,
            &[
                ("content-type", "application/octet-stream"),
                ("x-anet-envelope-bytes", &envelope_bytes),
            ],
            body,
        )
        .await?;
    let outcome = if answer["already_imported"] == true {
        "was already imported"
    } else {
        "imported"
    };
    print_line(format!(
        "{} {} v{} from {} {outcome}",
        answer["digest"].as_str().unwrap_or("?"),
        answer["role"].as_str().unwrap_or("?"),
        answer["version"],
        answer["signer"].as_str().unwrap_or("?"),
    ))?;
    Ok(())
}

async fn import(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    if options.from_local_store {
        if !options.positional.is_empty() || options.name.is_some() || options.version.is_some() {
            return Err(CliError::Usage(
                "--from-ollama copies every model of that store under its own name; it takes no file, --name or --version".to_string(),
            ));
        }
        service_control::ensure_site(&options).await?;
        return pull::import_local_store(&options).await;
    }
    let file = options.positional.first().ok_or_else(|| {
        CliError::Usage("the model file or bundle directory is required".to_string())
    })?;
    // A directory is a bundle someone already signed, such as a model from
    // the release page; a file is a GGUF the service signs (PSM-7).
    if Path::new(file).is_dir() {
        if options.name.is_some()
            || options.version.is_some()
            || options.role.is_some()
            || options.projector.is_some()
            || options.drafter.is_some()
            || options.for_board
            || options.ports.is_some()
        {
            return Err(CliError::Usage(
                "a signed bundle carries its own name, version and role; --name, --version, --role, --projector, --drafter, --for-board and --ports are for a model file".to_string(),
            ));
        }
        service_control::ensure_site(&options).await?;
        return send_signed_bundle(&options, Path::new(file), "/v1/bundles").await;
    }
    let split = split_parts_of(Path::new(file))?;
    // Without --name the file's own name is used, a split model's without
    // its part number, and without --version the service takes the store's
    // next free one (specs/0147, TWI-13); both are said below.
    let name = match (&options.name, &split) {
        (Some(name), _) => name.clone(),
        (None, Some(split)) => name_from_file(Path::new(&format!("{}.gguf", split.prefix)))?,
        (None, None) => name_from_file(Path::new(file))?,
    };
    if options.for_board != options.ports.is_some() {
        return Err(CliError::Usage(
            "a board model is imported with both --for-board and --ports <ports.json>".to_string(),
        ));
    }
    let drafter = import_drafter(&options)?;
    let import = antinet::ModelImport {
        model: PathBuf::from(file),
        parts: split.map(|split| split.further_parts).unwrap_or_default(),
        name: name.clone(),
        version: options.version,
        role: options.role.clone(),
        projector: options.projector.clone(),
        drafter,
        for_board: options.for_board,
        ports: options.ports.clone(),
        source: None,
    };
    if import.parts.is_empty() {
        eprintln!(
            "anet: sending {} to be signed and imported as {name}",
            import.model.display()
        );
    } else {
        eprintln!(
            "anet: sending {} and its {} further parts to be signed and imported as {name}",
            import.model.display(),
            import.parts.len()
        );
    }
    service_control::ensure_site(&options).await?;
    let mut client = service_control::connect_to_service(&options).await?;
    let imported = client.import_model(&import).await?;
    let (Some(version), Some(role), Some(digest)) = (
        imported["version"].as_u64(),
        imported["role"].as_str(),
        imported["digest"].as_str(),
    ) else {
        return Err(AntinetError::Answer(format!(
            "the import answer names no version, role or digest: {imported}"
        ))
        .into());
    };
    print_line(format!("imported {name} v{version} ({role}) as {digest}"))?;
    Ok(())
}

async fn typed(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let positional: Vec<&str> = options.positional.iter().map(String::as_str).collect();
    match positional.as_slice() {
        ["import", directory] => typed_import(&options, Path::new(directory)).await,
        ["list"] => typed_list(&options).await,
        ["load", name] => typed_load(&options, name, "load").await,
        ["unload", name] => typed_load(&options, name, "unload").await,
        _ => Err(CliError::Usage(
            "anet typed takes `import <model directory>`, `list`, `load <name>` or `unload <name>`"
                .to_string(),
        )),
    }
}

/// Sends a model directory as the service reads it (specs/0047, TSV-3): a JSON header naming
/// the model and each file with its size, then every file in that order.
async fn typed_import(options: &Options, directory: &Path) -> Result<(), CliError> {
    let name = options.required(&options.name, "--name")?;
    let version = *options.required(&options.version, "--version")?;
    let mut entries = Vec::new();
    for entry in std::fs::read_dir(directory).map_err(io_error("list", directory))? {
        let entry = entry.map_err(io_error("list", directory))?;
        let path = entry.path();
        let metadata = std::fs::symlink_metadata(&path).map_err(io_error("inspect", &path))?;
        if !metadata.is_file() {
            return Err(CliError::Failed(format!(
                "{} is not a regular file; a model directory holds only its files",
                path.display()
            )));
        }
        let file_name = entry.file_name().into_string().map_err(|_| {
            CliError::Failed(format!("{} has a name that is not Unicode", path.display()))
        })?;
        entries.push((file_name, path, metadata.len()));
    }
    entries.sort();
    let header = serde_json::json!({
        "name": name,
        "version": version,
        "description": options.description.clone().unwrap_or_default(),
        "files": entries
            .iter()
            .map(|(file_name, _, size)| serde_json::json!({ "name": file_name, "size": size }))
            .collect::<Vec<_>>(),
    });
    let mut body =
        serde_json::to_vec(&header).map_err(|error| CliError::Failed(error.to_string()))?;
    let header_length = body.len();
    for (_, path, size) in &entries {
        let bytes = std::fs::read(path).map_err(io_error("read", path))?;
        if bytes.len() as u64 != *size {
            return Err(CliError::Usage(format!(
                "{} changed while it was read",
                path.display()
            )));
        }
        body.extend_from_slice(&bytes);
    }
    let mut client = service_control::connect_to_service(options).await?;
    eprintln!("anet: sending {} files of {name} v{version}", entries.len());
    let header_length_text = header_length.to_string();
    let answer = client
        .request_bytes(
            "POST",
            "/v1/typed/import",
            &[
                ("content-type", "application/octet-stream"),
                ("x-anet-typed-header-bytes", &header_length_text),
            ],
            body,
        )
        .await?;
    print_line(format!(
        "{} v{} imported as {}",
        answer["name"].as_str().unwrap_or("?"),
        answer["version"],
        answer["digest"].as_str().unwrap_or("?")
    ))?;
    Ok(())
}

async fn typed_list(options: &Options) -> Result<(), CliError> {
    let mut client = service_control::connect_to_service(options).await?;
    let listed = client.request_json("GET", "/v1/typed/models", None).await?;
    let empty = Vec::new();
    for model in listed["data"].as_array().unwrap_or(&empty) {
        print_line(format!(
            "{} {:<32} v{:<4} {}",
            if model["loaded"] == true { "*" } else { " " },
            model["name"].as_str().unwrap_or("?"),
            model["version"],
            model["digest"].as_str().unwrap_or("?"),
        ))?;
    }
    Ok(())
}

async fn typed_load(options: &Options, name: &str, action: &str) -> Result<(), CliError> {
    let mut client = service_control::connect_to_service(options).await?;
    client
        .request_json("POST", &format!("/v1/typed/models/{name}/{action}"), None)
        .await?;
    print_line(format!("{name}: {action} done"))?;
    Ok(())
}

/// A worker executable and the delegated cgroup directory its processes are capped under, which
/// are given together or not at all.
fn worker_and_cgroup(
    worker: &Option<PathBuf>,
    cgroup: &Option<PathBuf>,
    worker_flag: &str,
    cgroup_flag: &str,
) -> Result<Option<(PathBuf, PathBuf)>, CliError> {
    match (worker, cgroup) {
        (Some(executable), Some(cgroup_directory)) => {
            Ok(Some((executable.clone(), cgroup_directory.clone())))
        }
        (Some(_), None) => Err(CliError::Usage(format!(
            "{worker_flag} needs {cgroup_flag}"
        ))),
        (None, Some(_)) => Err(CliError::Usage(format!(
            "{cgroup_flag} needs {worker_flag}"
        ))),
        (None, None) => Ok(None),
    }
}

/// The drafter to send with a model file: only an explanation model drafts,
/// so `--drafter` with another role or a board model is refused (specs/0146, BDS-3).
/// A store name from a model file's name: its stem in lower case, with
/// any character a stored name cannot hold made '-'.
/// A split model's first part as `anet import` takes it (specs/0154, SPL-7).
struct SplitImport {
    /// The file names' common start, which names the model.
    prefix: String,
    /// Parts 2 onwards, found beside the first by the published naming.
    further_parts: Vec<PathBuf>,
}

/// The further parts beside `file` when its name is a split part's,
/// `<prefix>-00001-of-00003.gguf`; `None` for any other file. A later part,
/// or a part that is not beside the first, is refused naming it.
fn split_parts_of(file: &Path) -> Result<Option<SplitImport>, CliError> {
    let Some(file_name) = file.file_name().and_then(|name| name.to_str()) else {
        return Ok(None);
    };
    let Some(split) = anet_gguf::split::split_part_name(file_name) else {
        return Ok(None);
    };
    if split.part != 1 {
        return Err(CliError::Usage(format!(
            "{file_name} is part {} of {}; import the model by its first part, {}",
            split.part,
            split.count,
            split.sibling(1)
        )));
    }
    let directory = file.parent().unwrap_or(Path::new("."));
    let mut further_parts = Vec::with_capacity(split.count as usize - 1);
    for part in 2..=split.count {
        let sibling = directory.join(split.sibling(part));
        if !sibling.is_file() {
            return Err(CliError::Usage(format!(
                "{file_name} is the first of {} parts, and part {part}, {}, is not beside it",
                split.count,
                sibling.display()
            )));
        }
        further_parts.push(sibling);
    }
    Ok(Some(SplitImport {
        prefix: split.prefix.to_string(),
        further_parts,
    }))
}

fn name_from_file(file: &Path) -> Result<String, CliError> {
    let stem = file
        .file_stem()
        .and_then(|stem| stem.to_str())
        .ok_or_else(|| {
            CliError::Usage(format!(
                "{} has no file name to name the model by; give --name",
                file.display()
            ))
        })?;
    let name: String = stem
        .to_ascii_lowercase()
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.') {
                character
            } else {
                '-'
            }
        })
        .collect();
    let name = name.trim_start_matches('.').to_string();
    if name.is_empty() {
        return Err(CliError::Usage(format!(
            "{} gives no usable name; give --name",
            file.display()
        )));
    }
    Ok(name)
}

/// The stored name for a model as a person or an app writes it.
pub(crate) fn local_name(text: &str) -> String {
    anet_serve::api::store_model_name(text)
}

/// `anet audit keys` (specs/0147, TWI-3).
fn audit(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    match options.positional.as_slice() {
        [command] if command == "keys" => {
            personal::audit_keys(&SiteHome::find(options.home.as_deref())?)
        }
        _ => Err(CliError::Usage(
            "anet audit keys shows a personal site's auditor keys".to_string(),
        )),
    }
}

fn import_drafter(options: &Options) -> Result<Option<PathBuf>, CliError> {
    let Some(drafter) = &options.drafter else {
        return Ok(None);
    };
    let explanation = options
        .role
        .as_deref()
        .is_none_or(|role| role == anet_trust::ModelRole::EXPLANATION);
    if options.for_board || !explanation {
        return Err(CliError::Usage(
            "--drafter is for an explanation model; a board, embedding or micro-chat model takes no drafter"
                .to_string(),
        ));
    }
    Ok(Some(drafter.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(arguments: &[&str]) -> Options {
        let arguments: Vec<String> = arguments.iter().map(|text| text.to_string()).collect();
        Options::parse(&arguments).unwrap()
    }

    /// specs/0146 BDS-3: a drafter goes with an explanation model only.
    #[test]
    fn the_drafter_goes_with_an_explanation_model_only() {
        assert_eq!(import_drafter(&options(&[])).unwrap(), None);
        for arguments in [
            &["--drafter", "draft.gguf"][..],
            &["--drafter", "draft.gguf", "--role", "explanation"][..],
        ] {
            assert_eq!(
                import_drafter(&options(arguments)).unwrap(),
                Some(PathBuf::from("draft.gguf"))
            );
        }
        for arguments in [
            &["--drafter", "d", "--role", "embedding"][..],
            &["--drafter", "d", "--role", "micro-chat"][..],
            &["--drafter", "d", "--for-board", "--ports", "p"][..],
        ] {
            let refusal = import_drafter(&options(arguments));
            assert!(
                matches!(&refusal, Err(CliError::Usage(message)) if message.contains("--drafter is for an explanation model")),
                "{arguments:?}: {refusal:?}"
            );
        }
    }

    /// specs/0107 NAB-6: the AMD NPU worker is named with the cgroup its processes are capped in.
    #[test]
    fn the_npu_language_worker_comes_with_its_cgroup() {
        let both = options(&["--npu-lm-worker", "w", "--npu-lm-cgroup", "g"]);
        assert_eq!(
            worker_and_cgroup(
                &both.npu_lm_worker,
                &both.npu_lm_cgroup,
                "--npu-lm-worker",
                "--npu-lm-cgroup"
            )
            .unwrap(),
            Some((PathBuf::from("w"), PathBuf::from("g")))
        );
        let alone = options(&["--npu-lm-worker", "w"]);
        let error = worker_and_cgroup(
            &alone.npu_lm_worker,
            &alone.npu_lm_cgroup,
            "--npu-lm-worker",
            "--npu-lm-cgroup",
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("--npu-lm-worker needs --npu-lm-cgroup"),
            "{error}"
        );
    }

    #[test]
    fn serve_takes_the_home_or_every_required_folder() {
        let workspace = anet_test_support::private_temp_dir();
        let home = workspace.path().join("site");
        let home_text = home.to_str().unwrap();

        match SiteFolders::from_options(&options(&["--home", home_text])) {
            Err(error @ CliError::NoSite(_)) => {
                assert!(error.to_string().contains("anet setup"), "{error}")
            }
            other => panic!("a missing home was not refused: {other:?}"),
        }

        std::fs::create_dir(&home).unwrap();
        let folders = SiteFolders::from_options(&options(&["--home", home_text])).unwrap();
        assert_eq!(
            folders,
            SiteFolders {
                home: Some(home.clone()),
                store: home.join("models"),
                access: home.join("access"),
                security_log: home.join("log"),
                site_key_file: home.join("site.key"),
                records: Some(home.join("records")),
            }
        );

        let partial = SiteFolders::from_options(&options(&["--store", "s", "--access", "a"]));
        assert!(
            matches!(&partial, Err(CliError::Usage(message)) if message == "--log-dir is required"),
            "{partial:?}"
        );
        let mixed = SiteFolders::from_options(&options(&["--home", home_text, "--records", "r"]));
        assert!(
            matches!(&mixed, Err(CliError::Usage(message)) if message.contains("--home and --records")),
            "{mixed:?}"
        );
        let explicit = SiteFolders::from_options(&options(&[
            "--store",
            "s",
            "--access",
            "a",
            "--log-dir",
            "l",
            "--site-key-file",
            "k",
        ]))
        .unwrap();
        assert_eq!(explicit.records, None);
        assert_eq!(explicit.store, PathBuf::from("s"));
    }

    #[cfg(unix)]
    #[test]
    fn the_network_listener_takes_all_three_options_and_a_private_key() {
        use std::os::unix::fs::PermissionsExt;
        assert!(network_config(&options(&[])).unwrap().is_none());
        let workspace = anet_test_support::private_temp_dir();
        let certificate = workspace.path().join("server.pem");
        let key = workspace.path().join("server.key");
        std::fs::write(&certificate, b"chain").unwrap();
        std::fs::write(&key, b"key").unwrap();
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap();
        let (certificate, key) = (certificate.to_str().unwrap(), key.to_str().unwrap());
        let all = [
            "--listen",
            "127.0.0.1:8443",
            "--tls-certificate",
            certificate,
            "--tls-key",
            key,
        ];
        let config = network_config(&options(&all)).unwrap().unwrap();
        assert_eq!(config.address.port(), 8443);
        for missing in 0..3 {
            let mut partial = all.to_vec();
            partial.drain(missing * 2..missing * 2 + 2);
            assert!(network_config(&options(&partial)).is_err(), "{partial:?}");
        }
        std::fs::set_permissions(key, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(network_config(&options(&all)).is_err());
        let not_an_address = ["--listen", "localhost:8443"];
        let arguments: Vec<String> = not_an_address.iter().map(|text| text.to_string()).collect();
        assert!(Options::parse(&arguments).is_err());
    }

    /// specs/0118, PCC-2: the client authority goes with --listen only and
    /// passes the private-file check; its content is checked when the
    /// listener opens.
    #[cfg(unix)]
    #[test]
    fn the_client_authority_needs_the_listener_and_a_private_file() {
        use std::os::unix::fs::PermissionsExt;
        let workspace = anet_test_support::private_temp_dir();
        let certificate = workspace.path().join("server.pem");
        let key = workspace.path().join("server.key");
        let authority = workspace.path().join("authority.pem");
        for (path, bytes) in [
            (&certificate, b"chain".as_slice()),
            (&key, b"key"),
            (&authority, b"authority"),
        ] {
            std::fs::write(path, bytes).unwrap();
        }
        for path in [&key, &authority] {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        let (certificate, key, authority_text) = (
            certificate.to_str().unwrap(),
            key.to_str().unwrap(),
            authority.to_str().unwrap(),
        );
        let all = [
            "--listen",
            "127.0.0.1:8443",
            "--tls-certificate",
            certificate,
            "--tls-key",
            key,
            "--tls-client-authority",
            authority_text,
        ];
        let config = network_config(&options(&all)).unwrap().unwrap();
        assert_eq!(
            config.client_authority.as_deref(),
            Some(b"authority".as_slice())
        );
        // specs/0119: the service is told where the pair came from and
        // checks there every 60 seconds; the client authority is not watched.
        let reload_from = config.reload_from.unwrap();
        assert_eq!(reload_from.certificate_chain, Path::new(certificate));
        assert_eq!(reload_from.key, Path::new(key));
        assert_eq!(reload_from.check_every, std::time::Duration::from_secs(60));

        let without_listener =
            network_config(&options(&["--tls-client-authority", authority_text])).err();
        assert!(
            matches!(&without_listener, Some(CliError::Usage(message)) if message.contains("with --listen only")),
            "{without_listener:?}"
        );
        std::fs::set_permissions(&authority, std::fs::Permissions::from_mode(0o644)).unwrap();
        let readable = network_config(&options(&all)).err();
        assert!(
            matches!(&readable, Some(CliError::Failed(message)) if message.contains("readable by it alone")),
            "{readable:?}"
        );
    }

    #[test]
    fn vendor_keys_name_their_roles() {
        let (path, roles) =
            parse_vendor_keys("/etc/anet/vendor.json=detector-*,explanation").unwrap();
        assert_eq!(path, PathBuf::from("/etc/anet/vendor.json"));
        assert_eq!(roles.to_string(), "explanation,detector-*");
        let (path, roles) = parse_vendor_keys("/a=b/keys.json=*").unwrap();
        assert_eq!(path, PathBuf::from("/a=b/keys.json"));
        assert_eq!(roles.to_string(), "*");
        for refused in [
            "/etc/anet/vendor.json",
            "/etc/anet/vendor.json=",
            "=detector-*",
            "k.json=Detector",
        ] {
            assert!(parse_vendor_keys(refused).is_err(), "{refused}");
        }
    }
}
