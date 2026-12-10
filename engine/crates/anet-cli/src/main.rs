//! `anet`: the command line of the local service (specs/0015, SRV-21).
//! `serve` runs the service in this process; every other command is a
//! client of the socket or pipe, so the service's rules apply to the
//! person at the keyboard exactly as to a program.

mod home;
mod release;
#[cfg(any(target_os = "linux", windows))]
mod service;
mod setup;
mod vision_listeners;

use anet_access::terminal;
use anet_client::{AnetError, ChatRequest, Client, ConnectOptions, Message};
use anet_serve::vision::VisionConfig;
use anet_serve::{NetworkConfig, ServeConfig, Service, TaskRegistration, WorkerConfig};
use anet_trust::{BundleKind, RolePatterns, SignerPublicKeys, TrustAnchor};
use home::SiteHome;
use std::io::{BufRead, Write};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "usage:
  anet setup [--home <dir>] [--admin <name>]
  anet service install [--admin <name>] [--memory-mib <n>] [--threads <n>]
              [--with-host-helper [--host-network nmcli|netplan --host-interface <name>...]
               [--host-time] [--host-reboot] [--host-output <pin>...]]
  anet service uninstall
  anet update <release folder>
  anet update rollback
  anet version
  anet serve [--home <dir> | --store <dir> --access <dir> --log-dir <dir> --site-key-file <file> [--records <dir>]]
             [--vendor-keys <public key file>=<roles>]... [--socket <path>] [--socket-group <group>]
             [--memory-mib <n>] [--threads <n>] [--worker <anet-worker file> [--worker-cgroup <dir>]]
             [--vision <anet-vision file> --vision-data <dir> --vision-install <dir>
              --vision-memory <bytes> --vision-cpus <cores> --vision-cgroup <dir>
              --vision-chip <bm1688|cv186x|rk3576|rv1126b|x86> [--host-helper <socket>]]
             [--listen <ip:port> --tls-certificate <pem chain> --tls-key <pem key> [--tls-client-authority <pem>] [--console <dir>]]
             [--typed-runner <anet-typed file>] [--npu-card-worker <anet-npu-card file> --npu-card-cgroup <dir>]
             [--lm-worker <anet-lm-worker file> --lm-cgroup <dir>]
             [--npu-lm-worker <anet-npu-lm-worker file> --npu-lm-cgroup <dir>]
             [--board-port <serial port>]
  anet run <model> [prompt] [--as <person>] [--system <text>] [--max-tokens <n>] [--think] [--socket <path>]
  anet board key <file> [--as <person>] [--socket <path>]
  anet list [--as <person>] [--socket <path>]
  anet status [--as <person>] [--socket <path>]
  anet import <model file> --name <name> --version <n> [--role explanation|embedding|micro-chat] [--projector <mmproj gguf>]
             [--drafter <draft gguf>] [--as <person>] [--socket <path>]
  anet import <model.tflite|model.micro-trees> --for-board --ports <ports.json> --role <task> --name <name> --version <n>
             [--as <person>] [--socket <path>]
  anet import <signed bundle directory> [--as <person>] [--socket <path>]
  anet vision import <signed vision bundle directory> [--as <person>] [--socket <path>]
  anet vision models [activate <bundle digest>...] [--as <person>] [--socket <path>]
  anet vision egress [set <kind>...|interface <name>|interface none] [--as <person>] [--socket <path>]
  anet vision listeners [gb28181 <sip ip:port> <media ip:port>|gb28181 off|responder <interface>|responder off] [--as <person>] [--socket <path>]
  anet typed import <model directory> --name <name> --version <n> [--description <text>]
             [--as <person>] [--socket <path>]
  anet typed list|load <name>|unload <name> [--as <person>] [--socket <path>]

`service install`, run as root (Administrator on Windows) from an unpacked
signed release, installs that release, creates the account anet, sets up the
site in /var/lib/anet (%ProgramData%\\anet) and starts the capped service;
`service uninstall` removes the service and keeps the site. `update` installs
a newer signed release and returns to the old one if the new one does not
start; `update rollback` goes back one release. `--socket-group` lets the
members of one group open the socket (Unix).
`setup` creates a site in its home folder: the security log, the site key,
the access store with its first SecurityAdmin (the password is typed twice),
the site signing key, the model store and the decision records. It prints the
initial keys of the security log and of the decision records once, for the
site's auditor. The home is --home, else $ANET_HOME, else .anet in this
account's home folder. `serve` without folder options serves the site in the
home, decision records included; with them, it takes the four required ones.
`--worker` runs the language models in a worker process started from that
executable, and `--worker-cgroup` caps it under a cgroup directory the site
delegated to the engine's account (Linux).
`--vision` runs the vision tier's worker (Linux) from the installed engine,
with its data directory, its install directory, a memory cap in bytes, a CPU
cap in cores, the delegated cgroup directory it is capped under and the chip
it is built for; all seven are required together.
`--typed-runner` runs each loaded typed-decision model in a runner process
started from that executable. `--npu-card-worker` runs each task model compiled
for an NPU card (Linux) in a card worker started from that executable, capped
under a group of its own in the delegated cgroup directory `--npu-card-cgroup`;
the task's settings name the device `npu-card`. `--lm-worker` runs each language
model whose bundle holds OpenVINO IR (Linux) in a worker started from that
executable, on the site's `serve.device` (cpu, gpu, or npu for a model whose
bundle holds an NPU blob), capped under a group of its own in `--lm-cgroup`.
`--npu-lm-worker` runs each language model whose bundle holds weights in the AMD
NPU format (.q4nx, Linux) in a worker started from that executable, on the NPU,
capped under a group of its own in `--npu-lm-cgroup`. `anet typed import` sends a directory holding one
.onnx graph, its weight files, tokenizer.json, decision.json and, optionally,
calibration.json; the service signs it with the site key. `anet import` given
a directory sends a bundle already signed by a key the site trusts, such as a
model from the release page, as it is.
`--vendor-keys` trusts a vendor's public key for the roles after `=`: role
names, prefixes such as `vision-*`, or `*` for every role, comma-separated.
`--records` names the decision records stream when the folders are given one
by one; without it the service serves chat, tools and embeddings but no
decision loop. `--think`
lets a model that supports it think before answering; by default the chat
template is asked not to. The socket defaults to $ANET_SOCKET, then /var/run/anet/anet.sock (Unix) or
\\\\.\\pipe\\anet (Windows). Without --as, a command runs as the program the
service has bound this account to; with --as, the person's password is read
from the terminal and the session lasts for the command.";

/// The engine's memory budget when none is given (specs/0004).
const DEFAULT_MEMORY_MIB: u64 = 2048;
/// A vendor public key file holds two public keys in JSON; anything far
/// larger is not one.
const MAX_VENDOR_KEY_FILE_BYTES: u64 = 64 << 10;

#[derive(Debug, thiserror::Error)]
enum CliError {
    #[error("{0}\n\n{USAGE}")]
    Usage(String),
    #[error(transparent)]
    Client(#[from] AnetError),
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
    Home(#[from] home::HomeError),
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

fn main() -> ExitCode {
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
        Err(error) => {
            eprintln!("anet: {error}");
            ExitCode::FAILURE
        }
    }
}

async fn run(arguments: &[String]) -> Result<(), CliError> {
    match arguments.split_first() {
        Some((command, rest)) if command == "setup" => setup::setup(rest),
        Some((command, rest)) if command == "service" => service_command(rest).await,
        Some((command, rest)) if command == "update" => update_command(rest).await,
        Some((command, rest)) if command == "version" && rest.is_empty() => version(),
        Some((command, rest)) if command == "serve" => serve(rest).await,
        Some((command, rest)) if command == "run" => chat(rest).await,
        Some((command, rest)) if command == "list" => list(rest).await,
        Some((command, rest)) if command == "status" => status(rest).await,
        Some((command, rest)) if command == "board" => board(rest).await,
        Some((command, rest)) if command == "import" => import(rest).await,
        Some((command, rest)) if command == "vision" => vision(rest).await,
        Some((command, rest)) if command == "typed" => typed(rest).await,
        Some((command, _)) => Err(CliError::Usage(format!("unknown command {command}"))),
        None => Err(CliError::Usage("a command is required".to_string())),
    }
}

/// The options every command shares, with the positional arguments left
/// over in order.
#[derive(Default)]
struct Options {
    positional: Vec<String>,
    socket: Option<PathBuf>,
    person: Option<String>,
    system: Option<String>,
    max_tokens: Option<u32>,
    think: bool,
    name: Option<String>,
    version: Option<u64>,
    role: Option<String>,
    projector: Option<PathBuf>,
    /// An explanation model's block drafter (specs/0146, BDS-3).
    drafter: Option<PathBuf>,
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
    vision: Option<PathBuf>,
    vision_data: Option<PathBuf>,
    vision_install: Option<PathBuf>,
    vision_memory: Option<u64>,
    vision_cpus: Option<f64>,
    vision_cgroup: Option<PathBuf>,
    vision_chip: Option<anet_trust::VisionChip>,
    host_helper: Option<PathBuf>,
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
    socket_group: Option<String>,
    board_port: Option<String>,
    service: bool,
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
                "--version" => {
                    options.version = Some(parse_number("--version", &value("--version")?)?)
                }
                "--role" => options.role = Some(value("--role")?),
                "--projector" => options.projector = Some(PathBuf::from(value("--projector")?)),
                "--drafter" => options.drafter = Some(PathBuf::from(value("--drafter")?)),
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
                "--vision" => options.vision = Some(PathBuf::from(value("--vision")?)),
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
                "--socket-group" => options.socket_group = Some(value("--socket-group")?),
                "--board-port" => options.board_port = Some(value("--board-port")?),
                "--service" => options.service = true,
                "--vision-data" => {
                    options.vision_data = Some(PathBuf::from(value("--vision-data")?))
                }
                "--vision-install" => {
                    options.vision_install = Some(PathBuf::from(value("--vision-install")?))
                }
                "--vision-memory" => {
                    options.vision_memory =
                        Some(parse_number("--vision-memory", &value("--vision-memory")?)?)
                }
                "--vision-cpus" => {
                    options.vision_cpus =
                        Some(parse_number("--vision-cpus", &value("--vision-cpus")?)?)
                }
                "--vision-cgroup" => {
                    options.vision_cgroup = Some(PathBuf::from(value("--vision-cgroup")?))
                }
                "--host-helper" => {
                    options.host_helper = Some(PathBuf::from(value("--host-helper")?))
                }
                "--with-host-helper" => options.with_host_helper = true,
                "--host-network" => options.host_network = Some(value("--host-network")?),
                "--host-interface" => options.host_interfaces.push(value("--host-interface")?),
                "--host-time" => options.host_time = true,
                "--host-reboot" => options.host_reboot = true,
                "--host-output" => options
                    .host_outputs
                    .push(parse_number("--host-output", &value("--host-output")?)?),
                "--vision-chip" => {
                    let name = value("--vision-chip")?;
                    options.vision_chip =
                        Some(anet_trust::VisionChip::from_name(&name).ok_or_else(|| {
                            CliError::Usage(format!(
                                "--vision-chip {name:?} is not bm1688, cv186x, rk3576, rv1126b or x86"
                            ))
                        })?)
                }
                other if other.starts_with("--") => {
                    return Err(CliError::Usage(format!("unknown option {other}")));
                }
                positional => options.positional.push(positional.to_string()),
            }
        }
        Ok(options)
    }

    fn socket(&self) -> PathBuf {
        if let Some(socket) = &self.socket {
            return socket.clone();
        }
        if let Some(socket) = std::env::var_os("ANET_SOCKET") {
            return PathBuf::from(socket);
        }
        PathBuf::from(anet_client::DEFAULT_SOCKET)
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
            "--vendor-keys {value} names no roles; write <public key file>=<roles>, such as keys.json=vision-*"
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
async fn connect(options: &Options) -> Result<Client, CliError> {
    let mut client = Client::connect(&ConnectOptions {
        socket: Some(options.socket()),
        ..ConnectOptions::default()
    })
    .await?;
    if let Some(person) = &options.person {
        let password = terminal::read_password(&format!("Password of {person}"))?;
        client.login(person, password.as_str()).await?;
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
                CliError::Usage(format!(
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
                CliError::Usage(format!(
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
    if options.service {
        let memory_mib = options.memory_mib.unwrap_or(DEFAULT_MEMORY_MIB);
        let threads = match options.threads {
            Some(threads) => threads,
            None => default_threads()?.get(),
        };
        service::windows::cap_this_process(
            (memory_mib + service::MEMORY_ALLOWANCE_MIB) << 20,
            threads,
        )
        .map_err(io_error("cap", Path::new("this service's job object")))?;
    }
    let running_release = release::running_release()?;
    let vision = vision_config(&options)?;
    if let (Some(running), Some(vision)) = (&running_release, &vision) {
        release::check_vision_paths(running, &vision.executable, &vision.install_directory)?;
    }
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
    let threads = match options.threads {
        Some(threads) => NonZeroU32::new(threads)
            .ok_or_else(|| CliError::Usage("--threads must be at least 1".to_string()))?,
        None => default_threads()?,
    };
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
    let config = ServeConfig {
        listener_path: options.socket(),
        store_root: folders.store,
        access_directory: folders.access,
        security_log_directory: folders.security_log,
        records_directory: folders.records,
        site_key,
        vendor_anchors,
        memory_bytes: options.memory_mib.unwrap_or(DEFAULT_MEMORY_MIB) << 20,
        threads,
        // The product's assembly names the application tasks it serves
        // (specs/0023, VEN-1, VEN-10).
        tasks: vec![
            TaskRegistration::of::<anet_sensors::PatternTask>(),
            TaskRegistration::of::<anet_objects::DetectionTask>(),
        ],
        worker,
        vision,
        network: network_config(&options)?,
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
    let service = Service::open(config)?;
    eprintln!("anet: serving on {}", options.socket().display());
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
    CliError::Usage(format!(
        "anet service and anet update exist on Linux and Windows; on {} run `anet serve` by hand",
        std::env::consts::OS
    ))
}

#[cfg(any(target_os = "linux", windows))]
async fn service_command(arguments: &[String]) -> Result<(), CliError> {
    match arguments.split_first() {
        Some((command, rest)) if command == "install" => {
            let options = Options::parse(rest)?;
            let threads = match options.threads {
                Some(threads) => threads,
                None => default_threads()?.get(),
            };
            let budget = service::Budget {
                memory_mib: options.memory_mib.unwrap_or(DEFAULT_MEMORY_MIB),
                threads,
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
fn version() -> Result<(), CliError> {
    println!("anet {}", env!("CARGO_PKG_VERSION"));
    match release::running_release() {
        Ok(Some(running)) => println!("release {} ({})", running.number, running.digest),
        Ok(None) | Err(release::ReleaseError::DevelopmentBuild) => println!("release development"),
        Err(error) => return Err(error.into()),
    }
    match release::release_key_ids()? {
        Some((ed25519, ml_dsa_65)) => println!("release key {ed25519} {ml_dsa_65}"),
        None => println!("release key none (development build)"),
    }
    Ok(())
}

fn vision_config(options: &Options) -> Result<Option<VisionConfig>, CliError> {
    let Some(executable) = &options.vision else {
        let named = [
            ("--vision-data", options.vision_data.is_some()),
            ("--vision-install", options.vision_install.is_some()),
            ("--vision-memory", options.vision_memory.is_some()),
            ("--vision-cpus", options.vision_cpus.is_some()),
            ("--vision-cgroup", options.vision_cgroup.is_some()),
            ("--vision-chip", options.vision_chip.is_some()),
            ("--host-helper", options.host_helper.is_some()),
        ];
        if let Some((flag, _)) = named.iter().find(|(_, given)| *given) {
            return Err(CliError::Usage(format!("{flag} needs --vision")));
        }
        return Ok(None);
    };
    Ok(Some(VisionConfig {
        executable: executable.clone(),
        data_directory: options
            .required(&options.vision_data, "--vision-data")?
            .clone(),
        install_directory: options
            .required(&options.vision_install, "--vision-install")?
            .clone(),
        memory_bytes: *options.required(&options.vision_memory, "--vision-memory")?,
        cpu_cores: *options.required(&options.vision_cpus, "--vision-cpus")?,
        cgroup_directory: options
            .required(&options.vision_cgroup, "--vision-cgroup")?
            .clone(),
        chip: *options.required(&options.vision_chip, "--vision-chip")?,
        host_helper: options.host_helper.clone(),
    }))
}

/// One thread fewer than the cores, never fewer than one, as the engine's
/// own tests choose (specs/0004).
fn default_threads() -> Result<NonZeroU32, CliError> {
    let cores = std::thread::available_parallelism().map_err(|source| CliError::Io {
        action: "read the core count of",
        path: PathBuf::from("this machine"),
        source,
    })?;
    let threads = u32::try_from(cores.get().saturating_sub(1).max(1)).unwrap_or(1);
    Ok(NonZeroU32::new(threads).unwrap_or(NonZeroU32::MIN))
}

async fn list(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let mut client = connect(&options).await?;
    let body = client.request_json("GET", "/v1/models", None).await?;
    let empty = Vec::new();
    let models = body["data"].as_array().unwrap_or(&empty);
    if models.is_empty() {
        println!("no models; import one with `anet import <file> --name <name> --version 1`");
    }
    for model in models {
        println!(
            "{:<32} v{:<4} {:<10} {:>8} MB  {:>8} MB reserved  {}",
            model["id"].as_str().unwrap_or("?"),
            model["version"],
            model["owned_by"].as_str().unwrap_or("?"),
            model["bytes"].as_u64().unwrap_or(0) / 1_000_000,
            model["estimated_bytes"].as_u64().unwrap_or(0) / 1_000_000,
            if model["loaded"] == true {
                "loaded"
            } else {
                ""
            }
        );
    }
    Ok(())
}

async fn status(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let mut client = connect(&options).await?;
    let body = client.request_json("GET", "/v1/status", None).await?;
    println!("uptime: {} s", body["uptime_seconds"]);
    println!(
        "budget: {} MB reserved of {} MB, {} threads",
        body["reserved_bytes"].as_u64().unwrap_or(0) >> 20,
        body["budget_bytes"].as_u64().unwrap_or(0) >> 20,
        body["threads"]
    );
    println!("waiting requests: {}", body["waiting"]);
    let empty = Vec::new();
    for model in body["loaded"].as_array().unwrap_or(&empty) {
        println!(
            "loaded: {} ({} in flight, idle {} s)",
            model["name"].as_str().unwrap_or("?"),
            model["in_flight"],
            model["idle_seconds"]
        );
    }
    Ok(())
}

/// `anet board key <file>` (specs/0073, DGW-2): writes the site's 32-byte device key, which the
/// board firmware is built with (`micro/scripts/run-esp32s3-suite --chat <file>`).
async fn board(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let [command, file] = options.positional.as_slice() else {
        return Err(CliError::Usage("usage: anet board key <file>".to_string()));
    };
    if command != "key" {
        return Err(CliError::Usage(format!(
            "unknown board command {command}; usage: anet board key <file>"
        )));
    }
    let mut client = connect(&options).await?;
    let body = client.request_json("GET", "/v1/board/key", None).await?;
    let hex = body["device_key"]
        .as_str()
        .ok_or_else(|| AnetError::Answer(format!("the answer names no device key: {body}")))?;
    let key = (0..hex.len())
        .step_by(2)
        .map(|at| {
            hex.get(at..at + 2)
                .and_then(|pair| u8::from_str_radix(pair, 16).ok())
        })
        .collect::<Option<Vec<u8>>>()
        .filter(|key| key.len() == 32)
        .ok_or_else(|| {
            AnetError::Answer(format!("the device key {hex:?} is not 32 bytes of hex"))
        })?;
    std::fs::write(file, &key).map_err(|source| CliError::Io {
        action: "write",
        path: PathBuf::from(file),
        source,
    })?;
    println!("wrote the site's device key to {file}");
    Ok(())
}

async fn vision(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let positional: Vec<&str> = options.positional.iter().map(String::as_str).collect();
    match positional.as_slice() {
        ["import", directory] => vision_import(&options, Path::new(directory)).await,
        ["models"] => vision_models(&options, None).await,
        ["models", "activate", digests @ ..] => vision_models(&options, Some(digests)).await,
        ["egress"] => vision_egress(&options, EgressChange::None).await,
        ["egress", "set", kinds @ ..] => vision_egress(&options, EgressChange::Kinds(kinds)).await,
        ["egress", "interface", "none"] => {
            vision_egress(&options, EgressChange::Interface(None)).await
        }
        ["egress", "interface", name] => {
            vision_egress(&options, EgressChange::Interface(Some(name))).await
        }
        ["listeners", words @ ..] => match vision_listeners::ListenersChange::parse(words) {
            Some(change) => vision_listeners::vision_listeners(&options, change).await,
            None => Err(CliError::Usage(
                "anet vision listeners takes nothing, `gb28181 <sip ip:port> <media ip:port>`, `gb28181 off`, `responder <interface>` or `responder off`"
                    .to_string(),
            )),
        },
        _ => Err(CliError::Usage(
            "anet vision takes `import <bundle directory>`, `models`, `models activate <digest>...`, `egress`, `egress set <kind>...`, `egress interface <name>|none` or `listeners ...`"
                .to_string(),
        )),
    }
}

async fn vision_import(options: &Options, directory: &Path) -> Result<(), CliError> {
    send_signed_bundle(options, directory, "/v1/vision/bundles").await
}

/// Sends a signed bundle as the service reads it: the envelope, then each
/// file in the order its manifest lists them (specs/0032 VMT-5, specs/0086
/// PSM-7).
async fn send_signed_bundle(
    options: &Options,
    directory: &Path,
    route: &str,
) -> Result<(), CliError> {
    let envelope_path = directory.join(anet_trust::ENVELOPE_FILE_NAME);
    let envelope = std::fs::read(&envelope_path).map_err(io_error("read", &envelope_path))?;
    let manifest = anet_trust::envelope::unverified_manifest(&envelope).map_err(|error| {
        CliError::Usage(format!(
            "{} is not a bundle envelope: {error}",
            envelope_path.display()
        ))
    })?;
    let mut body = envelope.clone();
    for file in &manifest.files {
        let path = directory.join(&file.name);
        let bytes = std::fs::read(&path).map_err(io_error("read", &path))?;
        if bytes.len() as u64 != file.size {
            return Err(CliError::Usage(format!(
                "{} holds {} bytes; its manifest lists {}",
                path.display(),
                bytes.len(),
                file.size
            )));
        }
        body.extend_from_slice(&bytes);
    }
    let mut client = connect(options).await?;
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
    println!(
        "{} {} v{} from {} {outcome}",
        answer["digest"].as_str().unwrap_or("?"),
        answer["role"].as_str().unwrap_or("?"),
        answer["version"],
        answer["signer"].as_str().unwrap_or("?"),
    );
    Ok(())
}

async fn vision_models(options: &Options, activate: Option<&[&str]>) -> Result<(), CliError> {
    let mut client = connect(options).await?;
    let mut listed = client
        .request_json("GET", "/v1/vision/models", None)
        .await?;
    if let Some(digests) = activate {
        let current = listed["active"].clone();
        let changed = client
            .request_json(
                "PUT",
                "/v1/vision/models",
                Some(&serde_json::json!({ "current": current, "active": digests })),
            )
            .await?;
        listed = changed;
    }
    println!(
        "vision worker ({}): {}",
        listed["chip"].as_str().unwrap_or("?"),
        listed["worker"].as_str().unwrap_or("?")
    );
    let empty = Vec::new();
    for model in listed["models"].as_array().unwrap_or(&empty) {
        println!(
            "{} {} v{:<4} {:<12} {}",
            if model["active"] == true { "*" } else { " " },
            model["digest"].as_str().unwrap_or("?"),
            model["version"],
            model["signer"].as_str().unwrap_or("?"),
            model["role"].as_str().unwrap_or("?"),
        );
        for line in model["change_report"].as_str().unwrap_or_default().lines() {
            println!("      {line}");
        }
    }
    Ok(())
}

enum EgressChange<'a> {
    None,
    Kinds(&'a [&'a str]),
    Interface(Option<&'a str>),
}

/// Reads or changes the outbound connections the vision worker may open
/// (specs/0033, VEG-2). `set` with no kinds switches every kind off.
async fn vision_egress(options: &Options, change: EgressChange<'_>) -> Result<(), CliError> {
    let mut client = connect(options).await?;
    let mut current = client
        .request_json("GET", "/v1/vision/egress", None)
        .await?;
    let wanted = match change {
        EgressChange::None => None,
        EgressChange::Kinds(kinds) => Some(serde_json::json!({
            "egress": kinds,
            "discovery_interface": current["discovery_interface"],
        })),
        EgressChange::Interface(name) => Some(serde_json::json!({
            "egress": current["egress"],
            "discovery_interface": name,
        })),
    };
    if let Some(wanted) = wanted {
        let changed = client
            .request_json("PUT", "/v1/vision/egress", Some(&wanted))
            .await?;
        current = changed;
    }
    let empty = Vec::new();
    let kinds: Vec<&str> = current["egress"]
        .as_array()
        .unwrap_or(&empty)
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect();
    println!(
        "outbound connections switched on: {}",
        if kinds.is_empty() {
            "none (cameras only)".to_string()
        } else {
            kinds.join(", ")
        }
    );
    println!(
        "discovery interface: {}",
        current["discovery_interface"].as_str().unwrap_or("none")
    );
    Ok(())
}

async fn import(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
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
        return send_signed_bundle(&options, Path::new(file), "/v1/bundles").await;
    }
    let name = options.required(&options.name, "--name")?;
    let version = *options.required(&options.version, "--version")?;
    if options.for_board != options.ports.is_some() {
        return Err(CliError::Usage(
            "a board model is imported with both --for-board and --ports <ports.json>".to_string(),
        ));
    }
    let drafter = import_drafter(&options)?;
    let import = anet_client::ModelImport {
        model: PathBuf::from(file),
        name: name.clone(),
        version,
        role: options.role.clone(),
        projector: options.projector.clone(),
        drafter,
        for_board: options.for_board,
        ports: options.ports.clone(),
    };
    let mut client = connect(&options).await?;
    eprintln!(
        "anet: sending {} to be signed and imported as {name} v{version}",
        import.model.display()
    );
    let imported = client.import_model(&import).await?;
    let (Some(role), Some(digest)) = (imported["role"].as_str(), imported["digest"].as_str())
    else {
        return Err(AnetError::Answer(format!(
            "the import answer names no role or digest: {imported}"
        ))
        .into());
    };
    println!("imported {name} v{version} ({role}) as {digest}");
    Ok(())
}

async fn chat(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let model = options
        .positional
        .first()
        .cloned()
        .ok_or_else(|| CliError::Usage("the model name is required".to_string()))?;
    let one_shot = options.positional.get(1).cloned();
    let mut client = connect(&options).await?;
    let mut messages: Vec<Message> = Vec::new();
    if let Some(system) = &options.system {
        messages.push(Message::system(system.as_str()));
    }
    match one_shot {
        Some(prompt) => {
            ask(&mut client, &model, &mut messages, &prompt, &options).await?;
        }
        None => {
            eprintln!("anet: chatting with {model}; an empty line or Ctrl-D ends the chat");
            let stdin = std::io::stdin();
            loop {
                eprint!("> ");
                std::io::stderr().flush().map_err(|source| CliError::Io {
                    action: "flush",
                    path: PathBuf::from("stderr"),
                    source,
                })?;
                let mut line = String::new();
                let read = stdin
                    .lock()
                    .read_line(&mut line)
                    .map_err(|source| CliError::Io {
                        action: "read from",
                        path: PathBuf::from("stdin"),
                        source,
                    })?;
                let prompt = line.trim_end_matches(['\r', '\n']);
                if read == 0 || prompt.is_empty() {
                    break;
                }
                ask(&mut client, &model, &mut messages, prompt, &options).await?;
            }
        }
    }
    Ok(())
}

/// One turn: the user's message goes into the history, the answer streams
/// to the terminal and joins the history afterwards. A turn that fails
/// leaves the history as it was.
async fn ask(
    client: &mut Client,
    model: &str,
    messages: &mut Vec<Message>,
    prompt: &str,
    options: &Options,
) -> Result<(), CliError> {
    messages.push(Message::user(prompt));
    let mut request = ChatRequest::new(model, messages.clone());
    request.max_tokens = options.max_tokens;
    request.chat_template_kwargs = Some([("enable_thinking".to_string(), options.think)].into());
    let answer = stream_to_terminal(client, &request).await;
    println!();
    match answer {
        Ok(answer) => {
            messages.push(Message::assistant(answer));
            Ok(())
        }
        Err(error) => {
            messages.pop();
            Err(error)
        }
    }
}

/// Writes each piece of the streamed answer as it arrives and returns the
/// whole answer.
async fn stream_to_terminal(
    client: &mut Client,
    request: &ChatRequest,
) -> Result<String, CliError> {
    let mut stream = client.chat_stream(request).await?;
    let mut stdout = std::io::stdout();
    let mut answer = String::new();
    while let Some(chunk) = stream.next().await {
        for choice in chunk?.choices {
            if let Some(text) = choice.delta.content {
                // A terminal that stopped taking output must not end the
                // turn; the answer is still kept in the history.
                let _ = stdout
                    .write_all(text.as_bytes())
                    .and_then(|()| stdout.flush());
                answer.push_str(&text);
            }
        }
    }
    Ok(answer)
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
            return Err(CliError::Usage(format!(
                "{} is not a regular file; a model directory holds only its files",
                path.display()
            )));
        }
        let file_name = entry.file_name().into_string().map_err(|_| {
            CliError::Usage(format!("{} has a name that is not Unicode", path.display()))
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
        serde_json::to_vec(&header).map_err(|error| CliError::Usage(error.to_string()))?;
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
    let mut client = connect(options).await?;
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
    println!(
        "{} v{} imported as {}",
        answer["name"].as_str().unwrap_or("?"),
        answer["version"],
        answer["digest"].as_str().unwrap_or("?")
    );
    Ok(())
}

async fn typed_list(options: &Options) -> Result<(), CliError> {
    let mut client = connect(options).await?;
    let listed = client.request_json("GET", "/v1/typed/models", None).await?;
    let empty = Vec::new();
    for model in listed["data"].as_array().unwrap_or(&empty) {
        println!(
            "{} {:<32} v{:<4} {}",
            if model["loaded"] == true { "*" } else { " " },
            model["name"].as_str().unwrap_or("?"),
            model["version"],
            model["digest"].as_str().unwrap_or("?"),
        );
    }
    Ok(())
}

async fn typed_load(options: &Options, name: &str, action: &str) -> Result<(), CliError> {
    let mut client = connect(options).await?;
    client
        .request_json("POST", &format!("/v1/typed/models/{name}/{action}"), None)
        .await?;
    println!("{name}: {action} done");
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
            matches!(&readable, Some(CliError::Usage(message)) if message.contains("readable by it alone")),
            "{readable:?}"
        );
    }

    #[test]
    fn vision_flags_are_required_together() {
        assert!(vision_config(&options(&[])).unwrap().is_none());
        let all = [
            "--vision",
            "/opt/anet/vision/bin/anet-vision",
            "--vision-data",
            "/var/lib/anet/vision",
            "--vision-install",
            "/opt/anet/vision",
            "--vision-memory",
            "2147483648",
            "--vision-cpus",
            "1.5",
            "--vision-cgroup",
            "/sys/fs/cgroup/anet",
            "--vision-chip",
            "rv1126b",
        ];
        let config = vision_config(&options(&all)).unwrap().unwrap();
        assert_eq!(config.memory_bytes, 2 << 30);
        assert_eq!(config.cpu_cores, 1.5);
        assert_eq!(
            config.cgroup_directory,
            PathBuf::from("/sys/fs/cgroup/anet")
        );
        for missing in (2..all.len()).step_by(2) {
            let mut partial: Vec<&str> = all.to_vec();
            let flag = partial.remove(missing);
            partial.remove(missing);
            let error = vision_config(&options(&partial)).unwrap_err().to_string();
            assert!(error.contains(&format!("{flag} is required")), "{error}");
        }
        let error = vision_config(&options(&["--vision-cpus", "2"]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("--vision-cpus needs --vision"), "{error}");
        let arguments: Vec<String> = ["--vision-memory", "lots"]
            .iter()
            .map(|text| text.to_string())
            .collect();
        assert!(Options::parse(&arguments).is_err());
        let arguments: Vec<String> = ["--vision-chip", "rk3588"]
            .iter()
            .map(|text| text.to_string())
            .collect();
        assert!(Options::parse(&arguments).is_err());
        assert_eq!(config.chip, anet_trust::VisionChip::Rv1126b);
    }

    #[test]
    fn vendor_keys_name_their_roles() {
        let (path, roles) =
            parse_vendor_keys("/etc/anet/vendor.json=vision-*,explanation").unwrap();
        assert_eq!(path, PathBuf::from("/etc/anet/vendor.json"));
        assert_eq!(roles.to_string(), "explanation,vision-*");
        let (path, roles) = parse_vendor_keys("/a=b/keys.json=*").unwrap();
        assert_eq!(path, PathBuf::from("/a=b/keys.json"));
        assert_eq!(roles.to_string(), "*");
        for refused in [
            "/etc/anet/vendor.json",
            "/etc/anet/vendor.json=",
            "=vision-*",
            "k.json=Vision",
        ] {
            assert!(parse_vendor_keys(refused).is_err(), "{refused}");
        }
    }
}
