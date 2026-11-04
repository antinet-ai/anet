//! The access store's administration tool (specs/0014): creates the store
//! with its first SecurityAdmin, and manages principals, roles, passwords,
//! program keys and site policies for installers and for sites without
//! the vendor's screens. Every command logs in as a SecurityAdmin whose
//! password is read from the terminal, and runs against a stopped engine,
//! since the store and the log are held exclusively while the engine runs.

mod terminal;

use anet_trust::access::PrincipalSummary;
use anet_trust::errors::{AccessError, SecurityLogError, StoreError};
use anet_trust::{
    AccessConfig, AccessControl, ProgramPurpose, Role, SecurityLog, SecurityLogConfig, Session,
    SignerPublicKeys, SiteKey,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use zeroize::Zeroizing;

const USAGE: &str = "usage:
  anet-access init <access dir> --log-dir <dir> --site-key-file <file> --admin <name>
  anet-access person add <access dir> <common options> --name <name> [--role <role>]...
  anet-access program add <access dir> <common options> --name <name> --purpose <purpose> --keys <public key file>
  anet-access principal list|enable|disable|remove|unlock <access dir> <common options> [--name <name>]
  anet-access role assign|revoke <access dir> <common options> --name <name> --role <role>
  anet-access password set <access dir> <common options> --name <name>
  anet-access keys set <access dir> <common options> --name <name> --keys <public key file>
  anet-access policy show|set <access dir> <common options> [--file <cedar file>]

common options: --log-dir <security log dir> --site-key-file <file> --as <SecurityAdmin name>

The site key file holds the site's 32-byte data key as 64 hex characters
and must be readable by the engine's account only. Passwords are read from
the terminal and never from the command line. The roles are Observer,
Operator, Engineer, Supervisor, ConfigureAdmin and SecurityAdmin; the
program purposes are product, training and audit.";

#[derive(Debug, thiserror::Error)]
enum CliError {
    #[error("{0}\n\n{USAGE}")]
    Usage(String),
    #[error(transparent)]
    Access(#[from] AccessError),
    #[error(transparent)]
    SecurityLog(#[from] SecurityLogError),
    #[error(transparent)]
    Key(#[from] anet_trust::errors::KeyError),
    #[error("The site key file {path} is not protected: {source}")]
    SiteKeyFileUnprotected {
        path: PathBuf,
        #[source]
        source: StoreError,
    },
    #[error("The site key file {0} must hold exactly 32 bytes as 64 hex characters")]
    SiteKeyFileMalformed(PathBuf),
    #[error("The two passwords typed do not match")]
    PasswordsDiffer,
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("anet-access: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: &[String]) -> Result<(), CliError> {
    match arguments {
        [command, directory, options @ ..] if command == "init" => {
            init(Path::new(directory), options)
        }
        [group, command, directory, options @ ..] => {
            let options = Options::parse(options)?;
            let store = OpenStore::open(Path::new(directory), &options)?;
            match (group.as_str(), command.as_str()) {
                ("person", "add") => store.add_person(&options),
                ("program", "add") => store.add_program(&options),
                ("principal", "list") => store.list_principals(),
                ("principal", "enable") => store.set_enabled(&options, true),
                ("principal", "disable") => store.set_enabled(&options, false),
                ("principal", "remove") => store.remove_principal(&options),
                ("principal", "unlock") => store.unlock(&options),
                ("role", "assign") => store.change_role(&options, true),
                ("role", "revoke") => store.change_role(&options, false),
                ("password", "set") => store.set_password(&options),
                ("keys", "set") => store.set_keys(&options),
                ("policy", "show") => store.show_policies(),
                ("policy", "set") => store.set_policies(&options),
                _ => Err(CliError::Usage(format!(
                    "unknown command {group} {command}"
                ))),
            }
        }
        _ => Err(CliError::Usage(
            "unknown command or wrong arguments".to_string(),
        )),
    }
}

fn init(directory: &Path, options: &[String]) -> Result<(), CliError> {
    let options = Options::parse(options)?;
    let admin = options.required(&options.admin, "--admin")?;
    let log = SecurityLog::open(SecurityLogConfig::new(
        options.required_path(&options.log_dir, "--log-dir")?,
    ))?;
    let site_key =
        read_site_key(options.required_path(&options.site_key_file, "--site-key-file")?)?;
    let password = terminal::read_new_password("Password for the first SecurityAdmin")?;
    let control = AccessControl::create(
        AccessConfig::new(directory, site_key, log),
        admin,
        &password,
    )?;
    eprintln!(
        "anet-access: created the access store at {} with SecurityAdmin {admin:?}",
        control.directory().display()
    );
    Ok(())
}

fn read_site_key(path: &Path) -> Result<SiteKey, CliError> {
    anet_trust::store::ensure_private_path(path).map_err(|source| {
        CliError::SiteKeyFileUnprotected {
            path: path.to_path_buf(),
            source,
        }
    })?;
    let text = Zeroizing::new(fs::read_to_string(path).map_err(io_error("read", path))?);
    let mut bytes = Zeroizing::new([0u8; anet_trust::keys::SITE_KEY_BYTES]);
    anet_trust::digest::decode_hex(text.trim(), bytes.as_mut())
        .ok_or_else(|| CliError::SiteKeyFileMalformed(path.to_path_buf()))?;
    Ok(SiteKey::from_bytes(*bytes))
}

/// An opened store with the administrator logged in.
struct OpenStore {
    control: Arc<AccessControl>,
    admin: Session,
}

impl OpenStore {
    fn open(directory: &Path, options: &Options) -> Result<Self, CliError> {
        let admin_name = options.required(&options.admin, "--as")?;
        let log = SecurityLog::open(SecurityLogConfig::new(
            options.required_path(&options.log_dir, "--log-dir")?,
        ))?;
        let site_key =
            read_site_key(options.required_path(&options.site_key_file, "--site-key-file")?)?;
        let control = AccessControl::open(AccessConfig::new(directory, site_key, log))?;
        let password = terminal::read_password(&format!("Password of {admin_name}"))?;
        let admin = control.login_person(admin_name, &password)?;
        Ok(Self { control, admin })
    }

    fn add_person(&self, options: &Options) -> Result<(), CliError> {
        let name = options.required(&options.name, "--name")?;
        let password = terminal::read_new_password(&format!("Password for {name}"))?;
        self.control.create_person(&self.admin, name, &password)?;
        for role in &options.roles {
            self.control.assign_role(&self.admin, name, *role)?;
        }
        eprintln!("anet-access: created person {name:?}");
        Ok(())
    }

    fn add_program(&self, options: &Options) -> Result<(), CliError> {
        let name = options.required(&options.name, "--name")?;
        let purpose = options
            .purpose
            .ok_or_else(|| CliError::Usage("--purpose is required".to_string()))?;
        let keys = read_public_keys(options.required_path(&options.keys, "--keys")?)?;
        self.control
            .create_program(&self.admin, name, purpose, &keys)?;
        eprintln!("anet-access: created program {name:?} for {purpose}");
        Ok(())
    }

    fn list_principals(&self) -> Result<(), CliError> {
        for principal in self.control.principals(&self.admin)? {
            println!("{}", describe(&principal));
        }
        Ok(())
    }

    fn set_enabled(&self, options: &Options, enabled: bool) -> Result<(), CliError> {
        let name = options.required(&options.name, "--name")?;
        self.control.set_enabled(&self.admin, name, enabled)?;
        eprintln!(
            "anet-access: {} {name:?}",
            if enabled { "enabled" } else { "disabled" }
        );
        Ok(())
    }

    fn remove_principal(&self, options: &Options) -> Result<(), CliError> {
        let name = options.required(&options.name, "--name")?;
        self.control.remove_principal(&self.admin, name)?;
        eprintln!("anet-access: removed {name:?}");
        Ok(())
    }

    fn unlock(&self, options: &Options) -> Result<(), CliError> {
        let name = options.required(&options.name, "--name")?;
        self.control.unlock(&self.admin, name)?;
        eprintln!("anet-access: unlocked {name:?}");
        Ok(())
    }

    fn change_role(&self, options: &Options, assign: bool) -> Result<(), CliError> {
        let name = options.required(&options.name, "--name")?;
        let [role] = options.roles.as_slice() else {
            return Err(CliError::Usage(
                "exactly one --role is required".to_string(),
            ));
        };
        if assign {
            self.control.assign_role(&self.admin, name, *role)?;
            eprintln!("anet-access: assigned {role} to {name:?}");
        } else {
            self.control.revoke_role(&self.admin, name, *role)?;
            eprintln!("anet-access: revoked {role} from {name:?}");
        }
        Ok(())
    }

    fn set_password(&self, options: &Options) -> Result<(), CliError> {
        let name = options.required(&options.name, "--name")?;
        let password = terminal::read_new_password(&format!("New password for {name}"))?;
        self.control.set_password(&self.admin, name, &password)?;
        eprintln!("anet-access: set the password of {name:?}");
        Ok(())
    }

    fn set_keys(&self, options: &Options) -> Result<(), CliError> {
        let name = options.required(&options.name, "--name")?;
        let keys = read_public_keys(options.required_path(&options.keys, "--keys")?)?;
        self.control
            .register_program_keys(&self.admin, name, &keys)?;
        eprintln!("anet-access: registered new keys for {name:?}");
        Ok(())
    }

    fn show_policies(&self) -> Result<(), CliError> {
        print!("{}", self.control.site_policies(&self.admin)?);
        Ok(())
    }

    fn set_policies(&self, options: &Options) -> Result<(), CliError> {
        let path = options.required_path(&options.file, "--file")?;
        let text = fs::read_to_string(path).map_err(io_error("read", path))?;
        self.control.set_site_policies(&self.admin, &text)?;
        eprintln!("anet-access: set the site policies from {}", path.display());
        Ok(())
    }
}

fn describe(principal: &PrincipalSummary) -> String {
    let roles: Vec<&str> = principal.roles.iter().map(|role| role.name()).collect();
    let mut line = format!("{} ({})", principal.name, principal.kind);
    if let Some(purpose) = principal.purpose {
        line.push_str(&format!(" purpose {purpose}"));
    }
    if !roles.is_empty() {
        line.push_str(&format!(" roles {}", roles.join(",")));
    }
    if !principal.enabled {
        line.push_str(" disabled");
    }
    if let Some(until) = principal.locked_until {
        line.push_str(&format!(" locked until {}", until.to_rfc3339()));
    }
    line
}

fn read_public_keys(path: &Path) -> Result<SignerPublicKeys, CliError> {
    let bytes = fs::read(path).map_err(io_error("read", path))?;
    Ok(SignerPublicKeys::from_json(&bytes)?)
}

#[derive(Default)]
struct Options {
    log_dir: Option<PathBuf>,
    site_key_file: Option<PathBuf>,
    admin: Option<String>,
    name: Option<String>,
    roles: Vec<Role>,
    purpose: Option<ProgramPurpose>,
    keys: Option<PathBuf>,
    file: Option<PathBuf>,
}

impl Options {
    fn parse(options: &[String]) -> Result<Self, CliError> {
        let mut parsed = Self::default();
        let mut pairs = options.chunks(2);
        for pair in &mut pairs {
            let [flag, value] = pair else {
                return Err(CliError::Usage(format!("{} needs a value", pair[0])));
            };
            let duplicate = || CliError::Usage(format!("{flag} is given twice"));
            match flag.as_str() {
                "--log-dir" => set_once(&mut parsed.log_dir, PathBuf::from(value), duplicate)?,
                "--site-key-file" => {
                    set_once(&mut parsed.site_key_file, PathBuf::from(value), duplicate)?
                }
                "--admin" | "--as" => set_once(&mut parsed.admin, value.clone(), duplicate)?,
                "--name" => set_once(&mut parsed.name, value.clone(), duplicate)?,
                "--role" => parsed.roles.push(Role::parse(value)?),
                "--purpose" => set_once(
                    &mut parsed.purpose,
                    ProgramPurpose::parse(value)?,
                    duplicate,
                )?,
                "--keys" => set_once(&mut parsed.keys, PathBuf::from(value), duplicate)?,
                "--file" => set_once(&mut parsed.file, PathBuf::from(value), duplicate)?,
                unknown => return Err(CliError::Usage(format!("unknown option {unknown}"))),
            }
        }
        Ok(parsed)
    }

    fn required<'a>(&self, value: &'a Option<String>, flag: &str) -> Result<&'a str, CliError> {
        value
            .as_deref()
            .ok_or_else(|| CliError::Usage(format!("{flag} is required")))
    }

    fn required_path<'a>(
        &self,
        value: &'a Option<PathBuf>,
        flag: &str,
    ) -> Result<&'a Path, CliError> {
        value
            .as_deref()
            .ok_or_else(|| CliError::Usage(format!("{flag} is required")))
    }
}

fn set_once<T>(
    slot: &mut Option<T>,
    value: T,
    duplicate: impl FnOnce() -> CliError,
) -> Result<(), CliError> {
    if slot.is_some() {
        return Err(duplicate());
    }
    *slot = Some(value);
    Ok(())
}

fn io_error(action: &'static str, path: &Path) -> impl FnOnce(std::io::Error) -> CliError {
    let path = path.to_path_buf();
    move |source| CliError::Io {
        action,
        path,
        source,
    }
}

impl From<terminal::TerminalError> for CliError {
    fn from(error: terminal::TerminalError) -> Self {
        match error {
            terminal::TerminalError::Io { action, source } => CliError::Io {
                action,
                path: PathBuf::from("the terminal"),
                source,
            },
            terminal::TerminalError::PasswordsDiffer => CliError::PasswordsDiffer,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(words: &[&str]) -> Vec<String> {
        words.iter().map(|word| word.to_string()).collect()
    }

    #[test]
    fn unknown_commands_and_bad_options_are_usage_errors() {
        assert!(matches!(
            run(&strings(&["frobnicate"])),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            run(&strings(&["person", "forget", "dir", "--log-dir", "x"])),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            Options::parse(&strings(&["--name", "a", "--name", "b"])),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            Options::parse(&strings(&["--name"])),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            Options::parse(&strings(&["--role", "Janitor"])),
            Err(CliError::Access(AccessError::UnknownRole(_)))
        ));
        assert!(matches!(
            Options::parse(&strings(&["--purpose", "fun"])),
            Err(CliError::Access(AccessError::UnknownPurpose(_)))
        ));
        let parsed = Options::parse(&strings(&[
            "--log-dir",
            "log",
            "--site-key-file",
            "key",
            "--as",
            "root-admin",
            "--name",
            "jane",
            "--role",
            "Operator",
            "--role",
            "Observer",
        ]))
        .unwrap();
        assert_eq!(parsed.admin.as_deref(), Some("root-admin"));
        assert_eq!(parsed.roles, [Role::Operator, Role::Observer]);
    }

    /// The site key file must be private and hold 64 hex characters.
    #[cfg(unix)]
    #[test]
    fn site_key_file_is_checked() {
        use std::os::unix::fs::PermissionsExt;
        let workspace = tempfile::tempdir().unwrap();
        let path = workspace.path().join("site.key");
        fs::write(&path, "0".repeat(64)).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(matches!(
            read_site_key(&path),
            Err(CliError::SiteKeyFileUnprotected { .. })
        ));
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        assert!(read_site_key(&path).is_ok());
        fs::write(&path, "not hex at all").unwrap();
        assert!(matches!(
            read_site_key(&path),
            Err(CliError::SiteKeyFileMalformed(_))
        ));
    }
}
