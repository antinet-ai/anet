//! Fixtures the engine's test suites share. Every suite that calls a
//! guarded operation (specs/0014) needs an access store with a logged-in
//! principal of the right role or purpose; this builds one once.

pub mod small_words;

use anet_trust::access::{LoginPayload, PrincipalKind};
use anet_trust::{
    AccessConfig, AccessControl, Clock, Password, ProgramPurpose, Role, SecurityLog, Session,
    SignerKeyPair, SiteKey,
};
use chrono::{DateTime, Duration, Utc};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Once, PoisonError};

pub mod projectors;

/// A temporary directory only its owner can enter, whatever the umask: the
/// store, the logs and the key files refuse a directory whose ancestor the
/// group can write to, and under a umask of 002 a plain temporary directory
/// is group-writable (specs/0134, FLR-2).
pub fn private_temp_dir() -> tempfile::TempDir {
    private_temp_dir_builder()
        .tempdir()
        .expect("Failed to create a private temporary directory")
}

/// [`private_temp_dir`] inside `parent`.
pub fn private_temp_dir_in(parent: &Path) -> tempfile::TempDir {
    private_temp_dir_builder()
        .tempdir_in(parent)
        .unwrap_or_else(|error| {
            panic!(
                "Failed to create a private temporary directory in {}: {error}",
                parent.display()
            )
        })
}

/// The builder behind [`private_temp_dir`], for a tool that names its
/// directories or handles the error itself.
pub fn private_temp_dir_builder() -> tempfile::Builder<'static, 'static> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut builder = tempfile::Builder::new();
        builder.permissions(std::fs::Permissions::from_mode(0o700));
        builder
    }
    #[cfg(not(unix))]
    {
        tempfile::Builder::new()
    }
}

pub const SECURITY_ADMIN: &str = "security-admin";
pub const SECURITY_ADMIN_PASSWORD: &str = "factory floor seven lamps";
pub const PERSON_PASSWORD: &str = "turbine hall nine lanterns";

/// A clock the tests move by hand.
pub struct TestClock(Mutex<DateTime<Utc>>);

impl TestClock {
    pub fn starting_at(time: DateTime<Utc>) -> Arc<Self> {
        Arc::new(Self(Mutex::new(time)))
    }

    pub fn advance(&self, by: Duration) {
        let mut now = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *now += by;
    }

    pub fn set(&self, time: DateTime<Utc>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = time;
    }
}

impl Clock for TestClock {
    fn now(&self) -> DateTime<Utc> {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A person per role and a program per purpose, each logged in.
pub struct AccessFixture {
    pub control: Arc<AccessControl>,
    pub clock: Arc<TestClock>,
    pub security_admin: Session,
    pub observer: Session,
    pub operator: Session,
    pub supervisor: Session,
    pub engineer: Session,
    pub configure_admin: Session,
    pub product: Session,
    pub training: Session,
    pub audit: Session,
    pub product_keys: SignerKeyPair,
    pub training_keys: SignerKeyPair,
    pub audit_keys: SignerKeyPair,
}

impl AccessFixture {
    /// Creates the store in `directory`, which must already be private,
    /// recording into `log`.
    pub fn create(directory: &Path, log: Arc<SecurityLog>, site_key: SiteKey) -> Self {
        let clock = TestClock::starting_at(Utc::now());
        let config = AccessConfig::new(directory, site_key, log).with_clock(clock.clone());
        let control = AccessControl::create(
            config,
            SECURITY_ADMIN,
            &Password::new(SECURITY_ADMIN_PASSWORD),
        )
        .expect("the access store is created");
        let security_admin = control
            .login_person(SECURITY_ADMIN, &Password::new(SECURITY_ADMIN_PASSWORD))
            .expect("the first SecurityAdmin logs in");
        let person = |name: &str, role: Role| -> Session {
            control
                .create_person(&security_admin, name, &Password::new(PERSON_PASSWORD))
                .expect("the person is created");
            control
                .assign_role(&security_admin, name, role)
                .expect("the role is assigned");
            control
                .login_person(name, &Password::new(PERSON_PASSWORD))
                .expect("the person logs in")
        };
        let observer = person("observer", Role::Observer);
        let operator = person("operator", Role::Operator);
        let supervisor = person("supervisor", Role::Supervisor);
        let engineer = person("engineer", Role::Engineer);
        let configure_admin = person("configure-admin", Role::ConfigureAdmin);
        let program = |name: &str, purpose: ProgramPurpose| -> (Session, SignerKeyPair) {
            let keys = SignerKeyPair::generate().expect("a key pair is generated");
            control
                .create_program(
                    &security_admin,
                    name,
                    purpose,
                    &keys.public_keys().expect("public keys"),
                )
                .expect("the program is created");
            let session = login_program(&control, name, &keys);
            (session, keys)
        };
        let (product, product_keys) = program("vendor-product", ProgramPurpose::Product);
        let (training, training_keys) = program("training-job", ProgramPurpose::Training);
        let (audit, audit_keys) = program("audit-tool", ProgramPurpose::Audit);
        // One role each, so a test sees what each role alone may do; the
        // first administrator starts with all of them (specs/0165, OWN-3).
        control
            .set_roles(
                &security_admin,
                SECURITY_ADMIN,
                &BTreeSet::from([Role::SecurityAdmin]),
            )
            .expect("the first administrator keeps one role");
        Self {
            control,
            clock,
            security_admin,
            observer,
            operator,
            supervisor,
            engineer,
            configure_admin,
            product,
            training,
            audit,
            product_keys,
            training_keys,
            audit_keys,
        }
    }

    pub fn sessions_by_kind(&self, kind: PrincipalKind) -> Vec<(&'static str, &Session)> {
        match kind {
            PrincipalKind::Person => vec![
                ("security-admin", &self.security_admin),
                ("observer", &self.observer),
                ("operator", &self.operator),
                ("supervisor", &self.supervisor),
                ("engineer", &self.engineer),
                ("configure-admin", &self.configure_admin),
            ],
            PrincipalKind::Program => vec![
                ("vendor-product", &self.product),
                ("training-job", &self.training),
                ("audit-tool", &self.audit),
            ],
        }
    }
}

/// A program's full login: a challenge, signed, presented.
pub fn login_program(control: &AccessControl, name: &str, keys: &SignerKeyPair) -> Session {
    let challenge = control.challenge().expect("a challenge is issued");
    let envelope = LoginPayload::new(challenge, name)
        .sign(keys)
        .expect("the login payload is signed");
    control
        .login_program(name, &envelope)
        .expect("the program logs in")
}

/// A directory only the test account can read, as the engine requires.
pub fn private_directory(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(path)
            .expect("the private directory is created");
    }
    #[cfg(windows)]
    {
        let account = anet_trust::windows_security::current_account_sid()
            .expect("the account running the tests is known");
        anet_trust::windows_security::create_store_root(path, &account)
            .expect("the private directory is created");
    }
}

/// A site prepared for the local service (specs/0015): the test model
/// signed by a throwaway vendor key and imported as `test-model`, the
/// current account bound to the product program, a site signing key, and
/// whatever `configure` adds, then released so the service can open the
/// directories. Needs `TEST_MODEL`.
pub struct SignedModelSite {
    pub workspace: TempWorkspace,
    pub store_root: std::path::PathBuf,
    pub access_directory: std::path::PathBuf,
    pub log_directory: std::path::PathBuf,
    pub socket_path: std::path::PathBuf,
    pub model_path: std::path::PathBuf,
    pub vendor_keys: SignerKeyPair,
    /// The product program's keys, so the site can be reopened and the
    /// program logged in again after the fixture is released.
    pub product_keys: SignerKeyPair,
    /// The imported test model's bundle digest.
    pub digest: anet_trust::Sha256Digest,
}

/// A site reopened the way a product or the service opens it.
pub struct OpenedSite {
    pub log: Arc<SecurityLog>,
    pub access: Arc<AccessControl>,
    pub store: anet_trust::ModelStore,
    pub product: Session,
}

pub const TEST_MODEL_VARIABLE: &str = "TEST_MODEL";
pub const SIGNED_MODEL_NAME: &str = "test-model";

impl SignedModelSite {
    pub fn site_key() -> SiteKey {
        SiteKey::from_bytes([11u8; 32])
    }

    pub fn prepare(configure: impl FnOnce(&AccessFixture)) -> Self {
        use anet_trust::sign::{BundleSpec, sign_bundle_directory};
        use anet_trust::{
            Binding, BundleKind, ModelRole, ModelStore, SecurityLogConfig, TrustAnchor,
            TrustAnchors,
        };
        let model_path =
            std::path::PathBuf::from(std::env::var_os(TEST_MODEL_VARIABLE).unwrap_or_else(|| {
                panic!("Set {TEST_MODEL_VARIABLE} to the test explanation model's GGUF file")
            }))
            .canonicalize()
            .expect("the test model path resolves");
        let workspace = private_temp_dir_in(model_path.parent().expect("a parent directory"));
        let store_root = workspace.path().join("store");
        let access_directory = workspace.path().join("access");
        let log_directory = workspace.path().join("log");
        let socket_directory = workspace.path().join("run");
        let source = workspace.path().join("source");
        for directory in [
            &store_root,
            &access_directory,
            &log_directory,
            &socket_directory,
            &source,
        ] {
            private_directory(directory);
        }
        let entry = format!("{SIGNED_MODEL_NAME}.gguf");
        std::fs::hard_link(&model_path, source.join(&entry)).expect("the model is hard-linked");
        let vendor_keys = SignerKeyPair::generate().expect("vendor keys");
        sign_bundle_directory(
            &source,
            &BundleSpec {
                role: ModelRole::explanation(),
                kind: BundleKind::Base,
                version: 1,
                base_bundle: None,
                entry,
            },
            &vendor_keys,
        )
        .expect("the bundle is signed");
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory))
            .expect("the log is created");
        let fixture = AccessFixture::create(&access_directory, Arc::clone(&log), Self::site_key());
        fixture
            .control
            .set_binding(
                &fixture.security_admin,
                Binding {
                    principal: "vendor-product".to_string(),
                    account: current_peer_account(),
                    executable_sha256: None,
                },
            )
            .expect("the binding is set");
        fixture
            .control
            .create_site_signing_key(&fixture.security_admin)
            .expect("the site signing key is created");
        configure(&fixture);
        let anchor = TrustAnchor::new(
            "vendor",
            vendor_keys.public_keys().expect("public keys"),
            [BundleKind::Base],
            anet_trust::RolePatterns::every_role(),
        )
        .expect("the vendor anchor");
        let store = ModelStore::new(
            &store_root,
            TrustAnchors::new(vec![anchor]).expect("anchors"),
            Arc::clone(&log),
            Arc::clone(&fixture.control),
        )
        .expect("the store opens");
        let digest = store
            .import(&fixture.engineer, &source)
            .expect("the model is imported");
        drop(store);
        let AccessFixture { product_keys, .. } = fixture;
        drop(log);
        let socket_path = listener_path(&socket_directory, workspace.path());
        Self {
            workspace: workspace.into(),
            store_root,
            access_directory,
            log_directory,
            socket_path,
            model_path,
            vendor_keys,
            product_keys,
            digest,
        }
    }

    /// Reopens the log, the access store and the model store, and logs the
    /// product program in, for a test that loads the model itself.
    pub fn open(&self) -> OpenedSite {
        use anet_trust::{AccessConfig, ModelStore, SecurityLogConfig, TrustAnchors};
        let log =
            SecurityLog::open(SecurityLogConfig::new(&self.log_directory)).expect("the log opens");
        let access = AccessControl::open(AccessConfig::new(
            &self.access_directory,
            Self::site_key(),
            Arc::clone(&log),
        ))
        .expect("the access store opens");
        let store = ModelStore::new(
            &self.store_root,
            TrustAnchors::new(vec![self.vendor_anchor()]).expect("anchors"),
            Arc::clone(&log),
            Arc::clone(&access),
        )
        .expect("the store opens");
        let product = login_program(&access, "vendor-product", &self.product_keys);
        OpenedSite {
            log,
            access,
            store,
            product,
        }
    }

    pub fn vendor_anchor(&self) -> anet_trust::TrustAnchor {
        anet_trust::TrustAnchor::new(
            "vendor",
            self.vendor_keys.public_keys().expect("public keys"),
            [anet_trust::BundleKind::Base],
            anet_trust::RolePatterns::every_role(),
        )
        .expect("the vendor anchor")
    }

    /// The records of one event kind in the site's log so far.
    pub fn events_named(&self, log: &SecurityLog, name: &str) -> Vec<serde_json::Value> {
        let head = log.head().expect("the log head");
        let mut exported = Vec::new();
        anet_trust::security_log::export_records(&self.log_directory, 1, head.seq, &mut exported)
            .expect("the log exports");
        exported
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice::<serde_json::Value>(line).expect("a JSON record"))
            .filter(|record| record["event"] == name)
            .collect()
    }
}

/// A test workspace that is deleted when dropped, like `TempDir`, but that
/// does not give up when a file in it is still open: on Windows a directory
/// cannot be deleted while a file in it is pinned, and a model's worker
/// thread can still hold its bundle for a moment after the test drops it.
/// The removal is retried for five seconds, and on Windows anything still
/// held then is deleted by a helper once this process has ended.
pub struct TempWorkspace(Option<tempfile::TempDir>);

impl TempWorkspace {
    pub fn path(&self) -> &Path {
        self.0.as_ref().expect("not yet dropped").path()
    }
}

impl From<tempfile::TempDir> for TempWorkspace {
    fn from(directory: tempfile::TempDir) -> Self {
        Self(Some(directory))
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let Some(directory) = self.0.take() else {
            return;
        };
        let path = directory.keep();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            match std::fs::remove_dir_all(&path) {
                Ok(()) => return,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
                Err(_) if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                Err(error) => {
                    #[cfg(windows)]
                    {
                        let _ = error;
                        delete_after_this_process(&[path]);
                    }
                    #[cfg(not(windows))]
                    eprintln!(
                        "Could not delete the test workspace {}: {error}",
                        path.display()
                    );
                    return;
                }
            }
        }
    }
}

/// Workspaces of fixtures held in a `static`, deleted when the process exits.
static WORKSPACES_TO_DELETE_AT_EXIT: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
static EXIT_HANDLER_REGISTERED: Once = Once::new();

/// Keeps `workspace` until the test process exits and deletes it then, for
/// a fixture held in a `static`: Rust never drops a static, so a `TempDir`
/// inside one outlived every test run and filled the disk with model and
/// runtime copies (specs/0017 REV-2). A process that is killed or aborts
/// still leaves its workspace.
pub fn delete_at_exit(workspace: tempfile::TempDir) -> PathBuf {
    let path = workspace.keep();
    WORKSPACES_TO_DELETE_AT_EXIT
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(path.clone());
    EXIT_HANDLER_REGISTERED.call_once(|| {
        let status = unsafe { atexit(delete_workspaces_at_exit) };
        assert_eq!(
            status, 0,
            "Could not register the exit handler that deletes test workspaces"
        );
    });
    path
}

extern "C" fn delete_workspaces_at_exit() {
    let workspaces = std::mem::take(
        &mut *WORKSPACES_TO_DELETE_AT_EXIT
            .lock()
            .unwrap_or_else(PoisonError::into_inner),
    );
    let mut left = Vec::new();
    for workspace in workspaces {
        if let Err(error) = std::fs::remove_dir_all(&workspace) {
            if cfg!(windows) {
                left.push(workspace);
            } else {
                eprintln!(
                    "Could not delete the test workspace {}: {error}",
                    workspace.display()
                );
            }
        }
    }
    #[cfg(windows)]
    delete_after_this_process(&left);
    #[cfg(not(windows))]
    let _ = left;
}

/// A static fixture's store keeps its files pinned until the process ends,
/// and Windows cannot delete a directory while a file in it is pinned, so
/// the exit handler cannot. A detached helper waits for this process to end
/// and deletes them then.
#[cfg(windows)]
fn delete_after_this_process(workspaces: &[PathBuf]) {
    use std::os::windows::process::CommandExt;
    // Not DETACHED_PROCESS: PowerShell started without a console exits at once.
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    if workspaces.is_empty() {
        return;
    }
    let paths = workspaces
        .iter()
        .map(|path| format!("'{}'", path.display().to_string().replace('\'', "''")))
        .collect::<Vec<_>>()
        .join(",");
    let script = format!(
        "Wait-Process -Id {} -ErrorAction SilentlyContinue; Remove-Item -LiteralPath {paths} -Recurse -Force -ErrorAction SilentlyContinue",
        std::process::id()
    );
    let spawned = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP)
        .spawn();
    if let Err(error) = spawned {
        eprintln!("Could not start the helper that deletes the test workspaces: {error}");
    }
}

unsafe extern "C" {
    fn atexit(callback: extern "C" fn()) -> std::ffi::c_int;
}

/// The account running the tests, as the service identifies a peer: its
/// uid on Unix, its SID on Windows (specs/0015, SRV-2).
pub fn current_peer_account() -> anet_trust::PeerAccount {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            #[link_name = "geteuid"]
            fn geteuid() -> u32;
        }
        anet_trust::PeerAccount::Unix {
            uid: unsafe { geteuid() },
        }
    }
    #[cfg(windows)]
    {
        anet_trust::PeerAccount::Windows {
            sid: anet_trust::windows_security::current_account_sid()
                .expect("the account running the tests is known"),
        }
    }
}

/// Where a test service listens: a socket in the site's private run
/// directory on Unix, and on Windows a pipe named after the workspace, so
/// tests running at once never share one.
pub fn listener_path(socket_directory: &Path, workspace: &Path) -> PathBuf {
    #[cfg(unix)]
    {
        let _ = workspace;
        socket_directory.join("anet.sock")
    }
    #[cfg(windows)]
    {
        let _ = socket_directory;
        let name = workspace
            .file_name()
            .and_then(|name| name.to_str())
            .expect("the workspace has a name")
            .trim_start_matches('.');
        PathBuf::from(format!(r"\\.\pipe\anet-test-{name}"))
    }
}

/// The client end of the service's listener.
#[cfg(unix)]
pub type LocalStream = tokio::net::UnixStream;
#[cfg(windows)]
pub type LocalStream = tokio::net::windows::named_pipe::NamedPipeClient;

/// Whether the service is listening at `path`. On Windows this asks for a
/// free pipe instance without connecting, so the check opens no session.
pub fn listener_ready(path: &Path) -> bool {
    #[cfg(unix)]
    {
        path.exists()
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Foundation::{ERROR_SEM_TIMEOUT, GetLastError};
        use windows_sys::Win32::System::Pipes::WaitNamedPipeW;
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // A pipe that exists but has every instance busy times out instead
        // of reporting that it does not exist.
        unsafe { WaitNamedPipeW(wide.as_ptr(), 1) != 0 || GetLastError() == ERROR_SEM_TIMEOUT }
    }
}

/// Connects to the service's listener. On Windows a pipe whose instances
/// are all taken answers `ERROR_PIPE_BUSY` until the server makes the next
/// one, so that is retried for a few seconds.
pub async fn connect_local(path: &Path) -> std::io::Result<LocalStream> {
    #[cfg(unix)]
    {
        tokio::net::UnixStream::connect(path).await
    }
    #[cfg(windows)]
    {
        const ERROR_PIPE_BUSY: i32 = 231;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            match tokio::net::windows::named_pipe::ClientOptions::new().open(path) {
                Err(error)
                    if error.raw_os_error() == Some(ERROR_PIPE_BUSY)
                        && std::time::Instant::now() < deadline =>
                {
                    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                }
                result => return result,
            }
        }
    }
}

/// Writes a program that follows the Model Context Protocol into `folder`
/// and answers its path. It takes a folder as its argument and reads the
/// `note.txt` in it; the script says what else its tools do.
#[cfg(unix)]
pub fn write_notes_program(folder: &std::path::Path) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let program = folder.join("notes-program");
    write_program_text(&program, include_str!("notes_program.sh"));
    std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o700)).unwrap();
    program
}

/// Writes the text of a program a test starts. Linux refuses to start a file
/// that is open for writing ("Text file busy"), and a process another test
/// starts at that moment holds the files this one has open. So a process of
/// its own writes it, and this one never has it open.
#[cfg(unix)]
pub fn write_program_text(program: &std::path::Path, text: &str) {
    let source = program.with_extension("text");
    std::fs::write(&source, text).unwrap();
    let copied = std::process::Command::new("cp")
        .arg(&source)
        .arg(program)
        .status()
        .unwrap();
    assert!(copied.success(), "cp to {}: {copied}", program.display());
    std::fs::remove_file(&source).unwrap();
}

/// Writes a GGUF file of the named architecture that holds these numbers
/// and no tensor, for a test that needs no more of it than its header.
pub fn write_gguf_header(path: &Path, architecture: &str, numbers: &[(&str, u32)]) {
    const VERSION: u32 = 3;
    const NUMBER: u32 = 4;
    const TEXT: u32 = 8;
    let sized = |text: &str| {
        let mut bytes = (text.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(text.as_bytes());
        bytes
    };
    let mut file = b"GGUF".to_vec();
    file.extend(VERSION.to_le_bytes());
    file.extend(0u64.to_le_bytes());
    file.extend((1 + numbers.len() as u64).to_le_bytes());
    file.extend(sized("general.architecture"));
    file.extend(TEXT.to_le_bytes());
    file.extend(sized(architecture));
    for (key, value) in numbers {
        file.extend(sized(key));
        file.extend(NUMBER.to_le_bytes());
        file.extend(value.to_le_bytes());
    }
    std::fs::write(path, file).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
}

/// Writes the header of a vision projector of `projector_type`, with no
/// tensor, for a test that imports one and never loads it.
pub fn write_projector_header(path: &Path, projector_type: &str) {
    const VERSION: u32 = 3;
    const TRUTH: u32 = 7;
    const TEXT: u32 = 8;
    let sized = |text: &str| {
        let mut bytes = (text.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(text.as_bytes());
        bytes
    };
    let mut file = b"GGUF".to_vec();
    file.extend(VERSION.to_le_bytes());
    file.extend(0u64.to_le_bytes());
    file.extend(3u64.to_le_bytes());
    for (key, value) in [
        ("general.architecture", "clip"),
        ("clip.projector_type", projector_type),
    ] {
        file.extend(sized(key));
        file.extend(TEXT.to_le_bytes());
        file.extend(sized(value));
    }
    file.extend(sized("clip.has_vision_encoder"));
    file.extend(TRUTH.to_le_bytes());
    file.push(1);
    std::fs::write(path, file).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
}
