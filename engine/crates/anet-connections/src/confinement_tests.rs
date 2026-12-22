use super::*;
use std::fs;
use std::io::ErrorKind;
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::os::unix::net::{UnixListener, UnixStream};

const PLACE: &str = "ANET_TEST_PLACE";
const PORT: &str = "ANET_TEST_PORT";
const GIVEN_FILE: &str = "given.txt";
const OTHER_FILE: &str = "other.txt";
const NEW_FILE: &str = "new.txt";
const SOCKET: &str = "service.sock";

/// Starts this test program again under the rules and has it try everything
/// they refuse.
#[test]
fn a_confined_process_reads_its_files_and_reaches_nothing_else() {
    let place = tempfile::tempdir().unwrap();
    // The rules name a file by its resolved path, and macOS has a link in the path of its
    // temporary folder.
    let folder = place.path().canonicalize().unwrap();
    fs::write(folder.join(GIVEN_FILE), "given").unwrap();
    fs::write(folder.join(OTHER_FILE), "other").unwrap();
    let _service = UnixListener::bind(folder.join(SOCKET)).unwrap();
    let network_service = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = network_service.local_addr().unwrap().port().to_string();

    let probe = |mut command: Command| {
        let output = command
            .env(PLACE, &folder)
            .env(PORT, &port)
            .output()
            .unwrap();
        (
            output.status.success(),
            String::from_utf8_lossy(&output.stdout).into_owned(),
        )
    };
    let arguments = ["--exact", "--ignored", "--nocapture", "--test-threads=1"]
        .into_iter()
        .chain(["confinement::tests::everything_else_is_refused"])
        .map(OsString::from)
        .collect::<Vec<_>>();
    let command = command_that_reads_only(
        &std::env::current_exe().unwrap(),
        &arguments,
        &[folder.join(GIVEN_FILE), folder.join("absent.txt")],
    )
    .unwrap();
    let (succeeded, printed) = probe(command);
    assert!(succeeded && printed.contains("1 passed"), "{printed}");
    assert!(!folder.join(NEW_FILE).exists());

    // The same attempts succeed without the rules, so it is the rules that refused them.
    let mut unconfined = Command::new(std::env::current_exe().unwrap());
    unconfined.args([
        "--exact",
        "--ignored",
        "--test-threads=1",
        "confinement::tests::everything_is_open_without_the_rules",
    ]);
    let (succeeded, printed) = probe(unconfined);
    assert!(succeeded && printed.contains("1 passed"), "{printed}");
}

/// What each attempt came to, by its name.
fn attempts(folder: &Path) -> Vec<(&'static str, io::Result<()>)> {
    let port: u16 = std::env::var(PORT).unwrap().parse().unwrap();
    vec![
        (
            "read another file",
            fs::read(folder.join(OTHER_FILE)).map(drop),
        ),
        ("list the folder", fs::read_dir(folder).map(drop)),
        ("write a file", fs::write(folder.join(NEW_FILE), "new")),
        (
            "write its own file",
            fs::OpenOptions::new()
                .append(true)
                .open(folder.join(GIVEN_FILE))
                .map(drop),
        ),
        (
            "reach a program's socket",
            UnixStream::connect(folder.join(SOCKET)).map(drop),
        ),
        (
            "reach a network service",
            TcpStream::connect(("127.0.0.1", port)).map(drop),
        ),
        (
            "open a network socket",
            UdpSocket::bind("127.0.0.1:0").map(drop),
        ),
        (
            "start a program",
            Command::new("/bin/ls").arg("/").output().map(drop),
        ),
    ]
}

#[test]
#[ignore = "run confined by a_confined_process_reads_its_files_and_reaches_nothing_else"]
fn everything_else_is_refused() {
    let folder = PathBuf::from(std::env::var_os(PLACE).unwrap());
    confine_this_process(&[folder.join(GIVEN_FILE), folder.join("absent.txt")]).unwrap();
    assert_eq!(fs::read(folder.join(GIVEN_FILE)).unwrap(), b"given");
    for (attempt, outcome) in attempts(&folder) {
        let refusal = outcome.expect_err(attempt);
        assert_eq!(refusal.kind(), ErrorKind::PermissionDenied, "{attempt}");
    }
}

#[test]
#[ignore = "run by a_confined_process_reads_its_files_and_reaches_nothing_else"]
fn everything_is_open_without_the_rules() {
    let folder = PathBuf::from(std::env::var_os(PLACE).unwrap());
    for (attempt, outcome) in attempts(&folder) {
        outcome.unwrap_or_else(|error| panic!("{attempt}: {error}"));
    }
}
