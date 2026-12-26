//! Every SDK's site routes against a running service (specs/0179, SDR-1 to
//! SDR-10): a company site for connections, people, programs and a model's
//! limits, and a personal site for the editors' address, since each kind of
//! site offers one group only. The engine is scripted, so no model is needed;
//! the tests need `uv`, `npm`, `dotnet` and a C++ compiler.

mod common;
// Shared with `editor_address.rs`, which uses the parts this file does not.
#[allow(dead_code)]
#[path = "editor_address/site.rs"]
mod site;

use anet_test_support::{
    PERSON_PASSWORD, SECURITY_ADMIN, SECURITY_ADMIN_PASSWORD, private_temp_dir,
};
use common::connected_site::no_helpers;
use common::scripted_engine::MODEL;
use common::sdk::{Sdk, run_sdk};
use site::{Site, free_port};

/// An account no site of these tests binds to a program.
fn unbound_account() -> String {
    if cfg!(windows) {
        r#"{"os":"windows","sid":"S-1-5-21-1004336348-1177238915-682003330-54321"}"#.to_string()
    } else {
        r#"{"os":"unix","uid":54321}"#.to_string()
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
#[ignore = "run as the keeper by the service of the company site"]
fn keeper() -> std::process::ExitCode {
    anet_connections::run_program_keeper()
}

/// The keeper of connected programs, and the program and folder a suite
/// connects, where the keeper's test program can run.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn connected_program(
    place: &std::path::Path,
) -> (anet_serve::ConnectionsConfig, Vec<(&'static str, String)>) {
    let letters = place.join("letters");
    std::fs::create_dir(&letters).unwrap();
    std::fs::write(letters.join("note.txt"), "The deposit is 900.").unwrap();
    let program = anet_test_support::write_notes_program(place);
    let keeper = anet_connections::HelperProgram {
        executable: std::env::current_exe().unwrap(),
        arguments: ["--exact", "--ignored", "--nocapture", "keeper"]
            .map(Into::into)
            .to_vec(),
    };
    let connections = anet_serve::ConnectionsConfig {
        program_keeper: keeper,
        ..no_helpers()
    };
    let settings = vec![
        ("ANET_TEST_PROGRAM", program.display().to_string()),
        ("ANET_TEST_PROGRAM_FOLDER", letters.display().to_string()),
    ];
    (connections, settings)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn connected_program(
    _place: &std::path::Path,
) -> (anet_serve::ConnectionsConfig, Vec<(&'static str, String)>) {
    (no_helpers(), Vec::new())
}

/// One company site, and the SDKs one after another on it; each leaves it as
/// it found it. Ignored because each SDK's tool fetches the locked packages
/// on its first run; run it with `--ignored`.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn the_sdks_set_up_a_company_site() {
    let site = Site::enterprise();
    let place = private_temp_dir();
    let root = place.path().canonicalize().unwrap();
    let notes = root.join("notes");
    std::fs::create_dir(&notes).unwrap();
    std::fs::write(notes.join("flat.txt"), "The deposit is 900.").unwrap();
    let (connections, program_settings) = connected_program(&root);
    let service = site
        .service(None, Vec::new())
        .with_connections(connections)
        .unwrap();
    let running = site.run(service).await;

    let mut settings = vec![
        ("ANET_TEST_MODEL", MODEL.to_string()),
        ("ANET_TEST_FOLDER", notes.display().to_string()),
        ("ANET_TEST_CONFIGURE_ADMIN", "configure-admin".to_string()),
        ("ANET_TEST_OPERATOR", "operator".to_string()),
        ("ANET_TEST_PASSWORD", PERSON_PASSWORD.to_string()),
        ("ANET_TEST_SECURITY_ADMIN", SECURITY_ADMIN.to_string()),
        (
            "ANET_TEST_SECURITY_ADMIN_PASSWORD",
            SECURITY_ADMIN_PASSWORD.to_string(),
        ),
        ("ANET_TEST_ACCOUNT", unbound_account()),
    ];
    settings.extend(program_settings);
    for sdk in Sdk::ALL {
        run_sdk(sdk, &running.socket_path, "site", &settings).await;
    }
    running.stop().await;
}

/// One personal site, whose owner is the account that runs the suites.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn the_sdks_open_the_editor_address() {
    let site = Site::personal();
    let running = site.start().await;
    for sdk in Sdk::ALL {
        let settings = [("ANET_TEST_EDITOR_PORT", free_port().to_string())];
        run_sdk(sdk, &running.socket_path, "editor", &settings).await;
    }
    running.stop().await;
}
