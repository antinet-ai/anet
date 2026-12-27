//! The refusals of `anet-sbom licences` (specs/0181, OPR-3) on the built
//! binary. `engine/scripts/release.sh` runs it on the real workspaces.

use std::path::Path;
use std::process::{Command, Output};

fn licences(folder: &Path, notices: &Path, out: &Path) -> Output {
    let engine = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    Command::new(env!("CARGO_BIN_EXE_anet-sbom"))
        .arg("licences")
        .arg("--licence")
        .arg(engine.join("../LICENSE"))
        .arg("--engine")
        .arg(folder)
        .arg("--typed")
        .arg(folder)
        .args(["--typed-features", "runtime-from-bundle"])
        .args(["--target", "x86_64-unknown-linux-gnu"])
        .arg("--rust-notices")
        .arg(notices)
        .arg("--out")
        .arg(out)
        .output()
        .expect("Failed to run anet-sbom")
}

#[test]
fn missing_notices_and_a_missing_workspace_leave_no_file() {
    let folder = tempfile::tempdir().unwrap();
    let out = folder.path().join("LICENSES.txt");
    let absent = folder.path().join("COPYRIGHT-library.html");
    let refused = licences(folder.path(), &absent, &out);
    let message = String::from_utf8_lossy(&refused.stderr).into_owned();
    assert!(!refused.status.success(), "{message}");
    assert!(
        message.contains("notices") && message.contains("COPYRIGHT-library.html"),
        "{message}"
    );

    std::fs::write(&absent, "<body><h1>Notices</h1></body>").unwrap();
    let refused = licences(folder.path(), &absent, &out);
    let message = String::from_utf8_lossy(&refused.stderr).into_owned();
    assert!(!refused.status.success(), "{message}");
    assert!(message.contains("cargo metadata"), "{message}");
    let names: Vec<_> = std::fs::read_dir(folder.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(names, ["COPYRIGHT-library.html"]);
}
