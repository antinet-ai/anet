//! What a record says about the build that produced it (specs/0063, BEN-3).

use crate::CoverageError;
use crate::speed::site_error;

const WORKSPACE_LOCK_FILE: &str = include_str!("../../../Cargo.lock");
const LLAMA_BINDING_PACKAGE: &str = "llama-cpp-sys-2";

/// The commit the engine was built from, marked when the tree had changes.
pub(crate) fn engine_commit() -> Result<String, CoverageError> {
    let git = |arguments: &[&str]| -> Result<String, CoverageError> {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(env!("CARGO_MANIFEST_DIR"))
            .args(arguments)
            .output()
            .map_err(|error| site_error("engine commit", error))?;
        if !output.status.success() {
            return Err(site_error(
                "engine commit",
                String::from_utf8_lossy(&output.stderr),
            ));
        }
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    };
    let commit = git(&["rev-parse", "--short", "HEAD"])?;
    let uncommitted_changes = git(&["status", "--porcelain", "--untracked-files=no"])?;
    Ok(if uncommitted_changes.is_empty() {
        commit
    } else {
        format!("{commit} with uncommitted changes")
    })
}

/// The version of the llama.cpp binding the workspace is locked to, which
/// fixes the llama.cpp commit the engine was built with.
pub(crate) fn llama_binding_version() -> Result<String, CoverageError> {
    let mut lines = WORKSPACE_LOCK_FILE.lines();
    let package_line = format!("name = \"{LLAMA_BINDING_PACKAGE}\"");
    while let Some(line) = lines.next() {
        if line == package_line {
            return lines
                .next()
                .and_then(|version_line| version_line.strip_prefix("version = \""))
                .and_then(|rest| rest.strip_suffix('"'))
                .map(|version| format!("{LLAMA_BINDING_PACKAGE} {version}"))
                .ok_or_else(|| {
                    site_error("llama.cpp version", "the lock file entry has no version")
                });
        }
    }
    Err(site_error(
        "llama.cpp version",
        format!("{LLAMA_BINDING_PACKAGE} is not in the lock file"),
    ))
}
