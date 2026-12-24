//! What a record says about the build that produced it (specs/0063, BEN-3).

use crate::CoverageError;
use crate::speed::site_error;

const WORKSPACE_LOCK_FILE: &str = include_str!("../../../Cargo.lock");
/// What `build.rs` writes behind a commit that is not all there is.
pub(crate) const UNCOMMITTED: &str = " with uncommitted changes";
const LM_BINDING_PACKAGE: &str = "anet-lm-sys";

/// The commit the engine was built from, marked when its sources had changes.
pub(crate) fn engine_commit() -> Result<String, CoverageError> {
    option_env!("ANET_COVERAGE_ENGINE_COMMIT")
        .map(str::to_string)
        .ok_or_else(|| {
            site_error(
                "engine commit",
                "this program was built outside a git checkout, so its records could not name the commit",
            )
        })
}

/// The version of the runtime binding the workspace is locked to, which
/// fixes the runtime commit the engine was built with.
pub(crate) fn lm_binding_version() -> Result<String, CoverageError> {
    let mut lines = WORKSPACE_LOCK_FILE.lines();
    let package_line = format!("name = \"{LM_BINDING_PACKAGE}\"");
    while let Some(line) = lines.next() {
        if line == package_line {
            return lines
                .next()
                .and_then(|version_line| version_line.strip_prefix("version = \""))
                .and_then(|rest| rest.strip_suffix('"'))
                .map(|version| format!("{LM_BINDING_PACKAGE} {version}"))
                .ok_or_else(|| {
                    site_error("the runtime version", "the lock file entry has no version")
                });
        }
    }
    Err(site_error(
        "the runtime version",
        format!("{LM_BINDING_PACKAGE} is not in the lock file"),
    ))
}
