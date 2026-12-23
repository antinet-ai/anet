//! Names the commit the engine is built from, for the records.
//!
//! Asked when a record is written, git would name the commit the checkout has
//! moved to since. The answer is taken again whenever the checkout moves or a
//! source of the engine changes.

use std::process::Command;

const ENGINE_SOURCES: [&str; 4] = [
    "../../crates",
    "../../runtime",
    "../../trees",
    "../../Cargo.lock",
];

fn git(arguments: &[&str]) -> Result<String, String> {
    let output = Command::new("git")
        .args(arguments)
        .output()
        .map_err(|error| format!("git {}: {error}", arguments.join(" ")))?;
    if !output.status.success() {
        return Err(format!(
            "git {}: {}",
            arguments.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn engine_commit() -> Result<String, String> {
    for moved_with_the_checkout in ["HEAD", "logs/HEAD"] {
        let path = git(&["rev-parse", "--git-path", moved_with_the_checkout])?;
        println!("cargo::rerun-if-changed={path}");
    }
    let commit = git(&["rev-parse", "--short", "HEAD"])?;
    let mut changes = vec!["status", "--porcelain", "--untracked-files=no", "--"];
    changes.extend(ENGINE_SOURCES);
    Ok(if git(&changes)?.is_empty() {
        commit
    } else {
        format!("{commit} with uncommitted changes")
    })
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    for source in ENGINE_SOURCES {
        println!("cargo::rerun-if-changed={source}");
    }
    match engine_commit() {
        Ok(commit) => println!("cargo::rustc-env=ANET_COVERAGE_ENGINE_COMMIT={commit}"),
        Err(error) => println!("cargo::warning=records cannot name the engine's commit: {error}"),
    }
}
