//! The NPU card sub-engine's pinned externals and the kernel driver and firmware its runtime
//! requires, as bill-of-materials components (specs/0104, CFU-3), read from
//! `accelerators/externals.lock` and the runtime line's own CMake files.

use anet_trust::Sha256Digest;
use serde::Deserialize;
use std::path::{Path, PathBuf};

const LOCK_SCHEMA: u64 = 1;
/// Every pinned external of the card runtime is source the release build compiles.
const EXTERNAL_KIND: &str = "source";

#[derive(Debug, thiserror::Error)]
pub enum AcceleratorsLockError {
    #[error("Could not read {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("The accelerators lock {path} is not a lock this tool reads: {reason}")]
    Malformed { path: PathBuf, reason: String },
    #[error("The runtime line {line} is unknown; expected npu-card-5 or npu-card-4")]
    UnknownLine { line: String },
    #[error("{path} does not state {what}")]
    VersionMissing { path: PathBuf, what: &'static str },
}

#[derive(Deserialize)]
struct Lock {
    schema: u64,
    items: Vec<LockItem>,
}

#[derive(Deserialize)]
struct LockItem {
    name: Option<String>,
    version: Option<String>,
    licence: Option<String>,
    url: Option<String>,
    sha256: Option<String>,
    line: Option<String>,
}

/// What the card runtime of one line needs on the site: its kernel driver must have exactly the
/// runtime's own version, and the card's firmware the line's major version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardRequirements {
    pub line: String,
    pub driver_version: String,
    pub firmware_major: String,
}

/// One pinned external of the lock: the URL anyone can fetch it from and the hash of what the
/// lock fetched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedItem {
    pub name: String,
    pub version: String,
    pub licence: String,
    pub kind: String,
    pub url: String,
    pub sha256: Sha256Digest,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcceleratorItems {
    pub externals: Vec<PinnedItem>,
    pub requirements: CardRequirements,
}

/// The externals of `line` in the lock at `lock_path`, and the driver and firmware versions read
/// from that line's runtime beside the lock (`npu-card/line-5` for `npu-card-5`).
pub fn shipped_items(
    lock_path: &Path,
    line: &str,
) -> Result<AcceleratorItems, AcceleratorsLockError> {
    let line_folder = match line {
        "npu-card-5" => "line-5",
        "npu-card-4" => "line-4",
        other => {
            return Err(AcceleratorsLockError::UnknownLine {
                line: other.to_string(),
            });
        }
    };
    let externals = line_externals(lock_path, line)?;
    let runtime = lock_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("npu-card")
        .join(line_folder)
        .join("anet_accel_rt");
    let library_cmake = runtime.join("libanet_accel_rt").join("CMakeLists.txt");
    let library = read_text(&library_cmake)?;
    let version_part = |name: &str, what: &'static str| {
        cmake_set_value(&library, name).ok_or_else(|| AcceleratorsLockError::VersionMissing {
            path: library_cmake.clone(),
            what,
        })
    };
    let driver_version = format!(
        "{}.{}.{}",
        version_part("ANET_ACCEL_RT_MAJOR_VERSION", "the runtime's major version")?,
        version_part("ANET_ACCEL_RT_MINOR_VERSION", "the runtime's minor version")?,
        version_part(
            "ANET_ACCEL_RT_REVISION_VERSION",
            "the runtime's revision version"
        )?,
    );
    let top_cmake = runtime.join("CMakeLists.txt");
    let firmware_major = definition_value(&read_text(&top_cmake)?, "FIRMWARE_VERSION_MAJOR")
        .ok_or_else(|| AcceleratorsLockError::VersionMissing {
            path: top_cmake.clone(),
            what: "the firmware's major version",
        })?;
    Ok(AcceleratorItems {
        externals,
        requirements: CardRequirements {
            line: line.to_string(),
            driver_version,
            firmware_major,
        },
    })
}

fn line_externals(lock_path: &Path, line: &str) -> Result<Vec<PinnedItem>, AcceleratorsLockError> {
    let malformed = |reason: String| AcceleratorsLockError::Malformed {
        path: lock_path.to_path_buf(),
        reason,
    };
    let lock: Lock = serde_json::from_str(&read_text(lock_path)?)
        .map_err(|error| malformed(error.to_string()))?;
    if lock.schema != LOCK_SCHEMA {
        return Err(malformed(format!(
            "its schema is {}, and this tool reads {LOCK_SCHEMA}",
            lock.schema
        )));
    }
    let mut externals = Vec::new();
    for (index, item) in lock.items.into_iter().enumerate() {
        let label = item
            .name
            .clone()
            .unwrap_or_else(|| format!("item {}", index + 1));
        let required = |value: Option<String>, field: &str| {
            value
                .filter(|text| !text.trim().is_empty())
                .ok_or_else(|| malformed(format!("{label} has no {field}")))
        };
        if required(item.line, "line")? != line {
            continue;
        }
        let sha256 = required(item.sha256, "SHA-256")?
            .parse::<Sha256Digest>()
            .map_err(|error| malformed(format!("{label}: {error}")))?;
        externals.push(PinnedItem {
            name: required(item.name, "name")?,
            version: required(item.version, "version")?,
            licence: required(item.licence, "licence")?,
            kind: EXTERNAL_KIND.to_string(),
            url: required(item.url, "URL")?,
            sha256,
        });
    }
    if externals.is_empty() {
        return Err(malformed(format!("it pins nothing for the line {line}")));
    }
    Ok(externals)
}

fn read_text(path: &Path) -> Result<String, AcceleratorsLockError> {
    std::fs::read_to_string(path).map_err(|source| AcceleratorsLockError::Read {
        path: path.to_path_buf(),
        source,
    })
}

/// The value of `set(<name> <value>)` in a CMake file, when it is a plain number.
fn cmake_set_value(text: &str, name: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let inner = line.trim().strip_prefix("set(")?.strip_suffix(')')?;
        let mut words = inner.split_whitespace();
        (words.next()? == name)
            .then(|| words.next())
            .flatten()
            .filter(|value| !value.is_empty() && value.chars().all(|c| c.is_ascii_digit()))
            .map(str::to_string)
    })
}

/// The value of a `-D<name>=<value>` definition in a CMake file, when it is a plain number.
fn definition_value(text: &str, name: &str) -> Option<String> {
    let marker = format!("-D{name}=");
    text.lines().find_map(|line| {
        let after = &line[line.find(&marker)? + marker.len()..];
        let value: String = after.chars().take_while(char::is_ascii_digit).collect();
        (!value.is_empty()).then_some(value)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repository_lock() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../accelerators/externals.lock")
    }

    #[test]
    fn the_real_lock_gives_each_lines_externals_driver_and_firmware() {
        for (line, firmware) in [("npu-card-5", "5"), ("npu-card-4", "4")] {
            let items = shipped_items(&repository_lock(), line).unwrap();
            assert!(!items.externals.is_empty(), "{line}");
            let prefix = format!("{line}-");
            assert!(
                items
                    .externals
                    .iter()
                    .all(|item| item.name.starts_with(&prefix))
            );
            assert_eq!(items.requirements.firmware_major, firmware);
            assert!(
                items
                    .requirements
                    .driver_version
                    .starts_with(&format!("{firmware}.")),
                "{line}: {}",
                items.requirements.driver_version
            );
        }
    }

    #[test]
    fn an_unknown_line_is_refused() {
        assert!(matches!(
            shipped_items(&repository_lock(), "npu-card-9"),
            Err(AcceleratorsLockError::UnknownLine { .. })
        ));
    }

    #[test]
    fn versions_are_read_only_from_plain_numbers() {
        let cmake = "set(ANET_ACCEL_RT_MAJOR_VERSION    5)\nset(OTHER x)\n  set(ANET_ACCEL_RT_MINOR_VERSION ${X})";
        assert_eq!(
            cmake_set_value(cmake, "ANET_ACCEL_RT_MAJOR_VERSION").as_deref(),
            Some("5")
        );
        assert_eq!(cmake_set_value(cmake, "ANET_ACCEL_RT_MINOR_VERSION"), None);
        assert_eq!(cmake_set_value(cmake, "MISSING"), None);
        assert_eq!(
            definition_value(
                "add_definitions( -DFIRMWARE_VERSION_MAJOR=4 )",
                "FIRMWARE_VERSION_MAJOR"
            )
            .as_deref(),
            Some("4")
        );
        assert_eq!(
            definition_value("-DFIRMWARE_VERSION_MAJOR=", "FIRMWARE_VERSION_MAJOR"),
            None
        );
    }
}
