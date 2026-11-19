//! The vision tier's pinned third-party items as bill-of-materials
//! components (specs/0036, VRL-10), read from `vision/third-party.lock`.

use anet_trust::Sha256Digest;
use serde::Deserialize;
use std::path::{Path, PathBuf};

const LOCK_SCHEMA: u64 = 1;
/// Test clips and other media are fetched for benchmarks and tutorials only;
/// no package carries them.
const UNSHIPPED_KIND: &str = "media";

#[derive(Debug, thiserror::Error)]
pub enum VisionLockError {
    #[error("Could not read the vision lock {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("The vision lock {path} is not a lock this tool reads: {reason}")]
    Malformed { path: PathBuf, reason: String },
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
    kind: Option<String>,
    url: Option<String>,
    store_path: Option<String>,
    sha256: Option<String>,
    targets: Option<Vec<String>>,
}

/// Where an item comes from: a URL anyone can fetch, or a path in the build
/// machine's artifact store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ItemSource {
    Url(String),
    StorePath(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionItem {
    pub name: String,
    pub version: String,
    pub licence: String,
    pub kind: String,
    pub source: ItemSource,
    pub sha256: Sha256Digest,
}

/// The lock's items a release for `target` carries.
pub fn shipped_items(path: &Path, target: &str) -> Result<Vec<VisionItem>, VisionLockError> {
    let malformed = |reason: String| VisionLockError::Malformed {
        path: path.to_path_buf(),
        reason,
    };
    let bytes = std::fs::read(path).map_err(|source| VisionLockError::Read {
        path: path.to_path_buf(),
        source,
    })?;
    let lock: Lock =
        serde_json::from_slice(&bytes).map_err(|error| malformed(error.to_string()))?;
    if lock.schema != LOCK_SCHEMA {
        return Err(malformed(format!(
            "its schema is {}, and this tool reads {LOCK_SCHEMA}",
            lock.schema
        )));
    }
    let mut shipped = Vec::new();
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
        let kind = required(item.kind, "kind")?;
        let for_target = item
            .targets
            .as_ref()
            .is_none_or(|targets| targets.iter().any(|named| named == target));
        if kind == UNSHIPPED_KIND || !for_target {
            continue;
        }
        let source = match (item.url, item.store_path) {
            (Some(url), None) if !url.trim().is_empty() => ItemSource::Url(url),
            (None, Some(store_path)) if !store_path.trim().is_empty() => {
                ItemSource::StorePath(store_path)
            }
            _ => {
                return Err(malformed(format!(
                    "{label} needs exactly one of a URL and a store path"
                )));
            }
        };
        let sha256 = required(item.sha256, "SHA-256")?
            .parse::<Sha256Digest>()
            .map_err(|error| malformed(format!("{label}: {error}")))?;
        shipped.push(VisionItem {
            name: required(item.name, "name")?,
            version: required(item.version, "version")?,
            licence: required(item.licence, "licence")?,
            kind,
            source,
            sha256,
        });
    }
    Ok(shipped)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lock(items: &str) -> tempfile::NamedTempFile {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), format!("{{\"schema\":1,\"items\":[{items}]}}")).unwrap();
        file
    }

    const DIGEST: &str = "33bd4372d83bc43117928ee842be64d05e7807f511b5195f85d30015cad9cac6";

    #[test]
    fn items_for_the_target_are_listed_and_others_left_out() {
        let file = lock(&format!(
            r#"{{"name":"zlib","version":"1.3","licence":"Zlib","kind":"source","url":"https://example.invalid/z.tar.gz","sha256":"{DIGEST}"}},
               {{"name":"models-x86","version":"1","licence":"Apache-2.0","kind":"model","store_path":"m.tar","sha256":"{DIGEST}","targets":["x86-64"]}},
               {{"name":"models-rv","version":"1","licence":"Apache-2.0","kind":"model","store_path":"r.tar","sha256":"{DIGEST}","targets":["rv1126b"]}},
               {{"name":"clip","version":"1","licence":"CC0-1.0","kind":"media","store_path":"c.mp4","sha256":"{DIGEST}"}}"#
        ));
        let items = shipped_items(file.path(), "rv1126b").unwrap();
        let names: Vec<&str> = items.iter().map(|item| item.name.as_str()).collect();
        assert_eq!(names, ["zlib", "models-rv"]);
        assert_eq!(items[1].source, ItemSource::StorePath("r.tar".to_string()));
    }

    #[test]
    fn the_real_lock_reads() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../vision/third-party.lock");
        let items = shipped_items(&path, "rv1126b").unwrap();
        assert!(items.iter().any(|item| item.name == "models-rv1126b"));
        assert!(!items.iter().any(|item| item.name == "models-x86"));
        assert!(!items.iter().any(|item| item.kind == "media"));
    }

    #[test]
    fn malformed_locks_are_refused() {
        for items in [
            format!(
                r#"{{"name":"a","licence":"MIT","kind":"source","url":"u","sha256":"{DIGEST}"}}"#
            ),
            r#"{"name":"a","version":"1","licence":"MIT","kind":"source","url":"u","sha256":"zz"}"#
                .to_string(),
            format!(
                r#"{{"name":"a","version":"1","licence":"MIT","kind":"source","sha256":"{DIGEST}"}}"#
            ),
            format!(
                r#"{{"name":"a","version":"1","licence":"MIT","kind":"source","url":"u","store_path":"s","sha256":"{DIGEST}"}}"#
            ),
            format!(
                r#"{{"name":"a","version":"1","licence":" ","kind":"source","url":"u","sha256":"{DIGEST}"}}"#
            ),
        ] {
            let file = lock(&items);
            assert!(
                matches!(
                    shipped_items(file.path(), "x86-64"),
                    Err(VisionLockError::Malformed { .. })
                ),
                "{items}"
            );
        }
        let other_schema = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(other_schema.path(), r#"{"schema":2,"items":[]}"#).unwrap();
        assert!(shipped_items(other_schema.path(), "x86-64").is_err());
    }
}
