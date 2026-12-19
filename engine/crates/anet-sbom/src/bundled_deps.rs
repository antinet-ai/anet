//! The unedited libraries the language-model runtime compiles in from its `deps/` folder, as
//! bill-of-materials components (specs/0148, PUB-13), read from `deps/deps.json`. Every file the
//! manifest names is hashed and compared, so an edited or swapped copy stops the document.

use anet_trust::Sha256Digest;
use serde::Deserialize;
use std::path::{Path, PathBuf};

const MANIFEST_SCHEMA: u64 = 1;

/// The runtime's bundled libraries, relative to the engine directory.
pub const RUNTIME_DEPS_FOLDER: &str = "runtime/lm-sys/native/deps";

/// The crate that compiles the bundled libraries in.
pub const COMPILING_CRATE: &str = "anet-lm-sys";

#[derive(Debug, thiserror::Error)]
pub enum BundledDepsError {
    #[error("Could not read {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("The bundled-library manifest {path} is not one this tool reads: {reason}")]
    Malformed { path: PathBuf, reason: String },
    #[error(
        "{path} does not match the manifest: it hashes to {actual}, the manifest pins {pinned}"
    )]
    Changed {
        path: PathBuf,
        pinned: Sha256Digest,
        actual: Sha256Digest,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: u64,
    items: Vec<ManifestItem>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestItem {
    name: String,
    version: String,
    licence: String,
    url: String,
    files: Vec<ManifestFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestFile {
    path: String,
    sha256: String,
}

/// One bundled file: its path inside the `deps/` folder and the hash it was checked against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundledFile {
    pub path: String,
    pub sha256: Sha256Digest,
}

/// One bundled library as released by its authors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundledLibrary {
    pub name: String,
    pub version: String,
    pub licence: String,
    pub url: String,
    pub files: Vec<BundledFile>,
}

/// The runtime's bundled libraries under `engine_dir`, each file checked against its pinned hash.
pub fn runtime_libraries(engine_dir: &Path) -> Result<Vec<BundledLibrary>, BundledDepsError> {
    libraries_in(&engine_dir.join(RUNTIME_DEPS_FOLDER))
}

fn libraries_in(deps_folder: &Path) -> Result<Vec<BundledLibrary>, BundledDepsError> {
    let manifest_path = deps_folder.join("deps.json");
    let text =
        std::fs::read_to_string(&manifest_path).map_err(|source| BundledDepsError::Read {
            path: manifest_path.clone(),
            source,
        })?;
    let malformed = |reason: String| BundledDepsError::Malformed {
        path: manifest_path.clone(),
        reason,
    };
    let manifest: Manifest =
        serde_json::from_str(&text).map_err(|error| malformed(error.to_string()))?;
    if manifest.schema != MANIFEST_SCHEMA {
        return Err(malformed(format!(
            "schema {} is not {MANIFEST_SCHEMA}",
            manifest.schema
        )));
    }
    if manifest.items.is_empty() {
        return Err(malformed("it lists no library".to_string()));
    }
    let mut libraries = Vec::with_capacity(manifest.items.len());
    for item in manifest.items {
        for (field, value) in [
            ("name", &item.name),
            ("version", &item.version),
            ("licence", &item.licence),
            ("url", &item.url),
        ] {
            if value.trim().is_empty() {
                return Err(malformed(format!("an item has an empty {field}")));
            }
        }
        if item.files.is_empty() {
            return Err(malformed(format!("{} lists no file", item.name)));
        }
        let mut files = Vec::with_capacity(item.files.len());
        for file in item.files {
            if file.path.is_empty()
                || Path::new(&file.path).is_absolute()
                || file.path.contains("..")
            {
                return Err(malformed(format!(
                    "{} names a file outside its folder: {:?}",
                    item.name, file.path
                )));
            }
            let pinned: Sha256Digest = file.sha256.parse().map_err(|_| {
                malformed(format!(
                    "{} pins {} with an invalid SHA-256",
                    item.name, file.path
                ))
            })?;
            let path = deps_folder.join(&file.path);
            let bytes = std::fs::read(&path).map_err(|source| BundledDepsError::Read {
                path: path.clone(),
                source,
            })?;
            let actual = Sha256Digest::of_bytes(&bytes);
            if actual != pinned {
                return Err(BundledDepsError::Changed {
                    path,
                    pinned,
                    actual,
                });
            }
            files.push(BundledFile {
                path: file.path,
                sha256: pinned,
            });
        }
        libraries.push(BundledLibrary {
            name: item.name,
            version: item.version,
            licence: item.licence,
            url: item.url,
            files,
        });
    }
    Ok(libraries)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn the_runtime_manifest_matches_every_bundled_file() {
        let libraries = runtime_libraries(&engine_dir()).unwrap();
        let names: Vec<&str> = libraries
            .iter()
            .map(|library| library.name.as_str())
            .collect();
        assert!(names.contains(&"nlohmann-json"), "{names:?}");
        assert!(libraries.iter().all(|library| !library.files.is_empty()));
    }

    #[test]
    fn an_edited_file_is_refused_with_its_hashes() {
        let folder = tempfile::tempdir().unwrap();
        std::fs::write(folder.path().join("lib.h"), b"edited\n").unwrap();
        let pinned = Sha256Digest::of_bytes(b"original\n");
        std::fs::write(
            folder.path().join("deps.json"),
            format!(
                r#"{{"schema":1,"items":[{{"name":"lib","version":"1","licence":"MIT","url":"https://example.org/lib","files":[{{"path":"lib.h","sha256":"{pinned}"}}]}}]}}"#
            ),
        )
        .unwrap();
        match libraries_in(folder.path()) {
            Err(BundledDepsError::Changed {
                pinned: refused, ..
            }) => assert_eq!(refused, pinned),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_path_leaving_the_folder_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        std::fs::write(
            folder.path().join("deps.json"),
            r#"{"schema":1,"items":[{"name":"lib","version":"1","licence":"MIT","url":"https://example.org/lib","files":[{"path":"../outside.h","sha256":"00"}]}]}"#,
        )
        .unwrap();
        assert!(matches!(
            libraries_in(folder.path()),
            Err(BundledDepsError::Malformed { .. })
        ));
    }
}
