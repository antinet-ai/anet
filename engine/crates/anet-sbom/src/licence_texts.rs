//! The licence texts a crate carries in its folder (specs/0181, OPR-11).

use super::graph::RegistryCrate;
use std::fs;
use std::path::{Path, PathBuf};

const LICENCE_NAMES: [&str; 8] = [
    "license",
    "licenses",
    "licence",
    "copying",
    "notice",
    "notices",
    "unlicense",
    "copyright",
];
/// Source and data files that are named after a licence and hold none.
const OTHER_FILES: [&str; 6] = ["rs", "py", "toml", "json", "yml", "html"];
const LICENCE_FOLDER: &str = "LICENSES";

/// The texts of crates whose package holds none and whose licence asks for
/// one, each for exactly this name and version (OPR-3).
const KEPT_TEXTS: [(&str, &str, &[u8]); 4] = [
    ("alloc-stdlib", "0.3.0", ALLOC_STDLIB_LICENCE),
    ("taffy", "0.17.0", TAFFY_LICENCE),
    ("uuid-simd", "0.8.0", NUGINE_SIMD_LICENCE),
    ("vsimd", "0.8.0", NUGINE_SIMD_LICENCE),
];
const ALLOC_STDLIB_LICENCE: &[u8] = include_bytes!("../deps/alloc-stdlib-0.3.0/LICENSE");
const TAFFY_LICENCE: &[u8] = include_bytes!("../deps/taffy-0.17.0/LICENSE");
const NUGINE_SIMD_LICENCE: &[u8] = include_bytes!("../deps/nugine-simd-0.8.0/LICENSE");

#[derive(Debug, thiserror::Error)]
#[error("Could not read {path}: {source}")]
pub struct UnreadableText {
    path: PathBuf,
    #[source]
    source: std::io::Error,
}

/// Every licence text in the crate's folder, by path. The file its manifest
/// names is among them and must exist.
pub fn carried_texts(package: &RegistryCrate) -> Result<Vec<Vec<u8>>, UnreadableText> {
    let mut files = Vec::new();
    collect_licence_files(&package.folder, false, &mut files)?;
    files.extend(package.licence_file.clone());
    files.sort();
    files.dedup();
    files
        .iter()
        .map(|file| fs::read(file).map_err(unreadable(file)))
        .collect()
}

pub fn kept_text(package: &RegistryCrate) -> Option<&'static [u8]> {
    KEPT_TEXTS
        .iter()
        .find(|(name, version, _)| *name == package.name && *version == package.version)
        .map(|(_, _, text)| *text)
}

fn collect_licence_files(
    folder: &Path,
    in_licence_folder: bool,
    files: &mut Vec<PathBuf>,
) -> Result<(), UnreadableText> {
    for entry in fs::read_dir(folder).map_err(unreadable(folder))? {
        let entry = entry.map_err(unreadable(folder))?;
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if entry.file_type().map_err(unreadable(&path))?.is_dir() {
            collect_licence_files(&path, in_licence_folder || name == LICENCE_FOLDER, files)?;
        } else if in_licence_folder || is_licence_file(&name) {
            files.push(path);
        }
    }
    Ok(())
}

fn is_licence_file(name: &str) -> bool {
    let lowercase = name.to_ascii_lowercase();
    let is_other_file = lowercase
        .rsplit_once('.')
        .is_some_and(|(_, extension)| OTHER_FILES.contains(&extension));
    let stem = lowercase
        .split(['-', '_', '.'])
        .next()
        .unwrap_or(&lowercase);
    LICENCE_NAMES.contains(&stem) && !is_other_file
}

fn unreadable(path: &Path) -> impl FnOnce(std::io::Error) -> UnreadableText {
    let path = path.to_path_buf();
    move |source| UnreadableText { path, source }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn licence_files_are_known_by_name() {
        for name in [
            "LICENSE",
            "LICENSE-MIT",
            "license.txt",
            "License_Apache.md",
            "COPYING",
            "NOTICE",
            "NOTICES.txt",
            "UNLICENSE",
            "COPYRIGHT",
            "LICENCE.md",
        ] {
            assert!(is_licence_file(name), "{name}");
        }
        for name in [
            "license.rs",
            "LICENSE.html",
            "licenses.json",
            "notice.py",
            "copyrights",
            "licensing.md",
            "README.md",
        ] {
            assert!(!is_licence_file(name), "{name}");
        }
    }
}
