//! The prose and the code the measurement reads (specs/0173, Measurement):
//! the specs and the Rust sources of this repository at fixed commits,
//! fixed again by the digest of the whole tree.

use super::seeded::SeededNumbers;
use crate::{CoverageError, io_error};
use anet_trust::Sha256Digest;
use std::path::{Path, PathBuf};

/// Of the tree `measurement/texts.sh` of the spec writes: the specs at
/// records commit fcce7bde and `engine/crates` at engine commit 0a5ce422.
pub(super) const TEXTS_SHA256: &str =
    "835de1c9a84b8e58d62baeb6eeffcc641b0dbce752b12e3f43f34a62758c991d";

pub(super) struct TextFile {
    pub(super) name: String,
    pub(super) text: String,
}

pub(super) struct Texts {
    pub(super) prose: Vec<TextFile>,
    pub(super) code: Vec<TextFile>,
    pub(super) sha256: String,
}

impl Texts {
    /// Reads `directory/prose` and `directory/code`, in the order of their
    /// paths.
    pub(super) fn read(directory: &Path) -> Result<Self, CoverageError> {
        let prose = files_below(&directory.join("prose"))?;
        let code = files_below(&directory.join("code"))?;
        let mut listing = String::new();
        for (kind, files) in [("prose", &prose), ("code", &code)] {
            for file in files {
                let digest = Sha256Digest::of_bytes(file.text.as_bytes());
                listing.push_str(&format!("{digest}  {kind}/{}\n", file.name));
            }
        }
        Ok(Self {
            prose,
            code,
            sha256: Sha256Digest::of_bytes(listing.as_bytes()).to_string(),
        })
    }

    pub(super) fn ensure_expected(&self) -> Result<(), CoverageError> {
        if self.sha256 == TEXTS_SHA256 {
            return Ok(());
        }
        Err(CoverageError::Usage(format!(
            "the texts have digest {}, and the measurement is defined on {TEXTS_SHA256}",
            self.sha256
        )))
    }
}

fn files_below(root: &Path) -> Result<Vec<TextFile>, CoverageError> {
    let mut paths = Vec::new();
    let mut folders = vec![root.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).map_err(io_error("read", &folder))? {
            let path = entry.map_err(io_error("read", &folder))?.path();
            if path.is_dir() {
                folders.push(path);
            } else {
                paths.push(path);
            }
        }
    }
    let name_of = |path: &PathBuf| {
        path.strip_prefix(root)
            .map(|name| name.to_string_lossy().replace('\\', "/"))
            .map_err(|_| CoverageError::Usage(format!("{} is outside the texts", path.display())))
    };
    let mut files = paths
        .iter()
        .map(|path| {
            Ok(TextFile {
                name: name_of(path)?,
                text: std::fs::read_to_string(path).map_err(io_error("read", path))?,
            })
        })
        .collect::<Result<Vec<_>, CoverageError>>()?;
    files.sort_by(|left, right| left.name.cmp(&right.name));
    if files.is_empty() {
        return Err(CoverageError::Usage(format!(
            "{} holds no text",
            root.display()
        )));
    }
    Ok(files)
}

/// Words that some model's vocabulary or the engine takes for a marker. The
/// engine refuses a control token in a message, so a file that spells one
/// can be asked about by none, and is left out for all models alike.
const MARKERS: [&str; 11] = [
    "<|",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<__media__>",
    "<unk>",
    "<s>",
    "</s>",
];

pub(super) fn askable<'texts>(
    files: impl IntoIterator<Item = &'texts TextFile>,
) -> Vec<&'texts TextFile> {
    files
        .into_iter()
        .filter(|file| !MARKERS.iter().any(|marker| file.text.contains(marker)))
        .collect()
}

/// One file in five is a trial's, so it asks nothing the test asks too.
const TRIAL_SHARE: usize = 5;

pub(super) fn share_of(files: &[TextFile], is_trial: bool) -> Vec<&TextFile> {
    files
        .iter()
        .enumerate()
        .filter(|(number, _)| number.is_multiple_of(TRIAL_SHARE) == is_trial)
        .map(|(_, file)| file)
        .collect()
}

/// The files in an order of their own, so a long text is not all from one
/// folder.
pub(super) fn shuffled<'texts>(
    files: impl IntoIterator<Item = &'texts TextFile>,
    seed: u64,
) -> Vec<&'texts TextFile> {
    let mut order: Vec<&TextFile> = files.into_iter().collect();
    SeededNumbers::new(seed).shuffle(&mut order);
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_that_spells_a_marker_is_asked_about_by_no_model() {
        let files = [
            "plain words with a < b and |x| x",
            "ends with <|im_end|> here",
            "<|channel|>analysis",
            "a <think> block",
            "an <__media__> place",
            "</s>",
        ]
        .map(|text| TextFile {
            name: "file".to_string(),
            text: text.to_string(),
        });
        let left: Vec<&str> = askable(&files)
            .iter()
            .map(|file| file.text.as_str())
            .collect();
        assert_eq!(left, ["plain words with a < b and |x| x"]);
    }

    #[test]
    fn a_trial_and_the_test_share_no_file() {
        let files: Vec<TextFile> = (0..11)
            .map(|number| TextFile {
                name: format!("file {number}"),
                text: String::new(),
            })
            .collect();
        let names = |is_trial| -> Vec<&str> {
            share_of(&files, is_trial)
                .iter()
                .map(|file| file.name.as_str())
                .collect()
        };
        assert_eq!(names(true), ["file 0", "file 5", "file 10"]);
        assert_eq!(names(false).len(), 8);
        assert!(names(false).iter().all(|name| !names(true).contains(name)));
    }
}
