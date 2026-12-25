//! What one answer would do to one connection, and how it is made and taken back (specs/0177).

use crate::folder_change::FolderChange;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// How large a change may become (CHG-11).
#[derive(Debug, Clone, Copy)]
pub struct ChangeLimits {
    /// Old and new text together.
    pub text_bytes: usize,
    pub files: usize,
}

impl Default for ChangeLimits {
    fn default() -> Self {
        Self {
            text_bytes: 1024 * 1024,
            files: 100,
        }
    }
}

/// The state before and the state after of all that a change touches, and
/// nothing about how it came about.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SourceChange {
    Folder(FolderChange),
}

/// How far a change got that was being made when the engine stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Settled {
    Made,
    /// Nothing of it is made, or what was made is taken back.
    NotMade,
    Mixed(Vec<PlaceState>),
    /// The folder or database is not there now, so nothing is known.
    NotReachable,
}

/// One file or row, and which side of a change it is on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaceState {
    pub place: String,
    pub side: Side,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Before,
    After,
    /// Another program wrote there.
    Neither,
}

/// Why a change was not made. Only `Mixed` leaves something changed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ChangeFailure {
    #[error("{} changed since the change was prepared, so none of it was made{}", places.join(", "), kept_text(kept))]
    OutOfDate {
        places: Vec<String>,
        /// Files that hold what another program wrote at that very moment.
        kept: Vec<String>,
    },
    #[error("it could not be made, and nothing was changed: {}{reason}", file.as_ref().map(|file| format!("{file}: ")).unwrap_or_default())]
    Failed {
        file: Option<String>,
        /// Names no file, so that it can be logged.
        reason: String,
    },
    #[error("it was made only in part, and taking that back failed")]
    Mixed(Vec<PlaceState>),
}

fn kept_text(kept: &[String]) -> String {
    if kept.is_empty() {
        return String::new();
    }
    format!(
        "; another program wrote while it was tried, and what it wrote is kept in {}",
        kept.join(", ")
    )
}

impl SourceChange {
    /// The same change the other way round, which takes it back.
    pub fn reversed(&self) -> Self {
        match self {
            Self::Folder(change) => Self::Folder(change.reversed()),
        }
    }

    /// Makes the change whole or not at all (CHG-21, CHG-24). `mark` names
    /// the change in the files that are there only while it is made, so that
    /// [`Self::settle`] finds them after a stop.
    pub fn make(&self, source: &Path, mark: &str) -> Result<(), ChangeFailure> {
        match self {
            Self::Folder(change) => change.make(source, mark),
        }
    }

    /// Finds out how far [`Self::make`] got before the engine stopped, and
    /// takes back a part.
    pub fn settle(&self, source: &Path, mark: &str) -> Settled {
        match self {
            Self::Folder(change) => change.settle(source, mark),
        }
    }

    /// Hands over every piece of the change in a fixed order and number, for
    /// a digest that no other change gives.
    pub fn for_each_piece(&self, add: &mut dyn FnMut(&[u8])) {
        match self {
            Self::Folder(change) => {
                add(b"folder");
                for file in &change.files {
                    add(file.file.as_bytes());
                    for side in [&file.before, &file.after] {
                        add(&[u8::from(side.is_some())]);
                        add(side.as_deref().unwrap_or_default().as_bytes());
                    }
                }
            }
        }
    }

    /// The files or rows it touches, by names that are equal where two
    /// changes touch the same one.
    pub fn places(&self) -> Vec<String> {
        match self {
            Self::Folder(change) => change.files.iter().map(|file| file.file.clone()).collect(),
        }
    }
}
