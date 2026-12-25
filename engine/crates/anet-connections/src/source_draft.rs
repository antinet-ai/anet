//! The change one answer is preparing to one connection (specs/0177, CHG-7).

use crate::change::SourceChange;
use crate::folder_draft::FolderDraft;

#[derive(Debug, Clone)]
pub enum SourceDraft {
    Folder(FolderDraft),
}

impl SourceDraft {
    /// Whether the calls of the answer still see the connection as it is.
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Folder(draft) => draft.is_empty(),
        }
    }

    /// What differs in the end, or `None` where nothing does (CHG-8).
    pub fn into_change(self) -> Option<SourceChange> {
        match self {
            Self::Folder(draft) => draft.into_change().map(SourceChange::Folder),
        }
    }
}
