//! The changes one answer is preparing, one for each connection it asks to change (specs/0177,
//! CHG-7).

use crate::connections::ReadFailure;
use anet_changes::{NewChange, ReadBefore};
use anet_connections::{CallLimits, CallResult, ConnectedSource, SourceDraft};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
pub(crate) struct AnswerDrafts {
    /// The tools that prepare a change, by connection, as this answer was
    /// offered them.
    changing_tools: BTreeMap<String, BTreeSet<String>>,
    drafts: BTreeMap<String, Draft>,
    /// Connections the answer asked to change, whether or not it could.
    asked_to_change: BTreeSet<String>,
}

#[derive(Debug, Clone)]
struct Draft {
    place: PathBuf,
    changes: SourceDraft,
    read_before: Vec<ReadBefore>,
}

/// One connection an answer asked to change, and what there is to keep.
pub(crate) struct FinishedDraft {
    pub connection: String,
    pub change: Option<NewChange>,
}

impl AnswerDrafts {
    pub fn new(changing_tools: BTreeMap<String, BTreeSet<String>>) -> Self {
        Self {
            changing_tools,
            ..Self::default()
        }
    }

    pub fn prepares(&self, connection: &str, tool: &str) -> bool {
        self.changing_tools
            .get(connection)
            .is_some_and(|tools| tools.contains(tool))
    }

    /// Whether a call to this connection sees more than what is there.
    pub fn holds_changes_to(&self, connection: &str) -> bool {
        self.drafts
            .get(connection)
            .is_some_and(|draft| !draft.changes.is_empty())
    }

    pub fn asked_to_change(&self) -> bool {
        !self.asked_to_change.is_empty()
    }

    pub fn note_asked(&mut self, connection: &str) {
        self.asked_to_change.insert(connection.to_string());
    }

    /// What the answer has read up to now counts as read before its change.
    pub fn note_read_before(&mut self, connection: &str, read: Vec<ReadBefore>) {
        if let Some(draft) = self.drafts.get_mut(connection) {
            draft.read_before = read;
        }
    }

    /// Goes back to `earlier`, for a call whose result could not be given.
    pub fn go_back_to(&mut self, earlier: Self) {
        self.drafts = earlier.drafts;
    }

    pub fn call(
        &mut self,
        connection: &str,
        place: &Path,
        source: &ConnectedSource,
        (tool, arguments): (&str, &Value),
        limits: &CallLimits,
    ) -> Result<CallResult, ReadFailure> {
        let draft = match self.drafts.get_mut(connection) {
            Some(draft) if draft.place != place => return Err(ReadFailure::Gone),
            Some(draft) => draft,
            None => {
                let Some(changes) = source.new_draft() else {
                    return source
                        .call(tool, arguments, limits)
                        .map_err(ReadFailure::Call);
                };
                self.drafts.entry(connection.to_string()).or_insert(Draft {
                    place: place.to_path_buf(),
                    changes,
                    read_before: Vec::new(),
                })
            }
        };
        source
            .call_preparing(tool, arguments, limits, &mut draft.changes)
            .map_err(ReadFailure::Call)
    }

    /// Everything the answer asked to change, for the person with this
    /// pseudonym.
    pub fn finish(&mut self, person: &str) -> Vec<FinishedDraft> {
        let mut drafts = std::mem::take(&mut self.drafts);
        std::mem::take(&mut self.asked_to_change)
            .into_iter()
            .map(|connection| {
                let change = drafts.remove(&connection).and_then(|draft| {
                    Some(NewChange {
                        person: person.to_string(),
                        connection: connection.clone(),
                        place: draft.place,
                        read_before: draft.read_before,
                        change: draft.changes.into_change()?,
                    })
                });
                FinishedDraft { connection, change }
            })
            .collect()
    }

    pub fn drop_all(&mut self) {
        self.drafts.clear();
        self.asked_to_change.clear();
    }
}
