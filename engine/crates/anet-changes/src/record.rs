//! One change as it is stored (specs/0177, CHG-15, CHG-17, CHG-27).

use anet_connections::{PlaceState, Source, SourceChange};
use anet_trust::Sha256Digest;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub(crate) const FORMAT_VERSION: u32 = 1;

/// What an answer had read when it prepared its change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadBefore {
    pub connection: String,
    pub source: Source,
}

/// A change an answer prepared, before it has a number.
#[derive(Debug, Clone)]
pub struct NewChange {
    /// The pseudonym of whoever asked, who alone decides.
    pub person: String,
    pub connection: String,
    /// The resolved path of the folder or database.
    pub place: PathBuf,
    pub read_before: Vec<ReadBefore>,
    pub change: SourceChange,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ChangeState {
    Waiting,
    BeingMade,
    Made {
        at: DateTime<Utc>,
    },
    BeingTakenBack {
        made_at: DateTime<Utc>,
    },
    /// Neither made nor not made, because another program wrote there while
    /// the engine was stopped. The contents are kept.
    Mixed {
        at: DateTime<Utc>,
        places: Vec<PlaceState>,
    },
    /// Over, and its contents are gone from the store.
    Ended {
        at: DateTime<Utc>,
        how: Ending,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ending {
    Declined,
    Expired,
    OutOfDate,
    TakenBack,
    /// The connection went, or is no longer for the person.
    Dropped,
    /// Made, and kept for as long as undo is offered.
    TooOldToTakeBack,
}

impl ChangeState {
    pub(crate) fn is_unfinished(&self) -> bool {
        matches!(self, Self::BeingMade | Self::BeingTakenBack { .. })
    }
}

/// All of a change but its contents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChangeSummary {
    pub number: u64,
    pub person: String,
    pub connection: String,
    pub place: PathBuf,
    pub prepared_at: DateTime<Utc>,
    pub state: ChangeState,
    /// Files or rows.
    pub count: usize,
    /// The files or rows by name, to find changes that touch the same ones.
    pub touches: Vec<String>,
    pub digest: Sha256Digest,
}

impl ChangeSummary {
    /// Whether both touch the same file or row, also where one was prepared
    /// through a folder inside that of the other.
    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        let is_touched = |path: PathBuf| {
            other
                .touches
                .iter()
                .any(|touched| other.place.join(touched) == path)
        };
        self.number != other.number
            && self
                .touches
                .iter()
                .any(|touched| is_touched(self.place.join(touched)))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChangeRecord {
    pub(crate) format_version: u32,
    #[serde(flatten)]
    pub summary: ChangeSummary,
    pub read_before: Vec<ReadBefore>,
    /// `None` once the change has ended.
    pub change: Option<SourceChange>,
}

impl ChangeRecord {
    pub fn new(number: u64, prepared_at: DateTime<Utc>, new: NewChange) -> Self {
        let touches = new.change.places();
        Self {
            format_version: FORMAT_VERSION,
            summary: ChangeSummary {
                number,
                digest: change_digest(number, &new.connection, &new.place, &new.change),
                person: new.person,
                connection: new.connection,
                place: new.place,
                prepared_at,
                state: ChangeState::Waiting,
                count: touches.len(),
                touches,
            },
            read_before: new.read_before,
            change: Some(new.change),
        }
    }

    /// Whether what is stored fits together: its number is the file's, and
    /// its digest that of its contents.
    pub(crate) fn is_consistent(&self, number: u64) -> bool {
        let summary = &self.summary;
        let is_ended = matches!(summary.state, ChangeState::Ended { .. });
        summary.number == number
            && match &self.change {
                Some(change) => {
                    let digest = change_digest(number, &summary.connection, &summary.place, change);
                    !is_ended && digest == summary.digest
                }
                None => is_ended,
            }
    }

    /// Ends the change and lets go of everything it held.
    pub(crate) fn end(&mut self, at: DateTime<Utc>, how: Ending) {
        self.summary.state = ChangeState::Ended { at, how };
        self.summary.place = PathBuf::new();
        self.summary.touches.clear();
        self.read_before.clear();
        self.change = None;
    }
}

/// One value for the whole change as it is shown, which a yes has to name.
pub fn change_digest(
    number: u64,
    connection: &str,
    place: &Path,
    change: &SourceChange,
) -> Sha256Digest {
    let mut whole = anet_trust::Sha256Stream::new();
    // Each piece carries its length, so no two changes give the same bytes.
    let mut add = |piece: &[u8]| {
        whole.update(&(piece.len() as u64).to_le_bytes());
        whole.update(piece);
    };
    add(&FORMAT_VERSION.to_le_bytes());
    add(&number.to_le_bytes());
    add(connection.as_bytes());
    add(place.as_os_str().as_encoded_bytes());
    change.for_each_piece(&mut add);
    whole.finish().0
}
