//! Why a change was not kept, made or taken back.

use crate::record::{ChangeState, Ending};
use anet_connections::ChangeFailure;
use anet_records::RecordsError;
use anet_trust::errors::{KeyError, StoreError};
use std::path::PathBuf;

/// Why the store could not do its own part.
#[derive(Debug, thiserror::Error)]
pub enum StoreFailure {
    #[error(transparent)]
    Files(#[from] StoreError),
    #[error("could not read the stored changes in {path}: {source}")]
    Unreadable {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error(transparent)]
    Key(#[from] KeyError),
    #[error(transparent)]
    Seal(#[from] RecordsError),
    #[error("could not write a change down: {0}")]
    Serialize(serde_json::Error),
    #[error(
        "stored change {0} does not open; it was damaged or altered, and nothing is done with it"
    )]
    Damaged(u64),
    #[error("{0} changes wait for a yes already; decide on some of them first")]
    TooManyWaiting(usize),
}

/// Why a yes, a no or an undo did nothing.
#[derive(Debug, thiserror::Error)]
pub enum DecisionError {
    #[error("there is no change {0}")]
    Unknown(u64),
    #[error("this cannot be done with change {number}: {}", state_words(.state))]
    WrongState { number: u64, state: ChangeState },
    #[error("change {0} is not the one that was shown; look at it again")]
    OtherDigest(u64),
    #[error("the place of the change now leads to something else, so nothing was changed")]
    LeadsElsewhere,
    #[error("the place of the change cannot be reached ({0}), so nothing was changed")]
    PlaceUnreachable(std::io::ErrorKind),
    #[error(transparent)]
    NotMade(ChangeFailure),
    #[error(transparent)]
    Store(#[from] StoreFailure),
}

fn state_words(state: &ChangeState) -> &'static str {
    match state {
        ChangeState::Waiting => "it waits for a yes",
        ChangeState::BeingMade => "it was being made when anet stopped",
        ChangeState::Made { .. } => "it was made",
        ChangeState::BeingTakenBack { .. } => "it was being taken back when anet stopped",
        ChangeState::Mixed { .. } => "it was made only in part",
        ChangeState::Ended { how, .. } => match how {
            Ending::Declined => "it was declined",
            Ending::Expired => "nobody decided in time",
            Ending::OutOfDate => "something it touches had changed",
            Ending::TakenBack => "it was taken back",
            Ending::Dropped => "its connection is gone, or no longer for the person who asked",
            Ending::TooOldToTakeBack => {
                "it was made, and what taking it back needs is kept no longer"
            }
        },
    }
}
