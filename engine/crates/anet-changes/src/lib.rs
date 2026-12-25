//! The changes that wait for a person's yes, and those that were made and can be taken back
//! (specs/0177).
//!
//! A change is stored whole, before and after, sealed and under its number. Making it, taking it
//! back and finding out after a stop how far that got all start from what is stored here.

mod failures;
mod record;
mod store;

pub use failures::{DecisionError, StoreFailure};
pub use record::{
    ChangeRecord, ChangeState, ChangeSummary, Ending, NewChange, ReadBefore, change_digest,
};
pub use store::{ChangeStore, Direction, StoreLimits};
