//! Decision and operator action records (specs/0009): every decision the
//! engine makes and every action an operator takes on it, written to a
//! security log of their own, with every sensitive field sealed under a
//! per-day key, operator identifiers replaced by keyed pseudonyms, held-out
//! cases marked at decision time, and old days shredded by removing their
//! key while the chain of hashes stays whole.

pub mod errors;
mod keys;
pub mod records;
mod sealing;
pub mod store;

pub use errors::RecordsError;
pub use keys::SiteKey;
pub use records::{
    ActionInput, ActionRecord, Answer, DecisionId, DecisionInput, DecisionRecord, InputReference,
    OperatorAction, OperatorPseudonym, ReadRecord,
};
pub use store::{DecisionRecords, HELD_OUT_ONE_IN};
