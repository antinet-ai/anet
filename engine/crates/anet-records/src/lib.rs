//! Decision, operator action and explanation records (specs/0009 and
//! 0012): every decision the engine makes, every action an operator takes
//! on it and every explanation written for it, written to a
//! security log of their own, with every sensitive field sealed under a
//! per-day key, operator identifiers replaced by keyed pseudonyms, held-out
//! cases marked at decision time, and old days shredded by removing their
//! key while the chain of hashes stays whole.

mod decision_index;
pub mod errors;
mod keys;
pub mod records;
pub mod sealing;
pub mod store;

pub use errors::RecordsError;
pub use keys::SiteKey;
pub use records::{
    ActionInput, ActionRecord, Answer, BoardReplyRecord, DecisionId, DecisionInput, DecisionRecord,
    ExplanationOutcome, ExplanationRecord, GenerationFacts, InputReference, ModelReference,
    OperatorAction, OperatorPseudonym, ReadRecord,
};
pub use store::{DecisionRecords, HELD_OUT_ONE_IN};
