//! The engine layer (specs/0063): the scheduling of requests onto the
//! sequences and steps of one loaded model. It holds no runtime types; a
//! runtime executes the steps it plans and reports what happened.

mod draft;
mod draft_callers;
mod draft_choice;
mod draft_shares;
mod draft_times;
mod draft_tries;
mod draft_tuner;
mod prefix_cache;
mod prefix_entries;
mod scheduler;
mod scheduler_admission;
mod scheduler_room;
mod scheduler_state;
mod scheduler_types;

pub use draft::propose_draft;
pub use draft_callers::{AnswerEnding, CallerStates, DraftCaller, SourceState};
pub use draft_times::DrafterFacts;
pub use draft_tuner::{
    DraftChance, DraftSource, DraftTuner, DraftedStep, DraftedTurn, DrafterReading, PlannedDraft,
    ReadingChance,
};
pub use prefix_cache::{
    Continuation, FEWEST_POSITIONS_WORTH_RESTORING, PrefixCache, StoredPrefix, Storing,
};
pub use prefix_entries::{Claimant, ConversationMark, EntryKind, Keeping, Suspending};
pub use scheduler::Scheduler;
pub use scheduler_types::{
    Departure, EndReason, EndedRequest, EntryOutcome, LeavingSequence, NewRequest, PlannedEntry,
    PlannedWork, RequestClass, RequestId, SchedulerSettings, SequenceKeeper, StepPlan, SubmitError,
    WindowLayers,
};

#[cfg(test)]
mod scheduler_cache_tests;
#[cfg(test)]
mod scheduler_chunk_tests;
#[cfg(test)]
mod scheduler_completion_tests;
#[cfg(test)]
mod scheduler_departure_tests;
#[cfg(test)]
mod scheduler_room_tests;
#[cfg(test)]
mod scheduler_tests;
#[cfg(test)]
mod scheduler_window_tests;
