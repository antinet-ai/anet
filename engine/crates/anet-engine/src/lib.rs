//! The engine layer (specs/0063): the scheduling of requests onto the
//! sequences and steps of one loaded model. It holds no runtime types; a
//! runtime executes the steps it plans and reports what happened.

mod chunk_sizer;
mod scheduler;

pub use chunk_sizer::PromptChunkSizer;
pub use scheduler::{
    EndReason, EndedRequest, EntryOutcome, NewRequest, PlannedEntry, PlannedWork, RequestClass,
    RequestId, Scheduler, SchedulerSettings, StepPlan, SubmitError,
};

#[cfg(test)]
mod scheduler_tests;
