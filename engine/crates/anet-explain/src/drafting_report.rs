//! What a running engine tells of its drafting (specs/0174, DRM-26), read
//! without waiting for the step that runs.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

pub use anet_engine::{CallerStates, DraftCaller, SourceState};

#[derive(Debug, Clone, Default)]
pub struct DraftingReport {
    pub drafted_tokens: u64,
    pub accepted_draft_tokens: u64,
    callers: Vec<CallerStates>,
}

impl DraftingReport {
    pub(crate) fn new(
        drafted_tokens: u64,
        accepted_draft_tokens: u64,
        callers: Vec<CallerStates>,
    ) -> Self {
        Self {
            drafted_tokens,
            accepted_draft_tokens,
            callers,
        }
    }

    /// Leaves only what belongs to `principal`, so no caller is shown how
    /// drafting goes for another.
    pub fn for_principal(mut self, principal: &str) -> PrincipalDrafting {
        self.callers
            .retain(|states| states.caller.principal == principal);
        PrincipalDrafting {
            drafted_tokens: self.drafted_tokens,
            accepted_draft_tokens: self.accepted_draft_tokens,
            sources: self.callers,
        }
    }
}

/// The engine's drafting as one principal may see it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrincipalDrafting {
    /// Of all principals together.
    pub drafted_tokens: u64,
    pub accepted_draft_tokens: u64,
    /// The principal's chats and its text completions, those of the two
    /// that were seen lately.
    pub sources: Vec<CallerStates>,
}

/// The last report, shared between an engine's thread and its handle.
#[derive(Debug, Clone, Default)]
pub(crate) struct LastDraftingReport(Arc<Mutex<DraftingReport>>);

impl LastDraftingReport {
    pub(crate) fn publish(&self, report: DraftingReport) {
        *self.lock() = report;
    }

    pub(crate) fn get(&self) -> DraftingReport {
        self.lock().clone()
    }

    fn lock(&self) -> MutexGuard<'_, DraftingReport> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
