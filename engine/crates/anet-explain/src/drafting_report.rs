//! What a running engine tells of its drafting (specs/0174, DRM-26), read
//! without waiting for the step that runs.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

pub use anet_engine::{CallerStates, DraftCaller, SourceState};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DraftedTokens {
    pub drafted: u64,
    pub accepted: u64,
}

impl DraftedTokens {
    pub(crate) fn add(&mut self, further: Self) {
        self.drafted += further.drafted;
        self.accepted += further.accepted;
    }
}

#[derive(Debug, Default)]
pub struct DraftingReport {
    finished: DraftedTokens,
    callers: Vec<CallerStates>,
}

impl DraftingReport {
    /// `finished` are the tokens of answers that have ended: how often the
    /// drafts of a running answer stand tells how predictable its text is.
    pub(crate) fn new(finished: DraftedTokens, callers: Vec<CallerStates>) -> Self {
        Self { finished, callers }
    }

    /// Only what belongs to `principal`, so no caller is shown how drafting
    /// goes for another.
    pub fn for_principal(&self, principal: &str) -> PrincipalDrafting {
        PrincipalDrafting {
            finished: self.finished,
            sources: self
                .callers
                .iter()
                .filter(|states| states.caller.principal == principal)
                .cloned()
                .collect(),
        }
    }
}

/// The engine's drafting as one principal may see it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrincipalDrafting {
    /// Of all principals' answers that have ended, together.
    pub finished: DraftedTokens,
    /// The principal's chats and its text completions, those of the two
    /// that were seen lately.
    pub sources: Vec<CallerStates>,
}

/// The last report, shared between an engine's thread and its handle; none
/// from an engine that drafts nothing.
#[derive(Debug, Clone, Default)]
pub(crate) struct LastDraftingReport(Arc<Mutex<Option<Arc<DraftingReport>>>>);

impl LastDraftingReport {
    pub(crate) fn publish(&self, report: DraftingReport) {
        let earlier = self.lock().replace(Arc::new(report));
        drop(earlier);
    }

    pub(crate) fn get(&self) -> Option<Arc<DraftingReport>> {
        self.lock().clone()
    }

    fn lock(&self) -> MutexGuard<'_, Option<Arc<DraftingReport>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
