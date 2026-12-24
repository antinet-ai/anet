//! A request as the scheduler holds it, waiting or on a sequence.

use std::time::Duration;

use crate::scheduler_types::{NewRequest, PlannedEntry, PlannedWork, RequestId};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Waiting {
    pub(crate) request: NewRequest,
    pub(crate) arrived_at: Duration,
    pub(crate) arrival_number: u64,
    pub(crate) place: PlaceInQueue,
}

/// How a request came to wait, which decides when it may go on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlaceInQueue {
    Ordinary,
    /// Suspended for a completion, whose end it waits for. No other standard
    /// request takes the sequence it had (specs/0172, FIM-33).
    BehindCompletion {
        completion: RequestId,
        since: Duration,
        sequence: u32,
    },
    /// That completion has ended.
    Next { sequence: u32 },
}

impl Waiting {
    /// The sequence kept for the request.
    pub(crate) fn kept_sequence(&self) -> Option<u32> {
        match self.place {
            PlaceInQueue::Ordinary => None,
            PlaceInQueue::BehindCompletion { sequence, .. } | PlaceInQueue::Next { sequence } => {
                Some(sequence)
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Running {
    pub(crate) request: NewRequest,
    pub(crate) arrived_at: Duration,
    pub(crate) arrival_number: u64,
    pub(crate) admission_number: u64,
    pub(crate) sequence: u32,
    /// The prompt positions the sequence held when the request took it.
    pub(crate) cached_prefix_tokens: u32,
    /// The prompt positions read after the cached prefix.
    pub(crate) prompt_tokens_read: u32,
    pub(crate) decoded_tokens: u32,
    pub(crate) cancelled: bool,
    /// How long it must still compute before it may be suspended for a
    /// completion (specs/0172, FIM-33).
    pub(crate) undisturbed_for: Duration,
}

impl Running {
    pub(crate) fn prompt_positions_held(&self) -> u32 {
        self.cached_prefix_tokens + self.prompt_tokens_read
    }

    pub(crate) fn is_decoding(&self) -> bool {
        self.prompt_positions_held() == self.request.prompt_tokens
    }

    pub(crate) fn next_position(&self) -> u32 {
        self.prompt_positions_held() + self.decoded_tokens
    }

    /// The entry that reads the next part of the prompt, at most `budget`
    /// positions of it.
    pub(crate) fn read_prompt_entry(&self, budget: u32) -> PlannedEntry {
        let remaining = self.request.prompt_tokens - self.prompt_positions_held();
        PlannedEntry {
            request: self.request.id,
            sequence: self.sequence,
            first_position: self.next_position(),
            work: PlannedWork::ReadPrompt {
                tokens: remaining.min(budget.max(1)),
            },
        }
    }

    /// The entry that decodes the answer's next token, with room for
    /// `draft_budget` drafted tokens beside it.
    pub(crate) fn decode_entry(&self, draft_budget: u32) -> PlannedEntry {
        PlannedEntry {
            request: self.request.id,
            sequence: self.sequence,
            first_position: self.next_position(),
            work: PlannedWork::DecodeNext { draft_budget },
        }
    }
}
