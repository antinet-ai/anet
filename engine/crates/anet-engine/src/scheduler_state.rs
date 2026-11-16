//! A request as the scheduler holds it, waiting or on a sequence.

use std::time::Duration;

use crate::scheduler_types::NewRequest;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Waiting {
    pub(crate) request: NewRequest,
    pub(crate) arrived_at: Duration,
    pub(crate) arrival_number: u64,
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
}
