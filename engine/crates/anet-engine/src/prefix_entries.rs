//! What the index of stored prefixes keeps for each state, and how the
//! store is divided (specs/0065; specs/0172, FIM-29).

use crate::scheduler_types::RequestId;

/// What a stored state was computed for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryKind {
    Chat,
    Completion,
}

/// How a sequence is to be kept.
#[derive(Debug, Clone, Copy)]
pub struct Keeping {
    pub kind: EntryKind,
    /// A position before the sequence's end that the runtime can also
    /// continue it from (specs/0129, RPR-2).
    pub rewind_position: Option<u32>,
    /// The request that waits and goes on from it (specs/0172, FIM-32).
    pub held_for: Option<RequestId>,
}

impl Keeping {
    pub fn chat() -> Self {
        Self {
            kind: EntryKind::Chat,
            rewind_position: None,
            held_for: None,
        }
    }
}

#[derive(Debug)]
pub(crate) struct Entry<K> {
    pub(crate) owner: String,
    pub(crate) kind: EntryKind,
    pub(crate) keys: Vec<K>,
    pub(crate) handle: u64,
    pub(crate) bytes: u64,
    pub(crate) last_used: u64,
    pub(crate) rewind_position: Option<usize>,
}

/// What the store may hold in all, and how much of it completions may take.
#[derive(Debug)]
pub(crate) struct Limits {
    pub(crate) bytes: u64,
    pub(crate) entries: usize,
    pub(crate) completion_bytes: u64,
    pub(crate) completion_entries: usize,
}

impl Limits {
    /// A quarter for completions, and always room for a chat beside them.
    pub(crate) fn shared(bytes: u64, entries: usize) -> Self {
        Self {
            bytes,
            entries,
            completion_bytes: bytes / 4,
            completion_entries: (entries / 4).max(2).min(entries.saturating_sub(1)),
        }
    }
}
