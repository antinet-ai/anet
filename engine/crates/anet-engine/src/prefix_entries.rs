//! What the index of stored prefixes keeps for each state, and how the
//! store is divided (specs/0065; specs/0172, FIM-29; specs/0176).

use crate::prefix_cache::Continuation;
use crate::scheduler_types::RequestId;

/// What a stored state was computed for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryKind {
    Chat,
    Completion,
}

/// For whom room is made in the store, which decides what may go for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Claimant {
    Chat,
    /// A chat whose request waits for a completion and goes on afterwards
    /// (specs/0172, FIM-55).
    SuspendedChat,
    Completion,
}

impl From<EntryKind> for Claimant {
    fn from(kind: EntryKind) -> Self {
        match kind {
            EntryKind::Chat => Self::Chat,
            EntryKind::Completion => Self::Completion,
        }
    }
}

/// What a request that is about to be suspended would leave in the store.
#[derive(Debug, Clone)]
pub struct Suspending<'a, K> {
    pub owner: &'a str,
    pub keys: Vec<K>,
    pub bytes: u64,
}

/// What tells a later request that a stored state belongs to its
/// conversation (specs/0176, RDO-4 and RDO-7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConversationMark {
    /// Where the newest message of the prompt ended, before the opening of
    /// the answer.
    pub message_end: u32,
    /// The time the conversation was rendered with, in seconds since 1970.
    pub rendered_at: i64,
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
    /// `None` for a state stored on the way through a prompt.
    pub conversation: Option<ConversationMark>,
}

impl Keeping {
    pub fn chat() -> Self {
        Self {
            kind: EntryKind::Chat,
            rewind_position: None,
            held_for: None,
            conversation: None,
        }
    }

    pub fn claimant(&self) -> Claimant {
        match (self.kind, self.held_for) {
            (EntryKind::Chat, Some(_)) => Claimant::SuspendedChat,
            (kind, _) => kind.into(),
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
    /// When a completion last started from it, or when it was kept.
    pub(crate) last_completion: u64,
    pub(crate) rewind_position: Option<usize>,
    pub(crate) conversation: Option<ConversationMark>,
    /// What the engine had computed after `keys`, where the state was cut.
    pub(crate) computed_after: Vec<K>,
}

impl<K: PartialEq> Entry<K> {
    /// Whether nothing has to be stored for a state of `owner` that holds
    /// `keys`, because a request goes on from this entry as well.
    pub(crate) fn serves_as(
        &self,
        owner: &str,
        kind: EntryKind,
        keys: &[K],
        continuation: Continuation,
    ) -> bool {
        self.owner == owner
            && self.kind == kind
            && self.keys.starts_with(keys)
            && (continuation == Continuation::AtAnyPosition || self.keys.len() == keys.len())
    }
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
