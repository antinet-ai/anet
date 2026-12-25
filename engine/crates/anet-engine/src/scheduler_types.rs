//! What requests, plans and outcomes look like between the scheduler and
//! the runtime that executes its steps (specs/0063).

use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RequestId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestClass {
    /// A request whose answer must not depend on other requests: admitted
    /// first (SCH-6) and computed in steps that hold nothing else (REP-1).
    Exact,
    Standard,
    /// Text for the place where a person types: admitted before standard
    /// requests, which make room for it (specs/0172, FIM-30 to FIM-34).
    Completion,
}

#[derive(Debug, Clone)]
pub struct SchedulerSettings {
    pub sequence_count: u32,
    /// Whether the context has one sequence more, after the others, that
    /// completions alone may use (specs/0172, FIM-30).
    pub has_completion_sequence: bool,
    pub context_cells: u32,
    /// The most requests that may wait; one more is refused (SCH-8).
    pub max_waiting: u32,
    /// After this long a waiting request goes before every later arrival
    /// (SCH-7).
    pub waiting_limit: Duration,
    /// The cells kept free for a request's answer at admission, where its
    /// own token limit is not smaller (SCH-9).
    pub output_reserve_cells: u32,
    /// The most prompt tokens one step reads while some request is
    /// decoding and waits on the step for its next token (specs/0117,
    /// PRC-2).
    pub prompt_chunk_beside_answers: u32,
    /// The most prompt tokens one step reads while no request is
    /// decoding: the size the runtime computes in at once (PRC-1).
    pub prompt_chunk_without_answers: u32,
    /// The most tokens that may be drafted beside a request's next token
    /// in one step (SPD-1); 0 switches drafting off.
    pub max_draft_tokens: u32,
    /// Set for a model with sliding-window layers.
    pub window_layers: Option<WindowLayers>,
}

/// What a step must respect on a model with sliding-window layers
/// (specs/0173, KVC-4). They hold little more than the window of each
/// sequence, and a second micro-batch of a step may be written over cells
/// that a sequence still needs once its rejected drafts are cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowLayers {
    /// The tokens the runtime computes in at once.
    pub micro_batch: u32,
    /// The model has recurrent layers too, for which the runtime splits a
    /// step of several sequences into more than one micro-batch.
    pub beside_recurrent_layers: bool,
}

impl WindowLayers {
    /// The drafts a step may carry in all, beside the next tokens of
    /// `decoding` answers. A waiting prompt keeps half the micro-batch, or
    /// what the next tokens leave of it.
    pub(crate) fn most_drafts(&self, decoding: u32, prompts_waiting: u32) -> u32 {
        if self.beside_recurrent_layers && decoding + prompts_waiting > 1 {
            return 0;
        }
        let left = self.micro_batch.saturating_sub(decoding);
        if prompts_waiting == 0 {
            left
        } else {
            left.saturating_sub(self.micro_batch.div_ceil(2))
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct NewRequest {
    pub id: RequestId,
    pub class: RequestClass,
    /// The positions of the whole prompt, cached or not.
    pub prompt_tokens: u32,
    /// The context cells the whole prompt takes. A medium under M-RoPE takes more cells than
    /// positions, so fitting is counted in cells and reading progress in positions (specs/0144,
    /// LCF-12).
    pub prompt_cells: u32,
    /// The most tokens the answer may have. A completion may have none: it
    /// ends once its prompt is read (specs/0172, FIM-12).
    pub output_limit: u32,
}

/// How a request left its sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Departure {
    /// Its answer ended; what the sequence holds is worth keeping.
    Ended,
    /// It was suspended to free cells and will ask for its prefix again.
    Suspended,
    /// It was suspended for a completion and goes on from what its sequence
    /// holds (specs/0172, FIM-32).
    MadeRoom,
    /// Its caller left before the answer ended; the positions it read serve
    /// that caller's next request (specs/0172, FIM-28).
    Abandoned,
    /// It failed, or its model is being unloaded; nothing of it is kept.
    Cancelled,
}

/// A sequence with what it holds for a request that is to leave it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeavingSequence {
    pub request: RequestId,
    pub sequence: u32,
    pub positions: u32,
}

/// What the runtime does for the scheduler when requests take and leave
/// sequences, and the prefix cache it keeps behind them (PCH-1, PCH-4).
/// Every call takes effect at once, before the planned step runs.
pub trait SequenceKeeper {
    /// The context cells held by cached prefixes and by no request.
    fn cached_cells(&self) -> u64;
    /// Evicts cached prefixes until at least `cells` are free or nothing
    /// is left to evict. Returns the cells freed.
    fn release_cached_cells(&mut self, cells: u64) -> u64;
    /// The longest cached prefix `request` could start from, for the
    /// admission order (SCH-6).
    fn cached_prefix_of(&mut self, request: RequestId) -> u32;
    /// Gives the empty `sequence` to `request` with its longest cached
    /// prefix in it, and returns that prefix's length.
    fn start_sequence(&mut self, request: RequestId, sequence: u32) -> u32;
    /// Takes `sequence`, holding `positions` positions, back from
    /// `request`, and leaves it empty.
    fn end_sequence(&mut self, request: RequestId, sequence: u32, positions: u32, how: Departure);
    /// Counts the token that `request`, just suspended inside its answer,
    /// chose and did not decode to what it reads when it goes on, so that
    /// it goes on from the end of what its sequence held. Returns how many
    /// tokens that is.
    fn read_chosen_token_again(&mut self, request: RequestId) -> u32;
    /// Whether all of `leaving`, suspended now, would go on from what their
    /// sequences hold (specs/0172, FIM-32).
    fn can_keep_all(&mut self, leaving: &[LeavingSequence]) -> bool;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SubmitError {
    #[error("{waiting} requests already wait for this model")]
    QueueFull { waiting: u32 },
    #[error(
        "the prompt and one answer token need {needed} context cells; the context has {context_cells}"
    )]
    NeverFits { needed: u64, context_cells: u32 },
    #[error("the request has no prompt token to read, so there is nothing to answer from")]
    NothingToRead,
    #[error("the request's token limit is zero")]
    NoOutputAllowed,
    #[error("request {0:?} is already known to the scheduler")]
    DuplicateRequest(RequestId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlannedWork {
    /// Read `tokens` prompt positions from the entry's first position on.
    ReadPrompt { tokens: u32 },
    /// Decode the token the runtime chose from the request's last logits,
    /// and with it at most `draft_budget` drafted tokens to verify.
    DecodeNext { draft_budget: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedEntry {
    pub request: RequestId,
    pub sequence: u32,
    /// The context position of the entry's first token in its sequence.
    pub first_position: u32,
    pub work: PlannedWork,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndReason {
    Finished,
    OutputLimit,
    /// No cell could be freed for the request's next token.
    ContextFull,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EndedRequest {
    pub request: RequestId,
    pub reason: EndReason,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepPlan {
    /// Requests taken out of the context to free cells (SCH-10). Each
    /// waits again and will read what its cached prefix does not cover.
    pub suspended: Vec<RequestId>,
    pub ended: Vec<EndedRequest>,
    pub entries: Vec<PlannedEntry>,
    /// The tokens a drafter that reads the text itself may read in this
    /// step to catch up with its answers (specs/0174, DRM-42).
    pub most_drafter_reading: u32,
}

impl StepPlan {
    pub fn prompt_tokens(&self) -> u32 {
        self.entries
            .iter()
            .map(|entry| match entry.work {
                PlannedWork::ReadPrompt { tokens } => tokens,
                PlannedWork::DecodeNext { .. } => 0,
            })
            .sum()
    }
}

/// What became of a planned entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryOutcome {
    /// Prompt positions were read. The runtime may read fewer than
    /// planned, or more where a piece of the prompt cannot be divided.
    PromptRead { tokens: u32 },
    /// The request's next token and the drafted tokens the model agreed
    /// with were decoded into its sequence: `tokens` in all, at least 1.
    Decoded { tokens: u32 },
    /// The request's answer ended, so nothing was decoded.
    Finished,
}
