pub use anet_host::{BudgetError, UnsupportedCpuError};
use anet_lm::TokenToStringError;

use crate::drafter_fit::DrafterMismatch;
use crate::measure::MeasureError;

// Memory errors

#[derive(Debug, thiserror::Error)]
pub enum MemoryError {
    #[error("Not enough memory for context. Required: ~{:.1} GB, available: ~{:.1} GB. {suggestion}", *required_bytes as f64 / 1e9, *available_bytes as f64 / 1e9)]
    InsufficientMemory {
        required_bytes: u64,
        available_bytes: u64,
        suggestion: String,
    },

    #[error("Model does not fit in GPU memory. Required: ~{required_gb:.1} GB, available: ~{available_gb:.1} GB")]
    InsufficientGpuMemory { required_gb: f64, available_gb: f64 },

    #[error(
        "The model's weights other than its experts, and its context, need {needed_bytes} bytes on the GPU, which has {free_bytes} free (specs/0126, MOE-10)"
    )]
    CardTooSmallForNonExperts { needed_bytes: u64, free_bytes: u64 },

    #[error("GPU was requested, but no GPU device is available")]
    NoGpuDevice,

    #[error(
        "The NVIDIA driver supports CUDA up to {found_major}.{found_minor}, and this CUDA build of the engine needs {required_major}.{required_minor} or later; update the driver or run the engine's CPU build (specs/0106, CRL-6)"
    )]
    CudaDriverTooOld {
        found_major: i32,
        found_minor: i32,
        required_major: i32,
        required_minor: i32,
    },

    #[error("The NVIDIA driver did not report its CUDA version (driver error {0})")]
    CudaDriverUnreadable(i32),

    #[error("GPU device {0} chosen at load time is no longer available")]
    GpuDeviceMissing(usize),

    #[error("No CPU device is available")]
    NoCpuDevice,

    #[error("Could not read model file {path}: {source}")]
    ModelFileUnreadable {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("Invalid model architecture: {0}")]
    InvalidArchitecture(String),

    #[error("Could not read the model's GGUF header: {0}")]
    Header(#[from] anet_gguf::GgufError),

    #[error("The model's files are not one split model's parts in order: {0}")]
    Split(#[from] anet_gguf::split::SplitError),

    #[error("The model's experts were refused: {0}")]
    Experts(#[from] anet_gguf::experts::ExpertError),

    #[error("The model's metadata has no {0}")]
    MissingMetadata(String),

    #[error("The runtime cannot tell what this model takes: {0}")]
    NotMeasured(#[from] MeasureError),

    /// The runtime does not know the architecture or could not set the
    /// model up from its header (specs/0192, FAM-11).
    #[error(
        "This anet cannot load the model, whose architecture is {architecture}: {reason}. A newer anet may know it"
    )]
    NotLoadable {
        architecture: String,
        reason: String,
    },

    #[error("anet cannot serve {0} models yet: it cannot continue their conversations")]
    NotServedYet(String),

    #[error("a {0} file works beside a model and is none of its own")]
    NotAModelOfItsOwn(String),

    #[error("A memory size overflows 64 bits")]
    SizeOverflow,
}

// Model errors

#[derive(Debug, thiserror::Error)]
pub enum LoadModelError {
    #[error("The runtime could not load the drafter: {0}")]
    DrafterWeights(#[source] anet_lm::LmModelLoadError),
    #[error("The bundle's drafter cannot draft for its model: {0}")]
    DrafterDoesNotFit(#[from] DrafterMismatch),
    #[error(transparent)]
    Access(#[from] anet_trust::errors::AccessError),
    #[error("The bundle's projector was refused: {0}")]
    Projector(#[from] ProjectorError),
    #[error(
        "Bundle holds a {role} {kind:?} model, but only base explanation and embedding models can be loaded here"
    )]
    NotAnExplanationModel {
        role: anet_trust::ModelRole,
        kind: anet_trust::BundleKind,
    },
    #[error("Invalid or unsupported GGUF model: {0}")]
    InvalidModel(String),
    #[error("Channel for receiving model was closed unexpectedly")]
    ModelChannelError,
    #[error("Could not read the number of CPU cores: {0}")]
    CoreCountUnavailable(#[source] std::io::Error),
    #[error("Requested {requested} threads, but this machine has only {available} CPU cores")]
    ThreadBudgetExceedsCores { requested: u32, available: usize },
    #[error("Could not select the compute device: {0}")]
    DeviceSelection(#[from] anet_lm::LmError),
    #[error("Memory check failed: {0}")]
    Memory(#[from] MemoryError),
    #[error("The engine budget refused the load: {0}")]
    Budget(#[from] BudgetError),
    #[error("Unsupported CPU: {0}")]
    UnsupportedCpu(#[from] UnsupportedCpuError),
    #[error("Could not duplicate the verified model file's handle: {0}")]
    VerifiedFileDuplication(#[source] std::io::Error),
    #[error("Could not hand the verified model file to the runtime: {0}")]
    VerifiedFileHandoff(&'static str),
    /// A chunk of the stored model file no longer matches the digest
    /// recorded when it was verified, so nothing of it was used (specs/0137,
    /// CVL-3).
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[error("The model file (part {part} of {parts}) changed after it was verified: {failure}")]
    ChangedAfterVerification {
        part: usize,
        parts: usize,
        #[source]
        failure: anet_trust::ChunkReadError,
    },
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[error("The drafter's file changed after it was verified: {0}")]
    DrafterChangedAfterVerification(#[source] anet_trust::ChunkReadError),
    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[error("Could not open a stream over the verified model file: {0}")]
    VerifiedStream(#[source] std::io::Error),
    #[error(
        "The security log could not record the model load, so the model was not handed out: {0}"
    )]
    SecurityLog(#[from] anet_trust::errors::SecurityLogError),
    #[error("{refusal}; and the security log could not record it: {log}")]
    SecurityLogAfterRefusal {
        refusal: Box<LoadModelError>,
        #[source]
        log: anet_trust::errors::SecurityLogError,
    },
}

// Worker errors

// Generic worker errors

#[derive(Debug, thiserror::Error)]
pub enum InitWorkerError {
    #[error(transparent)]
    ToolCalls(#[from] ToolCallError),

    #[error("The drafter could not start: {0}")]
    Drafter(String),
    /// Its file is not what was verified, so the model is not loaded either.
    #[error(transparent)]
    DrafterRefused(Box<LoadModelError>),
    #[error("Context size must be greater than 0")]
    ContextSizeZero,

    #[error("Requested context of {requested} tokens exceeds the model's training context of {trained} tokens")]
    ContextExceedsModel { requested: u32, trained: u32 },

    #[error("Could not create context: {0}")]
    CreateContext(#[from] anet_lm::LmContextLoadError),

    #[error("Failed getting chat template from model: {0}")]
    ChatTemplate(#[from] SelectTemplateError),

    #[error("Failed to tokenize eos or bos tokens: {0}")]
    TokenToStringError(#[from] TokenToStringError),

    #[error("Got no response after initializing worker.")]
    NoResponse,

    #[error("Insufficient memory for context: {0}")]
    Memory(#[from] MemoryError),

    #[error("The engine budget refused the context: {0}")]
    Budget(#[from] BudgetError),

    /// specs/0191, MSR-6.
    #[error("The context was measured at {measured_bytes} bytes and takes {found_bytes}, more than was reserved for it, so it was closed again")]
    NotAsMeasured {
        measured_bytes: u64,
        found_bytes: u64,
    },

    /// KVC-10.
    #[error("The context's cache was planned with {planned:?} cells, and the runtime made it as {found:?}")]
    CellsNotAsPlanned {
        planned: anet_lm::context::params::KvCacheType,
        found: crate::context_facts::ContextFacts,
    },

    #[error("The engine planned this model's cache as {planned:?}, and the runtime made it as {found:?}. Answers could be wrong or take more memory than was reserved, so the model is not loaded")]
    CacheNotAsPlanned {
        planned: crate::context_facts::PlannedCache,
        found: crate::context_facts::ContextFacts,
    },

    #[error(
        "Could not put the inference worker in the idle scheduling class, so it refuses to run: {0}"
    )]
    IdleClass(#[source] std::io::Error),

    #[error("The worker thread could not be started: {0}")]
    Spawn(#[source] std::io::Error),

    #[error("Could not read the infill marks of the vocabulary: {0}")]
    InfillMarks(String),

    #[error("Could not look up the thinking markers in the vocabulary: {0}")]
    ThinkingMarkers(String),

    #[error(
        "The model's pooling is {0:?}, which gives no sequence embedding, so it is not an embedding model"
    )]
    NotAnEmbeddingModel(String),
    /// RRK-2: the file has no scoring head with one output.
    #[error("The model is not a reranker anet can run: {0}")]
    NotAReranker(#[from] crate::rank::RankHeadError),
    #[error("The reranker's context pools as {0}, not rank")]
    NotRankPooled(String),
    #[error("The reranker's pair format is unusable: {0}")]
    RerankFormat(String),
}

/// A conversation the chat runtime will not read. It carries no content,
/// the worker stays up, and nothing of the conversation reached the
/// context (specs/0018 CTL-2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Refusal {
    #[error(
        "A message spells a control token of the model, which only the chat template may write, so the conversation was refused"
    )]
    ControlTokenInContent,
    #[error(
        "The model's file has no chat template, so it takes no conversation; it answers text completions only"
    )]
    NoChatTemplate,
    #[error("The model carries no projector, so it takes no image or audio (specs/0026, VIS-1)")]
    MediaNotSupported,
    #[error("The model's projector reads no {kind}")]
    MediaKindNotSupported { kind: MediaKindName },
    #[error("An audio clip sampled at {found} Hz could not be resampled to the {required} Hz the projector takes")]
    AudioSampleRate { found: u32, required: u32 },
    #[error(
        "A message spells the media marker, which only the engine may write for a medium, so the conversation was refused"
    )]
    MediaMarkerInContent,
    #[error(
        "The conversation takes {tokens} tokens, more than the model's context of {context} even after dropping the earlier turns it may drop; shorten or summarise it"
    )]
    ConversationTooLong { tokens: u64, context: u32 },
    // The wording is what coding agents look for before they summarise a
    // conversation and go on (specs/0171, CDA-22).
    #[error("prompt is too long: {tokens} tokens > {context} maximum")]
    NoRoomForTheAnswer { tokens: u64, context: u32 },
    #[error(
        "Assistant message {message} of the history holds the model's reasoning markup in a form the engine cannot read; send its reasoning apart from its content"
    )]
    UnreadableReasoningInHistory { message: u32 },
    #[error(
        "A tool, a call or a result spells a token with which the model marks calls and results, which only its chat template may write, so the conversation was refused"
    )]
    ToolMarkerInToolText,
}

/// The kind of a medium, for refusals (specs/0026).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKindName {
    Image,
    Audio,
}

impl std::fmt::Display for MediaKindName {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Image => "image",
            Self::Audio => "audio",
        })
    }
}

impl Refusal {
    /// The refusal in `error` or anywhere in its chain of sources.
    pub fn found_in(error: &(dyn std::error::Error + 'static)) -> Option<Self> {
        let mut current = Some(error);
        while let Some(error) = current {
            if let Some(refusal) = error.downcast_ref::<Refusal>() {
                return Some(*refusal);
            }
            current = error.source();
        }
        None
    }
}

/// What a worker that stays up answers to a request it refused or could not
/// serve.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RequestError {
    #[error(transparent)]
    Refused(#[from] Refusal),

    #[error("{0}")]
    Failed(String),

    /// The model already has as many requests waiting as it may
    /// (specs/0063, SCH-8).
    #[error("{waiting} requests already wait for this model")]
    QueueFull { waiting: u32 },
}

impl RequestError {
    pub(crate) fn from_error(error: &(dyn std::error::Error + 'static)) -> Self {
        match Refusal::found_in(error) {
            Some(refusal) => Self::Refused(refusal),
            None => Self::Failed(error.to_string()),
        }
    }
}

// ChatWorker errors

/// Why a grammar could not be made ready for a model (specs/0063, GRD-7
/// to GRD-9).
#[derive(Debug, thiserror::Error)]
pub enum GrammarEngineError {
    #[error("Could not read a token of the vocabulary: {0}")]
    TokenBytes(#[from] anet_lm::TokenToStringError),

    #[error("Could not read the model's vocabulary for grammars: {0}")]
    Vocabulary(String),

    #[error("Could not set up the grammar engine: {0}")]
    Factory(String),

    #[error("The grammar could not be compiled: {0}")]
    Compile(String),
}

/// Why an answer that had started could not be finished, for a cause the
/// caller can act on. The worker and its model stay up (specs/0063, GRD-4
/// and GRD-13).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GenerationFailure {
    #[error(
        "the grammar of this request accepts no token at this point of the answer, so the answer cannot continue"
    )]
    GrammarAcceptsNothing,

    #[error(
        "the model ended its answer inside its thinking block, before the grammar of this request could start"
    )]
    AnswerEndedInsideThinking,

    /// A channel-format answer held a message header the engine cannot
    /// read (specs/0139, RSN-4).
    #[error("the model wrote a channel header the engine cannot read: {header:?}")]
    UnreadableChannelHeader { header: String },

    /// The model wrote a tool call its own format does not allow, or an
    /// answer the format's reader refuses (specs/0170, TCL-4 and TCL-10).
    #[error("the model wrote a tool call the engine cannot read")]
    UnreadableToolCall,

    /// The library's reader could not take the thinking of an answer apart
    /// from its text, or took back what was sent already (specs/0190,
    /// THK-6).
    #[error("the engine cannot tell the model's thinking and its answer apart")]
    UnreadableAnswer,

    /// Any other error after the prompt was read, with its cause, so the
    /// caller never takes a failed answer for a finished one (specs/0077,
    /// EFM-1).
    #[error("the answer could not be finished: {0}")]
    Interrupted(String),

    /// The answer's channel closed with no end, refusal or failure on it
    /// (specs/0077, EFM-2).
    #[error("the engine ended the answer without finishing it")]
    EndedUnfinished,
}

/// Why the text of a chosen token could not be sent.
#[derive(Debug, thiserror::Error)]
pub enum EmitError {
    #[error("the token's text could not be read: {0}")]
    Text(#[from] anet_lm::TokenToStringError),

    #[error("the answer could not be read into reasoning and answer")]
    Reasoning(#[source] GenerationFailure),

    #[error("the answer's tool calls could not be read")]
    ToolCall(#[source] GenerationFailure),
}

impl GenerationFailure {
    /// The failure in `error` or anywhere in its chain of sources.
    pub fn found_in(error: &(dyn std::error::Error + 'static)) -> Option<Self> {
        let mut current = Some(error);
        while let Some(error) = current {
            if let Some(failure) = error.downcast_ref::<GenerationFailure>() {
                return Some(failure.clone());
            }
            if let Some(TokenSelectionError::Failure(failure)) =
                error.downcast_ref::<TokenSelectionError>()
            {
                return Some(failure.clone());
            }
            current = error.source();
        }
        None
    }
}

#[derive(Debug, thiserror::Error)]
pub enum TokenSelectionError {
    #[error(transparent)]
    Failure(#[from] GenerationFailure),

    #[error("The sampling chain selected no token")]
    ChainSelectedNothing,

    /// KVC-18.
    #[error("The model's scores for the next token are not numbers")]
    ScoresAreNotNumbers,

    #[error("The grammar could not be applied: {0}")]
    Grammar(String),

    #[error("Could not look up the thinking markers in the vocabulary: {0}")]
    ThinkingMarkers(#[from] anet_lm::StringToTokenError),

    #[error(transparent)]
    ToolCalls(#[from] ToolCallError),
}

/// The step of a request with tools that failed in the model's own tool
/// format (specs/0170, TCL-10). None carries text of the conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ToolCallError {
    #[error("The model's chat template cannot render this conversation with its tools")]
    Render,
    #[error("The grammar of the tool calls cannot be built or cannot go on")]
    Grammar,
    #[error("The answer does not follow the model's tool format")]
    Answer,
    #[error("The conversation holds text the chat library cannot take")]
    Text,
    #[error("The model's vocabulary could not be read for its tool format")]
    Tokens,
}

/// Why a step over several sequences, or a change to what a sequence
/// holds, could not be done (specs/0063, SCH-3).
#[derive(Debug, thiserror::Error)]
pub enum SharedStepError {
    #[error("The drafter failed: {0}")]
    Drafter(String),
    #[error("Token {token} is not in the drafter's vocabulary")]
    DrafterCannotRead { token: i32 },

    #[error("the text has {tokens} tokens and the drafter was trained on {trained}")]
    DrafterTextTooLong { tokens: usize, trained: u32 },
    #[error("Sequence {sequence} does not exist; the context has {sequence_count} sequences")]
    UnknownSequence { sequence: u32, sequence_count: u32 },

    #[error("The step entry of sequence {sequence} has no tokens")]
    EmptyEntry { sequence: u32 },

    #[error("A sequence or position does not fit the runtime's index type")]
    PositionOutOfRange,

    #[error("Could not add a token to the step: {0}")]
    BatchAdd(#[from] anet_lm::batch::BatchAddError),

    #[error("the runtime failed computing the step: {0}")]
    Decode(#[from] anet_lm::DecodeError),

    #[error("Could not change what a sequence holds: {0}")]
    Cells(#[from] anet_lm::context::kv_cache::KvCacheConversionError),

    #[error("Could not copy a sequence's state out of or into the context: {0}")]
    SequenceState(#[from] anet_lm::StateSeqError),

    #[error("The model's memory cannot be cut at position {from_position} of sequence {sequence}")]
    CannotCutSequence { sequence: u32, from_position: u32 },

    #[error("Sequence {sequence} no longer holds the window before position {position} in its sliding-window layers, so it cannot go on from there")]
    WindowCellsLost { sequence: u32, position: u32 },

    #[error("Two sequences cannot share cells on a model with sliding-window layers")]
    WindowCellsNotShared,

    #[error("Could not tokenize the text: {0}")]
    Tokenize(#[from] anet_lm::StringToTokenError),

    #[error("The inference lock was poisoned by a panic in another step")]
    LockPoisoned,

    #[error(
        "{waiting} waiting requests can never start: none is running and the scheduler admits none of them"
    )]
    StrandedRequests { waiting: usize },

    #[error("The projector could not evaluate a media chunk: {0}")]
    Media(#[from] anet_lm::mtmd::MtmdEvalError),

    #[error("A media chunk reached a model that has no projector")]
    MediaWithoutProjector,

    #[error("The scheduler planned prompt position {index}, which the request does not have or which lies inside a media chunk")]
    PromptIndexOutOfRange { index: u32 },
}

/// Why the engine thread did not take a request (specs/0063).
#[derive(Debug, thiserror::Error)]
pub(crate) enum EngineRequestError {
    #[error(transparent)]
    Render(#[from] RenderError),

    #[error(transparent)]
    Prompt(#[from] TokenizationError),

    #[error(transparent)]
    Shift(#[from] ShiftError),

    #[error(transparent)]
    Sampler(#[from] GrammarEngineError),

    #[error(transparent)]
    ToolCalls(#[from] ToolCallError),

    #[error(transparent)]
    Refused(Refusal),

    #[error("{waiting} requests already wait for this model")]
    QueueFull { waiting: u32 },

    #[error("The scheduler refused the request: {0}")]
    Scheduler(String),

    /// The prompt opens the answer in a way the runtime's library does not
    /// know, so the answer could not be read (specs/0190, THK-6).
    #[error("The engine cannot tell where the model's thinking would begin after this prompt")]
    UnknownOpeningOfTheAnswer,
}

impl EngineRequestError {
    pub(crate) fn into_request_error(self) -> RequestError {
        match self {
            Self::QueueFull { waiting } => RequestError::QueueFull { waiting },
            Self::Refused(refusal) => RequestError::Refused(refusal),
            other => RequestError::from_error(&other),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum TokenizationError {
    #[error("Could not tokenize string: {0}")]
    StringToToken(#[from] anet_lm::StringToTokenError),

    #[error("Failed to tokenize the rendered conversation of {rendered_bytes} bytes: {error}")]
    TextTokenizationFailed {
        rendered_bytes: usize,
        error: String,
    },

    #[error("{0}")]
    Refused(#[source] Refusal),

    #[error(
        "The model's vocabulary does not hold {mark}, which its fill-in-the-middle prompt needs"
    )]
    MarkMissing { mark: &'static str },

    #[error("The model's vocabulary joins a character with the text after it, so the text after a mark cannot be read apart")]
    JoinedLoneCharacter,

    #[error("The projector could not tokenize the conversation with its media: {0}")]
    Media(#[from] anet_lm::mtmd::MtmdTokenizeError),

    #[error("Could not place a medium in a bitmap for the projector: {0}")]
    Bitmap(#[from] anet_lm::mtmd::MtmdBitmapError),

    #[error("Could not keep a media chunk: {0}")]
    Chunk(#[from] anet_lm::mtmd::MtmdInputChunkError),

    #[error(
        "The rendered conversation holds {markers} media markers for {media} media; a template may not drop or add one"
    )]
    MediaMarkerMismatch { markers: usize, media: usize },

    #[error("A medium's digest could not name its bitmap for the projector")]
    MediaIdNotText,

    #[error("The projector made a media chunk that names none of the conversation's media")]
    MediaChunkWithoutMedium,

    #[error("The projector made a media chunk that takes no position of the context, or more than it can count")]
    MediaChunkWithoutPositions,
}

#[derive(Debug, thiserror::Error)]
pub enum ShiftError {
    #[error(
        "The context is full and the conversation holds media, which a shift cannot cut (specs/0026, VIS-4)"
    )]
    MediaInHistory,

    /// The conversation cannot fit the context (specs/0052, SFT-2); carried
    /// as a source so `Refusal::found_in` finds it.
    #[error("{0}")]
    Refused(#[from] Refusal),

    /// A turn the shift found when it measured the conversation is missing
    /// when it drops; the conversation is left as it was.
    #[error("The context shift lost track of the conversation's turns: {0}")]
    Turns(&'static str),

    #[error("Could not tokenize template render {0}")]
    StringToToken(#[from] anet_lm::StringToTokenError),

    #[error("Could not render messages with template {0}")]
    TemplateRender(#[from] RenderError),

    #[error("Could not tokenize string: {0}")]
    Tokenize(#[from] TokenizationError),
}

#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    #[error(transparent)]
    ToolCalls(#[from] ToolCallError),

    #[error("Template failed to render: {0}")]
    MiniJinja(#[from] minijinja::Error),

    #[error("Could not tokenize string: {0}")]
    CreateContext(#[from] anet_lm::StringToTokenError),

    #[error("Could not tokenize string: {0}")]
    Tokenize(#[from] TokenizationError),
}

#[derive(Debug, thiserror::Error)]
pub enum SelectTemplateError {
    #[error("Lama.cpp failed fetching chat template from the model file. This is likely because you're using an older GGUF file, which might not include a chat template. For example, this is the case for most LLaMA2-based GGUF files. Try using a more recent GGUF model file. If you want to check if a given model includes a chat template, you can use the gguf-dump script from the runtime. Here is a more technical detailed error: {0}")]
    ChatTemplate(#[from] anet_lm::ChatTemplateError),

    #[error("Could not parse chat template as UTF8: {0}")]
    TemplateUtf8(#[from] std::str::Utf8Error),

    #[error("Could not detokenize string: {0}")]
    Detokenize(#[from] anet_lm::TokenToStringError),

    #[error("Could not create chat template: {0}")]
    CreateChatTemplate(#[from] minijinja::Error),
}

#[derive(Debug, thiserror::Error)]
pub enum CompletionError {
    #[error(transparent)]
    Refused(#[from] Refusal),

    #[error(transparent)]
    Failed(#[from] GenerationFailure),
}

/// Why an embedding model could not start or an input could not be
/// embedded (specs/0023, VEN-24).
#[derive(Debug, thiserror::Error)]
pub enum EmbedError {
    #[error("The input has {tokens} tokens; the model's context holds at most {limit}")]
    TooLong { tokens: usize, limit: u32 },
    #[error("The input could not be tokenized: {0}")]
    Tokenize(String),
    #[error("Could not add to batch: {0}")]
    BatchAdd(#[from] anet_lm::batch::BatchAddError),
    #[error("the runtime failed decoding: {0}")]
    Decode(#[from] anet_lm::DecodeError),
    #[error("the runtime gave no embedding: {0}")]
    Embeddings(#[from] anet_lm::EmbeddingsError),
    #[error("The model gave a zero vector, which has no direction to normalise")]
    ZeroVector,
    #[error("The embedding worker is gone")]
    WorkerGone,
    #[error("This model is loaded as a reranker, not an embedding model")]
    NotAnEmbeddingModel,
}

/// Why a bundle's `mmproj.gguf` could not be used beside its model
/// (specs/0026, VIS-1).
#[derive(Debug, thiserror::Error)]
pub enum ProjectorError {
    #[error("Could not read the projector's header: {0}")]
    Header(#[from] anet_gguf::GgufError),
    #[error("The projector's architecture is {architecture:?}, not clip")]
    NotClip { architecture: String },
    #[error("The projector's header lacks {key}")]
    MissingKey { key: &'static str },
    #[error("The projector is of the type {projector_type:?}, which this release cannot open")]
    UnknownType { projector_type: String },
    #[error("The projector reads neither images nor audio")]
    NoEncoder,
    #[error("The projector's path is not UTF-8, which the runtime needs to open it")]
    PathNotUtf8,
    #[error("A projector is one file")]
    NotOneFile,
    #[error("The projector is of the type {projector_type:?}, and this release cannot open it beside this model: {reason}")]
    DoesNotOpen {
        projector_type: String,
        /// In the runtime's words.
        reason: String,
    },
    /// A stored model is not loaded with a projector nobody judged
    /// (specs/0203, PRJ-17).
    #[error("whether the model's projector opens could not be told: {0}")]
    NotJudged(MeasureError),
    /// One of the above, for a model that is in the store (PRJ-9).
    #[error("{0}. To have the model without its projector, remove it with `anet rm`, which removes every stored version of it, and then pull it with --no-projector or import it without the projector; it then answers text only")]
    Stored(Box<ProjectorError>),
}

impl ProjectorError {
    /// As the load of a stored model tells it. Where nothing was told of the
    /// projector, removing the model is no advice.
    pub(crate) fn of_a_stored_model(self) -> Self {
        match self {
            Self::NotJudged(_) | Self::Stored(_) => self,
            told => Self::Stored(Box::new(told)),
        }
    }
}

impl MemoryError {
    /// Why there is no measurement, where that says nothing about the model:
    /// the runtime did not refuse it.
    pub fn not_measured(&self) -> Option<&MeasureError> {
        match self {
            Self::NotMeasured(MeasureError::Refused { .. }) => None,
            Self::NotMeasured(error) => Some(error),
            _ => None,
        }
    }

    /// What a measurement lacks of the engine's memory, where it was refused
    /// for that.
    pub fn lacks_room_to_measure(&self) -> Option<u64> {
        match self {
            Self::NotMeasured(MeasureError::NoRoom { needed_bytes, .. }) => Some(*needed_bytes),
            _ => None,
        }
    }
}

impl LoadModelError {
    /// As [`MemoryError::lacks_room_to_measure`], for the model or its
    /// projector.
    pub fn lacks_room_to_measure(&self) -> Option<u64> {
        match self {
            Self::Memory(error) => error.lacks_room_to_measure(),
            Self::Projector(ProjectorError::NotJudged(MeasureError::NoRoom {
                needed_bytes,
                ..
            })) => Some(*needed_bytes),
            _ => None,
        }
    }

    /// As [`MemoryError::not_measured`], for the model or its drafter.
    pub fn not_measured(&self) -> Option<&MeasureError> {
        match self {
            Self::Memory(error) | Self::DrafterDoesNotFit(DrafterMismatch::Memory(error)) => {
                error.not_measured()
            }
            Self::Projector(ProjectorError::NotJudged(error)) => Some(error),
            _ => None,
        }
    }
}
