pub use anet_host::{BudgetError, UnsupportedCpuError};
use llama_cpp_2::{context::kv_cache::KvCacheConversionError, TokenToStringError};

// Memory errors

#[derive(Debug, thiserror::Error)]
pub enum MemoryError {
    #[error("Not enough memory for context. Required: ~{required_gb:.1} GB, available: ~{available_gb:.1} GB. {suggestion}")]
    InsufficientMemory {
        required_gb: f64,
        available_gb: f64,
        suggestion: String,
    },

    #[error("Model does not fit in GPU memory. Required: ~{required_gb:.1} GB, available: ~{available_gb:.1} GB")]
    InsufficientGpuMemory { required_gb: f64, available_gb: f64 },

    #[error("GPU was requested, but no GPU device is available")]
    NoGpuDevice,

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

    #[error("The model's metadata has no {0}")]
    MissingMetadata(String),

    #[error("The memory of a {0} model cannot be estimated: its cache rules are not transcribed (specs/0022)")]
    UnsupportedArchitecture(String),

    #[error("A memory size overflows 64 bits")]
    SizeOverflow,
}

// Model errors

#[derive(Debug, thiserror::Error)]
pub enum LoadModelError {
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
    DeviceSelection(#[from] llama_cpp_2::LlamaCppError),
    #[error("Memory check failed: {0}")]
    Memory(#[from] MemoryError),
    #[error("The engine budget refused the load: {0}")]
    Budget(#[from] BudgetError),
    #[error("Unsupported CPU: {0}")]
    UnsupportedCpu(#[from] UnsupportedCpuError),
    #[error("Could not duplicate the verified model file's handle: {0}")]
    VerifiedFileDuplication(#[source] std::io::Error),
    #[error("Could not hand the verified model file to llama.cpp: {0}")]
    VerifiedFileHandoff(&'static str),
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
    #[error("Context size must be greater than 0")]
    ContextSizeZero,

    #[error("Requested context of {requested} tokens exceeds the model's training context of {trained} tokens")]
    ContextExceedsModel { requested: u32, trained: u32 },

    #[error("Could not create context: {0}")]
    CreateContext(#[from] llama_cpp_2::LlamaContextLoadError),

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

    #[error(
        "Could not put the inference worker in the idle scheduling class, so it refuses to run: {0}"
    )]
    IdleClass(#[source] std::io::Error),

    #[error("The worker thread could not be started: {0}")]
    Spawn(#[source] std::io::Error),

    #[error("Could not look up the thinking markers in the vocabulary: {0}")]
    ThinkingMarkers(String),

    #[error(
        "The model's pooling is {0:?}, which gives no sequence embedding, so it is not an embedding model"
    )]
    NotAnEmbeddingModel(String),
}

#[derive(Debug, thiserror::Error)]
pub enum SetterError {
    #[error("Worker terminated before processing setter: {0}")]
    SetterError(String),

    #[error(transparent)]
    Refused(#[from] Refusal),
}

#[derive(Debug, thiserror::Error)]
pub enum GetterError {
    #[error("Worker terminated before processing getter: {0}")]
    GetterError(String),

    #[error(transparent)]
    Request(#[from] RequestError),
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
    #[error("The model carries no projector, so it takes no image or audio (specs/0026, VIS-1)")]
    MediaNotSupported,
    #[error("The model's projector reads no {kind}")]
    MediaKindNotSupported { kind: MediaKindName },
    #[error("An audio clip is sampled at {found} Hz, but the projector takes {required} Hz")]
    AudioSampleRate { found: u32, required: u32 },
    #[error(
        "A message spells the media marker, which only the engine may write for a medium, so the conversation was refused"
    )]
    MediaMarkerInContent,
    #[error(
        "The conversation takes {tokens} tokens, more than the model's context of {context} even after dropping the earlier turns it may drop; shorten or summarise it"
    )]
    ConversationTooLong { tokens: u64, context: u32 },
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

#[derive(Debug, thiserror::Error)]
pub enum ReadError {
    #[error("Could not add to batch: {0}")]
    BatchAdd(#[from] llama_cpp_2::llama_batch::BatchAddError),

    #[error("Llama.cpp failed decoding: {0}")]
    Decode(#[from] llama_cpp_2::DecodeError),

    #[error("Could not tokenize string: {0}")]
    FailedToTokenize(#[from] TokenizationError),

    #[error("The projector could not evaluate a media chunk: {0}")]
    Media(#[from] llama_cpp_2::mtmd::MtmdEvalError),

    #[error("A media chunk reached a worker whose model has no projector")]
    MediaWithoutProjector,
}

// ChatWorker errors

#[derive(thiserror::Error, Debug)]
pub(crate) enum ChatWorkerError {
    #[error("Error initializing worker: {0}")]
    InitWorker(#[from] InitWorkerError),

    #[error("Error reading string: {0}")]
    Say(#[from] SayError),

    #[error("Init template error: {0}")]
    Template(#[from] SelectTemplateError),

    #[error("Error rendering template: {0}")]
    TemplateRender(#[from] minijinja::Error),

    #[error("Read error: {0}")]
    Read(#[from] ReadError),

    #[error("Error getting token difference: {0}")]
    Render(#[from] RenderError),

    #[error("Error removing tokens from KvCache: {0}")]
    KvCacheConversion(#[from] KvCacheConversionError),

    #[error("Error during context syncing: {0}")]
    ContextSyncError(#[from] ContextSyncError),
}

#[derive(Debug, thiserror::Error)]
pub enum WrappedResponseError {
    #[error("Error during context shift: {0}")]
    Shift(#[from] ShiftError),

    #[error("Error rendering chat history with chat template: {0}")]
    Render(#[from] RenderError),

    #[error("Error removing tokens not present in the common prefix: {0}")]
    KVCacheUpdate(#[from] KvCacheConversionError),

    #[error("Error syncing context and reading prompt: {0}")]
    ReadError(#[from] ContextSyncError),

    #[error("Error while generating response: {0}")]
    GenerateResponse(#[from] GenerateResponseError),

    #[error("Error receiving generated response: {0}")]
    Receive(#[from] std::sync::mpsc::RecvError),
}

#[derive(Debug, thiserror::Error)]
pub enum InferenceError {
    #[error("Error reading tokens: {0}")]
    Read(#[from] ReadError),

    #[error("Error while generating response: {0}")]
    GenerateResponse(#[from] GenerateResponseError),
}
#[derive(Debug, thiserror::Error)]

pub enum GenerateResponseError {
    #[error("Error removing tokens from context after context shift")]
    KVCacheUpdate(#[from] KvCacheConversionError),

    #[error("Error reading updated chat template render after context shift: {0}")]
    Read(#[from] ReadError),

    #[error("Error rendering template after context shift: {0}")]
    Render(#[from] RenderError),

    #[error("Error syncing context after context shift: {0}")]
    ReadError(#[from] ContextSyncError),

    #[error("Error during context shift: {0}")]
    Shift(#[from] ShiftError),

    #[error("Error converting token to bytes: {0}")]
    TokenToString(#[from] llama_cpp_2::TokenToStringError),

    #[error("Error while decoding next token: {0}")]
    Decoding(#[from] DecodingError),

    #[error("Context size too small to contain generated response!")]
    ContextSize,

    #[error("Invalid sampler configuration: {0}")]
    InvalidSamplerConfig(#[from] SamplerError),

    #[error("Error choosing the next token: {0}")]
    TokenSelection(#[from] TokenSelectionError),
}

/// Why a grammar could not be made ready for a model (specs/0063, GRD-7
/// to GRD-9).
#[derive(Debug, thiserror::Error)]
pub enum GrammarEngineError {
    #[error("Could not read a token of the vocabulary: {0}")]
    TokenBytes(#[from] llama_cpp_2::TokenToStringError),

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

    #[error("The grammar could not be applied: {0}")]
    Grammar(String),

    #[error("Could not look up the thinking markers in the vocabulary: {0}")]
    ThinkingMarkers(#[from] llama_cpp_2::StringToTokenError),
}

/// Why a step over several sequences, or a change to what a sequence
/// holds, could not be done (specs/0063, SCH-3).
#[derive(Debug, thiserror::Error)]
pub enum SharedStepError {
    #[error("Sequence {sequence} does not exist; the context has {sequence_count} sequences")]
    UnknownSequence { sequence: u32, sequence_count: u32 },

    #[error("The step entry of sequence {sequence} has no tokens")]
    EmptyEntry { sequence: u32 },

    #[error("A sequence or position does not fit the runtime's index type")]
    PositionOutOfRange,

    #[error("Could not add a token to the step: {0}")]
    BatchAdd(#[from] llama_cpp_2::llama_batch::BatchAddError),

    #[error("llama.cpp failed computing the step: {0}")]
    Decode(#[from] llama_cpp_2::DecodeError),

    #[error("Could not change what a sequence holds: {0}")]
    Cells(#[from] llama_cpp_2::context::kv_cache::KvCacheConversionError),

    #[error("Could not copy a sequence's state out of or into the context: {0}")]
    SequenceState(#[from] llama_cpp_2::StateSeqError),

    #[error("The model's memory cannot be cut at position {from_position} of sequence {sequence}")]
    CannotCutSequence { sequence: u32, from_position: u32 },

    #[error("Could not tokenize the text: {0}")]
    Tokenize(#[from] llama_cpp_2::StringToTokenError),

    #[error("The inference lock was poisoned by a panic in another step")]
    LockPoisoned,

    #[error(
        "{waiting} waiting requests can never start: none is running and the scheduler admits none of them"
    )]
    StrandedRequests { waiting: usize },

    #[error("The projector could not evaluate a media chunk: {0}")]
    Media(#[from] llama_cpp_2::mtmd::MtmdEvalError),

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
    Shift(#[from] ShiftError),

    #[error(transparent)]
    Sampler(#[from] SamplerError),

    #[error(transparent)]
    Refused(Refusal),

    #[error("{waiting} requests already wait for this model")]
    QueueFull { waiting: u32 },

    #[error("The scheduler refused the request: {0}")]
    Scheduler(String),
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

/// Why the next token of an answer could not be chosen or decoded.
#[derive(Debug, thiserror::Error)]
pub(crate) enum NextTokenError {
    #[error(transparent)]
    Selection(#[from] TokenSelectionError),

    #[error(transparent)]
    Decoding(#[from] DecodingError),
}

impl NextTokenError {
    pub(crate) fn failure(&self) -> Option<GenerationFailure> {
        match self {
            Self::Selection(selection_error) => selection_error.failure(),
            Self::Decoding(_) => None,
        }
    }
}

impl From<NextTokenError> for GenerateResponseError {
    fn from(error: NextTokenError) -> Self {
        match error {
            NextTokenError::Selection(selection_error) => Self::TokenSelection(selection_error),
            NextTokenError::Decoding(decoding_error) => Self::Decoding(decoding_error),
        }
    }
}

impl TokenSelectionError {
    pub(crate) fn failure(&self) -> Option<GenerationFailure> {
        match self {
            Self::Failure(failure) => Some(failure.clone()),
            Self::ChainSelectedNothing | Self::ThinkingMarkers(_) | Self::Grammar(_) => None,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SamplerError {
    #[error("Sample step is missing in the sampler! Maybe you did forget to add .sample() call?")]
    MissingSampleStep,

    #[error(transparent)]
    Grammar(#[from] GrammarEngineError),

    #[error("A grammar was given to the sampling chain as a step; it constrains the chain's choice instead")]
    GrammarInChain,

    #[error("The sampler has {count} grammar steps; a request has at most one grammar")]
    SeveralGrammars { count: usize },
}

#[derive(Debug, thiserror::Error)]
pub enum DecodingError {
    #[error("Could not add token to batch: {0}")]
    BatchAdd(#[from] llama_cpp_2::llama_batch::BatchAddError),

    #[error("Llama.cpp failed decoding: {0}")]
    Decode(#[from] llama_cpp_2::DecodeError),
}

#[derive(Debug, thiserror::Error)]
pub enum SayError {
    #[error("Error getting response: {0}")]
    Response(#[from] std::sync::mpsc::RecvError),

    #[error("Error finding token difference: {0}")]
    Render(#[from] RenderError),

    #[error("Error creating response: {0}")]
    WrappedResponse(#[from] WrappedResponseError),

    #[error("Tokenization error: {0}")]
    Tokenization(#[from] TokenizationError),

    #[error("Error generating response: {0}")]
    GenerateResponse(#[from] GenerateResponseError),
}

#[derive(Debug, thiserror::Error)]
pub enum TokenizationError {
    #[error("Could not tokenize string: {0}")]
    StringToToken(#[from] llama_cpp_2::StringToTokenError),

    #[error("Failed to tokenize the rendered conversation of {rendered_bytes} bytes: {error}")]
    TextTokenizationFailed {
        rendered_bytes: usize,
        error: String,
    },

    #[error("{0}")]
    Refused(#[source] Refusal),

    #[error("The projector could not tokenize the conversation with its media: {0}")]
    Media(#[from] llama_cpp_2::mtmd::MtmdTokenizeError),

    #[error("Could not place a medium in a bitmap for the projector: {0}")]
    Bitmap(#[from] llama_cpp_2::mtmd::MtmdBitmapError),

    #[error("Could not keep a media chunk: {0}")]
    Chunk(#[from] llama_cpp_2::mtmd::MtmdInputChunkError),

    #[error(
        "The rendered conversation holds {markers} media markers for {media} media; a template may not drop or add one"
    )]
    MediaMarkerMismatch { markers: usize, media: usize },

    #[error("A medium's digest could not name its bitmap for the projector")]
    MediaIdNotText,

    #[error("The projector made a media chunk that names none of the conversation's media")]
    MediaChunkWithoutMedium,

    #[error("The projector made a media chunk whose position count does not fit")]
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
    StringToToken(#[from] llama_cpp_2::StringToTokenError),

    #[error("Could not render messages with template {0}")]
    TemplateRender(#[from] RenderError),

    #[error("Error reading token render into model {0}")]
    KVCacheUpdate(#[from] ReadError),

    #[error("Could not tokenize string: {0}")]
    Tokenize(#[from] TokenizationError),
}

#[derive(Debug, thiserror::Error)]
pub enum ContextSyncError {
    #[error("Error removing tokens from context {0}")]
    KvCacheConversionError(#[from] KvCacheConversionError),

    #[error("Could not tokenize template render {0}")]
    StringToToken(#[from] llama_cpp_2::StringToTokenError),

    #[error("Could not render messages {0}")]
    TemplateRender(#[from] RenderError),

    #[error("Error reading token render into model {0}")]
    KVCacheUpdate(#[from] ReadError),

    #[error("Error tokenizing chunks: {0}")]
    Tokenize(#[from] TokenizationError),

    #[error("Error shifting context: {0}")]
    Shift(#[from] ShiftError),
}

#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    #[error("Template failed to render: {0}")]
    MiniJinja(#[from] minijinja::Error),

    #[error("Could not tokenize string: {0}")]
    CreateContext(#[from] llama_cpp_2::StringToTokenError),

    #[error("Could not tokenize string: {0}")]
    Tokenize(#[from] TokenizationError),
}

#[derive(Debug, thiserror::Error)]
pub enum SelectTemplateError {
    #[error("Lama.cpp failed fetching chat template from the model file. This is likely because you're using an older GGUF file, which might not include a chat template. For example, this is the case for most LLaMA2-based GGUF files. Try using a more recent GGUF model file. If you want to check if a given model includes a chat template, you can use the gguf-dump script from llama.cpp. Here is a more technical detailed error: {0}")]
    ChatTemplate(#[from] llama_cpp_2::ChatTemplateError),

    #[error("Could not parse chat template as UTF8: {0}")]
    TemplateUtf8(#[from] std::str::Utf8Error),

    #[error("Could not detokenize string: {0}")]
    Detokenize(#[from] llama_cpp_2::TokenToStringError),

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
    BatchAdd(#[from] llama_cpp_2::llama_batch::BatchAddError),
    #[error("llama.cpp failed decoding: {0}")]
    Decode(#[from] llama_cpp_2::DecodeError),
    #[error("llama.cpp gave no embedding: {0}")]
    Embeddings(#[from] llama_cpp_2::EmbeddingsError),
    #[error("The model gave a zero vector, which has no direction to normalise")]
    ZeroVector,
    #[error("The embedding worker is gone")]
    WorkerGone,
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
    #[error("The projector reads neither images nor audio")]
    NoEncoder,
    #[error("The projector's path is not UTF-8, which llama.cpp needs to open it")]
    PathNotUtf8,
    #[error("llama.cpp refused the projector beside this model: {0}")]
    Init(#[from] llama_cpp_2::mtmd::MtmdInitError),
}
