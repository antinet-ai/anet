use crate::arguments::USAGE;
use llama_cpp_2::llama_batch::BatchAddError;
use llama_cpp_2::{
    DecodeError, LlamaContextLoadError, LlamaCppError, LlamaModelLoadError, StringToTokenError,
};
use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum ConvertError {
    #[error("{0}\n\n{USAGE}")]
    Usage(String),
    #[error("Could not {action} {path}: {source}")]
    Io {
        action: &'static str,
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{path} is not the JSON the command expects: {source}")]
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error("{path} exists; anet-convert never overwrites a file")]
    OutputExists { path: PathBuf },
    #[error("{path} is not a file")]
    InputMissing { path: PathBuf },
    #[error("The path {path} cannot be handed to llama.cpp: {reason}")]
    UnusablePath { path: PathBuf, reason: &'static str },
    #[error(
        "{name} needs an importance matrix, which this tool does not take (specs/0027 leaves importance-matrix types out of scope)"
    )]
    ImportanceMatrixRequired { name: String },
    #[error("{name} is not a quantization type; use one of Q4_0, Q4_K_M, Q5_K_M, Q6_K or Q8_0")]
    UnknownQuantizationType { name: String },
    #[error("llama.cpp could not quantize {input} (llama_model_quantize returned {status})")]
    QuantizeFailed { input: PathBuf, status: u32 },
    #[error("Could not count the machine's cores: {0}")]
    CoreCountUnavailable(std::io::Error),
    #[error("--threads {requested} exceeds the machine's {available} cores")]
    ThreadsExceedCores { requested: u32, available: usize },
    #[error("Could not start llama.cpp: {0}")]
    Backend(LlamaCppError),
    #[error("Could not set the model's devices: {0}")]
    ModelParams(LlamaCppError),
    #[error("llama.cpp could not load {path}: {source}")]
    ModelLoad {
        path: PathBuf,
        source: LlamaModelLoadError,
    },
    #[error("Could not tokenize text {index}: {source}")]
    Tokenize {
        index: usize,
        source: StringToTokenError,
    },
    #[error("Sequence {sequence} is empty")]
    EmptySequence { sequence: usize },
    #[error("Sequence {sequence} has {length} tokens, more than one llama.cpp batch can hold")]
    SequenceTooLong { sequence: usize, length: usize },
    #[error(
        "Sequence {sequence} has token {token} at position {position}, outside the model's vocabulary of {n_vocab}"
    )]
    TokenOutOfRange {
        sequence: usize,
        position: usize,
        token: i32,
        n_vocab: i32,
    },
    #[error("The model reports a vocabulary of {0} tokens")]
    InvalidVocabulary(i32),
    #[error("Could not create a context for sequence {sequence}: {source}")]
    ContextLoad {
        sequence: usize,
        source: LlamaContextLoadError,
    },
    #[error(
        "llama.cpp gave sequence {sequence} a batch of {n_batch} and a micro-batch of {n_ubatch}, not its {length} tokens in one"
    )]
    BatchNotWhole {
        sequence: usize,
        length: usize,
        n_batch: u32,
        n_ubatch: u32,
    },
    #[error("Could not add a token of sequence {sequence} to its batch: {source}")]
    BatchAdd {
        sequence: usize,
        source: BatchAddError,
    },
    #[error("llama.cpp could not decode sequence {sequence}: {source}")]
    Decode {
        sequence: usize,
        source: DecodeError,
    },
}
