use crate::arguments::resolve_threads;
use crate::errors::ConvertError;
use crate::output::{NewOutput, read_json, refuse_existing, require_file};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::token::LlamaToken;
use std::io::{BufWriter, Write};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

/// llama.cpp rounds every context up to a multiple of this many cells
/// (`GGML_PAD(n_ctx, 256)` in `llama-context.cpp` at the engine's pin).
const CONTEXT_PADDING: u32 = 256;

/// Writes the ids of each text as the engine's tokenizer gives them, with
/// no leading token and no control tokens parsed from the text, so they
/// compare with the checkpoint tokenizer's ids without special tokens.
pub fn tokenize(
    backend: &LlamaBackend,
    model_path: &Path,
    texts_path: &Path,
    output_path: &Path,
) -> Result<(), ConvertError> {
    refuse_existing(output_path)?;
    let texts: Vec<String> = read_json(texts_path)?;
    let params = LlamaModelParams::default()
        .with_vocab_only(true)
        .with_devices(&[])
        .map_err(ConvertError::ModelParams)?;
    let model = load_model(backend, model_path, &params)?;

    let mut sequences = Vec::with_capacity(texts.len());
    for (index, text) in texts.iter().enumerate() {
        let tokens = model
            .tokenize(text, false, false)
            .map_err(|source| ConvertError::Tokenize { index, source })?;
        sequences.push(tokens.iter().map(|token| token.0).collect::<Vec<i32>>());
    }
    let encoded = serde_json::to_vec(&sequences).map_err(|source| ConvertError::Json {
        path: output_path.to_path_buf(),
        source,
    })?;
    write_new_file(output_path, &encoded)
}

/// Evaluates each sequence in a context of its own, in one batch with
/// logits at every position, and writes positions × vocabulary f32 values
/// per sequence, in order.
pub fn logits(
    backend: &LlamaBackend,
    model_path: &Path,
    tokens_path: &Path,
    output_path: &Path,
    threads: Option<NonZeroU32>,
) -> Result<(), ConvertError> {
    let header_path = header_path(output_path);
    refuse_existing(output_path)?;
    refuse_existing(&header_path)?;
    let sequences: Vec<Vec<i32>> = read_json(tokens_path)?;
    let threads = resolve_threads(threads)?;
    let params = LlamaModelParams::default()
        .with_devices(&[])
        .map_err(ConvertError::ModelParams)?
        .with_n_gpu_layers(0)
        .with_use_extra_bufts(true);
    let model = load_model(backend, model_path, &params)?;
    model_vocabulary(&model)?;
    let n_vocab = model.n_vocab();
    for (sequence, tokens) in sequences.iter().enumerate() {
        check_sequence(sequence, tokens, n_vocab)?;
    }

    let values = NewOutput::beside(output_path)?;
    let file =
        std::fs::File::create(values.path()).map_err(|source| write_error(&values, source))?;
    let mut writer = BufWriter::new(file);
    let mut positions = Vec::with_capacity(sequences.len());
    for (sequence, tokens) in sequences.iter().enumerate() {
        let sequence_logits = evaluate_sequence(backend, &model, sequence, tokens, threads)?;
        for value in sequence_logits {
            writer
                .write_all(&value.to_le_bytes())
                .map_err(|source| write_error(&values, source))?;
        }
        positions.push(tokens.len());
    }
    writer
        .into_inner()
        .map_err(|error| write_error(&values, error.into_error()))?
        .sync_all()
        .map_err(|source| write_error(&values, source))?;

    let header = serde_json::json!({ "n_vocab": n_vocab, "positions": positions });
    let header_bytes = serde_json::to_vec(&header).map_err(|source| ConvertError::Json {
        path: header_path.clone(),
        source,
    })?;
    values.persist()?;
    write_new_file(&header_path, &header_bytes).inspect_err(|_| {
        // The values are only usable with their header; a run that could
        // not write it leaves neither.
        let _ = std::fs::remove_file(output_path);
    })
}

/// `<out.bin>.json`, the header beside the logits.
fn header_path(output_path: &Path) -> PathBuf {
    let mut name = output_path.as_os_str().to_os_string();
    name.push(".json");
    PathBuf::from(name)
}

fn check_sequence(sequence: usize, tokens: &[i32], n_vocab: i32) -> Result<(), ConvertError> {
    if tokens.is_empty() {
        return Err(ConvertError::EmptySequence { sequence });
    }
    if u32::try_from(tokens.len()).is_err() || i32::try_from(tokens.len()).is_err() {
        return Err(ConvertError::SequenceTooLong {
            sequence,
            length: tokens.len(),
        });
    }
    for (position, &token) in tokens.iter().enumerate() {
        if token < 0 || token >= n_vocab {
            return Err(ConvertError::TokenOutOfRange {
                sequence,
                position,
                token,
                n_vocab,
            });
        }
    }
    Ok(())
}

fn evaluate_sequence(
    backend: &LlamaBackend,
    model: &LlamaModel,
    sequence: usize,
    tokens: &[i32],
    threads: i32,
) -> Result<Vec<f32>, ConvertError> {
    let length = u32::try_from(tokens.len()).map_err(|_| ConvertError::SequenceTooLong {
        sequence,
        length: tokens.len(),
    })?;
    let context_size = length
        .div_ceil(CONTEXT_PADDING)
        .saturating_mul(CONTEXT_PADDING);
    let params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(context_size))
        .with_n_batch(length)
        .with_n_ubatch(length)
        .with_n_threads(threads)
        .with_n_threads_batch(threads);
    let mut context = model
        .new_context(backend, params)
        .map_err(|source| ConvertError::ContextLoad { sequence, source })?;
    if context.n_batch() < length || context.n_ubatch() < length {
        return Err(ConvertError::BatchNotWhole {
            sequence,
            length: tokens.len(),
            n_batch: context.n_batch(),
            n_ubatch: context.n_ubatch(),
        });
    }

    let mut batch = LlamaBatch::new(tokens.len(), 1);
    for (position, &token) in (0_i32..).zip(tokens) {
        batch
            .add(LlamaToken::new(token), position, &[0], true)
            .map_err(|source| ConvertError::BatchAdd { sequence, source })?;
    }
    context
        .decode(&mut batch)
        .map_err(|source| ConvertError::Decode { sequence, source })?;

    let mut logits = Vec::with_capacity(tokens.len().saturating_mul(model_vocabulary(model)?));
    for position in 0..batch.n_tokens() {
        logits.extend_from_slice(context.get_logits_ith(position));
    }
    Ok(logits)
}

fn model_vocabulary(model: &LlamaModel) -> Result<usize, ConvertError> {
    let n_vocab = model.n_vocab();
    match usize::try_from(n_vocab) {
        Ok(size) if size > 0 => Ok(size),
        _ => Err(ConvertError::InvalidVocabulary(n_vocab)),
    }
}

fn load_model(
    backend: &LlamaBackend,
    path: &Path,
    params: &LlamaModelParams,
) -> Result<LlamaModel, ConvertError> {
    require_file(path)?;
    LlamaModel::load_from_file(backend, path, params).map_err(|source| ConvertError::ModelLoad {
        path: path.to_path_buf(),
        source,
    })
}

fn write_new_file(path: &Path, bytes: &[u8]) -> Result<(), ConvertError> {
    let output = NewOutput::beside(path)?;
    std::fs::write(output.path(), bytes).map_err(|source| ConvertError::Io {
        action: "write",
        path: output.path().to_path_buf(),
        source,
    })?;
    output.persist()
}

fn write_error(output: &NewOutput, source: std::io::Error) -> ConvertError {
    ConvertError::Io {
        action: "write",
        path: output.path().to_path_buf(),
        source,
    }
}
