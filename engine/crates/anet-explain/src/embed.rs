//! Embeddings on a language model (specs/0023, VEN-24): a worker thread
//! owns a context created with embeddings on and the model's own pooling,
//! embeds several inputs per decode from a cleared memory, one sequence
//! each (specs/0063, KVM-1), and returns each sequence embedding divided by
//! its Euclidean norm, as lm-server does. The same worker run with rank
//! pooling scores query and document pairs on a reranker (specs/0149,
//! RRK-10; the pairs and the score are in `rank.rs`).

use crate::errors::{EmbedError, InitWorkerError};
use crate::llm::{Model, Worker, GLOBAL_INFERENCE_LOCK};
use crate::rank::{PairFormat, RankError, RankManyError, RankRequest, RankedDocument, ScoreForm};
use anet_lm::context::params::LmPoolingType;
use anet_lm::token::LmToken;
use std::num::NonZeroU32;
use std::sync::mpsc;
use std::sync::Arc;
use std::thread::JoinHandle;

/// The most inputs one decode embeds together. Each takes a sequence of
/// the context; all of them share its tokens.
pub const EMBEDDING_SEQUENCES: NonZeroU32 = NonZeroU32::new(8).expect("non-zero");

/// The input of a call that could not be embedded, and why. The inputs
/// before it were fine; none of the call's vectors is returned.
#[derive(Debug, thiserror::Error)]
#[error("input {index}: {error}")]
pub struct EmbedManyError {
    pub index: usize,
    #[source]
    pub error: EmbedError,
}

/// One input's unit vector and the tokens it took.
#[derive(Clone, Debug, PartialEq)]
pub struct Embedding {
    pub vector: Vec<f32>,
    pub tokens: u32,
}

enum PooledJob {
    Embed {
        texts: Vec<String>,
        reply: mpsc::Sender<Result<Vec<Embedding>, EmbedManyError>>,
    },
    Rank {
        request: RankRequest,
        reply: mpsc::Sender<Result<Vec<RankedDocument>, RankManyError>>,
    },
}

/// What the worker's context pools each input into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PooledKind {
    /// A vector, with the model's own pooling.
    Embedding,
    /// A reranker's score, with rank pooling.
    Ranking,
}

/// What the worker reports once its context exists.
#[derive(Clone, Copy, Debug)]
struct WorkerFacts {
    dimensions: u32,
    context_tokens: u32,
}

/// The handle to an embedding or reranking worker; a call blocks until its
/// inputs are done, in the order the calls arrive.
pub struct EmbeddingHandle {
    jobs: Option<mpsc::Sender<PooledJob>>,
    worker: Option<JoinHandle<()>>,
    facts: WorkerFacts,
}

impl std::fmt::Debug for EmbeddingHandle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("EmbeddingHandle")
            .field("dimensions", &self.facts.dimensions)
            .field("context_tokens", &self.facts.context_tokens)
            .finish_non_exhaustive()
    }
}

impl EmbeddingHandle {
    /// Starts the worker with a context of `context_tokens`, waiting for
    /// its set-up, and returns the worker's error instead of a handle whose
    /// worker is gone; a model whose pooling resolves to `none` is refused
    /// (VEN-24).
    pub fn start(model: Arc<Model>, context_tokens: u32) -> Result<Self, InitWorkerError> {
        Self::start_kind(model, context_tokens, PooledKind::Embedding)
    }

    /// Starts the worker on a reranker, refusing a model without a scoring
    /// head of one output (RRK-2) or without a usable pair format (RRK-6).
    pub fn start_reranker(model: Arc<Model>, context_tokens: u32) -> Result<Self, InitWorkerError> {
        Self::start_kind(model, context_tokens, PooledKind::Ranking)
    }

    fn start_kind(
        model: Arc<Model>,
        context_tokens: u32,
        kind: PooledKind,
    ) -> Result<Self, InitWorkerError> {
        let (jobs_tx, jobs_rx) = mpsc::channel::<PooledJob>();
        let (started_tx, started_rx) = mpsc::channel::<Result<WorkerFacts, InitWorkerError>>();
        let worker = std::thread::Builder::new()
            .name("anet-explain embeddings".to_string())
            .spawn(move || {
                let mut worker = match EmbeddingWorker::new(&model, context_tokens, kind) {
                    Ok(worker) => worker,
                    Err(error) => {
                        // Nobody waiting is the caller's choice; the error is
                        // theirs to read from `start`.
                        let _ = started_tx.send(Err(error));
                        return;
                    }
                };
                let _ = started_tx.send(Ok(worker.facts()));
                // The caller may have stopped waiting; the next job still
                // runs.
                for job in jobs_rx {
                    match job {
                        PooledJob::Embed { texts, reply } => {
                            let _ = reply.send(worker.embed_many(&texts));
                        }
                        PooledJob::Rank { request, reply } => {
                            let _ = reply.send(worker.rank(&request));
                        }
                    }
                }
            })
            .map_err(InitWorkerError::Spawn)?;
        match started_rx.recv() {
            Ok(Ok(facts)) => Ok(Self {
                jobs: Some(jobs_tx),
                worker: Some(worker),
                facts,
            }),
            Ok(Err(error)) => Err(error),
            Err(_) => Err(InitWorkerError::NoResponse),
        }
    }

    pub fn dimensions(&self) -> u32 {
        self.facts.dimensions
    }

    /// The most tokens one input may have.
    pub fn context_tokens(&self) -> u32 {
        self.facts.context_tokens
    }

    pub fn embed(&self, text: &str) -> Result<Embedding, EmbedError> {
        let mut embeddings = self
            .embed_many(&[text.to_string()])
            .map_err(|failure| failure.error)?;
        embeddings.pop().ok_or(EmbedError::WorkerGone)
    }

    /// The unit vectors of `texts`, in their order, computed several per
    /// decode.
    pub fn embed_many(&self, texts: &[String]) -> Result<Vec<Embedding>, EmbedManyError> {
        let worker_gone = || EmbedManyError {
            index: 0,
            error: EmbedError::WorkerGone,
        };
        let (reply, outcome) = mpsc::channel();
        self.jobs
            .as_ref()
            .ok_or_else(worker_gone)?
            .send(PooledJob::Embed {
                texts: texts.to_vec(),
                reply,
            })
            .map_err(|_| worker_gone())?;
        outcome.recv().map_err(|_| worker_gone())?
    }

    /// Each document's score against the query, in the documents' order,
    /// several pairs per decode (RRK-10).
    pub fn rank(&self, request: RankRequest) -> Result<Vec<RankedDocument>, RankManyError> {
        let worker_gone = || RankManyError::of_query(RankError::WorkerGone);
        let (reply, outcome) = mpsc::channel();
        self.jobs
            .as_ref()
            .ok_or_else(worker_gone)?
            .send(PooledJob::Rank { request, reply })
            .map_err(|_| worker_gone())?;
        outcome.recv().map_err(|_| worker_gone())?
    }
}

impl Drop for EmbeddingHandle {
    fn drop(&mut self) {
        drop(self.jobs.take());
        if let Some(worker) = self.worker.take() {
            // A panic in the worker has already ended it.
            let _ = worker.join();
        }
    }
}

/// The context and the facts about it; the model has no memory between
/// inputs beyond what `embed` clears.
struct EmbeddingWorker<'a> {
    worker: Worker<'a>,
    has_memory: bool,
    dimensions: u32,
    /// How a reranker's pairs are written and its outputs read; none on an
    /// embedding model.
    pairs: Option<(PairFormat, ScoreForm)>,
}

impl<'a> EmbeddingWorker<'a> {
    fn new(
        model: &'a Model,
        context_tokens: u32,
        kind: PooledKind,
    ) -> Result<Self, InitWorkerError> {
        // Before the context: rank pooling on a file without its head would
        // score with whatever the last layer holds (RRK-2).
        let score_form = match kind {
            PooledKind::Ranking => Some(model.rank_head().check()?),
            PooledKind::Embedding => None,
        };
        // First, so that neither the context nor any decode runs outside
        // the budget's scheduling class (specs/0065, PRI-2).
        model
            .budget
            .enter_compute_class()
            .map_err(InitWorkerError::IdleClass)?;
        let pooling = match score_form {
            None => LmPoolingType::Unspecified,
            Some(_) => LmPoolingType::Rank,
        };
        let worker = Worker::new_embedding(model, context_tokens, pooling)?;
        let resolved = worker.ctx.pooling_type();
        let (dimensions, pairs) = match score_form {
            None => {
                if matches!(
                    resolved,
                    LmPoolingType::None | LmPoolingType::Rank | LmPoolingType::Unspecified
                ) {
                    return Err(InitWorkerError::NotAnEmbeddingModel(format!(
                        "{resolved:?}"
                    )));
                }
                let dimensions =
                    u32::try_from(model.language_model.n_embd_out()).map_err(|_| {
                        InitWorkerError::NotAnEmbeddingModel("a negative width".to_string())
                    })?;
                (dimensions, None)
            }
            Some(form) => {
                if resolved != LmPoolingType::Rank {
                    return Err(InitWorkerError::NotRankPooled(format!("{resolved:?}")));
                }
                (1, Some((PairFormat::of(&model.language_model)?, form)))
            }
        };
        Ok(Self {
            worker,
            has_memory: model.shape().has_memory(),
            dimensions,
            pairs,
        })
    }

    fn facts(&self) -> WorkerFacts {
        WorkerFacts {
            dimensions: self.dimensions,
            context_tokens: self.worker.ctx.n_ctx(),
        }
    }

    fn tokens_of(&self, text: &str) -> Result<Vec<LmToken>, EmbedError> {
        // Special parsing off: no text can produce a control token, and the
        // vocabulary's own leading and trailing tokens are still added.
        let tokens = self
            .worker
            .ctx
            .model
            .tokenize(text, true, false)
            .map_err(|error| EmbedError::Tokenize(error.to_string()))?;
        if tokens.is_empty() {
            return Err(EmbedError::Tokenize("the input has no tokens".to_string()));
        }
        let limit = self.worker.ctx.n_ctx();
        if tokens.len() > limit as usize {
            return Err(EmbedError::TooLong {
                tokens: tokens.len(),
                limit,
            });
        }
        Ok(tokens)
    }

    /// Every input is tokenized and checked first, so a bad input fails
    /// the call before anything is computed. The inputs are then decoded
    /// in groups of as many as have a sequence and fit the context
    /// together.
    fn embed_many(&mut self, texts: &[String]) -> Result<Vec<Embedding>, EmbedManyError> {
        if self.pairs.is_some() {
            return Err(EmbedManyError {
                index: 0,
                error: EmbedError::NotAnEmbeddingModel,
            });
        }
        let mut tokenized = Vec::with_capacity(texts.len());
        for (index, text) in texts.iter().enumerate() {
            tokenized.push(
                self.tokens_of(text)
                    .map_err(|error| EmbedManyError { index, error })?,
            );
        }
        let context_tokens = self.worker.ctx.n_ctx() as usize;
        let mut embeddings = Vec::with_capacity(tokenized.len());
        for group in decode_groups(&tokenized, context_tokens) {
            let group_start = group.start;
            let outputs = decode_pooled(&mut self.worker, self.has_memory, &tokenized[group])
                .map_err(|error| EmbedManyError {
                    index: group_start,
                    error,
                })?;
            for (offset, raw) in outputs.iter().enumerate() {
                let tokens = &tokenized[group_start + offset];
                embeddings.push(unit_embedding(raw, tokens.len()).map_err(|error| {
                    EmbedManyError {
                        index: group_start + offset,
                        error,
                    }
                })?);
            }
        }
        Ok(embeddings)
    }

    /// Every pair is built and checked first, so a bad document fails the
    /// call before anything is computed, then the pairs are decoded in
    /// groups as `embed_many` decodes inputs.
    fn rank(&mut self, request: &RankRequest) -> Result<Vec<RankedDocument>, RankManyError> {
        let Some((format, form)) = &self.pairs else {
            return Err(RankManyError::of_query(RankError::NotAReranker));
        };
        let limit = self.worker.ctx.n_ctx();
        let pairs = format.pairs(self.worker.ctx.model, request, limit)?;
        let tokens: Vec<Vec<LmToken>> = pairs.iter().map(|pair| pair.tokens.clone()).collect();
        let mut ranked = Vec::with_capacity(pairs.len());
        for group in decode_groups(&tokens, limit as usize) {
            let group_start = group.start;
            let outputs = decode_pooled(&mut self.worker, self.has_memory, &tokens[group])
                .map_err(|error| RankManyError::of_query(RankError::Decode(error)))?;
            for (offset, raw) in outputs.iter().enumerate() {
                let index = group_start + offset;
                let score = crate::rank::score_of(raw, *form)
                    .map_err(|error| RankManyError::of_document(index, error))?;
                ranked.push(RankedDocument {
                    score,
                    tokens: u32::try_from(pairs[index].tokens.len()).map_err(|_| {
                        RankManyError::of_document(
                            index,
                            RankError::Tokenize("too many tokens".to_string()),
                        )
                    })?,
                    truncated: pairs[index].truncated,
                });
            }
        }
        Ok(ranked)
    }
}

/// `raw` divided by its Euclidean norm.
fn unit_embedding(raw: &[f32], tokens: usize) -> Result<Embedding, EmbedError> {
    let norm = raw
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return Err(EmbedError::ZeroVector);
    }
    Ok(Embedding {
        vector: raw
            .iter()
            .map(|value| (f64::from(*value) / norm) as f32)
            .collect(),
        tokens: u32::try_from(tokens)
            .map_err(|_| EmbedError::Tokenize("too many tokens".to_string()))?,
    })
}

/// The runs of `inputs` decoded together: each holds as many inputs, in
/// order, as have a sequence (`EMBEDDING_SEQUENCES`) and fit
/// `context_tokens` together. Every input must fit the context alone.
pub(crate) fn decode_groups(
    inputs: &[Vec<LmToken>],
    context_tokens: usize,
) -> Vec<std::ops::Range<usize>> {
    let mut groups = Vec::new();
    let mut group_start = 0;
    while group_start < inputs.len() {
        let mut group_end = group_start;
        let mut group_tokens = 0;
        while group_end < inputs.len()
            && group_end - group_start < EMBEDDING_SEQUENCES.get() as usize
            && group_tokens + inputs[group_end].len() <= context_tokens
        {
            group_tokens += inputs[group_end].len();
            group_end += 1;
        }
        groups.push(group_start..group_end);
        group_start = group_end;
    }
    groups
}

/// One decode for the inputs of `group`, the i-th in sequence i, from a
/// cleared memory, and each sequence's pooled output as the context's
/// pooling gives it: an embedding, or a reranker's head output. The
/// inference lock is held for this one step.
pub(crate) fn decode_pooled(
    worker: &mut Worker<'_>,
    has_memory: bool,
    group: &[Vec<LmToken>],
) -> Result<Vec<Vec<f32>>, EmbedError> {
    let _inference_lock = GLOBAL_INFERENCE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // An encoder has no memory to clear, and the runtime's clear takes a
    // memory, so only a model with one is cleared.
    if has_memory {
        worker.ctx.clear_kv_cache();
    }
    worker.n_past = 0;
    worker.big_batch.clear();
    for (sequence, tokens) in (0i32..).zip(group) {
        for (position, token) in (0i32..).zip(tokens.iter()) {
            worker.big_batch.add(*token, position, &[sequence], true)?;
        }
    }
    worker.ctx.decode(&mut worker.big_batch)?;
    let mut outputs = Vec::with_capacity(group.len());
    for sequence in (0i32..).take(group.len()) {
        outputs.push(worker.ctx.embeddings_seq_ith(sequence)?.to_vec());
    }
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils;

    /// VEN-24: a chat model's pooling is none, so it is refused as an
    /// embedding model.
    #[test]
    fn a_chat_model_is_not_an_embedding_model() {
        let model = test_utils::load_test_model();
        let refused = EmbeddingHandle::start(model, 512).expect_err("a chat model was accepted");
        assert!(
            matches!(refused, InitWorkerError::NotAnEmbeddingModel(_)),
            "{refused}"
        );
    }

    fn cosine(left: &Embedding, right: &Embedding) -> f32 {
        left.vector
            .iter()
            .zip(&right.vector)
            .map(|(left_value, right_value)| left_value * right_value)
            .sum()
    }

    /// specs/0063, KVM-1: 32 inputs embedded in one call give the vectors
    /// of 32 single calls; the time is checked in `anet-serve`'s
    /// `embedding_timing` test binary, alone. The vectors are not bit-equal:
    /// The runtime's kernels round differently for a batch of eight
    /// sequences than for one, which moved the cosine to 0.99988 at worst
    /// when this was measured. Needs `ANET_TEST_EMBEDDING_MODEL`.
    #[test]
    fn inputs_embedded_together_match_inputs_embedded_alone() {
        let handle = EmbeddingHandle::start(test_utils::load_test_embedding_model(), 512)
            .expect("the embedding worker starts");
        let inputs: Vec<String> = (0..32)
            .map(|index| {
                format!(
                    "Pump P-{index} was inspected on day {} and found in good order.",
                    index * 3
                )
            })
            .collect();

        let alone: Vec<Embedding> = inputs
            .iter()
            .map(|input| handle.embed(input).expect("the input is embedded"))
            .collect();
        let together = handle.embed_many(&inputs).expect("the inputs are embedded");

        assert_eq!(together.len(), alone.len());
        for (index, (one, of_many)) in alone.iter().zip(&together).enumerate() {
            assert_eq!(one.tokens, of_many.tokens, "input {index}");
            let similarity = cosine(one, of_many);
            assert!(similarity >= 0.9995, "input {index}: cosine {similarity}");
        }
    }

    /// An input's vector does not depend on what it is embedded beside:
    /// with seven copies of itself or with seven unrelated long inputs it
    /// is the same vector, so no sequence reads another's tokens.
    #[test]
    fn an_inputs_vector_does_not_depend_on_its_companions() {
        let handle = EmbeddingHandle::start(test_utils::load_test_embedding_model(), 512)
            .expect("the embedding worker starts");
        let subject = "Pump P-7 was inspected on day 21 and found in good order.".to_string();
        let unrelated = "Unrelated text about medieval poetry, gardens, rivers and the long history of bread making in mountain villages. ".repeat(3);
        let beside_copies = vec![subject.clone(); EMBEDDING_SEQUENCES.get() as usize];
        let mut beside_unrelated = vec![unrelated; EMBEDDING_SEQUENCES.get() as usize];
        beside_unrelated[0] = subject;

        let with_copies = handle.embed_many(&beside_copies).expect("embedded");
        let with_unrelated = handle.embed_many(&beside_unrelated).expect("embedded");

        let largest_difference = with_copies[0]
            .vector
            .iter()
            .zip(&with_unrelated[0].vector)
            .map(|(left, right)| (left - right).abs())
            .fold(0f32, f32::max);
        assert!(largest_difference <= 1e-5, "{largest_difference}");
    }

    /// A bad input fails the whole call and is named by its place.
    #[test]
    fn a_bad_input_among_many_is_named_by_its_index() {
        let handle = EmbeddingHandle::start(test_utils::load_test_embedding_model(), 512)
            .expect("the embedding worker starts");
        let inputs = vec![
            "A fine input.".to_string(),
            "word ".repeat(2000),
            "Another fine input.".to_string(),
        ];

        let refused = handle
            .embed_many(&inputs)
            .expect_err("the long input is refused");

        assert_eq!(refused.index, 1);
        assert!(
            matches!(refused.error, EmbedError::TooLong { .. }),
            "{refused}"
        );
    }

    /// VEN-25: an encoder's header gives a cache term of zero, so the
    /// context term is the compute and output buffers alone. Needs
    /// `ANET_TEST_EMBEDDING_MODEL`.
    #[test]
    fn an_encoder_has_no_cache_term() {
        let path = std::env::var_os("ANET_TEST_EMBEDDING_MODEL")
            .expect("Set ANET_TEST_EMBEDDING_MODEL to an embedding model's GGUF file");
        let header = anet_gguf::read(std::path::Path::new(&path)).unwrap();
        let shape = crate::memory::ModelShape::of(
            &header,
            crate::measure::WeightsPlace::Cpu { repack: true },
        )
        .unwrap();
        assert!(!shape.has_memory(), "{shape:?}");
        let layout = crate::memory::ContextLayout::chat(
            512,
            std::num::NonZeroU32::MIN,
            crate::llm::FlashAttention::On,
        );
        let memory = crate::memory::context_memory(&shape, &layout).unwrap();
        assert_eq!(memory.kv, 0);
        assert_eq!(memory.recurrent, 0);
        assert!(memory.compute > 0 && memory.output > 0);
        assert_eq!(
            memory.total(),
            memory.compute + memory.output + memory.beside_buffers
        );
    }
}
