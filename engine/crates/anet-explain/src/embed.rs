//! Embeddings on a language model (specs/0023, VEN-24): a worker thread
//! owns a context created with embeddings on and the model's own pooling,
//! embeds one input per decode from a cleared memory, and returns the
//! sequence embedding divided by its Euclidean norm, as llama-server does.

use crate::errors::{EmbedError, InitWorkerError};
use crate::llm::{ContextKind, Model, Worker, GLOBAL_INFERENCE_LOCK};
use llama_cpp_2::context::params::LlamaPoolingType;
use std::sync::mpsc;
use std::sync::Arc;
use std::thread::JoinHandle;

/// One input's unit vector and the tokens it took.
#[derive(Clone, Debug, PartialEq)]
pub struct Embedding {
    pub vector: Vec<f32>,
    pub tokens: u32,
}

struct EmbedJob {
    text: String,
    reply: mpsc::Sender<Result<Embedding, EmbedError>>,
}

/// What the worker reports once its context exists.
#[derive(Clone, Copy, Debug)]
struct WorkerFacts {
    dimensions: u32,
    context_tokens: u32,
}

/// The handle to an embedding worker; `embed` blocks for one input at a
/// time, in the order the calls arrive.
pub struct EmbeddingHandle {
    jobs: Option<mpsc::Sender<EmbedJob>>,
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
        let (jobs_tx, jobs_rx) = mpsc::channel::<EmbedJob>();
        let (started_tx, started_rx) = mpsc::channel::<Result<WorkerFacts, InitWorkerError>>();
        let worker = std::thread::Builder::new()
            .name("anet-explain embeddings".to_string())
            .spawn(move || {
                let mut worker = match EmbeddingWorker::new(&model, context_tokens) {
                    Ok(worker) => worker,
                    Err(error) => {
                        // Nobody waiting is the caller's choice; the error is
                        // theirs to read from `start`.
                        let _ = started_tx.send(Err(error));
                        return;
                    }
                };
                let _ = started_tx.send(Ok(worker.facts()));
                for job in jobs_rx {
                    // The caller may have stopped waiting; the next job
                    // still runs.
                    let _ = job.reply.send(worker.embed(&job.text));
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
        let (reply, outcome) = mpsc::channel();
        self.jobs
            .as_ref()
            .ok_or(EmbedError::WorkerGone)?
            .send(EmbedJob {
                text: text.to_string(),
                reply,
            })
            .map_err(|_| EmbedError::WorkerGone)?;
        outcome.recv().map_err(|_| EmbedError::WorkerGone)?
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
    worker: Worker<'a, ()>,
    has_memory: bool,
    dimensions: u32,
}

impl<'a> EmbeddingWorker<'a> {
    fn new(model: &'a Model, context_tokens: u32) -> Result<Self, InitWorkerError> {
        // First, so that neither the context nor any decode runs at normal
        // priority (specs/0004, CAP-6).
        crate::budget::enter_idle_class().map_err(InitWorkerError::IdleClass)?;
        let worker = Worker::new_with_type(model, context_tokens, (), ContextKind::Embedding)?;
        let pooling = worker.ctx.pooling_type();
        if matches!(
            pooling,
            LlamaPoolingType::None | LlamaPoolingType::Rank | LlamaPoolingType::Unspecified
        ) {
            return Err(InitWorkerError::NotAnEmbeddingModel(format!("{pooling:?}")));
        }
        let dimensions = u32::try_from(model.language_model.n_embd_out())
            .map_err(|_| InitWorkerError::NotAnEmbeddingModel("a negative width".to_string()))?;
        Ok(Self {
            worker,
            has_memory: model.shape().has_memory,
            dimensions,
        })
    }

    fn facts(&self) -> WorkerFacts {
        WorkerFacts {
            dimensions: self.dimensions,
            context_tokens: self.worker.ctx.n_ctx(),
        }
    }

    fn embed(&mut self, text: &str) -> Result<Embedding, EmbedError> {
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
        let token_count = u32::try_from(tokens.len())
            .map_err(|_| EmbedError::Tokenize("too many tokens".to_string()))?;
        let _inference_lock = GLOBAL_INFERENCE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // An encoder has no memory to clear, and llama.cpp's clear takes a
        // memory, so only a model with one is cleared.
        if self.has_memory {
            self.worker.ctx.clear_kv_cache();
        }
        self.worker.n_past = 0;
        self.worker.big_batch.clear();
        for (position, token) in (0i32..).zip(tokens.iter()) {
            self.worker.big_batch.add(*token, position, &[0], true)?;
        }
        self.worker.ctx.decode(&mut self.worker.big_batch)?;
        let raw = self.worker.ctx.embeddings_seq_ith(0)?;
        let norm = raw
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum::<f64>()
            .sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return Err(EmbedError::ZeroVector);
        }
        let vector = raw
            .iter()
            .map(|value| (f64::from(*value) / norm) as f32)
            .collect();
        Ok(Embedding {
            vector,
            tokens: token_count,
        })
    }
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

    /// VEN-25: an encoder's header gives a cache term of zero, so the
    /// context term is the compute and output buffers alone. Needs
    /// `ANET_TEST_EMBEDDING_MODEL`.
    #[test]
    fn an_encoder_has_no_cache_term() {
        let path = std::env::var_os("ANET_TEST_EMBEDDING_MODEL")
            .expect("Set ANET_TEST_EMBEDDING_MODEL to an embedding model's GGUF file");
        let header = anet_gguf::read(std::path::Path::new(&path)).unwrap();
        let shape = crate::memory::ModelShape::from_header(&header).unwrap();
        assert!(!shape.has_memory, "{shape:?}");
        let memory = crate::memory::context_memory(&shape, 512, 512, 1, false).unwrap();
        assert_eq!(memory.kv, 0);
        assert_eq!(memory.recurrent, 0);
        assert!(memory.compute > 0 && memory.output > 0);
        assert_eq!(memory.total(), memory.compute + memory.output);
    }
}
