//! The worker process (specs/0028): the language-model runtime with
//! nothing else. It is started by the service with a private channel as
//! its standard input, takes verified files and requests from it, and
//! holds no key and opens no file of the engine's state (WRK-3).

use super::lifetime::{WorkGuard, WorkerLifetime};
use super::protocol::{
    PROTOCOL_VERSION, Packet, PacketLimits, ProtocolError, ServiceMessage, WireDevice,
    WireEngineSettings, WireFile, WireIdentity, WireModelKind, WireProjector, WireProjectorFacts,
    WireRankFault, WireRankedDocument, WorkerMessage, decode_completion, samples_to_bytes,
};
use super::transport::{ChannelWriter, ReceivedDescriptor, inherited_channel};
use anet_explain::EngineBudget;
use anet_explain::chat::{AnswerPiece, CompletionRequest};
use anet_explain::embed::EmbeddingHandle;
use anet_explain::engine_loop::{EngineCompletion, ModelEngine, RequestId};
use anet_explain::errors::{
    CompletionError, EmbedError, InitWorkerError, LoadModelError, RequestError,
};
use anet_explain::llm::{
    ComputeDevice, ContextUse, ModelFiles, ProjectorFile, ServingContext, load_files,
};
use anet_explain::rank::RankRequest;
use anet_host::{ProcessIdentity, ProcessWatch, ProcessWatchError};
use anet_trust::Sha256Digest;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

const SERVICE_WATCH_INTERVAL: Duration = Duration::from_millis(500);
const DRAIN_DEADLINE: Duration = Duration::from_secs(5);
const EXIT_NO_SERVICE: i32 = 3;

/// What the worker accepts from the service in one packet. The service
/// has already bounded every request it forwards (specs/0015 SRV-11,
/// specs/0026), so this only stops a runaway length: the system prompt and
/// history as one part, and one part per medium.
const SERVICE_PACKET_LIMITS: PacketLimits = PacketLimits {
    max_bytes: 4 << 30,
    max_parts: 1 + 64,
};

#[derive(Debug, thiserror::Error)]
enum WorkerError {
    #[error("The channel from the service could not be used: {0}")]
    Channel(#[source] std::io::Error),
    #[error(transparent)]
    Protocol(#[from] ProtocolError),
    #[error("The service sent {0}, which the worker does not expect here")]
    Unexpected(&'static str),
    #[error("The service asked to unload model {0:?} while its load is in progress")]
    UnloadDuringLoad(String),
    #[error("The service that started the worker could not be watched: {0}")]
    ServiceWatch(#[from] ProcessWatchError),
    #[error("The budget the service sent cannot be used: {0}")]
    Budget(#[from] anet_host::BudgetError),
    #[error("A thread could not be started: {0}")]
    Thread(#[source] std::io::Error),
    #[error("The forwarding runtime could not be built: {0}")]
    Runtime(#[source] std::io::Error),
}

enum LoadedModel {
    Chat(ModelEngine),
    Embedding(Arc<EmbeddingHandle>),
    Ranking(Arc<EmbeddingHandle>),
}

struct Worker {
    budget: Arc<EngineBudget>,
    writer: Mutex<ChannelWriter>,
    lifetime: WorkerLifetime,
    models: Mutex<HashMap<String, LoadedModel>>,
    /// The completions in progress, by the request that started each: the
    /// model's engine and the number it gave the completion.
    generating: Mutex<HashMap<u64, (ModelEngine, RequestId)>>,
    /// Held for a whole load, so what one load reserved can be read from
    /// the budget.
    loading: Mutex<()>,
    /// The names of the loads received and not yet answered.
    loads_in_progress: Arc<LoadsInProgress>,
    forwarding: tokio::runtime::Runtime,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The models whose load the worker received and has not answered. The
/// service never unloads a model it is loading, so an unload of one breaks
/// the protocol: answering it would leave the model loaded once its load
/// ends (specs/0144, LCF-25).
#[derive(Default)]
struct LoadsInProgress {
    names: Mutex<Vec<String>>,
}

/// One load in progress, which ends when this is dropped.
struct LoadInProgress {
    loads: Arc<LoadsInProgress>,
    name: String,
}

impl LoadsInProgress {
    fn begin(self: &Arc<Self>, name: &str) -> LoadInProgress {
        lock(&self.names).push(name.to_string());
        LoadInProgress {
            loads: Arc::clone(self),
            name: name.to_string(),
        }
    }

    fn refuse_unload(&self, name: &str) -> Result<(), WorkerError> {
        if lock(&self.names).iter().any(|loading| loading == name) {
            return Err(WorkerError::UnloadDuringLoad(name.to_string()));
        }
        Ok(())
    }
}

impl Drop for LoadInProgress {
    fn drop(&mut self) {
        let mut names = lock(&self.loads.names);
        if let Some(index) = names.iter().position(|loading| *loading == self.name) {
            names.swap_remove(index);
        }
    }
}

/// The entry point of the `anet-worker` executable.
pub fn run() -> ExitCode {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_writer(std::io::stderr)
        .init();
    match serve() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            tracing::error!(%error, "the worker stopped");
            ExitCode::FAILURE
        }
    }
}

fn spawn(name: &str, work: impl FnOnce() + Send + 'static) -> Result<(), WorkerError> {
    std::thread::Builder::new()
        .name(name.to_string())
        .spawn(work)
        .map(|_| ())
        .map_err(WorkerError::Thread)
}

fn serve() -> Result<(), WorkerError> {
    let lifetime = WorkerLifetime::new();
    let awaiting = lifetime.clone();
    spawn("anet-worker attach deadline", move || {
        std::thread::sleep(super::GREETING_DEADLINE);
        if awaiting.state() == super::lifetime::LifetimeState::AwaitingService {
            tracing::error!("no service attached in time, so the worker exits");
            std::process::exit(EXIT_NO_SERVICE);
        }
    })?;

    let (mut reader, mut writer) = inherited_channel().map_err(WorkerError::Channel)?;
    let hello = match reader.receive(&SERVICE_PACKET_LIMITS) {
        Ok(hello) => hello,
        Err(ProtocolError::Closed) => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    let ServiceMessage::Hello {
        version,
        memory_bytes,
        threads,
        service,
    } = hello.packet.parse()?
    else {
        return Err(WorkerError::Unexpected("a message before the hello"));
    };
    if version != PROTOCOL_VERSION {
        return Err(ProtocolError::Version {
            found: version,
            expected: PROTOCOL_VERSION,
        }
        .into());
    }
    let mut service_watch = ProcessWatch::new(ProcessIdentity::new(
        service.process_id,
        service.creation_stamp,
    )?)?;
    let budget = EngineBudget::new(memory_bytes, threads)?;
    // As the service did, whose plan the load is held against.
    anet_explain::measure::measure_here(threads.get());
    let identity = ProcessIdentity::current()?;
    let ready = Packet::message(
        hello.packet.request,
        &WorkerMessage::Ready {
            version: PROTOCOL_VERSION,
            worker: WireIdentity {
                process_id: identity.process_id(),
                creation_stamp: identity.creation_stamp(),
            },
        },
        Vec::new(),
    )?;
    writer.send(&ready, &[]).map_err(WorkerError::Channel)?;
    if !lifetime.attach() {
        return Ok(());
    }

    let worker = Arc::new(Worker {
        budget,
        writer: Mutex::new(writer),
        lifetime,
        models: Mutex::new(HashMap::new()),
        generating: Mutex::new(HashMap::new()),
        loading: Mutex::new(()),
        loads_in_progress: Arc::new(LoadsInProgress::default()),
        forwarding: tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_time()
            .build()
            .map_err(WorkerError::Runtime)?,
    });

    let watched = Arc::clone(&worker);
    spawn("anet-worker service watch", move || {
        loop {
            match service_watch.wait_until(Instant::now() + SERVICE_WATCH_INTERVAL) {
                Ok(false) => {}
                Ok(true) => {
                    tracing::warn!("the service has exited, so the worker exits");
                    watched.stop_generating();
                    std::process::exit(0);
                }
                Err(error) => {
                    tracing::error!(%error, "the service can no longer be watched, so the worker exits");
                    watched.stop_generating();
                    std::process::exit(1);
                }
            }
        }
    })?;

    let outcome = worker.read_requests(&mut reader);
    worker.lifetime.begin_draining();
    worker.stop_generating();
    lock(&worker.models).clear();
    if !worker
        .lifetime
        .wait_until_stopped(Instant::now() + DRAIN_DEADLINE)
    {
        tracing::warn!("admitted work did not end in time; the worker exits with it");
    }
    outcome
}

impl Worker {
    fn read_requests(
        self: &Arc<Self>,
        reader: &mut super::transport::ChannelReader,
    ) -> Result<(), WorkerError> {
        loop {
            let received = match reader.receive(&SERVICE_PACKET_LIMITS) {
                Ok(received) => received,
                Err(ProtocolError::Closed) => return Ok(()),
                Err(error) => return Err(error.into()),
            };
            let request = received.packet.request;
            let worker = Arc::clone(self);
            match received.packet.parse()? {
                ServiceMessage::Hello { .. } => {
                    return Err(WorkerError::Unexpected("a second hello"));
                }
                ServiceMessage::Shutdown {} => return Ok(()),
                ServiceMessage::Stop { answer_is_complete } => {
                    if let Some((engine, completion)) = lock(&self.generating).get(&request) {
                        if answer_is_complete {
                            engine.finish(*completion);
                        } else {
                            engine.cancel(*completion);
                        }
                    }
                }
                ServiceMessage::Load {
                    name,
                    kind,
                    device,
                    context_tokens,
                    engine,
                    bundle,
                    version,
                    entry,
                    parts,
                    projector,
                } => {
                    let Some(admitted) = self.lifetime.admit() else {
                        return Ok(());
                    };
                    // Marked here, on the reading thread, so an unload read
                    // next finds it before the load's own thread starts.
                    let in_progress = self.loads_in_progress.begin(&name);
                    let descriptors = received.descriptors;
                    spawn("anet-worker load", move || {
                        let reply = match worker.load(LoadRequest {
                            name,
                            kind,
                            device,
                            context_tokens,
                            engine,
                            bundle,
                            version,
                            entry,
                            parts,
                            projector,
                            descriptors,
                        }) {
                            Ok(loaded) => loaded,
                            Err(refusal) => *refusal,
                        };
                        drop(in_progress);
                        worker.reply(request, &reply, Vec::new());
                        drop(admitted);
                    })?;
                }
                ServiceMessage::Unload { name } => {
                    self.loads_in_progress.refuse_unload(&name)?;
                    let Some(admitted) = self.lifetime.admit() else {
                        return Ok(());
                    };
                    spawn("anet-worker unload", move || {
                        let unloaded = lock(&worker.models).remove(&name);
                        if let Some(LoadedModel::Chat(engine)) = &unloaded {
                            engine.cancel_every_request();
                        }
                        drop(unloaded);
                        worker.reply(request, &WorkerMessage::Unloaded {}, Vec::new());
                        drop(admitted);
                    })?;
                }
                ServiceMessage::Complete {
                    name,
                    request: wire,
                } => {
                    let Some(admitted) = self.lifetime.admit() else {
                        return Ok(());
                    };
                    let completion = decode_completion(*wire, received.packet.blobs)?;
                    let class = crate::engine::request_class(&completion);
                    worker.complete(request, &name, admitted, |chat| {
                        chat.complete(completion, class)
                    })?;
                }
                ServiceMessage::CompleteText {
                    name,
                    request: completion,
                } => {
                    let Some(admitted) = self.lifetime.admit() else {
                        return Ok(());
                    };
                    worker.complete(request, &name, admitted, |chat| {
                        chat.complete_text(*completion)
                    })?;
                }
                ServiceMessage::Count {
                    name,
                    request: wire,
                } => {
                    let Some(admitted) = self.lifetime.admit() else {
                        return Ok(());
                    };
                    let counted = decode_completion(*wire, received.packet.blobs)?;
                    spawn("anet-worker count", move || {
                        let reply = worker.count(&name, counted);
                        worker.reply(request, &reply, Vec::new());
                        drop(admitted);
                    })?;
                }
                ServiceMessage::ForgetOwner { name, owner } => {
                    if let Some(LoadedModel::Chat(engine)) = lock(&self.models).get(&name) {
                        engine.forget_owner(&owner);
                    }
                }
                ServiceMessage::Embed { name, inputs } => {
                    let Some(admitted) = self.lifetime.admit() else {
                        return Ok(());
                    };
                    spawn("anet-worker embed", move || {
                        let (reply, vector) = worker.embed(&name, &inputs);
                        worker.reply(request, &reply, vector);
                        drop(admitted);
                    })?;
                }
                ServiceMessage::Rerank {
                    name,
                    query,
                    documents,
                    max_tokens_per_doc,
                    truncate,
                } => {
                    let Some(admitted) = self.lifetime.admit() else {
                        return Ok(());
                    };
                    let rank_request = RankRequest {
                        query,
                        documents,
                        max_tokens_per_doc,
                        truncate,
                    };
                    spawn("anet-worker rerank", move || {
                        let reply = worker.rerank(&name, rank_request);
                        worker.reply(request, &reply, Vec::new());
                        drop(admitted);
                    })?;
                }
            }
        }
    }

    /// Answers the service. A channel that fails means the service is
    /// going, which the reader and the watch each notice; nothing more is
    /// generated meanwhile.
    fn reply(&self, request: u64, message: &WorkerMessage, blobs: Vec<Vec<u8>>) {
        let sent = Packet::message(request, message, blobs)
            .map_err(|error| error.to_string())
            .and_then(|packet| {
                lock(&self.writer)
                    .send(&packet, &[])
                    .map_err(|error| error.to_string())
            });
        if let Err(error) = sent {
            tracing::warn!(%error, "an answer could not be sent to the service");
            self.stop_generating();
        }
    }

    fn stop_generating(&self) {
        for (engine, completion) in lock(&self.generating).values() {
            engine.cancel(*completion);
        }
    }

    fn load(&self, request: LoadRequest) -> Result<WorkerMessage, Box<WorkerMessage>> {
        let refused =
            |error: String, budget: bool| Box::new(WorkerMessage::LoadFailed { error, budget });
        let _loading = lock(&self.loading);
        if lock(&self.models).contains_key(&request.name) {
            return Err(refused(
                format!("model {:?} is already loaded in the worker", request.name),
                false,
            ));
        }
        self.budget
            .set_compute_priority(request.engine.compute_priority.compute_priority());
        let reserved_before = self.budget.reserved_bytes();
        let files = HandedFiles::receive(&request).map_err(|error| refused(error, false))?;
        let device = match request.device {
            WireDevice::Cpu { repack } => ComputeDevice::Cpu { repack },
            WireDevice::Gpu => ComputeDevice::Gpu {
                serving: ServingContext {
                    tokens: request.context_tokens,
                    context_use: if request.kind.is_pooled() {
                        ContextUse::Embedding
                    } else {
                        ContextUse::Chat {
                            sequences: request.engine.sequences,
                            precision: request.engine.cache.precision,
                            draft_tokens: request.engine.draft_tokens,
                        }
                    },
                },
            },
        };
        let model = load_files(Box::new(files), device, self.budget.threads(), &self.budget)
            .map_err(|error| {
                let budget = matches!(error, LoadModelError::Budget(_));
                refused(error.to_string(), budget)
            })?;
        let model = Arc::new(model);
        let mut facts = model.loaded_facts();
        let context_refused = |error: InitWorkerError| {
            let budget = matches!(error, InitWorkerError::Budget(_));
            refused(error.to_string(), budget)
        };
        // An input or a pair is at most the model's context, within the
        // site's context size (VEN-24, RRK-7).
        let pooled_context = model.max_ctx().min(request.context_tokens);
        let loaded = match request.kind {
            WireModelKind::Embedding => LoadedModel::Embedding(Arc::new(
                EmbeddingHandle::start(model, pooled_context).map_err(context_refused)?,
            )),
            WireModelKind::Reranking => LoadedModel::Ranking(Arc::new(
                EmbeddingHandle::start_reranker(model, pooled_context).map_err(context_refused)?,
            )),
            WireModelKind::Chat => {
                let settings = request.engine.for_context(request.context_tokens);
                let engine = ModelEngine::start(model, settings).map_err(context_refused)?;
                facts = facts.with_cache(engine.cache());
                LoadedModel::Chat(engine)
            }
        };
        let reserved_bytes = self.budget.reserved_bytes().saturating_sub(reserved_before);
        lock(&self.models).insert(request.name, loaded);
        Ok(WorkerMessage::Loaded {
            reserved_bytes,
            gpu_placement: facts
                .gpu_placement
                .map(|placement| Box::new(placement.into())),
            files_released: facts.files_released,
            cache: facts.cache,
            device: facts.device,
            flash_attention: facts.flash_attention,
            matrix_library: facts.matrix_library,
            projector: facts.projector.map(|projector| WireProjectorFacts {
                projector_type: projector.projector_type,
                tensor_bytes: projector.tensor_bytes,
                vision: projector.capabilities.vision,
                audio: projector.capabilities.audio,
                audio_sample_rate: projector.capabilities.audio_sample_rate,
            }),
        })
    }

    fn complete(
        self: &Arc<Self>,
        request: u64,
        name: &str,
        admitted: WorkGuard,
        start: impl FnOnce(&ModelEngine) -> EngineCompletion,
    ) -> Result<(), WorkerError> {
        let chat = match lock(&self.models).get(name) {
            Some(LoadedModel::Chat(chat)) => chat.clone(),
            _ => {
                self.reply(
                    request,
                    &WorkerMessage::StartFailed {
                        refusal: None,
                        queue_full_waiting: None,
                        error: format!(
                            "model {name:?} is not loaded as a chat model in the worker"
                        ),
                    },
                    Vec::new(),
                );
                return Ok(());
            }
        };
        let running = start(&chat);
        lock(&self.generating).insert(request, (chat, running.request));
        let running = running.completion;
        let worker = Arc::clone(self);
        spawn("anet-worker completion", move || {
            worker.forwarding.block_on(worker.forward(request, running));
            lock(&worker.generating).remove(&request);
            drop(admitted);
        })
    }

    async fn forward(&self, request: u64, mut running: anet_explain::chat::Completion) {
        let started = match running.started.await {
            Ok(Ok(started)) => started,
            Ok(Err(RequestError::Refused(refusal))) => {
                return self.reply(
                    request,
                    &WorkerMessage::StartFailed {
                        refusal: Some(refusal.into()),
                        queue_full_waiting: None,
                        error: refusal.to_string(),
                    },
                    Vec::new(),
                );
            }
            Ok(Err(RequestError::Failed(error))) => {
                return self.reply(
                    request,
                    &WorkerMessage::StartFailed {
                        refusal: None,
                        queue_full_waiting: None,
                        error,
                    },
                    Vec::new(),
                );
            }
            Ok(Err(queue_full @ RequestError::QueueFull { waiting })) => {
                return self.reply(
                    request,
                    &WorkerMessage::StartFailed {
                        refusal: None,
                        queue_full_waiting: Some(waiting),
                        error: queue_full.to_string(),
                    },
                    Vec::new(),
                );
            }
            Err(_) => {
                return self.reply(
                    request,
                    &WorkerMessage::StartFailed {
                        refusal: None,
                        queue_full_waiting: None,
                        error: "the model's worker is gone".to_string(),
                    },
                    Vec::new(),
                );
            }
        };
        self.reply(
            request,
            &WorkerMessage::Started {
                prompt_tokens: started.prompt_tokens,
                cached_tokens: started.cached_tokens,
                reads_tool_calls: started.reads_tool_calls,
            },
            Vec::new(),
        );
        while let Some(piece) = running.stream.next_token().await {
            let message = match piece {
                AnswerPiece::Answer(text) => WorkerMessage::Token { text },
                AnswerPiece::Reasoning(text) => WorkerMessage::Reasoning { text },
                AnswerPiece::HeldAnswer(text) => WorkerMessage::HeldText { text },
                AnswerPiece::HeldReasoning(text) => WorkerMessage::HeldReasoning { text },
                AnswerPiece::ToolCall(call) => WorkerMessage::ToolCall { call },
            };
            self.reply(request, &message, Vec::new());
        }
        let ended = match running.stream.completed().await {
            Ok(_) => WorkerMessage::Finished {
                at_context_limit: running.stream.ended_at_context_limit(),
                reasoning_tokens: running.stream.reasoning_tokens(),
            },
            Err(CompletionError::Refused(refusal)) => WorkerMessage::Refused {
                refusal: refusal.into(),
            },
            Err(error @ CompletionError::Failed(_)) => WorkerMessage::Failed {
                error: error.to_string(),
            },
        };
        self.reply(request, &ended, Vec::new());
    }

    /// The count of a request on a loaded chat model, as its reply.
    fn count(&self, name: &str, request: CompletionRequest) -> WorkerMessage {
        let chat = match lock(&self.models).get(name) {
            Some(LoadedModel::Chat(chat)) => chat.clone(),
            _ => {
                return WorkerMessage::CountFailed {
                    refusal: None,
                    error: format!("model {name:?} is not loaded as a chat model in the worker"),
                };
            }
        };
        match chat.count(request).blocking_recv() {
            Ok(Ok(tokens)) => match u32::try_from(tokens) {
                Ok(input_tokens) => WorkerMessage::Counted { input_tokens },
                Err(_) => WorkerMessage::CountFailed {
                    refusal: None,
                    error: format!("a count of {tokens} tokens overflows"),
                },
            },
            Ok(Err(RequestError::Refused(refusal))) => WorkerMessage::CountFailed {
                refusal: Some(refusal.into()),
                error: refusal.to_string(),
            },
            Ok(Err(RequestError::Failed(error))) => WorkerMessage::CountFailed {
                refusal: None,
                error,
            },
            Ok(Err(queue_full @ RequestError::QueueFull { .. })) => WorkerMessage::CountFailed {
                refusal: None,
                error: queue_full.to_string(),
            },
            Err(_) => WorkerMessage::CountFailed {
                refusal: None,
                error: "the model's worker is gone".to_string(),
            },
        }
    }

    fn embed(&self, name: &str, inputs: &[String]) -> (WorkerMessage, Vec<Vec<u8>>) {
        let handle = match lock(&self.models).get(name) {
            Some(LoadedModel::Embedding(handle)) => Arc::clone(handle),
            _ => {
                return (
                    WorkerMessage::EmbedFailed {
                        faulty_input: None,
                        error: format!(
                            "model {name:?} is not loaded as an embedding model in the worker"
                        ),
                    },
                    Vec::new(),
                );
            }
        };
        match handle.embed_many(inputs) {
            Ok(embeddings) => {
                let mut vectors = Vec::new();
                let mut tokens = Vec::with_capacity(embeddings.len());
                for embedding in &embeddings {
                    tokens.push(embedding.tokens);
                    vectors.extend_from_slice(&samples_to_bytes(&embedding.vector));
                }
                (WorkerMessage::Embedded { tokens }, vec![vectors])
            }
            Err(failure) => {
                let input_is_at_fault = matches!(
                    failure.error,
                    EmbedError::TooLong { .. } | EmbedError::Tokenize(_)
                );
                let faulty_input = match u32::try_from(failure.index) {
                    Ok(index) if input_is_at_fault => Some(index),
                    _ => None,
                };
                (
                    WorkerMessage::EmbedFailed {
                        faulty_input,
                        error: failure.error.to_string(),
                    },
                    Vec::new(),
                )
            }
        }
    }

    fn rerank(&self, name: &str, request: RankRequest) -> WorkerMessage {
        let handle = match lock(&self.models).get(name) {
            Some(LoadedModel::Ranking(handle)) => Arc::clone(handle),
            _ => {
                return WorkerMessage::RerankFailed {
                    fault: WireRankFault::Engine {},
                    error: format!("model {name:?} is not loaded as a reranker in the worker"),
                };
            }
        };
        match handle.rank(request) {
            Ok(documents) => WorkerMessage::Reranked {
                documents: documents
                    .into_iter()
                    .map(|document| WireRankedDocument {
                        score_bits: document.score.to_bits(),
                        tokens: document.tokens,
                        truncated: document.truncated,
                    })
                    .collect(),
            },
            Err(failure) => {
                let fault = match (failure.error.is_input_fault(), failure.document) {
                    (false, _) => WireRankFault::Engine {},
                    (true, None) => WireRankFault::Query {},
                    (true, Some(index)) => match u32::try_from(index) {
                        Ok(index) => WireRankFault::Document { index },
                        Err(_) => WireRankFault::Engine {},
                    },
                };
                WorkerMessage::RerankFailed {
                    fault,
                    error: failure.error.to_string(),
                }
            }
        }
    }
}

struct LoadRequest {
    name: String,
    kind: WireModelKind,
    device: WireDevice,
    context_tokens: u32,
    engine: WireEngineSettings,
    bundle: Sha256Digest,
    version: u64,
    entry: WireFile,
    parts: Vec<WireFile>,
    projector: Option<WireProjector>,
    descriptors: Vec<ReceivedDescriptor>,
}

/// One file as the service handed it over (WRK-5).
#[derive(Debug)]
struct HandedFile {
    path: PathBuf,
    /// The descriptor or handle that was handed over. It keeps a sealed
    /// copy reachable through `path` and a pinned file pinned.
    #[cfg(any(target_os = "linux", target_os = "android", windows))]
    file: std::fs::File,
}

/// The verified files of one bundle in the worker.
#[derive(Debug)]
struct HandedFiles {
    bundle: Sha256Digest,
    version: u64,
    entry: HandedFile,
    /// A split model's parts after the entry, in order (specs/0154).
    parts: Vec<HandedFile>,
    projector: Option<(HandedFile, Sha256Digest)>,
}

impl HandedFiles {
    fn receive(request: &LoadRequest) -> Result<Self, String> {
        let entry = HandedFile::receive(&request.entry, &request.descriptors)?;
        let parts = request
            .parts
            .iter()
            .map(|part| HandedFile::receive(part, &request.descriptors))
            .collect::<Result<Vec<_>, _>>()?;
        let projector = match &request.projector {
            Some(projector) => Some((
                HandedFile::receive(&projector.file, &request.descriptors)?,
                projector.digest,
            )),
            None => None,
        };
        Ok(Self {
            bundle: request.bundle,
            version: request.version,
            entry,
            parts,
            projector,
        })
    }
}

impl HandedFile {
    /// A sealed copy as its descriptor, which must carry every seal: a
    /// descriptor that could still change is not what the service
    /// verified.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn receive(file: &WireFile, descriptors: &[ReceivedDescriptor]) -> Result<Self, String> {
        use std::os::fd::{AsFd, AsRawFd};
        let WireFile::Descriptor { index } = file else {
            return Err(
                "on Linux the worker takes a model only as a sealed descriptor".to_string(),
            );
        };
        let descriptor = descriptors
            .get(*index as usize)
            .ok_or_else(|| format!("descriptor {index} did not arrive with the load"))?;
        anet_worker_channel::sealed::check_sealed(descriptor.as_fd())
            .map_err(|error| format!("descriptor {index} {error}"))?;
        let owned = descriptor
            .try_clone()
            .map_err(|error| format!("descriptor {index} could not be kept: {error}"))?;
        Ok(Self {
            path: PathBuf::from(format!("/proc/self/fd/{}", owned.as_raw_fd())),
            file: std::fs::File::from(owned),
        })
    }

    #[cfg(windows)]
    fn receive(file: &WireFile, _descriptors: &[ReceivedDescriptor]) -> Result<Self, String> {
        use std::os::windows::io::{FromRawHandle, RawHandle};
        let WireFile::Handle { value, path } = file else {
            return Err("on Windows the worker takes a model only as a pinned handle".to_string());
        };
        let handle = usize::try_from(*value)
            .map_err(|_| format!("handle {value} does not fit this process"))?
            as RawHandle;
        Ok(Self {
            path: PathBuf::from(path),
            // SAFETY: the service duplicated this handle into this process
            // for this load alone, so nothing else owns it.
            file: unsafe { std::fs::File::from_raw_handle(handle) },
        })
    }

    #[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
    fn receive(file: &WireFile, _descriptors: &[ReceivedDescriptor]) -> Result<Self, String> {
        let WireFile::Path { path } = file else {
            return Err(format!(
                "on {} the worker takes a model only as its verified path",
                std::env::consts::OS
            ));
        };
        Ok(Self {
            path: PathBuf::from(path),
        })
    }

    fn bytes(&self) -> std::io::Result<u64> {
        #[cfg(any(target_os = "linux", target_os = "android", windows))]
        let metadata = self.file.metadata()?;
        #[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
        let metadata = std::fs::metadata(&self.path)?;
        Ok(metadata.len())
    }
}

impl ModelFiles for HandedFiles {
    fn digest(&self) -> Sha256Digest {
        self.bundle
    }

    fn version(&self) -> u64 {
        self.version
    }

    fn entry_path(&self) -> &Path {
        &self.entry.path
    }

    #[cfg(windows)]
    fn entry_file(&self) -> &std::fs::File {
        &self.entry.file
    }

    fn model_bytes(&self) -> std::io::Result<u64> {
        let mut total = self.entry.bytes()?;
        for part in &self.parts {
            total = total.saturating_add(part.bytes()?);
        }
        Ok(total)
    }

    fn part_paths(&self) -> Vec<&Path> {
        std::iter::once(&self.entry)
            .chain(&self.parts)
            .map(|file| file.path.as_path())
            .collect()
    }

    #[cfg(windows)]
    fn part_files(&self) -> Vec<&std::fs::File> {
        std::iter::once(&self.entry)
            .chain(&self.parts)
            .map(|file| &file.file)
            .collect()
    }

    fn projector(&self) -> Option<ProjectorFile<'_>> {
        self.projector.as_ref().map(|(file, digest)| ProjectorFile {
            path: &file.path,
            digest: *digest,
        })
    }

    fn is_sealed_in_memory(&self) -> bool {
        cfg!(any(target_os = "linux", target_os = "android"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// specs/0144 LCF-25: an unload of a model whose load is in progress is
    /// refused naming it, and allowed once the load has ended.
    #[test]
    fn an_unload_during_its_load_is_refused_naming_it() {
        let loads = Arc::new(LoadsInProgress::default());
        let loading = loads.begin("qwen3");
        loads.refuse_unload("other").unwrap();
        let refused = loads.refuse_unload("qwen3").unwrap_err();
        assert!(refused.to_string().contains("\"qwen3\""), "{refused}");
        drop(loading);
        loads.refuse_unload("qwen3").unwrap();
    }
}
