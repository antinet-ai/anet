//! The service's side of the worker (specs/0028): starting it with its
//! private channel and its cap, routing its answers to the requests that
//! wait for them, noticing its exit, and recording all of it.

use super::cap::{self, AppliedCap};
#[cfg(windows)]
use super::priority;
use super::protocol::{
    PROTOCOL_VERSION, Packet, PacketLimits, ProtocolError, ServiceMessage, WireIdentity,
    WireRankFault, WireRefusal, WorkerMessage, encode_completion, samples_from_bytes,
};
use super::transport::{ChannelReader, ChannelWriter, SentDescriptor};
use crate::engine::{EarlyEnd, EmbedFailure, RankFailure, RunningCompletion};
use crate::errors::ServeError;
use anet_explain::chat::{Completion, CompletionRequest, CompletionStart, TokenStreamAsync};
use anet_explain::embed::Embedding;
use anet_explain::errors::RequestError;
use anet_explain::llm::WriteOutput;
use anet_explain::rank::{RankRequest, RankedDocument};
use anet_explain::{EngineBudget, TextCompletionRequest};
use anet_host::{ProcessIdentity, ProcessWatch};
use anet_trust::{SecurityEvent, SecurityEventKind, SecurityLog, Sha256Digest};
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak, mpsc};
use std::time::{Duration, Instant};

const SOURCE: &str = env!("CARGO_PKG_NAME");
const HELLO_REQUEST: u64 = 0;
const UNLOAD_DEADLINE: Duration = Duration::from_secs(30);
const ORDERLY_EXIT_DEADLINE: Duration = Duration::from_secs(10);
const EXECUTABLE_BYTE_LIMIT: u64 = 1 << 30;

/// What the service accepts from the worker in one packet: a message and,
/// for an embedding, its vector.
const WORKER_PACKET_LIMITS: PacketLimits = PacketLimits {
    max_bytes: 16 << 20,
    max_parts: 2,
};

/// Where the worker executable is and how the site caps it (WRK-1).
#[derive(Clone, Debug)]
pub struct WorkerConfig {
    pub executable: PathBuf,
    /// A cgroup directory the site delegated to the engine's account
    /// (Linux only).
    pub cgroup_directory: Option<PathBuf>,
}

impl WorkerConfig {
    pub(crate) fn check(&self) -> Result<(), ServeError> {
        if !self.executable.is_absolute() {
            return Err(ServeError::WorkerConfig(format!(
                "the worker executable {} is not an absolute path",
                self.executable.display()
            )));
        }
        let metadata = std::fs::symlink_metadata(&self.executable).map_err(|error| {
            ServeError::WorkerConfig(format!(
                "the worker executable {} cannot be inspected: {error}",
                self.executable.display()
            ))
        })?;
        if !metadata.is_file() {
            return Err(ServeError::WorkerConfig(format!(
                "the worker executable {} is not a regular file",
                self.executable.display()
            )));
        }
        cap::check_configuration(self.cgroup_directory.as_deref())
    }
}

/// A loaded model that must give back what it holds when its worker goes
/// (WRK-10).
pub(crate) trait ReleasedWithWorker: Send + Sync {
    /// Lets go of what is held for `gone` only: by the time this runs the
    /// model may already be loaded again in another worker. Returns false,
    /// having let go of nothing, while a load or a request holds the model.
    fn release_unless_held(&self, gone: &Connection) -> bool;

    /// As `release_unless_held`, waiting for whoever holds the model.
    fn release_after_worker_exit(&self, gone: &Connection);
}

/// What the worker reported about a finished load.
pub(crate) struct LoadedReply {
    pub reserved_bytes: u64,
    pub device: String,
    pub flash_attention: String,
    pub matrix_library: String,
    pub projector: Option<super::protocol::WireProjectorFacts>,
    pub gpu_placement: Option<Box<super::protocol::WireGpuPlacement>>,
    pub files_released: bool,
    pub cache: Option<anet_explain::CacheReport>,
}

/// Why the worker did not load a model.
pub(crate) struct LoadRefusal {
    pub error: String,
    pub budget: bool,
}

#[derive(Clone)]
enum CompletionFailure {
    WorkerGone(String),
    Runtime(String),
}

struct CompletionRoute {
    started: Option<tokio::sync::oneshot::Sender<Result<CompletionStart, RequestError>>>,
    tokens: tokio::sync::mpsc::UnboundedSender<WriteOutput>,
    text: String,
    failure: Arc<Mutex<Option<CompletionFailure>>>,
}

enum Pending {
    Ready(mpsc::SyncSender<(u32, WireIdentity)>),
    Load(mpsc::SyncSender<Result<LoadedReply, LoadRefusal>>),
    Unload(mpsc::SyncSender<()>),
    Embed(mpsc::SyncSender<Result<Vec<Embedding>, EmbedReply>>),
    Rerank(mpsc::SyncSender<Result<Vec<RankedDocument>, RankReply>>),
    Count(mpsc::SyncSender<Result<u32, CountReply>>),
    Completion(Box<CompletionRoute>),
}

struct CountReply {
    refusal: Option<WireRefusal>,
    error: String,
}

struct EmbedReply {
    faulty_input: Option<u32>,
    error: String,
}

struct RankReply {
    fault: WireRankFault,
    error: String,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One running worker and the requests waiting on it.
pub(crate) struct Connection {
    identity: ProcessIdentity,
    writer: Mutex<ChannelWriter>,
    pending: Mutex<HashMap<u64, Pending>>,
    next_request: AtomicU64,
    alive: AtomicBool,
    gone_reason: Mutex<Option<String>>,
    child: Mutex<Option<Child>>,
    cap: Mutex<Option<AppliedCap>>,
    models: Mutex<Vec<(String, Weak<dyn ReleasedWithWorker>)>>,
    log: Arc<SecurityLog>,
    /// The priority class the service last put the worker in; any other
    /// ends the worker (specs/0029 PRI-7, specs/0077 EFM-12).
    #[cfg(windows)]
    expected_class: std::sync::atomic::AtomicU32,
}

impl Connection {
    pub(crate) fn process_id(&self) -> u32 {
        self.identity.process_id()
    }

    pub(crate) fn is_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst)
    }

    fn gone(&self) -> ServeError {
        ServeError::WorkerExited(
            lock(&self.gone_reason)
                .clone()
                .unwrap_or_else(|| "the worker has stopped".to_string()),
        )
    }

    fn next_request(&self) -> u64 {
        self.next_request.fetch_add(1, Ordering::SeqCst)
    }

    /// Registers who waits for the answer, then sends; a channel that
    /// fails ends the worker.
    fn send(
        self: &Arc<Self>,
        request: u64,
        message: &ServiceMessage,
        blobs: Vec<Vec<u8>>,
        descriptors: &[SentDescriptor<'_>],
        waiting: Option<Pending>,
    ) -> Result<(), ServeError> {
        if !self.is_alive() {
            return Err(self.gone());
        }
        #[cfg(windows)]
        if let Err(reason) = self.require_expected_class() {
            self.fail(&reason);
            return Err(self.gone());
        }
        let packet = Packet::message(request, message, blobs)
            .map_err(|error| ServeError::Engine(error.to_string()))?;
        if let Some(waiting) = waiting {
            lock(&self.pending).insert(request, waiting);
        }
        let sent = lock(&self.writer).send(&packet, descriptors);
        if let Err(error) = sent {
            self.fail(&format!("the channel to the worker failed: {error}"));
            return Err(self.gone());
        }
        Ok(())
    }

    pub(crate) fn load(
        self: &Arc<Self>,
        message: &ServiceMessage,
        descriptors: &[SentDescriptor<'_>],
    ) -> Result<Result<LoadedReply, LoadRefusal>, ServeError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.send(
            self.next_request(),
            message,
            Vec::new(),
            descriptors,
            Some(Pending::Load(reply_tx)),
        )?;
        reply_rx.recv().map_err(|_| self.gone())
    }

    /// Waits until the worker has let go of the model, so its memory is
    /// free before the service's reservation is.
    pub(crate) fn unload(self: &Arc<Self>, name: &str) -> Result<(), ServeError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.send(
            self.next_request(),
            &ServiceMessage::Unload {
                name: name.to_string(),
            },
            Vec::new(),
            &[],
            Some(Pending::Unload(reply_tx)),
        )?;
        match reply_rx.recv_timeout(UNLOAD_DEADLINE) {
            Ok(()) => Ok(()),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(self.gone()),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                self.fail("the worker did not unload a model in time");
                Err(self.gone())
            }
        }
    }

    pub(crate) fn complete(
        self: &Arc<Self>,
        name: &str,
        request: CompletionRequest,
    ) -> Result<RunningCompletion, ServeError> {
        let (wire, blobs) = encode_completion(request);
        let message = ServiceMessage::Complete {
            name: name.to_string(),
            request: Box::new(wire),
        };
        self.start_completion(&message, blobs)
    }

    pub(crate) fn complete_text(
        self: &Arc<Self>,
        name: &str,
        request: TextCompletionRequest,
    ) -> Result<RunningCompletion, ServeError> {
        let message = ServiceMessage::CompleteText {
            name: name.to_string(),
            request: Box::new(request),
        };
        self.start_completion(&message, Vec::new())
    }

    fn start_completion(
        self: &Arc<Self>,
        message: &ServiceMessage,
        blobs: Vec<Vec<u8>>,
    ) -> Result<RunningCompletion, ServeError> {
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (tokens_tx, tokens_rx) = tokio::sync::mpsc::unbounded_channel();
        let failure = Arc::new(Mutex::new(None));
        let request_number = self.next_request();
        self.send(
            request_number,
            message,
            blobs,
            &[],
            Some(Pending::Completion(Box::new(CompletionRoute {
                started: Some(started_tx),
                tokens: tokens_tx,
                text: String::new(),
                failure: Arc::clone(&failure),
            }))),
        )?;
        let stopping = Arc::downgrade(self);
        Ok(RunningCompletion {
            completion: Completion {
                started: started_rx,
                stream: TokenStreamAsync::new(tokens_rx),
            },
            end: Box::new(move |why| {
                if let Some(connection) = stopping.upgrade() {
                    connection.stop_completion(request_number, why);
                }
            }),
            failure: Some(Box::new(move || {
                lock(&failure).clone().map(|failure| match failure {
                    CompletionFailure::WorkerGone(reason) => ServeError::WorkerExited(reason),
                    CompletionFailure::Runtime(error) => ServeError::Engine(error),
                })
            })),
        })
    }

    fn stop_completion(self: &Arc<Self>, request: u64, why: EarlyEnd) {
        // A worker that is gone has nothing left to stop, and `send` has
        // already ended a worker whose channel failed.
        let stop = ServiceMessage::Stop {
            answer_is_complete: why == EarlyEnd::AnswerComplete,
        };
        let _ = self.send(request, &stop, Vec::new(), &[], None);
    }

    pub(crate) fn forget_owner(
        self: &Arc<Self>,
        name: &str,
        owner: &str,
    ) -> Result<(), ServeError> {
        self.send(
            self.next_request(),
            &ServiceMessage::ForgetOwner {
                name: name.to_string(),
                owner: owner.to_string(),
            },
            Vec::new(),
            &[],
            None,
        )
    }

    /// The worker's count of a completion request (specs/0050, RSP-8).
    pub(crate) fn count(
        self: &Arc<Self>,
        name: &str,
        request: CompletionRequest,
    ) -> Result<usize, ServeError> {
        let (wire, blobs) = encode_completion(request);
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.send(
            self.next_request(),
            &ServiceMessage::Count {
                name: name.to_string(),
                request: Box::new(wire),
            },
            blobs,
            &[],
            Some(Pending::Count(reply_tx)),
        )?;
        match reply_rx.recv() {
            Ok(Ok(tokens)) => usize::try_from(tokens)
                .map_err(|_| ServeError::Engine(format!("a count of {tokens} tokens overflows"))),
            Ok(Err(CountReply {
                refusal: Some(refusal),
                ..
            })) => Err(ServeError::Refused(refusal.into())),
            Ok(Err(CountReply {
                refusal: None,
                error,
            })) => Err(ServeError::Engine(error)),
            Err(_) => Err(self.gone()),
        }
    }

    pub(crate) fn rank(
        self: &Arc<Self>,
        name: &str,
        request: RankRequest,
    ) -> Result<Vec<RankedDocument>, RankFailure> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.send(
            self.next_request(),
            &ServiceMessage::Rerank {
                name: name.to_string(),
                query: request.query,
                documents: request.documents,
                max_tokens_per_doc: request.max_tokens_per_doc,
                truncate: request.truncate,
            },
            Vec::new(),
            &[],
            Some(Pending::Rerank(reply_tx)),
        )
        .map_err(RankFailure::Engine)?;
        match reply_rx.recv() {
            Ok(Ok(documents)) => Ok(documents),
            Ok(Err(RankReply { fault, error })) => Err(match fault {
                WireRankFault::Document { index } => RankFailure::Document {
                    index: index as usize,
                    reason: error,
                },
                WireRankFault::Query {} => RankFailure::Query(error),
                WireRankFault::Engine {} => RankFailure::Engine(ServeError::Engine(error)),
            }),
            Err(_) => Err(RankFailure::Engine(self.gone())),
        }
    }

    pub(crate) fn embed_many(
        self: &Arc<Self>,
        name: &str,
        inputs: &[String],
    ) -> Result<Vec<Embedding>, EmbedFailure> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.send(
            self.next_request(),
            &ServiceMessage::Embed {
                name: name.to_string(),
                inputs: inputs.to_vec(),
            },
            Vec::new(),
            &[],
            Some(Pending::Embed(reply_tx)),
        )
        .map_err(EmbedFailure::Engine)?;
        match reply_rx.recv() {
            Ok(Ok(embeddings)) => Ok(embeddings),
            Ok(Err(EmbedReply {
                faulty_input: Some(index),
                error,
            })) => Err(EmbedFailure::Input {
                index: index as usize,
                reason: error,
            }),
            Ok(Err(reply)) => Err(EmbedFailure::Engine(ServeError::Engine(reply.error))),
            Err(_) => Err(EmbedFailure::Engine(self.gone())),
        }
    }

    /// Refused once the worker is gone: a worker that ended between its
    /// load reply and this registration never releases the model, so the
    /// load gives back what it reserved itself (specs/0144, LCF-8).
    pub(crate) fn register_model(
        &self,
        name: String,
        model: Weak<dyn ReleasedWithWorker>,
    ) -> Result<(), ServeError> {
        let mut models = lock(&self.models);
        // Checked under the models lock, which `fail` takes after marking
        // the worker gone, so a model is either refused here or released
        // there.
        if !self.is_alive() {
            return Err(self.gone());
        }
        models.retain(|(_, model)| model.strong_count() > 0);
        models.push((name, model));
        Ok(())
    }

    /// A worker found outside the class the service put it in is a broken
    /// worker (specs/0029, PRI-7). A worker already reaped has nothing left
    /// to read.
    #[cfg(windows)]
    fn require_expected_class(&self) -> Result<(), String> {
        let child = lock(&self.child);
        let expected = self
            .expected_class
            .load(std::sync::atomic::Ordering::SeqCst);
        match child.as_ref() {
            Some(worker) => priority::require_class(worker, expected),
            None => Ok(()),
        }
    }

    /// Puts the worker in the class the site's priority names before a
    /// load, so the model computes as the setting says (specs/0077,
    /// EFM-12). Elsewhere the worker's threads take the class themselves.
    pub(crate) fn follow_priority(
        &self,
        priority: super::protocol::WirePriority,
    ) -> Result<(), ServeError> {
        #[cfg(windows)]
        {
            let child = lock(&self.child);
            let worker = child
                .as_ref()
                .ok_or_else(|| ServeError::WorkerStart("the worker has stopped".to_string()))?;
            let class = priority::class_for(priority);
            // Expected first, so a check between the two calls never ends
            // a worker the service is moving.
            self.expected_class
                .store(class, std::sync::atomic::Ordering::SeqCst);
            priority::set_class(worker, class).map_err(ServeError::WorkerStart)?;
        }
        #[cfg(not(windows))]
        let _ = priority;
        Ok(())
    }

    /// A handle of this process as the worker may use it (WRK-5).
    #[cfg(windows)]
    pub(crate) fn duplicate_into_worker(&self, file: &std::fs::File) -> std::io::Result<u64> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let child = lock(&self.child);
        let worker = child
            .as_ref()
            .ok_or_else(|| std::io::Error::other("the worker has stopped"))?;
        let mut duplicate: HANDLE = std::ptr::null_mut();
        if unsafe {
            DuplicateHandle(
                GetCurrentProcess(),
                file.as_raw_handle() as HANDLE,
                worker.as_raw_handle() as HANDLE,
                &mut duplicate,
                0,
                0,
                DUPLICATE_SAME_ACCESS,
            )
        } == 0
        {
            return Err(std::io::Error::last_os_error());
        }
        Ok(duplicate as usize as u64)
    }

    /// Routes one packet of the worker to whoever waits for it. An error is
    /// a violation of the protocol, which ends the worker (WRK-7).
    fn dispatch(self: &Arc<Self>, packet: Packet) -> Result<(), String> {
        let message: WorkerMessage = packet.parse().map_err(|error| error.to_string())?;
        if !packet.blobs.is_empty() && !matches!(message, WorkerMessage::Embedded { .. }) {
            return Err("a message that carries no vector came with binary parts".to_string());
        }
        let request = packet.request;
        let mut abandoned = false;
        {
            let mut pending = lock(&self.pending);
            let unexpected = |what: &str| {
                format!("the worker sent {what} for request {request}, which does not wait for it")
            };
            match message {
                WorkerMessage::Ready { version, worker } => match pending.remove(&request) {
                    Some(Pending::Ready(reply)) => {
                        // The starter may have stopped waiting; its deadline
                        // then ends the worker.
                        let _ = reply.send((version, worker));
                    }
                    _ => return Err(unexpected("a ready message")),
                },
                WorkerMessage::Loaded {
                    reserved_bytes,
                    device,
                    flash_attention,
                    matrix_library,
                    projector,
                    gpu_placement,
                    files_released,
                    cache,
                } => match pending.remove(&request) {
                    Some(Pending::Load(reply)) => {
                        // The loader waits without a deadline, so the
                        // receiver exists unless its thread is gone.
                        let _ = reply.send(Ok(LoadedReply {
                            reserved_bytes,
                            device,
                            flash_attention,
                            matrix_library,
                            projector,
                            gpu_placement,
                            files_released,
                            cache,
                        }));
                    }
                    _ => return Err(unexpected("a load result")),
                },
                WorkerMessage::LoadFailed { error, budget } => match pending.remove(&request) {
                    Some(Pending::Load(reply)) => {
                        let _ = reply.send(Err(LoadRefusal { error, budget }));
                    }
                    _ => return Err(unexpected("a load refusal")),
                },
                WorkerMessage::Unloaded {} => match pending.remove(&request) {
                    Some(Pending::Unload(reply)) => {
                        // An unload that timed out has already ended the
                        // worker.
                        let _ = reply.send(());
                    }
                    _ => return Err(unexpected("an unload result")),
                },
                WorkerMessage::Started {
                    prompt_tokens,
                    cached_tokens,
                    reads_tool_calls,
                } => match pending.get_mut(&request) {
                    Some(Pending::Completion(route)) => {
                        if cached_tokens > prompt_tokens {
                            return Err(format!(
                                "the worker kept {cached_tokens} tokens of a {prompt_tokens}-token prompt"
                            ));
                        }
                        let started = route
                            .started
                            .take()
                            .ok_or_else(|| unexpected("a second start"))?;
                        abandoned = started
                            .send(Ok(CompletionStart {
                                prompt_tokens,
                                cached_tokens,
                                reads_tool_calls,
                            }))
                            .is_err();
                    }
                    _ => return Err(unexpected("a completion start")),
                },
                WorkerMessage::StartFailed {
                    refusal,
                    queue_full_waiting,
                    error,
                } => match pending.remove(&request) {
                    Some(Pending::Completion(mut route)) => {
                        let started = route
                            .started
                            .take()
                            .ok_or_else(|| unexpected("a start refusal after the start"))?;
                        let failure = match (refusal, queue_full_waiting) {
                            (Some(refusal), _) => RequestError::Refused(refusal.into()),
                            (None, Some(waiting)) => RequestError::QueueFull { waiting },
                            (None, None) => RequestError::Failed(error),
                        };
                        // The client may have left before the prompt was
                        // read.
                        let _ = started.send(Err(failure));
                    }
                    _ => return Err(unexpected("a start refusal")),
                },
                WorkerMessage::Token { text } => match pending.get_mut(&request) {
                    Some(Pending::Completion(route)) if route.started.is_none() => {
                        route.text.push_str(&text);
                        abandoned = route.tokens.send(WriteOutput::Token(text)).is_err();
                    }
                    _ => return Err(unexpected("a token")),
                },
                WorkerMessage::Reasoning { text } => match pending.get_mut(&request) {
                    Some(Pending::Completion(route)) if route.started.is_none() => {
                        abandoned = route.tokens.send(WriteOutput::Reasoning(text)).is_err();
                    }
                    _ => return Err(unexpected("a reasoning token")),
                },
                WorkerMessage::HeldText { text } => match pending.get_mut(&request) {
                    Some(Pending::Completion(route)) if route.started.is_none() => {
                        route.text.push_str(&text);
                        abandoned = route.tokens.send(WriteOutput::HeldText(text)).is_err();
                    }
                    _ => return Err(unexpected("held-back text")),
                },
                WorkerMessage::HeldReasoning { text } => match pending.get_mut(&request) {
                    Some(Pending::Completion(route)) if route.started.is_none() => {
                        abandoned = route.tokens.send(WriteOutput::HeldReasoning(text)).is_err();
                    }
                    _ => return Err(unexpected("held-back reasoning")),
                },
                WorkerMessage::ToolCall { call } => match pending.get_mut(&request) {
                    Some(Pending::Completion(route)) if route.started.is_none() => {
                        abandoned = route.tokens.send(WriteOutput::ToolCall(call)).is_err();
                    }
                    _ => return Err(unexpected("a tool call")),
                },
                WorkerMessage::Finished {
                    at_context_limit,
                    reasoning_tokens,
                } => match pending.remove(&request) {
                    Some(Pending::Completion(route)) if route.started.is_none() => {
                        // The reader of the answer may have left already.
                        let _ = route
                            .tokens
                            .send(WriteOutput::ReasoningTokens(reasoning_tokens));
                        let ended = if at_context_limit {
                            WriteOutput::DoneAtContextLimit(route.text)
                        } else {
                            WriteOutput::Done(route.text)
                        };
                        // The reader of the answer may have left already.
                        let _ = route.tokens.send(ended);
                    }
                    _ => return Err(unexpected("the end of a completion")),
                },
                WorkerMessage::Refused { refusal } => match pending.remove(&request) {
                    Some(Pending::Completion(route)) if route.started.is_none() => {
                        let _ = route.tokens.send(WriteOutput::Refused(refusal.into()));
                    }
                    _ => return Err(unexpected("a refusal")),
                },
                WorkerMessage::Failed { error } => match pending.remove(&request) {
                    Some(Pending::Completion(route)) => {
                        *lock(&route.failure) = Some(CompletionFailure::Runtime(error));
                    }
                    _ => return Err(unexpected("a completion failure")),
                },
                WorkerMessage::Embedded { tokens } => match pending.remove(&request) {
                    Some(Pending::Embed(reply)) => {
                        let [vector_bytes] = packet.blobs.as_slice() else {
                            return Err(
                                "embeddings came without exactly one part of vectors".to_string()
                            );
                        };
                        let values =
                            samples_from_bytes(vector_bytes).map_err(|error| error.to_string())?;
                        if tokens.is_empty() || values.is_empty() {
                            return Err("embeddings came empty".to_string());
                        }
                        if values.len() % tokens.len() != 0 {
                            return Err(format!(
                                "{} values do not divide into {} vectors of one length",
                                values.len(),
                                tokens.len()
                            ));
                        }
                        let dimensions = values.len() / tokens.len();
                        let embeddings = values
                            .chunks_exact(dimensions)
                            .zip(tokens)
                            .map(|(vector, tokens)| Embedding {
                                vector: vector.to_vec(),
                                tokens,
                            })
                            .collect();
                        // The embedder waits without a deadline.
                        let _ = reply.send(Ok(embeddings));
                    }
                    _ => return Err(unexpected("an embedding")),
                },
                WorkerMessage::Counted { input_tokens } => match pending.remove(&request) {
                    Some(Pending::Count(reply)) => {
                        // The counter waits without a deadline.
                        let _ = reply.send(Ok(input_tokens));
                    }
                    _ => return Err(unexpected("a count")),
                },
                WorkerMessage::CountFailed { refusal, error } => match pending.remove(&request) {
                    Some(Pending::Count(reply)) => {
                        let _ = reply.send(Err(CountReply { refusal, error }));
                    }
                    _ => return Err(unexpected("a count refusal")),
                },
                WorkerMessage::EmbedFailed {
                    faulty_input,
                    error,
                } => match pending.remove(&request) {
                    Some(Pending::Embed(reply)) => {
                        let _ = reply.send(Err(EmbedReply {
                            faulty_input,
                            error,
                        }));
                    }
                    _ => return Err(unexpected("an embedding failure")),
                },
                WorkerMessage::Reranked { documents } => match pending.remove(&request) {
                    Some(Pending::Rerank(reply)) => {
                        let documents = documents
                            .into_iter()
                            .map(|document| RankedDocument {
                                score: f32::from_bits(document.score_bits),
                                tokens: document.tokens,
                                truncated: document.truncated,
                            })
                            .collect();
                        // The reranker waits without a deadline.
                        let _ = reply.send(Ok(documents));
                    }
                    _ => return Err(unexpected("a rerank")),
                },
                WorkerMessage::RerankFailed { fault, error } => match pending.remove(&request) {
                    Some(Pending::Rerank(reply)) => {
                        let _ = reply.send(Err(RankReply { fault, error }));
                    }
                    _ => return Err(unexpected("a rerank failure")),
                },
            }
        }
        if abandoned {
            // Nobody reads the answer any more, so the worker stops writing
            // it; its remaining frames are still routed and dropped.
            self.stop_completion(request, EarlyEnd::Abandoned);
        }
        Ok(())
    }

    /// Ends a worker that exited, broke the protocol or hung, once: every
    /// waiting request fails, every model gives back what it held, and the
    /// exit is recorded (WRK-10).
    pub(crate) fn fail(self: &Arc<Self>, reason: &str) {
        if !self.alive.swap(false, Ordering::SeqCst) {
            return;
        }
        *lock(&self.gone_reason) = Some(reason.to_string());
        let status = self.end_process(None);
        let models: Vec<(String, Weak<dyn ReleasedWithWorker>)> =
            lock(&self.models).drain(..).collect();
        let mut model_names = Vec::new();
        let mut held_by_others: Vec<Arc<dyn ReleasedWithWorker>> = Vec::new();
        for (name, model) in models {
            if let Some(model) = model.upgrade() {
                if !model.release_unless_held(self) {
                    held_by_others.push(model);
                }
                model_names.push(name);
            }
        }
        let event = SecurityEvent::new(SecurityEventKind::WorkerExited, SOURCE)
            .field("process", u64::from(self.identity.process_id()))
            .field("creation_stamp", self.identity.creation_stamp())
            .field("status", status)
            .field("reason", reason)
            .field("models", model_names.join(","));
        if let Err(error) = self.log.record(event) {
            tracing::error!(%error, "the worker's exit could not be recorded");
        }
        // The waiting requests fail last, so a caller that sees its request
        // fail finds the memory given back and the exit recorded.
        let waiting: Vec<Pending> = lock(&self.pending)
            .drain()
            .map(|(_, pending)| pending)
            .collect();
        for pending in waiting {
            if let Pending::Completion(route) = pending {
                *lock(&route.failure) = Some(CompletionFailure::WorkerGone(reason.to_string()));
            }
        }
        self.release_when_free(held_by_others);
    }

    /// Releases models a load or a request holds once they are let go, on a
    /// thread of its own: a reload holds its model while it waits on a
    /// worker, and that worker's exit must not wait on the reload (specs/0144,
    /// LCF-8).
    fn release_when_free(self: &Arc<Self>, models: Vec<Arc<dyn ReleasedWithWorker>>) {
        if models.is_empty() {
            return;
        }
        let gone = Arc::clone(self);
        let release = move || {
            for model in models {
                model.release_after_worker_exit(&gone);
            }
        };
        // Every waiting request has failed by now, so a release run here
        // when no thread starts waits on nothing that waits on this worker.
        let release_here = release.clone();
        if let Err(error) = std::thread::Builder::new()
            .name("anet-serve worker release".to_string())
            .spawn(release)
        {
            tracing::error!(%error, "the release thread could not start, so the models are released here");
            release_here();
        }
    }

    /// Asks the worker to exit, waits for it, and records the stop.
    fn shut_down(&self) {
        if !self.alive.swap(false, Ordering::SeqCst) {
            return;
        }
        *lock(&self.gone_reason) = Some("the worker was stopped".to_string());
        let asked = Packet::message(
            self.next_request(),
            &ServiceMessage::Shutdown {},
            Vec::new(),
        )
        .map_err(|error| error.to_string())
        .and_then(|packet| {
            lock(&self.writer)
                .send(&packet, &[])
                .map_err(|error| error.to_string())
        });
        if let Err(error) = &asked {
            tracing::warn!(%error, "the worker could not be asked to stop and is ended instead");
        }
        let deadline = asked
            .is_ok()
            .then(|| Instant::now() + ORDERLY_EXIT_DEADLINE);
        let status = self.end_process(deadline);
        lock(&self.pending).clear();
        let event = SecurityEvent::new(SecurityEventKind::WorkerStopped, SOURCE)
            .field("process", u64::from(self.identity.process_id()))
            .field("creation_stamp", self.identity.creation_stamp())
            .field("status", status);
        if let Err(error) = self.log.record(event) {
            tracing::error!(%error, "the worker's stop could not be recorded");
        }
    }

    /// Waits for the worker to exit by itself until `orderly_deadline`,
    /// ends it otherwise, reaps it and lifts its cap. Returns its exit
    /// status as text.
    fn end_process(&self, orderly_deadline: Option<Instant>) -> String {
        let Some(mut child) = lock(&self.child).take() else {
            return "already reaped".to_string();
        };
        let exited_in_order = match orderly_deadline {
            Some(deadline) => match ProcessWatch::new(self.identity) {
                Ok(mut watch) => watch.wait_until(deadline).unwrap_or(false),
                // A stale identity here means the worker is already gone.
                Err(_) => true,
            },
            None => false,
        };
        if !exited_in_order && let Err(error) = child.kill() {
            tracing::debug!(%error, "the worker was already gone when it was ended");
        }
        let status = match child.wait() {
            Ok(status) => status.to_string(),
            Err(error) => format!("unknown ({error})"),
        };
        drop(lock(&self.cap).take());
        status
    }
}

fn read_worker(connection: Arc<Connection>, mut reader: ChannelReader) {
    loop {
        match reader.receive(&WORKER_PACKET_LIMITS) {
            Ok(received) => {
                #[cfg(windows)]
                if let Err(reason) = connection.require_expected_class() {
                    connection.fail(&reason);
                    return;
                }
                if let Err(violation) = connection.dispatch(received.packet) {
                    connection.fail(&format!("the worker broke the protocol: {violation}"));
                    return;
                }
            }
            Err(ProtocolError::Closed) => {
                connection.fail("the worker closed its channel");
                return;
            }
            Err(error) => {
                connection.fail(&format!("the worker's channel could not be read: {error}"));
                return;
            }
        }
    }
}

struct CurrentWorker {
    connection: Option<Arc<Connection>>,
    models: usize,
}

/// Starts the worker when the first model needs it and stops it when the
/// last one is unloaded (WRK-2).
pub(crate) struct Supervisor {
    config: WorkerConfig,
    log: Arc<SecurityLog>,
    budget: Arc<EngineBudget>,
    current: Mutex<CurrentWorker>,
}

impl Supervisor {
    pub(crate) fn new(
        config: WorkerConfig,
        log: Arc<SecurityLog>,
        budget: Arc<EngineBudget>,
    ) -> Result<Self, ServeError> {
        config.check()?;
        Ok(Self {
            config,
            log,
            budget,
            current: Mutex::new(CurrentWorker {
                connection: None,
                models: 0,
            }),
        })
    }

    /// The running worker, started if there is none, counted as holding
    /// one more model.
    pub(crate) fn acquire(&self) -> Result<Arc<Connection>, ServeError> {
        let mut current = lock(&self.current);
        let running = current
            .connection
            .as_ref()
            .filter(|connection| connection.is_alive())
            .map(Arc::clone);
        if let Some(connection) = running {
            current.models += 1;
            return Ok(connection);
        }
        let connection = self.start()?;
        current.connection = Some(Arc::clone(&connection));
        current.models = 1;
        Ok(connection)
    }

    /// One model fewer on `connection`; the worker is stopped with its
    /// last model.
    pub(crate) fn release(&self, connection: &Arc<Connection>) {
        let stopped = {
            let mut current = lock(&self.current);
            let is_current = current
                .connection
                .as_ref()
                .is_some_and(|running| Arc::ptr_eq(running, connection));
            if !is_current {
                return;
            }
            current.models = current.models.saturating_sub(1);
            if current.models > 0 && connection.is_alive() {
                return;
            }
            current.models = 0;
            current.connection.take()
        };
        if let Some(connection) = stopped {
            connection.shut_down();
        }
    }

    fn start(&self) -> Result<Arc<Connection>, ServeError> {
        let start_failed = |what: &str, error: &dyn std::fmt::Display| {
            ServeError::WorkerStart(format!("{what}: {error}"))
        };
        let executable_digest = std::fs::File::open(&self.config.executable)
            .and_then(|mut file| Sha256Digest::of_reader(&mut file, EXECUTABLE_BYTE_LIMIT))
            .map_err(|error| start_failed("the executable could not be read", &error))?
            .0;
        let mut command = Command::new(&self.config.executable);
        command.env_clear().stderr(Stdio::inherit());
        #[cfg(unix)]
        let (reader, writer) = {
            let (reader, writer, worker_end) = super::transport::service_channel()
                .map_err(|error| start_failed("the channel could not be made", &error))?;
            command.stdin(Stdio::from(worker_end)).stdout(Stdio::null());
            (reader, writer)
        };
        #[cfg(windows)]
        {
            // Windows needs the system directory in the environment to
            // start a process that loads system libraries.
            if let Some(system_root) = std::env::var_os("SystemRoot") {
                command.env("SystemRoot", system_root);
            }
            command.stdin(Stdio::piped()).stdout(Stdio::piped());
            priority::configure(&mut command);
        }
        let mut child = command
            .spawn()
            .map_err(|error| start_failed("the executable could not be run", &error))?;
        // The command holds the worker's end of the channel; while it lives
        // the service would never see the channel close.
        drop(command);
        #[cfg(windows)]
        let (reader, writer) = {
            let output = child.stdout.take();
            let input = child.stdin.take();
            match (output, input) {
                (Some(output), Some(input)) => {
                    super::transport::service_channel_from_pipes(output, input)
                }
                _ => {
                    end_unstarted(&mut child);
                    return Err(ServeError::WorkerStart(
                        "the worker's pipes are missing".to_string(),
                    ));
                }
            }
        };
        let applied_cap = match cap::apply(
            &child,
            self.budget.memory_bytes(),
            None,
            self.config.cgroup_directory.as_deref(),
            "anet-worker",
        ) {
            Ok(applied_cap) => applied_cap,
            Err(error) => {
                end_unstarted(&mut child);
                return Err(error);
            }
        };
        // The class was set at creation; reading it back shows the system
        // honoured it before the worker is told anything (PRI-1).
        #[cfg(windows)]
        if let Err(reason) = priority::require_class(
            &child,
            priority::class_for(super::protocol::WirePriority::Idle),
        ) {
            end_unstarted(&mut child);
            return Err(ServeError::WorkerStart(reason));
        }
        let identity = match ProcessIdentity::of_running(child.id()) {
            Ok(identity) => identity,
            Err(error) => {
                end_unstarted(&mut child);
                return Err(start_failed("the worker could not be identified", &error));
            }
        };
        let cap_description = applied_cap.description().to_string();
        let connection = Arc::new(Connection {
            identity,
            writer: Mutex::new(writer),
            pending: Mutex::new(HashMap::new()),
            next_request: AtomicU64::new(HELLO_REQUEST + 1),
            alive: AtomicBool::new(true),
            gone_reason: Mutex::new(None),
            child: Mutex::new(Some(child)),
            cap: Mutex::new(Some(applied_cap)),
            models: Mutex::new(Vec::new()),
            log: Arc::clone(&self.log),
            #[cfg(windows)]
            expected_class: std::sync::atomic::AtomicU32::new(priority::class_for(
                super::protocol::WirePriority::Idle,
            )),
        });
        let reading = Arc::clone(&connection);
        if let Err(error) = std::thread::Builder::new()
            .name("anet-serve worker reader".to_string())
            .spawn(move || read_worker(reading, reader))
        {
            connection.fail("the service could not start reading the worker");
            return Err(start_failed(
                "the reader thread could not be started",
                &error,
            ));
        }
        self.greet(&connection)?;
        let started = SecurityEvent::new(SecurityEventKind::WorkerStarted, SOURCE)
            .field("process", u64::from(identity.process_id()))
            .field("creation_stamp", identity.creation_stamp())
            .field("executable", executable_digest)
            .field("cap", cap_description);
        #[cfg(windows)]
        let started = started.field("priority_class", priority::RECORDED_CLASS);
        if let Err(error) = self.log.record(started) {
            connection.fail("the worker's start could not be recorded");
            return Err(error.into());
        }
        Ok(connection)
    }

    /// The hello, and the check that the answer comes from the process
    /// that was started, speaking this protocol.
    fn greet(&self, connection: &Arc<Connection>) -> Result<(), ServeError> {
        let service = ProcessIdentity::current().map_err(|error| {
            ServeError::WorkerStart(format!("the service could not identify itself: {error}"))
        })?;
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        connection.send(
            HELLO_REQUEST,
            &ServiceMessage::Hello {
                version: PROTOCOL_VERSION,
                memory_bytes: self.budget.memory_bytes(),
                threads: self.budget.threads(),
                service: WireIdentity {
                    process_id: service.process_id(),
                    creation_stamp: service.creation_stamp(),
                },
            },
            Vec::new(),
            &[],
            Some(Pending::Ready(ready_tx)),
        )?;
        let (version, worker) = match ready_rx.recv_timeout(super::GREETING_DEADLINE) {
            Ok(ready) => ready,
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(connection.gone()),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                connection.fail("the worker did not answer the hello in time");
                return Err(connection.gone());
            }
        };
        if version != PROTOCOL_VERSION {
            connection.fail(
                &ProtocolError::Version {
                    found: version,
                    expected: PROTOCOL_VERSION,
                }
                .to_string(),
            );
            return Err(connection.gone());
        }
        let expected = connection.identity;
        if worker.process_id != expected.process_id()
            || worker.creation_stamp != expected.creation_stamp()
        {
            connection.fail(
                "the worker reported an identity that is not the process the service started",
            );
            return Err(connection.gone());
        }
        Ok(())
    }
}

/// Ends and reaps a worker that never got a connection.
fn end_unstarted(child: &mut Child) {
    if let Err(error) = child.kill() {
        tracing::debug!(%error, "the worker was already gone when it was ended");
    }
    if let Err(error) = child.wait() {
        tracing::warn!(%error, "the worker could not be reaped");
    }
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        let connection = lock(&self.current).connection.take();
        if let Some(connection) = connection {
            connection.shut_down();
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::sync::TryLockError;

    /// A model whose holder the test plays: a load or a request in progress
    /// holds `in_use`.
    #[derive(Default)]
    struct ModelInUse {
        in_use: Mutex<()>,
        released: AtomicBool,
    }

    impl ReleasedWithWorker for ModelInUse {
        fn release_unless_held(&self, _gone: &Connection) -> bool {
            match self.in_use.try_lock() {
                Ok(_) | Err(TryLockError::Poisoned(_)) => {
                    self.released.store(true, Ordering::SeqCst);
                    true
                }
                Err(TryLockError::WouldBlock) => false,
            }
        }

        fn release_after_worker_exit(&self, _gone: &Connection) {
            let _in_use = lock(&self.in_use);
            self.released.store(true, Ordering::SeqCst);
        }
    }

    /// A connection to a process that is not a worker, enough for the
    /// bookkeeping `fail` and `register_model` do.
    fn connection_to_sleeper() -> (Arc<Connection>, tempfile::TempDir) {
        let directory = anet_test_support::private_temp_dir();
        let log_directory = directory.path().join("log");
        anet_test_support::private_directory(&log_directory);
        let (log, _) =
            SecurityLog::create(anet_trust::SecurityLogConfig::new(&log_directory)).unwrap();
        let (_reader, writer, _worker_end) = super::super::transport::service_channel().unwrap();
        let child = Command::new("sleep")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let identity = ProcessIdentity::of_running(child.id()).unwrap();
        let connection = Arc::new(Connection {
            identity,
            writer: Mutex::new(writer),
            pending: Mutex::new(HashMap::new()),
            next_request: AtomicU64::new(HELLO_REQUEST + 1),
            alive: AtomicBool::new(true),
            gone_reason: Mutex::new(None),
            child: Mutex::new(Some(child)),
            cap: Mutex::new(None),
            models: Mutex::new(Vec::new()),
            log,
        });
        (connection, directory)
    }

    /// specs/0144 LCF-8: a worker gone before its model is registered
    /// refuses the registration, so the load gives back its reservation.
    #[test]
    fn a_model_is_not_registered_on_a_gone_worker() {
        let (connection, _directory) = connection_to_sleeper();
        let model: Arc<dyn ReleasedWithWorker> = Arc::new(ModelInUse::default());
        connection
            .register_model("first".to_string(), Arc::downgrade(&model))
            .unwrap();
        connection.fail("the test ended the worker");
        let refused = connection
            .register_model("second".to_string(), Arc::downgrade(&model))
            .unwrap_err();
        assert!(matches!(refused, ServeError::WorkerExited(_)), "{refused}");
        assert!(lock(&connection.models).is_empty());
    }

    /// specs/0144 LCF-8: a worker's exit fails its waiting requests without
    /// waiting for a model that a reload holds, and releases that model once
    /// the reload lets it go.
    #[test]
    fn an_exit_does_not_wait_behind_a_reload() {
        let (connection, _directory) = connection_to_sleeper();
        let free = Arc::new(ModelInUse::default());
        let reloading = Arc::new(ModelInUse::default());
        for (name, model) in [("free", &free), ("reloading", &reloading)] {
            let model: Arc<dyn ReleasedWithWorker> = Arc::clone(model) as _;
            connection
                .register_model(name.to_string(), Arc::downgrade(&model))
                .unwrap();
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        lock(&connection.pending).insert(7, Pending::Unload(reply_tx));
        let reload = lock(&reloading.in_use);

        let failing = Arc::clone(&connection);
        let failed = std::thread::spawn(move || failing.fail("the test ended the worker"));
        assert_eq!(
            reply_rx.recv_timeout(Duration::from_secs(10)),
            Err(mpsc::RecvTimeoutError::Disconnected),
            "the waiting request did not fail while a reload held a model"
        );
        failed.join().unwrap();
        assert!(free.released.load(Ordering::SeqCst));
        assert!(!reloading.released.load(Ordering::SeqCst));

        drop(reload);
        let deadline = Instant::now() + Duration::from_secs(10);
        while !reloading.released.load(Ordering::SeqCst) {
            assert!(
                Instant::now() < deadline,
                "the model was not released after the reload"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}
