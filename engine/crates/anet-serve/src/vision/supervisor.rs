use super::config::VisionConfig;
use super::decisions::DecisionSource;
use super::events::EventHub;
use super::protocol::{
    ANSWER_STATUSES, MAX_EGRESS_HOST_BYTES, Received, UNSOLICITED_REQUEST, VISION_PACKET_LIMITS,
    VISION_PROTOCOL_VERSION, VisionServiceMessage, VisionWorkerMessage, WireAnswerRange,
    WireFailure, WireListeners, WireModelRefusal,
};
use super::stream::StreamState;
use crate::errors::ServeError;
use crate::worker::cap::{self, AppliedCap};
use crate::worker::protocol::{Packet, ProtocolError, WireIdentity};
use crate::worker::transport::{ChannelReader, ChannelWriter};
use anet_host::{ProcessIdentity, ProcessWatch};
use anet_records::DecisionRecords;
use anet_trust::vision::{
    VISION_CONFIG_FILE, VisionBundleFiles, check_vision_bundle, check_vision_config,
};
use anet_trust::{
    AccessControl, ModelStore, SecurityEvent, SecurityEventKind, SecurityLog, Sha256Digest,
    VerifiedBundle, VisionChip,
};
use bytes::Bytes;
use std::collections::HashMap;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

const SOURCE: &str = env!("CARGO_PKG_NAME");
const STARTED_DEADLINE: Duration = Duration::from_secs(10);
const HOST_CHANGE_DEADLINE: Duration = Duration::from_secs(30);
const READY_DEADLINE: Duration = Duration::from_secs(120);
const MODELS_DEADLINE: Duration = Duration::from_secs(30);
const ORDERLY_EXIT_DEADLINE: Duration = Duration::from_secs(30);
const FIRST_RESTART_DELAY: Duration = Duration::from_secs(1);
const LONGEST_RESTART_DELAY: Duration = Duration::from_secs(60);
const SERVICE_THAT_RESETS_THE_DELAY: Duration = Duration::from_secs(600);
const EXECUTABLE_BYTE_LIMIT: u64 = 1 << 30;
const GROUP_PREFIX: &str = "anet-vision";
/// The label of the key that seals the worker's stored credentials
/// (specs/0033, VEG-6).
const SECRETS_KEY_LABEL: &[u8] = b"anet-vision secrets v1";
/// The label of the key that seals alarm pictures and clips (specs/0040,
/// VEV-1).
const MEDIA_KEY_LABEL: &[u8] = b"anet-vision media v1";

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) enum Answer {
    Json { status: u16, body: Vec<u8> },
    File(FileAnswer),
    Live(LiveAnswer),
}

/// A file answer whose pieces arrive under credit (specs/0038). Dropped
/// before its last piece was taken, it cancels the stream (VSA-4).
pub(crate) struct FileAnswer {
    pub name: String,
    pub size: u64,
    pub range: Option<WireAnswerRange>,
    request: u64,
    connection: Arc<Connection>,
    pieces: tokio::sync::mpsc::Receiver<Bytes>,
    finished: bool,
}

impl FileAnswer {
    /// Moves the pieces to the caller's body, granting one more piece for
    /// each the body takes. A worker or a caller that makes no progress
    /// within `idle` ends the stream (VSA-8, VSA-4); a failed stream ends
    /// the body with an error, short of its length (VSA-5).
    pub(crate) async fn forward(
        mut self,
        window: u32,
        idle: Duration,
        body: tokio::sync::mpsc::Sender<std::io::Result<Bytes>>,
    ) {
        let outcome = forward_pieces(
            &self.connection,
            self.request,
            &mut self.pieces,
            Some(self.size),
            window,
            idle,
            &body,
        )
        .await;
        let failure = match outcome {
            Forwarded::Ended { sent } if sent == self.size => {
                self.finished = true;
                return;
            }
            Forwarded::CallerLeft => return,
            Forwarded::Ended { .. } => "the vision worker's file stream failed",
            Forwarded::Stalled => "the vision worker's file stream stalled",
        };
        let _ = body.send(Err(std::io::Error::other(failure))).await;
    }
}

/// A live stream whose pieces arrive under credit until either side ends it
/// (specs/0043, LIV-2). Dropped before the worker ended it, it cancels the
/// stream (LIV-5).
pub(crate) struct LiveAnswer {
    request: u64,
    connection: Arc<Connection>,
    pieces: tokio::sync::mpsc::Receiver<Bytes>,
    finished: bool,
}

impl LiveAnswer {
    /// Moves the stream to the caller's body. The worker's end ends the body
    /// cleanly, since FLV has no length and a player reconnects at a
    /// keyframe; a stall on either side ends it with an error.
    pub(crate) async fn forward(
        mut self,
        window: u32,
        idle: Duration,
        body: tokio::sync::mpsc::Sender<std::io::Result<Bytes>>,
    ) {
        let outcome = forward_pieces(
            &self.connection,
            self.request,
            &mut self.pieces,
            None,
            window,
            idle,
            &body,
        )
        .await;
        match outcome {
            Forwarded::Ended { .. } => self.finished = true,
            Forwarded::CallerLeft => {}
            Forwarded::Stalled => {
                let _ = body
                    .send(Err(std::io::Error::other(
                        "the vision worker's live stream stalled",
                    )))
                    .await;
            }
        }
    }
}

impl Drop for LiveAnswer {
    fn drop(&mut self) {
        if !self.finished {
            self.connection.cancel_stream(self.request);
        }
    }
}

enum Forwarded {
    /// The worker ended the stream after `sent` bytes.
    Ended {
        sent: u64,
    },
    CallerLeft,
    Stalled,
}

/// Moves pieces to a caller's body, granting one more piece for each the
/// body takes, until the worker ends the stream, the caller leaves, or
/// either makes no progress within `idle` (VSA-4, VSA-8, LIV-5). A file of
/// `size` bytes needs no credit once its last piece is granted.
async fn forward_pieces(
    connection: &Arc<Connection>,
    request: u64,
    pieces: &mut tokio::sync::mpsc::Receiver<Bytes>,
    size: Option<u64>,
    window: u32,
    idle: Duration,
    body: &tokio::sync::mpsc::Sender<std::io::Result<Bytes>>,
) -> Forwarded {
    connection.grant(request, window);
    let mut sent = 0u64;
    loop {
        match tokio::time::timeout(idle, pieces.recv()).await {
            Ok(Some(piece)) => {
                sent += piece.len() as u64;
                match tokio::time::timeout(idle, body.send(Ok(piece))).await {
                    Ok(Ok(())) => {
                        if size.is_none_or(|size| sent < size) {
                            connection.grant(request, 1);
                        }
                    }
                    Ok(Err(_)) | Err(_) => return Forwarded::CallerLeft,
                }
            }
            Ok(None) => return Forwarded::Ended { sent },
            Err(_) => return Forwarded::Stalled,
        }
    }
}

impl Drop for FileAnswer {
    fn drop(&mut self) {
        if !self.finished {
            self.connection.cancel_stream(self.request);
        }
    }
}

/// One of the streams the service allows at once (specs/0038, VSA-6).
pub(crate) struct StreamPermit(Arc<AtomicU32>);

impl Drop for StreamPermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

type AnswerSender = oneshot::Sender<Result<Answer, ServeError>>;

enum Startup {
    Started {
        version: u32,
        worker: WireIdentity,
        chip: String,
    },
    Models(Result<(), Vec<WireModelRefusal>>),
    Ready,
}

#[derive(Default)]
struct Waiting {
    answers: HashMap<u64, AnswerSender>,
    /// Requests whose caller stopped waiting, with who sent each: the worker
    /// may still make a host change while serving one (specs/0039, HHL-5).
    abandoned: HashMap<u64, Option<String>>,
    /// Who sent each request still waited for, for the record of a host
    /// change the worker makes while serving it (specs/0039, HHL-5).
    callers: HashMap<u64, String>,
}

impl Waiting {
    /// Who sent `request`, whether its caller still waits or left.
    fn caller_of(&self, request: u64) -> Option<&str> {
        self.callers
            .get(&request)
            .or_else(|| self.abandoned.get(&request).and_then(Option::as_ref))
            .map(String::as_str)
    }

    /// Moves `request` from the callers to the abandoned requests once its
    /// caller stopped waiting (specs/0144, LCF-23).
    fn abandon(&mut self, request: u64) {
        if self.answers.remove(&request).is_some() {
            let caller = self.callers.remove(&request);
            self.abandoned.insert(request, caller);
        }
    }

    /// Forgets every request, as the worker that serves them is gone, and
    /// gives the senders of those still waited for.
    fn release(&mut self) -> Vec<AnswerSender> {
        self.abandoned.clear();
        self.callers.clear();
        self.answers.drain().map(|(_, sender)| sender).collect()
    }

    /// Forgets `request` once the worker has answered it.
    fn finish(&mut self, request: u64) -> Finished {
        self.callers.remove(&request);
        if let Some(sender) = self.answers.remove(&request) {
            return Finished::Waited(sender);
        }
        match self.abandoned.remove(&request) {
            Some(_) => Finished::Abandoned,
            None => Finished::Unknown,
        }
    }
}

/// Who an answer from the worker goes to.
enum Finished {
    Waited(AnswerSender),
    Abandoned,
    Unknown,
}

pub(crate) struct Connection {
    identity: ProcessIdentity,
    writer: Mutex<ChannelWriter>,
    waiting: Mutex<Waiting>,
    streams: Mutex<HashMap<u64, StreamState>>,
    piece_bytes: u64,
    startup: Mutex<Option<mpsc::SyncSender<Startup>>>,
    next_request: AtomicU64,
    alive: AtomicBool,
    ready: AtomicBool,
    child: Mutex<Option<Child>>,
    cap: Mutex<Option<AppliedCap>>,
    log: Arc<SecurityLog>,
    access: Arc<AccessControl>,
    events: Arc<EventHub>,
    decisions: DecisionSource,
    shared: Arc<Shared>,
    host_helper: Option<std::path::PathBuf>,
}

impl Connection {
    pub(crate) fn process_id(&self) -> u32 {
        self.identity.process_id()
    }

    fn is_serving(&self) -> bool {
        self.alive.load(Ordering::SeqCst) && self.ready.load(Ordering::SeqCst)
    }

    fn send(
        &self,
        request: u64,
        message: &VisionServiceMessage,
        part: Option<Vec<u8>>,
    ) -> Result<(), String> {
        let packet = message
            .packet(request, part)
            .map_err(|error| error.to_string())?;
        lock(&self.writer)
            .send(&packet, &[])
            .map_err(|error| format!("the worker's channel could not be written: {error}"))
    }

    fn send_file(
        &self,
        message: &VisionServiceMessage,
        file: std::os::fd::BorrowedFd<'_>,
    ) -> Result<(), String> {
        let packet = Packet::message(UNSOLICITED_REQUEST, message, Vec::new())
            .map_err(|error| error.to_string())?;
        lock(&self.writer)
            .send(&packet, &[file])
            .map_err(|error| format!("the worker's channel could not be written: {error}"))
    }

    fn send_unsolicited(&self, message: &VisionServiceMessage) -> Result<(), String> {
        let packet = Packet::message(UNSOLICITED_REQUEST, message, Vec::new())
            .map_err(|error| error.to_string())?;
        lock(&self.writer)
            .send(&packet, &[])
            .map_err(|error| format!("the worker's channel could not be written: {error}"))
    }

    /// Sends a message the caller does not wait on: off the async threads
    /// when there are any, since a write may wait on the channel's lock.
    fn send_control(self: &Arc<Self>, request: u64, message: VisionServiceMessage) {
        let connection = Arc::clone(self);
        let send = move || {
            if let Err(reason) = connection.send(request, &message, None) {
                connection.fail(&reason);
            }
        };
        match tokio::runtime::Handle::try_current() {
            Ok(runtime) => drop(runtime.spawn_blocking(send)),
            Err(_) => send(),
        }
    }

    fn grant(self: &Arc<Self>, request: u64, pieces: u32) {
        let streaming = lock(&self.streams)
            .get_mut(&request)
            .map(|state| state.grant(pieces))
            .is_some();
        if streaming {
            self.send_control(request, VisionServiceMessage::Credit { pieces });
        }
    }

    fn cancel_stream(self: &Arc<Self>, request: u64) {
        let streaming = lock(&self.streams)
            .get_mut(&request)
            .map(StreamState::cancel)
            .is_some();
        if streaming {
            self.send_control(request, VisionServiceMessage::Cancel {});
        }
    }

    fn abandon(&self, request: u64) {
        lock(&self.waiting).abandon(request);
    }

    fn dispatch(self: &Arc<Self>, received: Received<VisionWorkerMessage>) -> Result<(), String> {
        let Received {
            request,
            message,
            part,
        } = received;
        if request == UNSOLICITED_REQUEST {
            return match message {
                VisionWorkerMessage::Started {
                    version,
                    worker,
                    chip,
                } => self.signal_startup(Startup::Started {
                    version,
                    worker,
                    chip,
                }),
                VisionWorkerMessage::ModelsAccepted {} => {
                    self.signal_startup(Startup::Models(Ok(())))
                }
                VisionWorkerMessage::ModelsRefused { refusals } => {
                    if refusals.is_empty()
                        || refusals.len() > anet_trust::ServeSettings::MAX_VISION_MODELS
                    {
                        return Err(format!("a refusal of {} models", refusals.len()));
                    }
                    self.signal_startup(Startup::Models(Err(refusals)))
                }
                VisionWorkerMessage::Ready {} => {
                    self.signal_startup(Startup::Ready)?;
                    *lock(&self.startup) = None;
                    Ok(())
                }
                VisionWorkerMessage::Event {} => {
                    let bytes = part.ok_or("an event carries no body")?;
                    let bound = self.access.settings().serve.vision_max_event_bytes;
                    let Some(mut event) = EventHub::parse(&bytes, bound)? else {
                        return Ok(());
                    };
                    self.decisions
                        .record_alarm(&bytes, &mut event, self.access.clock().now())?;
                    self.events.publish_value(&event)
                }
                VisionWorkerMessage::Egress { kind, host, uses } => {
                    self.record_egress(&kind, &host, uses)
                }
                VisionWorkerMessage::Host {
                    ticket,
                    serving,
                    change,
                } => self.host_change(ticket, serving, change),
                VisionWorkerMessage::Answer { .. }
                | VisionWorkerMessage::AnswerStart { .. }
                | VisionWorkerMessage::AnswerPiece {}
                | VisionWorkerMessage::AnswerEnd { .. }
                | VisionWorkerMessage::LiveStart {}
                | VisionWorkerMessage::LivePiece {}
                | VisionWorkerMessage::LiveEnd { .. }
                | VisionWorkerMessage::Failed { .. } => {
                    Err("an answer to request 0, which the service never sends".to_string())
                }
            };
        }
        let outcome = match message {
            VisionWorkerMessage::Answer { status } => {
                if !ANSWER_STATUSES.contains(&status) {
                    return Err(format!("an answer with status {status}"));
                }
                Ok(Answer::Json {
                    status,
                    body: part.ok_or("an answer carries no body")?,
                })
            }
            VisionWorkerMessage::AnswerStart { name, size, range } => {
                return self.start_stream(request, name, size, range, part);
            }
            VisionWorkerMessage::AnswerPiece {} => {
                return self.stream_piece(request, part, false);
            }
            VisionWorkerMessage::LiveStart {} => {
                return self.start_live(request, part);
            }
            VisionWorkerMessage::LivePiece {} => {
                return self.stream_piece(request, part, true);
            }
            VisionWorkerMessage::LiveEnd { reason } => {
                if part.is_some() {
                    return Err("the end of a live stream carries a body".to_string());
                }
                let state = lock(&self.streams).remove(&request).ok_or_else(|| {
                    format!("the live end of request {request}, which streams nothing")
                })?;
                tracing::debug!(request, ?reason, "a live vision stream ended");
                return state.end_live();
            }
            VisionWorkerMessage::AnswerEnd { sha256 } => {
                if part.is_some() {
                    return Err("the end of a stream carries a body".to_string());
                }
                let state = lock(&self.streams).remove(&request).ok_or_else(|| {
                    format!("the end of request {request}, which streams nothing")
                })?;
                return state.end(sha256.as_deref());
            }
            VisionWorkerMessage::Failed {
                reason: WireFailure::Busy,
            } => Err(ServeError::VisionBusy),
            VisionWorkerMessage::Failed {
                reason: WireFailure::Malformed,
            } => Err(ServeError::Engine(
                "the vision worker could not read the request".to_string(),
            )),
            VisionWorkerMessage::Started { .. }
            | VisionWorkerMessage::ModelsAccepted {}
            | VisionWorkerMessage::ModelsRefused { .. }
            | VisionWorkerMessage::Ready {}
            | VisionWorkerMessage::Event {}
            | VisionWorkerMessage::Host { .. }
            | VisionWorkerMessage::Egress { .. } => {
                return Err(format!("a start-up or event message for request {request}"));
            }
        };
        let finished = lock(&self.waiting).finish(request);
        match finished {
            Finished::Waited(sender) => {
                let _ = sender.send(outcome);
                Ok(())
            }
            Finished::Abandoned => Ok(()),
            Finished::Unknown => Err(format!(
                "an answer to request {request}, which no request waits for"
            )),
        }
    }

    fn stream_piece(&self, request: u64, part: Option<Vec<u8>>, live: bool) -> Result<(), String> {
        let piece = part.ok_or("a piece carries no bytes")?;
        let mut streams = lock(&self.streams);
        let state = streams
            .get_mut(&request)
            .ok_or_else(|| format!("a piece for request {request}, which streams nothing"))?;
        if state.is_live() != live {
            return Err(format!(
                "a {} piece for request {request}, which streams a {}",
                if live { "live" } else { "file" },
                if state.is_live() { "live view" } else { "file" }
            ));
        }
        state.piece(piece, self.piece_bytes)
    }

    fn start_live(self: &Arc<Self>, request: u64, part: Option<Vec<u8>>) -> Result<(), String> {
        if part.is_some() {
            return Err("the start of a live stream carries a body".to_string());
        }
        let window = self.access.settings().serve.vision_stream_window;
        let (queue, pieces) = tokio::sync::mpsc::channel(window as usize);
        {
            let mut streams = lock(&self.streams);
            if streams.contains_key(&request) {
                return Err(format!("a second stream for request {request}"));
            }
            streams.insert(request, StreamState::live(queue));
        }
        let answer = LiveAnswer {
            request,
            connection: Arc::clone(self),
            pieces,
            finished: false,
        };
        self.hand_over(request, Answer::Live(answer))
    }

    /// Gives a streamed answer to the request waiting for it. A caller that
    /// left in the meantime drops it, which cancels the stream.
    fn hand_over(self: &Arc<Self>, request: u64, answer: Answer) -> Result<(), String> {
        let finished = lock(&self.waiting).finish(request);
        match finished {
            Finished::Waited(sender) => {
                let _ = sender.send(Ok(answer));
                Ok(())
            }
            Finished::Abandoned => {
                drop(answer);
                Ok(())
            }
            Finished::Unknown => {
                lock(&self.streams).remove(&request);
                Err(format!(
                    "a stream for request {request}, which no request waits for"
                ))
            }
        }
    }

    fn start_stream(
        self: &Arc<Self>,
        request: u64,
        name: String,
        size: u64,
        range: Option<WireAnswerRange>,
        part: Option<Vec<u8>>,
    ) -> Result<(), String> {
        if part.is_some() {
            return Err("the start of a stream carries a body".to_string());
        }
        if let Some(range) = range {
            let past_the_end = range.offset == range.total;
            if range.offset > range.total
                || size > range.total - range.offset
                || (past_the_end && size != 0)
            {
                return Err(format!(
                    "a range of {size} bytes at {} of {}",
                    range.offset, range.total
                ));
            }
        }
        let window = self.access.settings().serve.vision_stream_window;
        let (queue, pieces) = tokio::sync::mpsc::channel(window as usize);
        {
            let mut streams = lock(&self.streams);
            if streams.contains_key(&request) {
                return Err(format!("a second stream for request {request}"));
            }
            streams.insert(request, StreamState::new(size, queue));
        }
        let answer = FileAnswer {
            name,
            size,
            range,
            request,
            connection: Arc::clone(self),
            pieces,
            finished: false,
        };
        self.hand_over(request, Answer::File(answer))
    }

    /// Records the worker's report of outbound uses (specs/0033, VEG-4). A
    /// kind the site did not switch on was refused by the worker's gate, so
    /// its report breaks the protocol.
    /// Forwards a host change to the helper off the reader's thread, records
    /// it with who asked and how it went, and answers the worker (specs/0039,
    /// HHL-5). A change claimed for a request the service is not serving
    /// ends the worker.
    fn host_change(
        self: &Arc<Self>,
        ticket: u64,
        serving: Option<u64>,
        change: anet_host_helper::HostChange,
    ) -> Result<(), String> {
        let asked_by = match serving {
            None => "worker".to_string(),
            Some(request) => lock(&self.waiting)
                .caller_of(request)
                .map(str::to_string)
                .ok_or_else(|| {
                    format!("a host change for request {request}, which is not being served")
                })?,
        };
        let connection = Arc::clone(self);
        std::thread::Builder::new()
            .name("anet-vision-host-change".to_string())
            .spawn(move || {
                let outcome = match &connection.host_helper {
                    None => Err(format!(
                        "the host helper is not in use; a site admin installs it with `anet service install --with-host-helper` and gives the vision service `--host-helper <socket>` (specs/0039), so {} stays refused",
                        change.name()
                    )),
                    Some(socket) => anet_host_helper::client::request(socket, &change, HOST_CHANGE_DEADLINE)
                        .map_err(|error| error.to_string()),
                };
                let values = serde_json::to_string(&change)
                    .map_err(|error| format!("the change could not be written: {error}"));
                let recorded = values.and_then(|values| {
                    let mut event = SecurityEvent::new(SecurityEventKind::VisionHostChange, SOURCE)
                        .field("change", change.name())
                        .field("values", values)
                        .field("principal", asked_by.as_str())
                        .field("outcome", if outcome.is_ok() { "done" } else { "refused" });
                    if let Err(reason) = &outcome {
                        event = event.field("reason", reason.as_str());
                    }
                    connection
                        .log
                        .record(event)
                        .map_err(|error| format!("the host change could not be recorded: {error}"))
                });
                let answer = VisionServiceMessage::HostDone {
                    ticket,
                    error: match (&recorded, &outcome) {
                        (Err(reason), _) | (Ok(_), Err(reason)) => Some(reason.clone()),
                        (Ok(_), Ok(())) => None,
                    },
                };
                if let Err(reason) = connection.send_unsolicited(&answer) {
                    connection.fail(&reason);
                }
            })
            .map_err(|error| format!("the host change could not be started: {error}"))?;
        Ok(())
    }

    fn record_egress(&self, kind: &str, host: &str, uses: u64) -> Result<(), String> {
        let allowed = self.access.settings().serve.vision_egress;
        let known = kind == "camera" || allowed.iter().any(|allowed| allowed.name() == kind);
        if !known || uses == 0 || host.is_empty() || host.len() > MAX_EGRESS_HOST_BYTES {
            return Err(format!(
                "an outbound report of kind {kind:?} the site did not switch on"
            ));
        }
        let event = SecurityEvent::new(SecurityEventKind::VisionEgress, SOURCE)
            .field("kind", kind)
            .field("host", host)
            .field("uses", uses);
        self.log
            .record(event)
            .map(drop)
            .map_err(|error| format!("an outbound report could not be recorded: {error}"))
    }

    fn signal_startup(&self, startup: Startup) -> Result<(), String> {
        let sender = lock(&self.startup).clone();
        match sender {
            Some(sender) => sender
                .try_send(startup)
                .map_err(|_| "a start-up message nobody waits for".to_string()),
            None => Err("a start-up message after the worker was ready".to_string()),
        }
    }

    pub(crate) fn fail(&self, reason: &str) {
        if !self.alive.swap(false, Ordering::SeqCst) {
            return;
        }
        *lock(&self.startup) = None;
        let status = self.end_process(None);
        let event = SecurityEvent::new(SecurityEventKind::VisionWorkerExited, SOURCE)
            .field("process", u64::from(self.identity.process_id()))
            .field("creation_stamp", self.identity.creation_stamp())
            .field("status", status)
            .field("reason", reason);
        if let Err(error) = self.log.record(event) {
            tracing::error!(%error, "the vision worker's exit could not be recorded");
        }
        self.release_waiting(reason);
        self.events.close_all("vision_worker_exited", reason);
        self.shared.changed.notify_all();
    }

    fn shut_down(&self) {
        if !self.alive.swap(false, Ordering::SeqCst) {
            return;
        }
        *lock(&self.startup) = None;
        let asked = self.send_unsolicited(&VisionServiceMessage::Shutdown {});
        if let Err(error) = &asked {
            tracing::warn!(%error, "the vision worker could not be asked to stop and is ended instead");
        }
        let deadline = asked
            .is_ok()
            .then(|| Instant::now() + ORDERLY_EXIT_DEADLINE);
        let status = self.end_process(deadline);
        let event = SecurityEvent::new(SecurityEventKind::VisionWorkerStopped, SOURCE)
            .field("process", u64::from(self.identity.process_id()))
            .field("creation_stamp", self.identity.creation_stamp())
            .field("status", status);
        if let Err(error) = self.log.record(event) {
            tracing::error!(%error, "the vision worker's stop could not be recorded");
        }
        self.release_waiting("the service is stopping");
        self.events
            .close_all("shutting_down", "the service is stopping");
        self.shared.changed.notify_all();
    }

    fn release_waiting(&self, reason: &str) {
        // Dropping each stream's queue ends its body short of its length.
        lock(&self.streams).clear();
        let answers = lock(&self.waiting).release();
        for sender in answers {
            let _ = sender.send(Err(ServeError::VisionUnavailable(reason.to_string())));
        }
    }

    fn end_process(&self, orderly_deadline: Option<Instant>) -> String {
        let Some(mut child) = lock(&self.child).take() else {
            return "already reaped".to_string();
        };
        let exited_in_order = match orderly_deadline {
            Some(deadline) => match ProcessWatch::new(self.identity) {
                Ok(mut watch) => watch.wait_until(deadline).unwrap_or(false),
                Err(_) => true,
            },
            None => false,
        };
        if !exited_in_order && let Err(error) = child.kill() {
            tracing::debug!(%error, "the vision worker was already gone when it was ended");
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
        let received = reader.receive(&VISION_PACKET_LIMITS).and_then(|received| {
            if !received.descriptors.is_empty() {
                return Err(ProtocolError::Parts(
                    "the worker sent a descriptor, which it never may".to_string(),
                ));
            }
            let packet = received.packet;
            let message: VisionWorkerMessage = packet.parse()?;
            Ok(Received {
                request: packet.request,
                message,
                part: packet.blobs.into_iter().next(),
            })
        });
        match received {
            Ok(received) => {
                if let Err(violation) = connection.dispatch(received) {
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

struct State {
    current: Option<Arc<Connection>>,
    stopping: bool,
    /// Why the worker is kept down: an active bundle that does not verify
    /// or that the worker refused (specs/0032, VMT-8). Cleared when the
    /// active set changes.
    refused: Option<String>,
    /// Raised by every change of the active set, so the supervisor starts
    /// the worker again at once instead of after its restart delay.
    models_generation: u64,
}

/// The worker's state as the requests and the model routes both see it
/// (specs/0032, VMT-7).
enum WorkerState {
    Serving(Arc<Connection>),
    Starting,
    Stopping,
    Refused(String),
    Restarting,
}

impl State {
    fn worker_state(&self) -> WorkerState {
        match &self.current {
            Some(connection) if connection.is_serving() => {
                return WorkerState::Serving(Arc::clone(connection));
            }
            Some(connection) if connection.alive.load(Ordering::SeqCst) => {
                return WorkerState::Starting;
            }
            _ => {}
        }
        if self.stopping {
            return WorkerState::Stopping;
        }
        match &self.refused {
            Some(reason) => WorkerState::Refused(reason.clone()),
            None => WorkerState::Restarting,
        }
    }
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

pub struct VisionWorker {
    config: VisionConfig,
    store: Arc<ModelStore>,
    log: Arc<SecurityLog>,
    access: Arc<AccessControl>,
    shared: Arc<Shared>,
    events: Arc<EventHub>,
    records: Arc<DecisionRecords>,
    streams_open: Arc<AtomicU32>,
    lifecycle: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// One vision bundle import at a time (specs/0032, VMT-5).
    pub(crate) import_lock: tokio::sync::Mutex<()>,
    /// Held from reading the active set to saving its change, so two
    /// changes cannot overwrite each other unseen (VMT-7).
    pub(crate) models_lock: tokio::sync::Mutex<()>,
}

impl VisionWorker {
    pub(crate) fn new(
        config: VisionConfig,
        store: Arc<ModelStore>,
        log: Arc<SecurityLog>,
        access: Arc<AccessControl>,
        records: Option<Arc<DecisionRecords>>,
    ) -> Result<Self, ServeError> {
        config.check()?;
        // Every alarm is recorded as a decision (specs/0034, VDE-6).
        let records = records.ok_or_else(|| {
            ServeError::VisionConfig(
                "the vision worker needs a records directory, since every alarm is recorded"
                    .to_string(),
            )
        })?;
        Ok(Self {
            records,
            config,
            store,
            log,
            access,
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    current: None,
                    stopping: false,
                    refused: None,
                    models_generation: 0,
                }),
                changed: Condvar::new(),
            }),
            events: Arc::new(EventHub::default()),
            streams_open: Arc::new(AtomicU32::new(0)),
            lifecycle: Mutex::new(None),
            import_lock: tokio::sync::Mutex::new(()),
            models_lock: tokio::sync::Mutex::new(()),
        })
    }

    pub(crate) fn events(&self) -> &EventHub {
        &self.events
    }

    pub(crate) fn stream_permit(&self) -> Result<StreamPermit, ServeError> {
        let most = self.access.settings().serve.vision_max_streams;
        let open = self.streams_open.fetch_add(1, Ordering::SeqCst);
        // Dropped on refusal, the permit gives its place back.
        let permit = StreamPermit(Arc::clone(&self.streams_open));
        if open >= most {
            return Err(ServeError::VisionStreamsFull(most));
        }
        Ok(permit)
    }

    pub(crate) fn records(&self) -> &Arc<DecisionRecords> {
        &self.records
    }

    pub(crate) fn chip(&self) -> VisionChip {
        self.config.chip
    }

    pub(crate) fn start(self: &Arc<Self>) -> Result<(), ServeError> {
        let mut lifecycle = lock(&self.lifecycle);
        if lifecycle.is_some() {
            return Ok(());
        }
        let supervisor = Arc::clone(self);
        let handle = std::thread::Builder::new()
            .name("anet-serve vision supervisor".to_string())
            .spawn(move || supervisor.keep_running())
            .map_err(|error| {
                ServeError::VisionStart(format!("the supervisor thread could not start: {error}"))
            })?;
        *lifecycle = Some(handle);
        Ok(())
    }

    pub(crate) fn stop(&self) {
        let current = {
            let mut state = lock(&self.shared.state);
            state.stopping = true;
            state.current.take()
        };
        self.shared.changed.notify_all();
        if let Some(connection) = current {
            connection.shut_down();
        }
        if let Some(handle) = lock(&self.lifecycle).take()
            && handle.join().is_err()
        {
            tracing::error!("the vision supervisor thread panicked");
        }
    }

    pub(crate) fn serving(&self) -> Result<Arc<Connection>, ServeError> {
        match lock(&self.shared.state).worker_state() {
            WorkerState::Serving(connection) => Ok(connection),
            WorkerState::Starting => Err(ServeError::VisionUnavailable(
                "the worker is starting".to_string(),
            )),
            WorkerState::Stopping => Err(ServeError::VisionUnavailable(
                "the service is stopping".to_string(),
            )),
            WorkerState::Refused(reason) => Err(ServeError::VisionUnavailable(format!(
                "the worker is not started until the active vision models change: {reason}"
            ))),
            WorkerState::Restarting => Err(ServeError::VisionUnavailable(
                "the worker is not running; it is being started again".to_string(),
            )),
        }
    }

    pub(crate) async fn request(
        &self,
        message: VisionServiceMessage,
        part: Option<Vec<u8>>,
        wait: Duration,
    ) -> Result<Answer, ServeError> {
        let connection = self.serving()?;
        let request = connection.next_request.fetch_add(1, Ordering::SeqCst);
        let (sender, receiver) = oneshot::channel();
        {
            let mut waiting = lock(&connection.waiting);
            waiting.answers.insert(request, sender);
            if let VisionServiceMessage::Request { caller, .. } = &message {
                waiting.callers.insert(request, caller.id.clone());
            }
        }
        let mut guard = WaitGuard {
            connection: Arc::clone(&connection),
            request,
            answered: false,
        };
        let sending = Arc::clone(&connection);
        let sent = tokio::task::spawn_blocking(move || sending.send(request, &message, part)).await;
        match sent {
            Ok(Ok(())) => {}
            Ok(Err(reason)) => {
                connection.fail(&reason);
                guard.answered = true;
                return Err(ServeError::VisionUnavailable(reason));
            }
            Err(error) => {
                return Err(ServeError::Engine(format!(
                    "the vision request could not be sent: {error}"
                )));
            }
        }
        let outcome = tokio::time::timeout(wait, receiver).await;
        match outcome {
            Ok(Ok(answer)) => {
                guard.answered = true;
                answer
            }
            Ok(Err(_)) => {
                guard.answered = true;
                Err(ServeError::VisionUnavailable(
                    "the worker ended before it answered".to_string(),
                ))
            }
            Err(_) => Err(ServeError::VisionTimeout {
                seconds: u32::try_from(wait.as_secs()).unwrap_or(u32::MAX),
            }),
        }
    }

    /// The worker's state as the model routes report it, which they do
    /// whatever that state is (specs/0032, VMT-7).
    pub(crate) fn state_description(&self) -> String {
        match lock(&self.shared.state).worker_state() {
            WorkerState::Serving(_) => "serving".to_string(),
            WorkerState::Starting => "starting".to_string(),
            WorkerState::Stopping => "stopping".to_string(),
            WorkerState::Refused(reason) => format!("refused: {reason}"),
            WorkerState::Restarting => "restarting".to_string(),
        }
    }

    /// Restarts the worker at once on a new active set, whether it was
    /// serving, waiting to restart or kept down (specs/0032, VMT-7).
    pub(crate) fn restart_with_new_settings(&self) {
        let current = {
            let mut state = lock(&self.shared.state);
            state.models_generation += 1;
            state.refused = None;
            state.current.take()
        };
        self.shared.changed.notify_all();
        if let Some(connection) = current {
            connection.shut_down();
        }
    }

    fn keep_running(self: Arc<Self>) {
        let mut delay = FIRST_RESTART_DELAY;
        loop {
            let generation = {
                let mut state = lock(&self.shared.state);
                while state.refused.is_some() && !state.stopping {
                    state = self
                        .shared
                        .changed
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                }
                if state.stopping {
                    return;
                }
                state.models_generation
            };
            let started_at = Instant::now();
            match self.start_once() {
                Ok(connection) => {
                    let mut state = lock(&self.shared.state);
                    while connection.alive.load(Ordering::SeqCst)
                        && !state.stopping
                        && state.models_generation == generation
                    {
                        state = self
                            .shared
                            .changed
                            .wait(state)
                            .unwrap_or_else(PoisonError::into_inner);
                    }
                    if state.stopping {
                        return;
                    }
                    if state
                        .current
                        .as_ref()
                        .is_some_and(|current| Arc::ptr_eq(current, &connection))
                    {
                        state.current = None;
                    }
                    // A change of the active set while the worker started
                    // found no worker to stop, so the one that started on
                    // the old set is stopped here and started on the new.
                    if state.models_generation != generation {
                        drop(state);
                        connection.shut_down();
                        delay = FIRST_RESTART_DELAY;
                        continue;
                    }
                }
                Err(ServeError::VisionStartRefused(reason)) => {
                    let mut state = lock(&self.shared.state);
                    if state.models_generation == generation {
                        state.refused = Some(reason);
                    }
                    continue;
                }
                Err(error) => {
                    tracing::error!(%error, "the vision worker could not be started");
                }
            }
            if started_at.elapsed() >= SERVICE_THAT_RESETS_THE_DELAY {
                delay = FIRST_RESTART_DELAY;
            }
            let deadline = Instant::now() + delay;
            let mut state = lock(&self.shared.state);
            while !state.stopping && state.models_generation == generation {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                state = self
                    .shared
                    .changed
                    .wait_timeout(state, remaining)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
            if state.models_generation != generation {
                delay = FIRST_RESTART_DELAY;
                continue;
            }
            drop(state);
            delay = (delay * 2).min(LONGEST_RESTART_DELAY);
        }
    }

    /// Every active bundle verified afresh and checked against the vision
    /// bundle shape and this machine's chip (specs/0032, VMT-8). A bundle
    /// that fails keeps the worker down, recorded, rather than starting it
    /// without that model.
    fn active_models(&self) -> Result<Vec<ActiveModel>, ServeError> {
        let settings = self.access.settings().serve;
        let mut models: Vec<ActiveModel> = Vec::with_capacity(settings.vision_models.len());
        let mut active_bytes: u64 = 0;
        for digest in &settings.vision_models {
            let checked = (|| -> Result<ActiveModel, String> {
                let bundle = self
                    .store
                    .verified_bundle(*digest)
                    .map_err(|error| error.to_string())?;
                let files = check_vision_bundle(&bundle).map_err(|error| error.to_string())?;
                if files.role.chip() != self.config.chip {
                    return Err(format!(
                        "it is built for {}, this machine's vision worker for {}",
                        files.role.chip(),
                        self.config.chip
                    ));
                }
                let config = bundle
                    .read_file(VISION_CONFIG_FILE)
                    .map_err(|error| error.to_string())?;
                check_vision_config(&files, &config).map_err(|error| error.to_string())?;
                if models.iter().any(|model| model.files.role == files.role) {
                    return Err(format!(
                        "another active bundle has the role {}",
                        files.role.to_model_role()
                    ));
                }
                Ok(ActiveModel { bundle, files })
            })();
            let model = match checked {
                Ok(model) => model,
                Err(reason) => return Err(self.refuse_start(Some(*digest), &reason)),
            };
            active_bytes = active_bytes.saturating_add(model.files.handed_bytes());
            models.push(model);
        }
        if active_bytes > settings.vision_max_active_bytes {
            return Err(self.refuse_start(
                None,
                &format!(
                    "the active vision models hold {active_bytes} bytes, above the bound of {}",
                    settings.vision_max_active_bytes
                ),
            ));
        }
        Ok(models)
    }

    fn refuse_start(&self, bundle: Option<Sha256Digest>, reason: &str) -> ServeError {
        let mut event = SecurityEvent::new(SecurityEventKind::VisionWorkerStartRefused, SOURCE)
            .field("reason", reason);
        if let Some(bundle) = bundle {
            event = event.field("bundle", bundle);
        }
        if let Err(error) = self.log.record(event) {
            tracing::error!(%error, "the refused vision worker start could not be recorded");
        }
        let reason = match bundle {
            Some(bundle) => format!("bundle {bundle}: {reason}"),
            None => reason.to_string(),
        };
        ServeError::VisionStartRefused(reason)
    }

    fn start_once(&self) -> Result<Arc<Connection>, ServeError> {
        let start_failed = |what: &str, error: &dyn std::fmt::Display| {
            ServeError::VisionStart(format!("{what}: {error}"))
        };
        let models = self.active_models()?;
        let executable_digest = std::fs::File::open(&self.config.executable)
            .and_then(|mut file| Sha256Digest::of_reader(&mut file, EXECUTABLE_BYTE_LIMIT))
            .map_err(|error| start_failed("the executable could not be read", &error))?
            .0;
        let (reader, writer, worker_end) = crate::worker::transport::service_channel()
            .map_err(|error| start_failed("the channel could not be made", &error))?;
        let mut command = Command::new(&self.config.executable);
        command
            .env_clear()
            .env("ANET_VISION_DATA_DIR", &self.config.data_directory)
            .env("ANET_VISION_APP_DATA_DIR", &self.config.install_directory)
            .env("LD_LIBRARY_PATH", self.config.library_directory())
            .current_dir(self.config.working_directory()?)
            .stdin(Stdio::from(worker_end))
            .stdout(Stdio::null())
            .stderr(Stdio::inherit());
        crate::worker::forbid_new_privileges(&mut command);
        let mut child = command
            .spawn()
            .map_err(|error| start_failed("the executable could not be run", &error))?;
        drop(command);
        let applied_cap = match cap::apply(
            &child,
            self.config.memory_bytes,
            Some(self.config.cpu_cores),
            Some(&self.config.cgroup_directory),
            GROUP_PREFIX,
        ) {
            Ok(applied_cap) => applied_cap,
            Err(error) => {
                end_unstarted(&mut child);
                return Err(error);
            }
        };
        let identity = match ProcessIdentity::of_running(child.id()) {
            Ok(identity) => identity,
            Err(error) => {
                end_unstarted(&mut child);
                return Err(start_failed("the worker could not be identified", &error));
            }
        };
        let cap_description = applied_cap.description().to_string();
        let (startup_tx, startup_rx) = mpsc::sync_channel(2);
        let connection = Arc::new(Connection {
            identity,
            writer: Mutex::new(writer),
            waiting: Mutex::new(Waiting::default()),
            streams: Mutex::new(HashMap::new()),
            piece_bytes: self.access.settings().serve.vision_piece_bytes,
            startup: Mutex::new(Some(startup_tx)),
            next_request: AtomicU64::new(UNSOLICITED_REQUEST + 1),
            alive: AtomicBool::new(true),
            ready: AtomicBool::new(false),
            child: Mutex::new(Some(child)),
            cap: Mutex::new(Some(applied_cap)),
            log: Arc::clone(&self.log),
            access: Arc::clone(&self.access),
            events: Arc::clone(&self.events),
            decisions: DecisionSource {
                records: Arc::clone(&self.records),
                handed: models
                    .iter()
                    .map(|model| (model.bundle.digest(), model.bundle.version()))
                    .collect(),
                runtime_digest: executable_digest,
            },
            shared: Arc::clone(&self.shared),
            host_helper: self.config.host_helper.clone(),
        });
        let reading = Arc::clone(&connection);
        if let Err(error) = std::thread::Builder::new()
            .name("anet-serve vision reader".to_string())
            .spawn(move || read_worker(reading, reader))
        {
            connection.fail("the service could not start reading the worker");
            return Err(start_failed(
                "the reader thread could not be started",
                &error,
            ));
        }
        {
            let mut state = lock(&self.shared.state);
            if state.stopping {
                drop(state);
                connection.shut_down();
                return Err(ServeError::VisionUnavailable(
                    "the service is stopping".to_string(),
                ));
            }
            state.current = Some(Arc::clone(&connection));
        }
        if let Err(error) = self.greet(&connection, &startup_rx) {
            connection.fail(&format!("the worker could not be greeted: {error}"));
            return Err(error);
        }
        self.hand_over(&connection, &startup_rx, &models)?;
        let handed: Vec<String> = models
            .iter()
            .map(|model| model.bundle.digest().to_string())
            .collect();
        drop(models);
        let started = SecurityEvent::new(SecurityEventKind::VisionWorkerStarted, SOURCE)
            .field("process", u64::from(identity.process_id()))
            .field("creation_stamp", identity.creation_stamp())
            .field("executable", executable_digest)
            .field("cap", cap_description)
            .field("models", handed.join(","));
        if let Err(error) = self.log.record(started) {
            connection.fail("the worker's start could not be recorded");
            return Err(error.into());
        }
        match startup_rx.recv_timeout(READY_DEADLINE) {
            Ok(Startup::Ready) => {
                connection.ready.store(true, Ordering::SeqCst);
                Ok(connection)
            }
            Ok(Startup::Started { .. } | Startup::Models(_)) => {
                connection.fail("the worker repeated a start-up message");
                Err(gone(&connection))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                connection.fail("the worker did not report readiness in time");
                Err(gone(&connection))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(gone(&connection)),
        }
    }

    fn greet(
        &self,
        connection: &Arc<Connection>,
        startup: &mpsc::Receiver<Startup>,
    ) -> Result<(), ServeError> {
        let service = ProcessIdentity::current().map_err(|error| {
            ServeError::VisionStart(format!("the service could not identify itself: {error}"))
        })?;
        let settings = self.access.settings().serve;
        let key = self
            .access
            .site_key()
            .derive_bytes(SECRETS_KEY_LABEL)
            .map_err(|error| {
                ServeError::VisionStart(format!("the secrets key could not be derived: {error}"))
            })?;
        let secret_key: zeroize::Zeroizing<String> =
            zeroize::Zeroizing::new(key.iter().map(|byte| format!("{byte:02x}")).collect());
        let media = self
            .access
            .site_key()
            .derive_bytes(MEDIA_KEY_LABEL)
            .map_err(|error| {
                ServeError::VisionStart(format!("the media key could not be derived: {error}"))
            })?;
        let media_key: zeroize::Zeroizing<String> =
            zeroize::Zeroizing::new(media.iter().map(|byte| format!("{byte:02x}")).collect());
        let hello = VisionServiceMessage::Hello {
            version: VISION_PROTOCOL_VERSION,
            service: WireIdentity {
                process_id: service.process_id(),
                creation_stamp: service.creation_stamp(),
            },
            piece_bytes: connection.piece_bytes,
            egress: settings.vision_egress,
            discovery_interface: settings.vision_discovery_interface,
            listeners: WireListeners {
                gb28181: settings.vision_gb28181,
                responder_interface: settings.vision_responder_interface,
            },
            openvino_device: settings.vision_openvino_device,
            secret_key: secret_key.to_string(),
            media_key: media_key.to_string(),
            retention_days: settings.records_retention_days,
        };
        if let Err(reason) = connection.send_unsolicited(&hello) {
            connection.fail(&reason);
            return Err(gone(connection));
        }
        let (version, worker, chip) = match startup.recv_timeout(STARTED_DEADLINE) {
            Ok(Startup::Started {
                version,
                worker,
                chip,
            }) => (version, worker, chip),
            Ok(Startup::Ready | Startup::Models(_)) => {
                connection.fail("the worker sent another message before it answered the hello");
                return Err(gone(connection));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                connection.fail("the worker did not answer the hello in time");
                return Err(gone(connection));
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(gone(connection)),
        };
        if version != VISION_PROTOCOL_VERSION {
            connection.fail(
                &ProtocolError::Version {
                    found: version,
                    expected: VISION_PROTOCOL_VERSION,
                }
                .to_string(),
            );
            return Err(gone(connection));
        }
        let expected = connection.identity;
        if worker.process_id != expected.process_id()
            || worker.creation_stamp != expected.creation_stamp()
        {
            connection.fail(
                "the worker reported an identity that is not the process the service started",
            );
            return Err(gone(connection));
        }
        if VisionChip::from_name(&chip) != Some(self.config.chip) {
            let reason = format!(
                "the worker is built for {chip:?}, and --vision-chip names {}",
                self.config.chip
            );
            connection.fail(&reason);
            return Err(self.refuse_start(None, &reason));
        }
        Ok(())
    }

    /// Each active bundle's `config.json` and model file as the sealed
    /// copies the store verified, one descriptor per packet (specs/0032,
    /// VMT-8). The worker reads exactly the bytes that were hashed and can
    /// name no file of the store.
    fn hand_over(
        &self,
        connection: &Arc<Connection>,
        startup: &mpsc::Receiver<Startup>,
        models: &[ActiveModel],
    ) -> Result<(), ServeError> {
        let sent = (|| -> Result<(), String> {
            for model in models {
                connection.send_unsolicited(&VisionServiceMessage::Model {
                    role: model.files.role.to_model_role().to_string(),
                    digest: model.bundle.digest().to_string(),
                    version: model.bundle.version(),
                    signer: model.bundle.signer().to_string(),
                })?;
                // config.json, the primary model file, then the other data
                // files in manifest order (specs/0041, VMF-4).
                let files = [
                    (VISION_CONFIG_FILE, model.files.config_bytes),
                    (model.files.model_file.as_str(), model.files.model_bytes),
                ]
                .into_iter()
                .chain(
                    model
                        .files
                        .other_files
                        .iter()
                        .map(|(name, bytes)| (name.as_str(), *bytes)),
                );
                for (name, bytes) in files {
                    let file = sealed_copy(&model.bundle, name)?;
                    connection.send_file(
                        &VisionServiceMessage::ModelFile {
                            name: name.to_string(),
                            bytes,
                        },
                        file,
                    )?;
                }
            }
            connection.send_unsolicited(&VisionServiceMessage::ModelsEnd {})
        })();
        if let Err(reason) = sent {
            connection.fail(&reason);
            return Err(gone(connection));
        }
        match startup.recv_timeout(MODELS_DEADLINE) {
            Ok(Startup::Models(Ok(()))) => Ok(()),
            Ok(Startup::Models(Err(refusals))) => {
                let reason = refusals
                    .iter()
                    .map(|refusal| format!("bundle {}: {}", refusal.digest, refusal.reason))
                    .collect::<Vec<_>>()
                    .join("; ");
                let reason = format!("the worker refused the active models: {reason}");
                connection.fail(&reason);
                Err(self.refuse_start(None, &reason))
            }
            Ok(Startup::Started { .. } | Startup::Ready) => {
                connection.fail("the worker did not answer the models it was handed");
                Err(gone(connection))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                connection.fail("the worker did not answer the models in time");
                Err(gone(connection))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(gone(connection)),
        }
    }
}

/// The sealed in-memory copy a listed file was verified into, which is the
/// only form the worker takes a model in.
#[cfg(target_os = "linux")]
fn sealed_copy<'bundle>(
    bundle: &'bundle VerifiedBundle,
    name: &str,
) -> Result<std::os::fd::BorrowedFd<'bundle>, String> {
    use std::os::fd::AsFd;
    if !bundle.is_sealed_in_memory() {
        return Err(format!(
            "bundle {} was not verified into sealed copies",
            bundle.digest()
        ));
    }
    bundle
        .file_handle(name)
        .map(AsFd::as_fd)
        .ok_or_else(|| format!("bundle {} holds no {name}", bundle.digest()))
}

#[cfg(not(target_os = "linux"))]
fn sealed_copy<'bundle>(
    bundle: &'bundle VerifiedBundle,
    _name: &str,
) -> Result<std::os::fd::BorrowedFd<'bundle>, String> {
    Err(format!(
        "bundle {} cannot be handed over: the vision worker takes sealed copies, on Linux only",
        bundle.digest()
    ))
}

/// An active bundle held for the handover; its sealed copies stay open
/// until the worker has taken its own descriptors.
struct ActiveModel {
    bundle: VerifiedBundle,
    files: VisionBundleFiles,
}

impl Drop for VisionWorker {
    fn drop(&mut self) {
        let current = lock(&self.shared.state).current.take();
        if let Some(connection) = current {
            connection.shut_down();
        }
    }
}

fn gone(connection: &Connection) -> ServeError {
    ServeError::VisionStart(format!(
        "the worker (process {}) ended while starting",
        connection.process_id()
    ))
}

struct WaitGuard {
    connection: Arc<Connection>,
    request: u64,
    answered: bool,
}

impl Drop for WaitGuard {
    fn drop(&mut self) {
        if !self.answered {
            self.connection.abandon(self.request);
        }
    }
}

fn end_unstarted(child: &mut Child) {
    if let Err(error) = child.kill() {
        tracing::debug!(%error, "the vision worker was already gone when it was ended");
    }
    if let Err(error) = child.wait() {
        tracing::warn!(%error, "the vision worker could not be reaped");
    }
}

#[cfg(test)]
mod waiting_tests {
    use super::*;

    const ENGINEER: &str = "engineer";

    fn waiting_on(request: u64) -> (Waiting, oneshot::Receiver<Result<Answer, ServeError>>) {
        let mut waiting = Waiting::default();
        let (sender, receiver) = oneshot::channel();
        waiting.answers.insert(request, sender);
        waiting.callers.insert(request, ENGINEER.to_string());
        (waiting, receiver)
    }

    /// specs/0144 LCF-23: an abandoned request leaves the callers, while a
    /// host change the worker still makes for it is recorded with its
    /// caller, and the worker's answer to it forgets it.
    #[test]
    fn an_abandoned_request_leaves_the_callers() {
        let (mut waiting, _receiver) = waiting_on(7);
        waiting.abandon(7);
        assert!(waiting.callers.is_empty());
        assert!(waiting.answers.is_empty());
        assert_eq!(waiting.caller_of(7), Some(ENGINEER));
        assert!(matches!(waiting.finish(7), Finished::Abandoned));
        assert!(waiting.abandoned.is_empty());
        assert_eq!(waiting.caller_of(7), None);
    }

    /// specs/0144 LCF-23: a worker that ends leaves no caller behind, of a
    /// request waited for or of one abandoned.
    #[test]
    fn a_gone_worker_leaves_no_callers() {
        let (mut waiting, _receiver) = waiting_on(7);
        let (sender, _second_receiver) = oneshot::channel();
        waiting.answers.insert(8, sender);
        waiting.callers.insert(8, ENGINEER.to_string());
        waiting.abandon(7);
        assert_eq!(waiting.release().len(), 1);
        assert!(waiting.callers.is_empty());
        assert!(waiting.abandoned.is_empty());
        assert!(waiting.answers.is_empty());
    }
}
