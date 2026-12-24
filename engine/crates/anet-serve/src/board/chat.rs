//! Chat with the model a board serves (specs/0073, DGW-6 to DGW-8 and DGW-10): one request at a
//! time continues the board's own conversation or starts a new one, the reply streams as the board
//! writes it, and its record goes to `anet`'s records.

use super::{BoardLink, BoardState, Boards, Talk, link_is_dead};
use crate::engine::{ChatModel, ModelInfo, RunningCompletion};
use crate::errors::ServeError;
use anet_explain::TextCompletionRequest;
use anet_explain::chat::{Completion, CompletionRequest, CompletionStart, TokenStreamAsync};
use anet_explain::errors::{GenerationFailure, RequestError};
use anet_explain::llm::WriteOutput;
use anet_micro_link::{ChatRecord, ReplyEnd};
use anet_records::{BoardReplyRecord, DecisionRecords};
use anet_trust::{ModelStore, SecurityEvent, SecurityEventKind, SecurityLog, Sha256Digest};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

const USER: &str = "user";
const ASSISTANT: &str = "assistant";

/// How a request meets the board's conversation (DGW-6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Turn {
    /// The request's history is the board's conversation, from the same principal.
    Continue,
    /// The request holds one message: the board starts a new conversation first.
    Start,
}

/// Decides how a request with `history` from `owner` meets what the board holds; the reason a
/// request is refused, otherwise.
pub(crate) fn plan_turn(
    talk: &Talk,
    model: Sha256Digest,
    owner: &str,
    history: &[(String, String)],
) -> Result<Turn, &'static str> {
    if talk.holder != Some(model) {
        return Err("the board now serves another model; load this one again");
    }
    if history.is_empty() {
        return Ok(Turn::Start);
    }
    if talk.owner.as_deref() == Some(owner) && history == talk.conversation.as_slice() {
        return Ok(Turn::Continue);
    }
    Err("the board holds its own conversation; continue it message by message, or start a new one")
}

pub struct BoardChatModel {
    model: Arc<BoardModelRef>,
}

/// What a board chat model is made from when the board serves it.
pub(crate) struct BoardModelSource {
    pub(crate) boards: Boards,
    /// The store the model is read from again when the board serves another one since.
    pub(crate) store: Arc<ModelStore>,
    pub(crate) info: ModelInfo,
    /// The principal whose permitted load the model is.
    pub(crate) loaded_by: String,
    pub(crate) model_sha256: String,
    pub(crate) records: Arc<DecisionRecords>,
    pub(crate) log: Arc<SecurityLog>,
}

/// What a reply needs of the model, shared with its thread.
struct BoardModelRef {
    boards: Boards,
    store: Arc<ModelStore>,
    info: ModelInfo,
    loaded_by: String,
    name: String,
    version: u64,
    digest: Sha256Digest,
    model_sha256: String,
    records: Arc<DecisionRecords>,
    log: Arc<SecurityLog>,
}

impl BoardModelRef {
    /// A request refused for what it asks (DGW-6), logged in the security log (DGW-9).
    fn refused(&self, reason: &str) -> ServeError {
        let event = SecurityEvent::new(SecurityEventKind::RequestRefused, env!("CARGO_PKG_NAME"))
            .field("model", self.name.as_str())
            .field("bundle", self.digest)
            .field("reason", reason);
        // The refusal stands whether or not it is logged; a log that fails reports itself.
        if let Err(error) = self.log.record(event) {
            tracing::error!(%error, "a board request's refusal could not be logged");
        }
        ServeError::Bound {
            field: "messages",
            reason: format!("model {:?} runs on a board: {reason}", self.name),
        }
    }

    fn lock_talk(&self) -> std::sync::MutexGuard<'_, Talk> {
        self.boards
            .talk
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn state(&self) -> &Arc<Mutex<BoardState>> {
        &self.boards.state
    }
}

impl BoardChatModel {
    pub(crate) fn new(source: BoardModelSource) -> Self {
        let BoardModelSource {
            boards,
            store,
            info,
            loaded_by,
            model_sha256,
            records,
            log,
        } = source;
        Self {
            model: Arc::new(BoardModelRef {
                boards,
                store,
                name: info.name.clone(),
                version: info.version,
                digest: info.digest,
                info,
                loaded_by,
                model_sha256,
                records,
                log,
            }),
        }
    }
}

impl ChatModel for BoardChatModel {
    fn complete(&self, request: CompletionRequest) -> Result<RunningCompletion, ServeError> {
        if request
            .tools
            .as_ref()
            .is_some_and(|tools| tools.offers_tools())
        {
            return Err(self.model.refused("it takes no tools"));
        }
        if request.system_prompt.is_some() {
            return Err(self
                .model
                .refused("board chat does not support system messages"));
        }
        if !request.media.is_empty() {
            return Err(self.model.refused("it reads text only"));
        }
        let history = conversation_of(&request);
        plan_turn(
            &self.model.lock_talk(),
            self.model.digest,
            &request.owner,
            &history,
        )
        .map_err(|reason| self.model.refused(reason))?;
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (tokens_tx, tokens_rx) = tokio::sync::mpsc::unbounded_channel();
        let stopped = Arc::new(AtomicBool::new(false));
        let reply = Reply {
            model: Arc::clone(&self.model),
            history,
            request,
            started: Some(started_tx),
            tokens: tokens_tx,
            stopped: Arc::clone(&stopped),
        };
        std::thread::Builder::new()
            .name("anet-board-reply".to_string())
            .spawn(move || reply.run())
            .map_err(|error| ServeError::Engine(format!("the board's reply thread: {error}")))?;
        Ok(RunningCompletion {
            completion: Completion {
                started: started_rx,
                stream: TokenStreamAsync::new(tokens_rx),
            },
            end: Box::new(move |_| stopped.store(true, Ordering::SeqCst)),
            failure: None,
        })
    }

    fn complete_text(
        &self,
        _request: TextCompletionRequest,
    ) -> Result<RunningCompletion, ServeError> {
        Err(ServeError::NoTextCompletion(format!(
            "Model {:?}",
            self.model.name
        )))
    }

    fn count(&self, request: CompletionRequest) -> Result<usize, ServeError> {
        drop(request);
        Err(self
            .model
            .refused("it counts a prompt's tokens only while it answers it"))
    }

    /// The board's conversation of a forgotten principal is not continued by anyone.
    fn forget_owner(&self, owner: &str) -> Result<(), ServeError> {
        let mut talk = self.model.lock_talk();
        if talk.owner.as_deref() == Some(owner) {
            talk.forget_conversation();
        }
        Ok(())
    }

    /// A board holds one conversation and stores none for its model's next load.
    fn begin_unload(&self) {}

    /// A model the engine holds loaded while the board serves another since is served again, so
    /// a load never reports a model the board does not serve (specs/0144, LCF-7).
    fn ensure_ready(&self) -> Result<(), ServeError> {
        if self.model.lock_talk().holder == Some(self.model.digest) {
            return Ok(());
        }
        self.model
            .boards
            .serve_again(&self.model.store, &self.model.info, &self.model.loaded_by)
    }
}

/// One reply, run on its own thread while the board's link is held (DGW-10).
struct Reply {
    model: Arc<BoardModelRef>,
    history: Vec<(String, String)>,
    request: CompletionRequest,
    started: Option<tokio::sync::oneshot::Sender<Result<CompletionStart, RequestError>>>,
    tokens: tokio::sync::mpsc::UnboundedSender<WriteOutput>,
    stopped: Arc<AtomicBool>,
}

impl Reply {
    fn run(mut self) {
        let state_handle = Arc::clone(self.model.state());
        let mut state = state_handle.lock().unwrap_or_else(PoisonError::into_inner);
        // The caller may have left while this reply waited for the link, and starting it could
        // end another conversation for nobody (specs/0172, FIM-25).
        if self.stopped.load(Ordering::SeqCst) {
            return;
        }
        if let Err(reason) = self.converse(&mut state) {
            self.fail(reason);
        }
    }

    fn converse(&mut self, state: &mut BoardState) -> Result<(), String> {
        // Checked again with the link held: another reply may have moved the conversation on
        // since the request was accepted.
        let turn = plan_turn(
            &self.model.lock_talk(),
            self.model.digest,
            &self.request.owner,
            &self.history,
        )
        .map_err(|reason| self.model.refused(reason).to_string())?;
        let Some(link) = state.link.as_mut() else {
            return Err("the board link is not open; load the model again".to_string());
        };
        if turn == Turn::Start {
            if let Err(error) = link.chat_reset() {
                return Err(self.board_failed(state, &error));
            }
            let mut talk = self.model.lock_talk();
            talk.forget_conversation();
            talk.owner = Some(self.request.owner.clone());
        }
        let Some(link) = state.link.as_mut() else {
            return Err("the board link is not open; load the model again".to_string());
        };
        let (record, text) = match self.ask(link) {
            Ok(answered) => answered,
            Err(error) => return Err(self.board_failed(state, &error)),
        };
        // The board has taken the turn whether or not its record is kept, so a reply that is not
        // finished leaves a conversation this service no longer knows.
        let end = match self.record(&record) {
            Ok(end) => end,
            Err(reason) => {
                self.model.lock_talk().forget_conversation();
                return Err(reason);
            }
        };
        {
            let mut talk = self.model.lock_talk();
            talk.conversation
                .push((USER.to_string(), self.request.user_message.clone()));
            talk.conversation
                .push((ASSISTANT.to_string(), text.clone()));
        }
        let ended = if end == ReplyEnd::FullContext {
            WriteOutput::DoneAtContextLimit(text)
        } else {
            WriteOutput::Done(text)
        };
        let _ = self.tokens.send(ended);
        Ok(())
    }

    /// Sends the message and streams the reply as the board writes it (DGW-7, DGW-13).
    fn ask(
        &mut self,
        link: &mut BoardLink,
    ) -> Result<(ChatRecord, String), anet_micro_link::LinkError> {
        let limit = self.request.max_response_tokens.map(|limit| limit.get());
        let parts = std::cell::Cell::new(0u32);
        let mut text = String::new();
        let started = &mut self.started;
        let tokens = &self.tokens;
        let stopped = &self.stopped;
        let record = link.chat(
            self.request.user_message.as_bytes(),
            |read| {
                if let Some(started) = started.take() {
                    // The caller may have gone; the board's reply still runs to its end.
                    let _ = started.send(Ok(CompletionStart {
                        prompt_tokens: read.prompt_tokens,
                        cached_tokens: 0,
                        reads_tool_calls: false,
                    }));
                }
            },
            |piece| {
                parts.set(parts.get().saturating_add(1));
                let piece = String::from_utf8_lossy(piece).into_owned();
                text.push_str(&piece);
                if !stopped.load(Ordering::SeqCst) {
                    let _ = tokens.send(WriteOutput::Token(piece));
                }
            },
            // Each part the board sends is one token's whole characters, so the caller's token
            // limit stops the reply after that many parts.
            || stopped.load(Ordering::SeqCst) || limit.is_some_and(|limit| parts.get() >= limit),
        )?;
        Ok((record, text))
    }

    /// Records the reply (DGW-8) from the model this one is, and says how it ended.
    fn record(&self, record: &ChatRecord) -> Result<ReplyEnd, String> {
        if record.model_sha256 != self.model.model_sha256 {
            self.model.lock_talk().forget_model();
            return Err(format!(
                "the board answered with a model of SHA-256 {}, not {}",
                record.model_sha256, self.model.model_sha256
            ));
        }
        let board_reply = BoardReplyRecord {
            time: chrono::Utc::now(),
            model_name: self.model.name.clone(),
            model_version: self.model.version,
            model_digest: self.model.digest,
            target: record.target.clone(),
            kernels: record.kernels.clone(),
            prompt_tokens: record.prompt_tokens,
            reply_tokens: record.reply_tokens,
            tokens_per_second: record.tokens_per_second,
            context_used: record.context_used,
            context_size: record.context_size,
            end: record.end.to_string(),
        };
        self.model
            .records
            .record_board_reply(board_reply)
            .map_err(|error| format!("the reply could not be recorded: {error}"))?;
        Ok(record.end)
    }

    /// A failed exchange leaves the board's conversation unknown, so the next request must start
    /// a new one; a failed port is closed, so the next load opens it again.
    fn board_failed(&self, state: &mut BoardState, error: &anet_micro_link::LinkError) -> String {
        let mut talk = self.model.lock_talk();
        talk.forget_conversation();
        if link_is_dead(error) {
            state.link = None;
            talk.forget_model();
        }
        format!("the board: {error}")
    }

    /// Ends the answer with `message`: before it started, as a failed start; after, as an
    /// interrupted answer.
    fn fail(&mut self, message: String) {
        match self.started.take() {
            Some(started) => {
                let _ = started.send(Err(RequestError::Failed(message)));
            }
            None => {
                let _ = self
                    .tokens
                    .send(WriteOutput::Failed(GenerationFailure::Interrupted(message)));
            }
        }
    }
}

/// The request's history as (role, text) pairs, the form the board's conversation is kept in.
fn conversation_of(request: &CompletionRequest) -> Vec<(String, String)> {
    request
        .history
        .iter()
        .map(|message| {
            let role = match message.role() {
                anet_explain::chat::Role::User => USER,
                anet_explain::chat::Role::Assistant => ASSISTANT,
                anet_explain::chat::Role::System => "system",
            };
            (role.to_string(), message.content().to_string())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(byte: u8) -> Sha256Digest {
        Sha256Digest::of_bytes(&[byte])
    }

    fn pair(role: &str, text: &str) -> (String, String) {
        (role.to_string(), text.to_string())
    }

    fn talk_after_one_turn() -> Talk {
        Talk {
            holder: Some(digest(1)),
            conversation: vec![pair(USER, "Hi"), pair(ASSISTANT, "Hello!")],
            owner: Some("engineer".to_string()),
        }
    }

    #[test]
    fn one_message_starts_a_new_conversation() {
        assert_eq!(
            plan_turn(&talk_after_one_turn(), digest(1), "anyone", &[]),
            Ok(Turn::Start)
        );
    }

    #[test]
    fn the_board_conversation_continues_for_its_owner_only() {
        let talk = talk_after_one_turn();
        let history = talk.conversation.clone();
        assert_eq!(
            plan_turn(&talk, digest(1), "engineer", &history),
            Ok(Turn::Continue)
        );
        assert!(plan_turn(&talk, digest(1), "operator", &history).is_err());
    }

    #[test]
    fn a_history_the_board_never_saw_is_refused() {
        let talk = talk_after_one_turn();
        let changed = vec![pair(USER, "Hi"), pair(ASSISTANT, "Something else")];
        assert!(plan_turn(&talk, digest(1), "engineer", &changed).is_err());
        let longer = vec![
            pair(USER, "Hi"),
            pair(ASSISTANT, "Hello!"),
            pair(USER, "More"),
            pair(ASSISTANT, "Text"),
        ];
        assert!(plan_turn(&talk, digest(1), "engineer", &longer).is_err());
    }

    #[test]
    fn a_model_the_board_no_longer_serves_is_refused() {
        assert!(plan_turn(&talk_after_one_turn(), digest(2), "engineer", &[]).is_err());
        assert!(plan_turn(&Talk::default(), digest(1), "engineer", &[]).is_err());
    }
}
