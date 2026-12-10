//! Chat models on a board plugged into this machine over USB (specs/0073): the board found by its
//! USB IDs or the port the service names, the model uploaded with the device signature its bundle
//! carries when the board holds another, and every load and refusal in the security log.

mod chat;
mod decide;
pub(crate) mod ports;

pub use chat::BoardChatModel;
pub use decide::BoardStarter;

use crate::engine::ModelInfo;
use crate::errors::ServeError;
use anet_micro_link::{ChatModelState, DeviceInfo, Link, LinkError, find_board, open_serial};
use anet_records::DecisionRecords;
use anet_trust::micro_model::{MICRO_DEVICE_SIGNATURE_FILE, MICRO_MODEL_SIGNATURE_BYTES};
use anet_trust::{
    BundleKind, ModelStore, SecurityEvent, SecurityEventKind, SecurityLog, Session, Sha256Digest,
};
use std::sync::{Arc, Mutex, PoisonError};

/// The link the service holds to the one board.
pub(crate) type BoardLink = Link<Box<dyn anet_micro_link::SerialPort>>;

/// The link to the board, held for the whole of a load or a reply (DGW-10).
#[derive(Default)]
pub(crate) struct BoardState {
    pub(crate) link: Option<BoardLink>,
    pub(crate) port: String,
}

/// What the board serves and the conversation it holds, held only briefly, so a request can be
/// checked against it while another reply runs.
#[derive(Default)]
pub(crate) struct Talk {
    /// The bundle whose model the board serves, as this service uploaded or found it.
    pub(crate) holder: Option<Sha256Digest>,
    /// The board's conversation: each message served, as (role, text), in order (DGW-6).
    pub(crate) conversation: Vec<(String, String)>,
    /// The principal the conversation belongs to.
    pub(crate) owner: Option<String>,
}

impl Talk {
    /// The board holds no model this service can name, and no conversation.
    pub(crate) fn forget_model(&mut self) {
        self.holder = None;
        self.forget_conversation();
    }

    /// The board's conversation is unknown, so the next request starts a new one.
    pub(crate) fn forget_conversation(&mut self) {
        self.conversation.clear();
        self.owner = None;
    }
}

/// A link that failed at the port or gave no answer is dead: the next load opens the port again.
pub(crate) fn link_is_dead(error: &LinkError) -> bool {
    matches!(error, LinkError::Port(_) | LinkError::Timeout(_))
}

/// A board chat model's verified bytes, as the board takes them.
struct BoardUpload {
    model: Vec<u8>,
    device_signature: [u8; MICRO_MODEL_SIGNATURE_BYTES],
    log: Arc<SecurityLog>,
}

impl BoardUpload {
    /// specs/0073 DGW-5: a board model's bytes and device signature come from the verified
    /// bundle, for a caller permitted to load it; without a session the load it serves again was
    /// permitted.
    fn read(
        store: &ModelStore,
        digest: Sha256Digest,
        session: Option<&Session>,
    ) -> Result<Self, ServeError> {
        let bundle = store.verified_bundle(digest)?;
        // The engine's own load check also asks for a GGUF role, so a board model is checked for
        // the permission and its own role here.
        if let Some(session) = session {
            bundle.access().authorize(
                session,
                anet_trust::access::Action::LoadModel,
                anet_trust::access::Resource::Engine,
            )?;
        }
        if !bundle.role().is_micro_chat() || bundle.kind() != BundleKind::Base {
            return Err(ServeError::Engine(format!(
                "bundle {digest} is a {} model, not a base micro-chat model",
                bundle.role()
            )));
        }
        let model = std::fs::read(bundle.entry_path())
            .map_err(ServeError::io("read", bundle.entry_path()))?;
        Ok(Self {
            model,
            device_signature: device_signature(&bundle)?,
            log: Arc::clone(bundle.security_log()),
        })
    }
}

/// The board the service may run models on: one per machine (specs/0073, decided 2026-11-28).
#[derive(Clone)]
pub struct Boards {
    /// The port `anet serve --board-port` names; otherwise the board is found by its USB IDs.
    port: Option<String>,
    records: Option<Arc<DecisionRecords>>,
    state: Arc<Mutex<BoardState>>,
    talk: Arc<Mutex<Talk>>,
}

impl Boards {
    pub fn new(port: Option<String>, records: Option<Arc<DecisionRecords>>) -> Self {
        Self {
            port,
            records,
            state: Arc::new(Mutex::new(BoardState::default())),
            talk: Arc::new(Mutex::new(Talk::default())),
        }
    }

    /// Makes the board serve the bundle `info` names, uploading it when the board holds another
    /// model, and answers the model that chats through it (DGW-4, DGW-5).
    pub(crate) fn load(
        &self,
        session: &Session,
        info: &ModelInfo,
        store: Arc<ModelStore>,
    ) -> Result<BoardChatModel, ServeError> {
        let upload = BoardUpload::read(&store, info.digest, Some(session))?;
        let served = self.serve_recorded(info, &upload, session.principal())?;
        let records = self.records.clone().ok_or_else(|| {
            ServeError::Engine(
                "a board model's replies are recorded (DGW-8), and this service has no records store"
                    .to_string(),
            )
        })?;
        Ok(BoardChatModel::new(chat::BoardModelSource {
            boards: self.clone(),
            store,
            info: info.clone(),
            loaded_by: session.principal().to_string(),
            model_sha256: served.model_sha256,
            records,
            log: upload.log,
        }))
    }

    /// Makes the board serve a model the engine holds loaded again, when the board serves another
    /// one since (specs/0144, LCF-7).
    pub(crate) fn serve_again(
        &self,
        store: &ModelStore,
        info: &ModelInfo,
        loaded_by: &str,
    ) -> Result<(), ServeError> {
        let upload = BoardUpload::read(store, info.digest, None)?;
        self.serve_recorded(info, &upload, loaded_by).map(drop)
    }

    fn serve_recorded(
        &self,
        info: &ModelInfo,
        upload: &BoardUpload,
        principal: &str,
    ) -> Result<Served, ServeError> {
        let outcome = self.serve_on_board(info, &upload.model, &upload.device_signature);
        let mut event = SecurityEvent::new(
            if outcome.is_ok() {
                SecurityEventKind::ModelLoaded
            } else {
                SecurityEventKind::ModelLoadRefused
            },
            env!("CARGO_PKG_NAME"),
        )
        .field("bundle", info.digest)
        .field("role", info.role.as_str())
        .field("version", info.version)
        .field("principal", principal);
        event = match &outcome {
            Ok(served) => event
                .field("device", served.device.as_str())
                .field("uploaded", served.uploaded),
            Err(error) => event.display_field("error", error),
        };
        upload.log.record(event)?;
        outcome
    }

    /// Opens the link to the board when it is not open: the port `anet serve --board-port`
    /// names, or the one board found by its USB IDs.
    pub(crate) fn open_link(
        &self,
        state: &mut BoardState,
    ) -> Result<(), anet_micro_link::LinkError> {
        if state.link.is_none() {
            let port = match &self.port {
                Some(port) => port.clone(),
                None => find_board()?,
            };
            state.link = Some(Link::new(open_serial(&port)?));
            state.port = port;
        }
        Ok(())
    }

    fn serve_on_board(
        &self,
        info: &ModelInfo,
        model: &[u8],
        device_signature: &[u8; MICRO_MODEL_SIGNATURE_BYTES],
    ) -> Result<Served, ServeError> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        self.open_link(&mut state)
            .map_err(|error| ServeError::Engine(format!("the board: {error}")))?;
        let device = format!("esp32s3 board on {}", state.port);
        let model_sha256 = Sha256Digest::of_bytes(model).to_string();
        let holds_it = self.board_serves(&mut state, info, &model_sha256)?;
        if !holds_it {
            // The board erases the model it had before the upload, so it serves nothing this
            // service can name until the new one loads.
            self.lock_talk().forget_model();
            let Some(link) = state.link.as_mut() else {
                return Err(ServeError::Engine("the board link is not open".to_string()));
            };
            let loaded = link
                .put_chat(model, device_signature)
                .map_err(|error| self.load_failed(&mut state, &error))?;
            if loaded.model_sha256 != model_sha256 {
                return Err(ServeError::Engine(format!(
                    "the board loaded a model with SHA-256 {}, not {model_sha256}",
                    loaded.model_sha256
                )));
            }
        }
        let mut talk = self.lock_talk();
        talk.forget_conversation();
        talk.holder = Some(info.digest);
        Ok(Served {
            device,
            uploaded: !holds_it,
            model_sha256,
        })
    }
}

impl Boards {
    fn lock_talk(&self) -> std::sync::MutexGuard<'_, Talk> {
        self.talk.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether the board serves the bundle `digest` as far as this service knows.
    pub(crate) fn serves(&self, digest: Sha256Digest) -> bool {
        self.lock_talk().holder == Some(digest)
    }

    /// Whether the board serves the model of `model_sha256` now. A board that serves another
    /// model, or none, is recorded as holding none this service can name.
    fn board_serves(
        &self,
        state: &mut BoardState,
        info: &ModelInfo,
        model_sha256: &str,
    ) -> Result<bool, ServeError> {
        let Some(link) = state.link.as_mut() else {
            return Err(ServeError::Engine("the board link is not open".to_string()));
        };
        let board = match link.device_info() {
            Ok(DeviceInfo::Chat(board)) => board,
            Ok(DeviceInfo::Decision(_)) => {
                self.lock_talk().forget_model();
                return Err(ServeError::Engine(format!(
                    "the board on {} runs the decision firmware; flash the chat firmware to run {:?}",
                    state.port, info.name
                )));
            }
            Err(error) => return Err(self.load_failed(state, &error)),
        };
        let serves_it =
            board.model_state == ChatModelState::Served && board.model_sha256 == model_sha256;
        Ok(serves_it)
    }

    /// A link found dead while loading is closed, so the next load opens the port again; what
    /// the board serves is then unknown, so no model counts as served on it.
    fn load_failed(&self, state: &mut BoardState, error: &LinkError) -> ServeError {
        if link_is_dead(error) {
            state.link = None;
            self.lock_talk().forget_model();
        }
        ServeError::Engine(format!("the board: {error}"))
    }
}

struct Served {
    device: String,
    uploaded: bool,
    model_sha256: String,
}

/// The device signature a `micro-chat` bundle carries beside its model (DGW-1).
pub(crate) fn device_signature(
    bundle: &anet_trust::VerifiedBundle,
) -> Result<[u8; MICRO_MODEL_SIGNATURE_BYTES], ServeError> {
    let path = bundle.file_path(MICRO_DEVICE_SIGNATURE_FILE).ok_or_else(|| {
        ServeError::Engine(format!(
            "the bundle holds no {MICRO_DEVICE_SIGNATURE_FILE}; import the model again with --role micro-chat"
        ))
    })?;
    let bytes = std::fs::read(path).map_err(ServeError::io("read", path))?;
    bytes.try_into().map_err(|_| {
        ServeError::Engine(format!(
            "{MICRO_DEVICE_SIGNATURE_FILE} does not hold {MICRO_MODEL_SIGNATURE_BYTES} bytes"
        ))
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::engine::ModelHost;
    use anet_trust::ModelRole;

    const PORT: &str = "the test port";

    fn chat_model_info(digest: Sha256Digest) -> ModelInfo {
        ModelInfo {
            name: "codon".to_string(),
            role: ModelRole::new(ModelRole::MICRO_CHAT).unwrap(),
            digest,
            version: 1,
            signer: "test".to_string(),
            bytes: 0,
            estimated_bytes: 0,
            loaded: true,
            media: Vec::new(),
            prefix_store_megabytes: 0,
            host: ModelHost::Board,
        }
    }

    /// specs/0144 LCF-7: a link that fails at the port while a load asks the board what it serves
    /// is dropped, so the next load opens the port again, and the model the board was serving is
    /// no longer counted as served.
    #[test]
    fn a_link_found_dead_on_the_load_path_is_dropped() {
        let (board_end, service_end) = anet_micro_link::testing::port_pair().unwrap();
        drop(board_end);
        let digest = Sha256Digest::of_bytes(b"codon");
        let boards = Boards::new(Some(PORT.to_string()), None);
        boards.lock_talk().holder = Some(digest);
        let mut state = BoardState {
            link: Some(Link::new(service_end)),
            port: PORT.to_string(),
        };

        let error = boards
            .board_serves(&mut state, &chat_model_info(digest), "model")
            .unwrap_err();

        assert!(state.link.is_none(), "the dead link was kept: {error}");
        assert!(!boards.serves(digest), "a model was counted as served");
    }
}
