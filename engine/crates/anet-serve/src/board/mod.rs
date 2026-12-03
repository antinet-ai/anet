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
use anet_micro_link::{DeviceInfo, Link, find_board, open_serial};
use anet_records::DecisionRecords;
use anet_trust::micro_model::{MICRO_DEVICE_SIGNATURE_FILE, MICRO_MODEL_SIGNATURE_BYTES};
use anet_trust::{SecurityEvent, SecurityEventKind, SecurityLog, Session, Sha256Digest};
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
    /// model, and answers the model that chats through it (DGW-4, DGW-5). The caller has been
    /// permitted to load the bundle.
    pub(crate) fn load(
        &self,
        session: &Session,
        info: &ModelInfo,
        model: Vec<u8>,
        device_signature: [u8; MICRO_MODEL_SIGNATURE_BYTES],
        log: Arc<SecurityLog>,
    ) -> Result<BoardChatModel, ServeError> {
        let outcome = self.serve_on_board(info, &model, &device_signature);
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
        .field("principal", session.principal());
        event = match &outcome {
            Ok(served) => event
                .field("device", served.device.as_str())
                .field("uploaded", served.uploaded),
            Err(error) => event.display_field("error", error),
        };
        log.record(event)?;
        let served = outcome?;
        let records = self.records.clone().ok_or_else(|| {
            ServeError::Engine(
                "a board model's replies are recorded (DGW-8), and this service has no records store"
                    .to_string(),
            )
        })?;
        Ok(BoardChatModel::new(
            Arc::clone(&self.state),
            Arc::clone(&self.talk),
            info,
            served.model_sha256,
            records,
            log,
        ))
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
        let board_error =
            |error: anet_micro_link::LinkError| ServeError::Engine(format!("the board: {error}"));
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        self.open_link(&mut state).map_err(board_error)?;
        let device = format!("esp32s3 board on {}", state.port);
        let model_sha256 = Sha256Digest::of_bytes(model).to_string();
        let Some(link) = state.link.as_mut() else {
            return Err(ServeError::Engine("the board link is not open".to_string()));
        };
        let holds_it = match link.device_info().map_err(board_error)? {
            DeviceInfo::Chat(board) => {
                board.model_state == "served" && board.model_sha256 == model_sha256
            }
            DeviceInfo::Decision(_) => {
                return Err(ServeError::Engine(format!(
                    "the board on {} runs the decision firmware; flash the chat firmware to run {:?}",
                    state.port, info.name
                )));
            }
        };
        if !holds_it {
            let loaded = link
                .put_chat(model, device_signature)
                .map_err(board_error)?;
            if loaded.model_sha256 != model_sha256 {
                return Err(ServeError::Engine(format!(
                    "the board loaded a model with SHA-256 {}, not {model_sha256}",
                    loaded.model_sha256
                )));
            }
        }
        let mut talk = self.talk.lock().unwrap_or_else(PoisonError::into_inner);
        talk.holder = Some(info.digest);
        talk.conversation.clear();
        talk.owner = None;
        Ok(Served {
            device,
            uploaded: !holds_it,
            model_sha256,
        })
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
