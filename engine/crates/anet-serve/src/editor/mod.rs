//! The address of this machine that a personal site's owner opens for the
//! editors (specs/0172, FIM-36 to FIM-44): closed until they do, for the
//! holder of its key alone, and open again whenever the service starts.

mod refused;
mod serving;

pub(crate) use refused::{RefusedRequests, TurnedAway};

use crate::api::AppState;
use crate::api::types::EditorStatus;
use crate::caller_check::CallerKey;
use crate::errors::ServeError;
use anet_trust::{AccessControl, EditorAddress, SecurityLog, Session};
use serving::OpenPort;
use std::net::Ipv4Addr;
use std::sync::Arc;
use std::time::Instant;
use tokio::net::TcpListener;
use tokio::sync::watch;

pub const DEFAULT_EDITOR_PORT: u16 = 11435;

/// What the owner asks for; a port left out is the one in use, or the
/// default.
#[derive(Clone, Copy, Debug, Default)]
pub struct WantedAddress {
    pub port: Option<u16>,
    pub new_key: bool,
}

pub struct OpenedAddress {
    pub port: u16,
    /// Present when a key was made, which is the one time it can be read.
    pub key: Option<CallerKey>,
}

#[derive(Default)]
struct Place {
    /// The service's stop signal, present while the service runs.
    stop: Option<watch::Receiver<bool>>,
    open: Option<OpenPort>,
}

#[derive(Default)]
pub(crate) struct EditorPort {
    refused: Arc<RefusedRequests>,
    /// Held for the whole of a change, so two of them follow each other.
    place: tokio::sync::Mutex<Place>,
}

impl EditorPort {
    /// Opens the stored address, if there is one. The site serves without it
    /// when the port cannot be had, as it does without its other local port.
    pub(crate) async fn start(&self, state: &AppState, stop: watch::Receiver<bool>) {
        let mut place = self.place.lock().await;
        place.stop = Some(stop.clone());
        let Some(address) = state.access.editor_address() else {
            return;
        };
        let opened = match listen(address.port).await {
            Ok(listener) => self.serve(listener, address, state, stop),
            Err(error) => Err(error),
        };
        match opened {
            Ok(open) => place.open = Some(open),
            Err(error) => tracing::error!(
                %error,
                "the address for editors is closed; `anet editor` opens it once the port is free, and `anet editor --new-key --port <port>` moves it and ends a key the other program may have received"
            ),
        }
    }

    fn serve(
        &self,
        listener: Arc<TcpListener>,
        address: EditorAddress,
        state: &AppState,
        stop: watch::Receiver<bool>,
    ) -> Result<OpenPort, ServeError> {
        OpenPort::serve(
            listener,
            address.key_sha256,
            Arc::clone(&self.refused),
            state.clone(),
            stop,
        )
    }

    /// Opens the address, moves it or replaces its key. Whatever can be
    /// refused is refused before anything changes (FIM-44).
    pub(crate) async fn open(
        &self,
        state: &AppState,
        session: &Session,
        wanted: WantedAddress,
    ) -> Result<OpenedAddress, ServeError> {
        state.access.check_editor_change(session)?;
        let mut place = self.place.lock().await;
        let stop = place.stop.clone().ok_or(ServeError::ShuttingDown)?;
        let stored = state.access.editor_address();
        let port = wanted
            .port
            .or(stored.map(|address| address.port))
            .unwrap_or(DEFAULT_EDITOR_PORT);
        let in_use = place
            .open
            .as_ref()
            .filter(|open| open.port == port)
            .and_then(OpenPort::listener);
        let listener = match in_use {
            Some(listener) => listener,
            None => listen(port).await?,
        };
        let (key, key_sha256) = match stored {
            Some(stored) if !wanted.new_key => (None, stored.key_sha256),
            _ => {
                let key = CallerKey::random()?;
                let key_sha256 = key.sha256();
                (Some(key), key_sha256)
            }
        };
        let address = EditorAddress { port, key_sha256 };
        if let Err(error) = state.access.set_editor_address(session, address) {
            if state.access.editor_address() != stored {
                close(&mut place, state).await;
            }
            return Err(error.into());
        }
        let serves_already = place.open.is_some() && stored == Some(address);
        if !serves_already {
            close(&mut place, state).await;
            place.open = Some(self.serve(listener, address, state, stop)?);
        }
        Ok(OpenedAddress { port, key })
    }

    /// Closes the address and forgets its key. Answers whether it was open.
    pub(crate) async fn close(
        &self,
        state: &AppState,
        session: &Session,
    ) -> Result<bool, ServeError> {
        state.access.check_editor_change(session)?;
        let mut place = self.place.lock().await;
        let removed = state.access.remove_editor_address(session);
        // A key the store has dropped opens nothing, even where the change
        // could not be recorded.
        if state.access.editor_address().is_none() {
            close(&mut place, state).await;
        }
        Ok(removed?)
    }

    pub(crate) async fn status(&self, access: &AccessControl) -> Option<EditorStatus> {
        let place = self.place.lock().await;
        let port = access.editor_address()?.port;
        let open = place
            .open
            .as_ref()
            .is_some_and(|open| open.port == port && open.listener().is_some());
        Some(EditorStatus { port, open })
    }

    pub(crate) fn record_refused_if_due(&self, log: &SecurityLog) {
        self.refused.record_if_due(log, Instant::now());
    }

    /// Waits for the requests in progress once the service's stop signal has
    /// been given, and lets no change open the address again.
    pub(crate) async fn stop(&self, log: &SecurityLog) {
        let mut place = self.place.lock().await;
        place.stop = None;
        if let Some(open) = place.open.take() {
            open.drained().await;
        }
        self.refused.record_rest(log);
    }
}

async fn listen(port: u16) -> Result<Arc<TcpListener>, ServeError> {
    let refused = |error: std::io::Error| match error.kind() {
        std::io::ErrorKind::AddrInUse => ServeError::EditorPortTaken(port),
        std::io::ErrorKind::PermissionDenied => ServeError::EditorPortNotAllowed(port),
        _ => ServeError::Listener(error),
    };
    #[cfg(target_os = "macos")]
    find_a_listener_on_every_address(port).map_err(refused)?;
    TcpListener::bind((Ipv4Addr::LOCALHOST, port))
        .await
        .map(Arc::new)
        .map_err(refused)
}

/// macOS gives out `127.0.0.1:<port>` while another program listens on the
/// port of every address, and that program then loses its own callers from
/// this machine. Taking the same address as it does is refused. Nothing
/// listens here, so no other machine can connect meanwhile.
#[cfg(target_os = "macos")]
fn find_a_listener_on_every_address(port: u16) -> std::io::Result<()> {
    use std::net::{Ipv6Addr, SocketAddr};
    use tokio::net::TcpSocket;
    let taken = |socket: std::io::Result<TcpSocket>, address: SocketAddr| -> std::io::Result<()> {
        let socket = socket?;
        socket.set_reuseaddr(true)?;
        socket.bind(address)
    };
    taken(TcpSocket::new_v4(), (Ipv4Addr::UNSPECIFIED, port).into())?;
    match taken(TcpSocket::new_v6(), (Ipv6Addr::UNSPECIFIED, port).into()) {
        Err(error) if error.kind() == std::io::ErrorKind::AddrInUse => Err(error),
        // A machine without IPv6 has no listener there.
        _ => Ok(()),
    }
}

/// Ends the connections, and then the session they had.
async fn close(place: &mut Place, state: &AppState) {
    if let Some(open) = place.open.take() {
        open.close().await;
    }
    state.sessions.end_editor_session();
}
