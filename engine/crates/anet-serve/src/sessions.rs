//! Sessions scoped to connections (specs/0015, SRV-4, SRV-6, SRV-7): a
//! program's session comes from its peer binding, a person's from a login
//! over the connection, and both end when the connection does.

use crate::errors::ServeError;
use crate::peer::{ConnectionInfo, Entry, executable_sha256};
use crate::shared_sessions::SharedSessions;
use anet_trust::{AccessControl, Password, SecurityEvent, SecurityEventKind, SecurityLog, Session};
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};

const SOURCE: &str = env!("CARGO_PKG_NAME");
const TOKEN_BYTES: usize = 32;

/// A person's session from a browser on the network listener (specs/0042,
/// CON-2): it outlives the connection that logged in, since browsers spread
/// requests over several, and is accepted only from the address that did.
struct BrowserSession {
    session: Session,
    address: std::net::IpAddr,
}

/// The browser sessions held at once, beyond which ended ones are pruned
/// before a new one is kept.
const MOST_BROWSER_SESSIONS: usize = 1024;

#[derive(Default)]
struct ConnectionState {
    program: Option<Session>,
    person: Option<(String, Session)>,
    /// The connection's certificate verified but no binding names its
    /// authority: refused once and recorded once (specs/0118, PCC-5).
    unbound_certificate: bool,
}

pub struct ConnectionSessions {
    access: Arc<AccessControl>,
    log: Arc<SecurityLog>,
    connections: Mutex<HashMap<u64, ConnectionState>>,
    browsers: Mutex<HashMap<String, BrowserSession>>,
    shared: SharedSessions,
    closed_tx: mpsc::UnboundedSender<u64>,
}

impl ConnectionSessions {
    /// The registry and the receiver its closer task drains; `run_closer`
    /// takes the receiver.
    pub fn new(
        access: Arc<AccessControl>,
        log: Arc<SecurityLog>,
    ) -> (Arc<Self>, mpsc::UnboundedReceiver<u64>) {
        let (closed_tx, closed_rx) = mpsc::unbounded_channel();
        (
            Arc::new(Self {
                shared: SharedSessions::new(Arc::clone(&access)),
                access,
                log,
                connections: Mutex::new(HashMap::new()),
                browsers: Mutex::new(HashMap::new()),
                closed_tx,
            }),
            closed_rx,
        )
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<u64, ConnectionState>> {
        self.connections
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Called from the stream's drop: the sessions end on the closer task,
    /// off the connection's thread.
    pub fn connection_closed(&self, connection_id: u64) {
        let _ = self.closed_tx.send(connection_id);
    }

    /// Ends every session of closed connections as their ids arrive
    /// (SRV-7), until `stop` fires; then ends the sessions of every close
    /// still queued and returns. The service fires `stop` once every
    /// connection has closed and waits for this to return before it records
    /// `serve_stopped`. Aborting the task instead left a blocking logout
    /// writing to the log after the service had stopped, and dropped the
    /// queued closes unrecorded (specs/0017).
    pub async fn run_closer(
        self: Arc<Self>,
        mut closed_rx: mpsc::UnboundedReceiver<u64>,
        mut stop: oneshot::Receiver<()>,
    ) {
        loop {
            tokio::select! {
                biased;
                closed = closed_rx.recv() => match closed {
                    Some(connection_id) => Arc::clone(&self).end_off_the_runtime(connection_id).await,
                    None => return,
                },
                _ = &mut stop => break,
            }
        }
        closed_rx.close();
        while let Some(connection_id) = closed_rx.recv().await {
            Arc::clone(&self).end_off_the_runtime(connection_id).await;
        }
        let ended = tokio::task::spawn_blocking(move || self.shared.end_all()).await;
        match ended {
            Ok(Ok(())) => {}
            Ok(Err(error)) => tracing::error!(%error, "could not end the shared sessions"),
            Err(error) => tracing::error!(%error, "the closer task panicked"),
        }
    }

    /// Ends the sessions of local ports that no connection has used for a
    /// while (specs/0172, FIM-43).
    pub(crate) fn end_unused_shared(&self) {
        if let Err(error) = self.shared.end_unused(Instant::now()) {
            tracing::error!(%error, "could not end an unused session");
        }
    }

    /// Ends the editors' session with the port or the key it was opened
    /// for (specs/0172, FIM-42).
    pub(crate) fn end_editor_session(&self) {
        if let Err(error) = self.shared.end_entry(Entry::EditorPort) {
            tracing::error!(%error, "could not end the editors' session");
        }
    }

    async fn end_off_the_runtime(self: Arc<Self>, connection_id: u64) {
        let ended = tokio::task::spawn_blocking(move || self.end_connection(connection_id)).await;
        match ended {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                tracing::error!(connection_id, %error, "could not end a connection's sessions")
            }
            Err(error) => tracing::error!(connection_id, %error, "the closer task panicked"),
        }
    }

    fn end_connection(&self, connection_id: u64) -> Result<(), ServeError> {
        self.shared.connection_closed(connection_id, Instant::now());
        let Some(state) = self.lock().remove(&connection_id) else {
            return Ok(());
        };
        let mut first_error = None;
        for session in state
            .program
            .iter()
            .chain(state.person.iter().map(|(_, session)| session))
        {
            match self.access.logout(session) {
                // A session the access layer already ended is already gone.
                Ok(()) | Err(anet_trust::errors::AccessError::SessionEnded) => {}
                Err(error) if first_error.is_none() => first_error = Some(error),
                Err(_) => {}
            }
        }
        match first_error {
            Some(error) => Err(error.into()),
            None => Ok(()),
        }
    }

    /// The session a request runs under: the token's person session when
    /// a token is presented, otherwise the peer's bound program session
    /// (SRV-4, SRV-6).
    pub fn authenticate(
        &self,
        connection: &ConnectionInfo,
        bearer: Option<&str>,
    ) -> Result<Session, ServeError> {
        if let (Some(address), Some(token)) = (network_address(connection), bearer) {
            return self.browser_session(connection, address, token);
        }
        if let Some(token) = bearer {
            return self.person_session(connection, token);
        }
        if connection.shares_session()
            && let Some(binding) = self.access.peer_binding(&connection.peer.account)
            && binding.executable_sha256.is_none()
        {
            return self.shared.session_for(connection, &binding.principal, || {
                self.access.login_bound(&connection.peer, None)
            });
        }
        if let Some(session) = self.open_program_session(connection)? {
            return Ok(session);
        }
        if self
            .lock()
            .get(&connection.id)
            .is_some_and(|state| state.unbound_certificate)
        {
            return Err(ServeError::Access(
                anet_trust::errors::AccessError::UnboundCertificate(
                    connection.peer.account.to_string(),
                ),
            ));
        }
        let executable = match self.access.peer_binding(&connection.peer.account) {
            Some(binding) if binding.executable_sha256.is_some() => {
                let pid = connection.peer.pid.ok_or(ServeError::Unauthenticated(
                    "the binding pins an executable but the peer's process id is unknown",
                ))?;
                Some(executable_sha256(pid)?)
            }
            _ => None,
        };
        let session = match self.access.login_bound(&connection.peer, executable) {
            Ok(session) => session,
            Err(error @ anet_trust::errors::AccessError::UnboundCertificate(_)) => {
                self.lock()
                    .entry(connection.id)
                    .or_default()
                    .unbound_certificate = true;
                return Err(error.into());
            }
            Err(error) => return Err(error.into()),
        };
        self.lock().entry(connection.id).or_default().program = Some(session.clone());
        Ok(session)
    }

    fn person_session(
        &self,
        connection: &ConnectionInfo,
        token: &str,
    ) -> Result<Session, ServeError> {
        let holder = self.lock().iter().find_map(|(id, state)| {
            state
                .person
                .as_ref()
                .filter(|(held, _)| constant_time_equal(held, token))
                .map(|(_, session)| (*id, session.clone()))
        });
        match holder {
            Some((id, session)) if id == connection.id => Ok(session),
            Some(_) => {
                self.log.record(
                    SecurityEvent::new(SecurityEventKind::LoginRefused, SOURCE)
                        .field("kind", "person")
                        .field("reason", "token moved")
                        .field(
                            "peer",
                            self.access
                                .pseudonym(&connection.peer.account.to_string())?,
                        ),
                )?;
                Err(ServeError::Unauthenticated(
                    "the token was issued to another connection",
                ))
            }
            None => Err(ServeError::Unauthenticated("unknown token")),
        }
    }

    /// A person's login over the connection (SRV-6): the token is valid on
    /// this connection only. A second login on the same connection replaces
    /// the first, ending its session.
    pub fn login_person(
        &self,
        connection: &ConnectionInfo,
        name: &str,
        password: &Password,
    ) -> Result<String, ServeError> {
        let session = self.access.login_person(name, password)?;
        let mut token_bytes = [0u8; TOKEN_BYTES];
        SystemRandom::new()
            .fill(&mut token_bytes)
            .map_err(|_| ServeError::Engine("the random source failed".to_string()))?;
        let token = anet_trust::digest::encode_hex(&token_bytes);
        let previous = self
            .lock()
            .entry(connection.id)
            .or_default()
            .person
            .replace((token.clone(), session));
        if let Some((_, previous)) = previous {
            match self.access.logout(&previous) {
                Ok(()) | Err(anet_trust::errors::AccessError::SessionEnded) => {}
                Err(error) => return Err(error.into()),
            }
        }
        Ok(token)
    }

    /// Ends the person session behind a token presented on its own
    /// connection.
    pub fn logout_person(
        &self,
        connection: &ConnectionInfo,
        token: &str,
    ) -> Result<(), ServeError> {
        let session = self.person_session(connection, token)?;
        if let Some(state) = self.lock().get_mut(&connection.id) {
            state.person = None;
        }
        match self.access.logout(&session) {
            Ok(()) | Err(anet_trust::errors::AccessError::SessionEnded) => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    /// A person's login from the network listener: a browser session, not
    /// tied to the connection (CON-2).
    pub fn login_browser(
        &self,
        connection: &ConnectionInfo,
        name: &str,
        password: &Password,
    ) -> Result<String, ServeError> {
        let address = network_address(connection).ok_or(ServeError::Unauthenticated(
            "a browser session is opened only on the network listener",
        ))?;
        let session = self.access.login_person(name, password)?;
        let token = new_token()?;
        let mut browsers = self.browsers_lock();
        if browsers.len() >= MOST_BROWSER_SESSIONS {
            browsers.retain(|_, held| self.access.check_session(&held.session).is_ok());
        }
        if browsers.len() >= MOST_BROWSER_SESSIONS {
            drop(browsers);
            self.access.logout(&session)?;
            return Err(ServeError::TooManyInFlight(MOST_BROWSER_SESSIONS as u32));
        }
        browsers.insert(token.clone(), BrowserSession { session, address });
        Ok(token)
    }

    pub fn logout_browser(
        &self,
        connection: &ConnectionInfo,
        token: &str,
    ) -> Result<(), ServeError> {
        let address = network_address(connection).ok_or(ServeError::Unauthenticated(
            "a browser session is ended only on the network listener",
        ))?;
        let session = self.browser_session(connection, address, token)?;
        self.browsers_lock()
            .retain(|held, _| !constant_time_equal(held, token));
        match self.access.logout(&session) {
            Ok(()) | Err(anet_trust::errors::AccessError::SessionEnded) => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    fn browsers_lock(&self) -> MutexGuard<'_, HashMap<String, BrowserSession>> {
        self.browsers.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn browser_session(
        &self,
        connection: &ConnectionInfo,
        address: std::net::IpAddr,
        token: &str,
    ) -> Result<Session, ServeError> {
        let held = self.browsers_lock().iter().find_map(|(held, browser)| {
            constant_time_equal(held, token).then(|| (browser.session.clone(), browser.address))
        });
        let Some((session, logged_in_from)) = held else {
            return Err(ServeError::Unauthenticated("unknown token"));
        };
        if logged_in_from != address {
            self.log.record(
                SecurityEvent::new(SecurityEventKind::LoginRefused, SOURCE)
                    .field("kind", "person")
                    .field("reason", "token moved")
                    .field(
                        "peer",
                        self.access
                            .pseudonym(&connection.peer.account.to_string())?,
                    ),
            )?;
            return Err(ServeError::Unauthenticated(
                "the token was issued to another address",
            ));
        }
        if self.access.check_session(&session).is_err() {
            self.browsers_lock()
                .retain(|held, _| !constant_time_equal(held, token));
            return Err(ServeError::Unauthenticated("the session has ended"));
        }
        Ok(session)
    }

    /// The connection's cached program session, if the access layer still
    /// holds it open. One it has ended, at its idle or lifetime limit or
    /// with its principal, is forgotten here, so the request that finds it
    /// logs the peer in again. The cache is checked in this one place: a
    /// route that hits an ended session in some later step need not
    /// remember to forget it (specs/0120, LCS-32).
    fn open_program_session(
        &self,
        connection: &ConnectionInfo,
    ) -> Result<Option<Session>, ServeError> {
        let cached = self
            .lock()
            .get(&connection.id)
            .and_then(|state| state.program.clone());
        let Some(session) = cached else {
            return Ok(None);
        };
        match self.access.check_session(&session) {
            Ok(()) => Ok(Some(session)),
            Err(anet_trust::errors::AccessError::SessionEnded) => {
                self.uncache_program_session(connection, &session);
                Ok(None)
            }
            Err(error) => Err(error.into()),
        }
    }

    /// Forgets the cached program session if the access layer has ended
    /// it. The session that ended may be the person's, whose token is on
    /// the same connection; a program session still open stays cached, or
    /// the next request would open a second one beside it (specs/0120,
    /// LCS-33). A failure of the check itself leaves the cache as it is:
    /// the next request checks again and reports it.
    pub fn forget_program_session(&self, connection: &ConnectionInfo) {
        let cached = self
            .lock()
            .get(&connection.id)
            .and_then(|state| state.program.clone());
        if let Some(session) = cached
            && matches!(
                self.access.check_session(&session),
                Err(anet_trust::errors::AccessError::SessionEnded)
            )
        {
            self.uncache_program_session(connection, &session);
        }
    }

    /// Takes `ended` out of the cache, unless another request has put a
    /// newer session there meanwhile.
    fn uncache_program_session(&self, connection: &ConnectionInfo, ended: &Session) {
        if let Some(state) = self.lock().get_mut(&connection.id)
            && state
                .program
                .as_ref()
                .is_some_and(|held| held.id() == ended.id())
        {
            state.program = None;
        }
    }
}

/// Whether the connection's peer is a program identified by its client
/// certificate (specs/0118, PCC-4).
pub fn certificate_bound(connection: &ConnectionInfo) -> bool {
    matches!(
        connection.peer.account,
        anet_trust::PeerAccount::ClientAuthority { .. }
    )
}

/// The remote address of a network connection, or none for the local
/// socket or pipe.
pub fn network_address(connection: &ConnectionInfo) -> Option<std::net::IpAddr> {
    match &connection.peer.account {
        anet_trust::PeerAccount::Network { address } => address
            .parse::<std::net::SocketAddr>()
            .ok()
            .map(|socket| socket.ip()),
        _ => None,
    }
}

fn new_token() -> Result<String, ServeError> {
    let mut token_bytes = [0u8; TOKEN_BYTES];
    SystemRandom::new()
        .fill(&mut token_bytes)
        .map_err(|_| ServeError::Engine("the random source failed".to_string()))?;
    Ok(anet_trust::digest::encode_hex(&token_bytes))
}

/// Whether `value` can be a token of [`new_token`], whole or damaged on its
/// way: in capitals, in quotation marks, or cut short (specs/0180, CAR-1).
pub(crate) fn can_be_session_token(value: &str) -> bool {
    const FEWEST_DIGITS: usize = 16;
    let digits = value.trim_matches(|character: char| {
        character.is_whitespace() || matches!(character, '"' | '\'')
    });
    digits.len() >= FEWEST_DIGITS && digits.bytes().all(|digit| digit.is_ascii_hexdigit())
}

fn constant_time_equal(a: &str, b: &str) -> bool {
    aws_lc_rs::constant_time::verify_slices_are_equal(a.as_bytes(), b.as_bytes()).is_ok()
}
