//! Sessions scoped to connections (specs/0015, SRV-4, SRV-6, SRV-7): a
//! program's session comes from its peer binding, a person's from a login
//! over the connection, and both end when the connection does.

use crate::errors::ServeError;
use crate::peer::{ConnectionInfo, executable_sha256};
use anet_trust::{AccessControl, Password, SecurityEvent, SecurityEventKind, SecurityLog, Session};
use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use tokio::sync::{mpsc, oneshot};

const SOURCE: &str = env!("CARGO_PKG_NAME");
const TOKEN_BYTES: usize = 32;

#[derive(Default)]
struct ConnectionState {
    program: Option<Session>,
    person: Option<(String, Session)>,
}

pub struct ConnectionSessions {
    access: Arc<AccessControl>,
    log: Arc<SecurityLog>,
    connections: Mutex<HashMap<u64, ConnectionState>>,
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
                access,
                log,
                connections: Mutex::new(HashMap::new()),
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
        if let Some(token) = bearer {
            return self.person_session(connection, token);
        }
        if let Some(session) = self
            .lock()
            .get(&connection.id)
            .and_then(|state| state.program.clone())
        {
            return Ok(session);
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
        let session = self.access.login_bound(&connection.peer, executable)?;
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

    /// Forgets a cached program session the access layer has ended, so the
    /// next request logs the peer in again.
    pub fn forget_program_session(&self, connection: &ConnectionInfo) {
        if let Some(state) = self.lock().get_mut(&connection.id) {
            state.program = None;
        }
    }
}

fn constant_time_equal(a: &str, b: &str) -> bool {
    aws_lc_rs::constant_time::verify_slices_are_equal(a.as_bytes(), b.as_bytes()).is_ok()
}
