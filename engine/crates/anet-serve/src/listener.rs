//! The local listener (specs/0015, SRV-1, SRV-2): a Unix domain socket or a
//! Windows named pipe whose every accepted connection carries the peer's
//! operating-system identity, known before any byte is interpreted, and whose streams end
//! their connection's sessions when they close (SRV-7).

use crate::certificate_reload::ServerIdentity;
use crate::first_request::{FIRST_REQUEST_DEADLINE, FirstRequestDeadline};
use crate::peer::{ConnectionInfo, Entry};
use crate::sessions::ConnectionSessions;
use anet_trust::{SecurityEvent, SecurityEventKind, SecurityLog};
use axum::extract::connect_info::Connected;
use axum::serve::{IncomingStream, Listener};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

const SOURCE: &str = env!("CARGO_PKG_NAME");

/// A connection's stream that reports its close.
pub struct TrackedStream<S> {
    inner: S,
    connection_id: u64,
    sessions: Arc<ConnectionSessions>,
    /// A network connection's place under the listener's bound, given back
    /// when the connection closes (specs/0035, NET-4).
    _slot: Option<tokio::sync::OwnedSemaphorePermit>,
}

impl<S> Drop for TrackedStream<S> {
    fn drop(&mut self) {
        self.sessions.connection_closed(self.connection_id);
    }
}

impl<S: AsyncRead + Unpin> AsyncRead for TrackedStream<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(context, buffer)
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for TrackedStream<S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(context, bytes)
    }

    fn poll_flush(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(context)
    }

    fn poll_shutdown(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(context)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        buffers: &[std::io::IoSlice<'_>],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write_vectored(context, buffers)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }
}

/// Shared by the listeners: numbers connections and records refusals.
pub struct Accepting {
    log: Arc<SecurityLog>,
    sessions: Arc<ConnectionSessions>,
    next_connection_id: AtomicU64,
}

impl Accepting {
    /// Connection ids are keys of the shared session table, so each
    /// listener numbers its connections from its own start: the socket
    /// from 1, the loopback listener from 2^62, the network listener from
    /// 2^63.
    pub fn new(
        log: Arc<SecurityLog>,
        sessions: Arc<ConnectionSessions>,
        first_connection_id: u64,
    ) -> Self {
        Self {
            log,
            sessions,
            next_connection_id: AtomicU64::new(first_connection_id),
        }
    }

    pub(crate) fn refuse(&self, error: &dyn std::fmt::Display) {
        let event = SecurityEvent::new(SecurityEventKind::PeerRefused, SOURCE)
            .display_field("error", error);
        if let Err(log_error) = self.log.record(event) {
            tracing::error!(%log_error, "could not record a refused peer");
        }
    }

    pub(crate) fn track<S>(
        &self,
        stream: S,
        peer: anet_trust::PeerIdentity,
        entry: Entry,
    ) -> (TrackedStream<S>, ConnectionInfo) {
        let id = self.next_connection_id.fetch_add(1, Ordering::SeqCst);
        (
            TrackedStream {
                inner: stream,
                connection_id: id,
                sessions: Arc::clone(&self.sessions),
                _slot: None,
            },
            ConnectionInfo { id, peer, entry },
        )
    }
}

/// The next connection, whose small packets, such as the pieces of a
/// streamed answer, then leave at once instead of waiting for more
/// (specs/0172, FIM-45).
pub(crate) async fn accept_without_delay(
    listener: &tokio::net::TcpListener,
) -> std::io::Result<(tokio::net::TcpStream, std::net::SocketAddr)> {
    let (stream, remote) = listener.accept().await?;
    if let Err(error) = stream.set_nodelay(true) {
        tracing::debug!(%error, "a connection that has already ended takes no options");
    }
    Ok((stream, remote))
}

pub(crate) async fn accept_backoff(error: std::io::Error) {
    tracing::error!(%error, "accept failed; retrying");
    tokio::time::sleep(Duration::from_millis(50)).await;
}

#[cfg(unix)]
pub struct PeerListener {
    inner: tokio::net::UnixListener,
    accepting: Accepting,
}

#[cfg(unix)]
impl PeerListener {
    pub fn new(
        inner: tokio::net::UnixListener,
        log: Arc<SecurityLog>,
        sessions: Arc<ConnectionSessions>,
    ) -> Self {
        Self {
            inner,
            accepting: Accepting {
                log,
                sessions,
                next_connection_id: AtomicU64::new(1),
            },
        }
    }
}

#[cfg(unix)]
impl Listener for PeerListener {
    type Io = TrackedStream<tokio::net::UnixStream>;
    type Addr = ConnectionInfo;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            match self.inner.accept().await {
                Ok((stream, _)) => match crate::peer::unix_peer(&stream) {
                    Ok(peer) => return self.accepting.track(stream, peer, Entry::OwnSocket),
                    Err(error) => {
                        self.accepting.refuse(&error);
                        drop(stream);
                    }
                },
                Err(error) => accept_backoff(error).await,
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        Err(std::io::Error::other(
            "a peer listener has no address of its own",
        ))
    }
}

#[cfg(unix)]
impl Connected<IncomingStream<'_, PeerListener>> for ConnectionInfo {
    fn connect_info(stream: IncomingStream<'_, PeerListener>) -> Self {
        stream.remote_addr().clone()
    }
}

#[cfg(windows)]
pub struct PeerListener {
    pipe_name: std::ffi::OsString,
    security: anet_trust::windows_security::PipeSecurity,
    pending: Option<tokio::net::windows::named_pipe::NamedPipeServer>,
    identifying: tokio::task::JoinSet<
        std::io::Result<(crate::pipe_client::ClientPipe, anet_trust::PeerIdentity)>,
    >,
    accepting: Accepting,
}

#[cfg(windows)]
impl PeerListener {
    /// Creates the first pipe instance; later instances are created as
    /// connections are accepted.
    pub fn new(
        pipe_name: std::ffi::OsString,
        security: anet_trust::windows_security::PipeSecurity,
        log: Arc<SecurityLog>,
        sessions: Arc<ConnectionSessions>,
    ) -> std::io::Result<Self> {
        let mut listener = Self {
            pipe_name,
            security,
            pending: None,
            identifying: tokio::task::JoinSet::new(),
            accepting: Accepting {
                log,
                sessions,
                next_connection_id: AtomicU64::new(1),
            },
        };
        listener.pending = Some(listener.create_instance(true)?);
        Ok(listener)
    }

    fn create_instance(
        &self,
        first: bool,
    ) -> std::io::Result<tokio::net::windows::named_pipe::NamedPipeServer> {
        let mut attributes = self.security.attributes();
        let mut options = tokio::net::windows::named_pipe::ServerOptions::new();
        options
            .first_pipe_instance(first)
            .reject_remote_clients(true);
        // The attributes point into `self.security`, which outlives the call.
        unsafe {
            options
                .create_with_security_attributes_raw(&self.pipe_name, (&raw mut attributes).cast())
        }
    }
}

#[cfg(windows)]
impl Listener for PeerListener {
    type Io = TrackedStream<crate::pipe_client::ClientPipe>;
    type Addr = ConnectionInfo;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            let server = match self.pending.take() {
                Some(server) => server,
                None => match self.create_instance(false) {
                    Ok(server) => server,
                    Err(error) => {
                        accept_backoff(error).await;
                        continue;
                    }
                },
            };
            tokio::select! {
                connected = server.connect() => {
                    if let Err(error) = connected {
                        accept_backoff(error).await;
                        continue;
                    }
                    // The next instance is created before this one is handed
                    // out, so a client arriving now finds a pipe to open.
                    match self.create_instance(false) {
                        Ok(next) => self.pending = Some(next),
                        Err(error) => {
                            tracing::error!(%error, "could not create the next pipe instance");
                        }
                    }
                    self.identifying.spawn(crate::pipe_client::identify(
                        server,
                        crate::pipe_client::FIRST_BYTES_DEADLINE,
                    ));
                }
                Some(identified) = self.identifying.join_next() => {
                    self.pending = Some(server);
                    match identified {
                        Ok(Ok((pipe, peer))) => return self.accepting.track(pipe, peer, Entry::OwnSocket),
                        Ok(Err(error)) => self.accepting.refuse(&error),
                        Err(error) => self.accepting.refuse(&error),
                    }
                }
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        Err(std::io::Error::other(
            "a peer listener has no address of its own",
        ))
    }
}

#[cfg(windows)]
impl Connected<IncomingStream<'_, PeerListener>> for ConnectionInfo {
    fn connect_info(stream: IncomingStream<'_, PeerListener>) -> Self {
        stream.remote_addr().clone()
    }
}

/// How long a network peer has to finish its TLS handshake (NET-4).
const HANDSHAKE_DEADLINE: Duration = Duration::from_secs(10);

type TlsConnection = tokio_rustls::server::TlsStream<tokio::net::TcpStream>;
type NetworkStream = FirstRequestDeadline<TlsConnection>;

/// The network listener (specs/0035): TLS 1.3 over TCP, at most a bounded
/// number of connections, each handshake done off the accept path so a
/// slow peer holds only its own place.
pub struct TlsListener {
    ready: tokio::sync::mpsc::Receiver<(TrackedStream<NetworkStream>, ConnectionInfo)>,
    address: std::net::SocketAddr,
    acceptor: tokio::task::JoinHandle<()>,
}

impl Drop for TlsListener {
    fn drop(&mut self) {
        self.acceptor.abort();
    }
}

impl TlsListener {
    pub fn new(
        tcp: tokio::net::TcpListener,
        tls: tokio_rustls::TlsAcceptor,
        most_connections: usize,
        log: Arc<SecurityLog>,
        sessions: Arc<ConnectionSessions>,
        client_authority: Option<anet_trust::Sha256Digest>,
    ) -> std::io::Result<Self> {
        let address = tcp.local_addr()?;
        let accepting = Arc::new(Accepting {
            log,
            sessions,
            // Network connections are numbered apart from the local ones,
            // from the top half, so the two never share an id.
            next_connection_id: AtomicU64::new(1 << 63),
        });
        let slots = Arc::new(tokio::sync::Semaphore::new(most_connections));
        let (sender, ready) = tokio::sync::mpsc::channel(most_connections.max(1));
        let acceptor = tokio::spawn(async move {
            loop {
                let (stream, remote) = match accept_without_delay(&tcp).await {
                    Ok(accepted) => accepted,
                    Err(error) => {
                        accept_backoff(error).await;
                        continue;
                    }
                };
                // A connection over the bound is closed at once.
                let Ok(slot) = Arc::clone(&slots).try_acquire_owned() else {
                    drop(stream);
                    continue;
                };
                let tls = tls.clone();
                let accepting = Arc::clone(&accepting);
                let sender = sender.clone();
                tokio::spawn(async move {
                    let handshake =
                        tokio::time::timeout(HANDSHAKE_DEADLINE, tls.accept(stream)).await;
                    match handshake {
                        Ok(Ok(connection)) => {
                            let peer = network_peer(&connection, remote, client_authority);
                            let connection =
                                FirstRequestDeadline::new(connection, FIRST_REQUEST_DEADLINE);
                            let (mut tracked, info) =
                                accepting.track(connection, peer, Entry::Network);
                            tracked._slot = Some(slot);
                            let _ = sender.send((tracked, info)).await;
                        }
                        Ok(Err(error)) => accepting.refuse(&format_args!("{remote}: {error}")),
                        Err(_) => accepting.refuse(&format_args!(
                            "{remote}: the TLS handshake did not finish in time"
                        )),
                    }
                });
            }
        });
        Ok(Self {
            ready,
            address,
            acceptor,
        })
    }

    pub fn address(&self) -> std::net::SocketAddr {
        self.address
    }
}

impl Listener for TlsListener {
    type Io = TrackedStream<NetworkStream>;
    type Addr = ConnectionInfo;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        match self.ready.recv().await {
            Some(accepted) => accepted,
            // The acceptor only ends when the listener is dropped.
            None => std::future::pending().await,
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        Err(std::io::Error::other(
            "a TLS listener's address is read with address()",
        ))
    }
}

impl Connected<IncomingStream<'_, TlsListener>> for ConnectionInfo {
    fn connect_info(stream: IncomingStream<'_, TlsListener>) -> Self {
        stream.remote_addr().clone()
    }
}

/// A network connection's peer: the bound client authority when its client
/// certificate verified against it (specs/0118, PCC-1), else its address
/// alone (specs/0035, NET-3). The verifier only exists with an authority, so
/// a certificate without one cannot reach here.
fn network_peer(
    connection: &TlsConnection,
    remote: std::net::SocketAddr,
    client_authority: Option<anet_trust::Sha256Digest>,
) -> anet_trust::PeerIdentity {
    let certified = connection
        .get_ref()
        .1
        .peer_certificates()
        .is_some_and(|chain| !chain.is_empty());
    let account = match client_authority {
        Some(authority) if certified => anet_trust::PeerAccount::ClientAuthority { authority },
        _ => anet_trust::PeerAccount::Network {
            address: remote.to_string(),
        },
    };
    anet_trust::PeerIdentity {
        account,
        pid: None,
        network_address: Some(remote.to_string()),
    }
}

/// The network listener's TLS: what accepts its connections, and what a
/// running listener is told about them.
pub struct NetworkTls {
    pub acceptor: tokio_rustls::TlsAcceptor,
    /// The server identity the acceptor presents, replaced when the
    /// certificate files are (specs/0119).
    pub identity: Arc<ServerIdentity>,
    pub provider: Arc<tokio_rustls::rustls::crypto::CryptoProvider>,
    /// The SHA-256 of the leaf certificate presented at start.
    pub certificate: anet_trust::Sha256Digest,
    /// The SHA-256 of the client authority (specs/0118).
    pub client_authority: Option<anet_trust::Sha256Digest>,
}

/// The TLS 1.3 server configuration of a certificate chain and its key, both
/// PEM files (NET-2), and with a client authority, the client verifier that
/// accepts certificates from it alone and clients without one (specs/0118,
/// PCC-1).
pub fn tls_acceptor(
    certificate_chain: &[u8],
    key: &[u8],
    client_authority: Option<&[u8]>,
) -> Result<NetworkTls, String> {
    use tokio_rustls::rustls::pki_types::CertificateDer;
    use tokio_rustls::rustls::pki_types::pem::PemObject;
    let provider = Arc::new(tokio_rustls::rustls::crypto::aws_lc_rs::default_provider());
    let (certified, certificate) =
        crate::certificate_reload::certified_key(certificate_chain, key, &provider)?;
    let identity = Arc::new(ServerIdentity::new(certified));
    let builder = tokio_rustls::rustls::ServerConfig::builder_with_provider(Arc::clone(&provider))
        .with_protocol_versions(&[&tokio_rustls::rustls::version::TLS13])
        .map_err(|error| format!("TLS 1.3 is not available: {error}"))?;
    let (builder, authority_digest) = match client_authority {
        None => (builder.with_no_client_auth(), None),
        Some(pem) => {
            let digest = anet_trust::client_authority_digest(pem)?;
            let mut roots = tokio_rustls::rustls::RootCertStore::empty();
            for certificate in CertificateDer::pem_slice_iter(pem) {
                let certificate = certificate
                    .map_err(|error| format!("the client authority is not PEM: {error}"))?;
                roots.add(certificate).map_err(|error| {
                    format!("the client authority is not a usable certificate: {error}")
                })?;
            }
            let verifier =
                tokio_rustls::rustls::server::WebPkiClientVerifier::builder_with_provider(
                    Arc::new(roots),
                    Arc::clone(&provider),
                )
                .allow_unauthenticated()
                .build()
                .map_err(|error| format!("the client authority cannot verify clients: {error}"))?;
            (builder.with_client_cert_verifier(verifier), Some(digest))
        }
    };
    let resolver: Arc<dyn tokio_rustls::rustls::server::ResolvesServerCert> =
        Arc::clone(&identity) as _;
    let config = builder.with_cert_resolver(resolver);
    Ok(NetworkTls {
        acceptor: tokio_rustls::TlsAcceptor::from(Arc::new(config)),
        identity,
        provider,
        certificate,
        client_authority: authority_digest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn an_accepted_connection_sends_small_packets_without_delay() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let _client = tokio::net::TcpStream::connect(address).await.unwrap();
        let (accepted, _) = accept_without_delay(&listener).await.unwrap();
        assert!(accepted.nodelay().unwrap());
    }
}
