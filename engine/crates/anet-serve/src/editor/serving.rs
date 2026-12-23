//! The editors' port while it is open (specs/0172, FIM-38, FIM-39): every
//! connection belongs to one task, which ends them all at once when the
//! port is closed or its key replaced.

use super::refused::{RefusedRequests, TurnedAway};
use crate::api::AppState;
use crate::caller_check::CallerCheck;
use crate::errors::ServeError;
use crate::first_request::{FIRST_REQUEST_DEADLINE, FirstRequestDeadline};
use crate::listener::{accept_backoff, accept_without_delay};
use crate::loopback;
use crate::peer::{ConnectionInfo, Entry};
use crate::service::stopped;
use anet_trust::{PeerAccount, PeerIdentity, Sha256Digest};
use axum::Router;
use axum::extract::ConnectInfo;
use hyper::server::conn::http1;
use hyper_util::rt::TokioIo;
use hyper_util::service::TowerToHyperService;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{oneshot, watch};
use tokio::task::{JoinHandle, JoinSet};

/// Where this port's connection ids start (see `Accepting::new`).
const FIRST_CONNECTION_ID: u64 = 1 << 61;
/// Any account of the machine can connect, so one that never sends a
/// request takes no more than its place among these.
const MOST_CONNECTIONS: usize = 256;

pub(super) struct OpenPort {
    pub(super) listener: Arc<TcpListener>,
    pub(super) port: u16,
    close: oneshot::Sender<()>,
    serving: JoinHandle<()>,
}

impl OpenPort {
    /// Serves the holder of the key on `listener` until the port is closed
    /// or `stop` becomes true.
    pub(super) fn serve(
        listener: Arc<TcpListener>,
        key_sha256: Sha256Digest,
        refused: Arc<RefusedRequests>,
        state: AppState,
        stop: watch::Receiver<bool>,
    ) -> Result<Self, ServeError> {
        let address = listener.local_addr().map_err(ServeError::Listener)?;
        let owner = state
            .access
            .owner_account()
            .ok_or(anet_trust::errors::AccessError::EditorAddressNotOffered)?;
        let router = crate::api::editor::router(
            state,
            CallerCheck::new(key_sha256, address),
            Arc::clone(&refused),
        );
        let connections = Connections {
            address,
            owner,
            refused,
            router,
            next_id: FIRST_CONNECTION_ID,
            open: JoinSet::new(),
        };
        let (close, closed) = oneshot::channel();
        let serving = tokio::spawn(connections.serve(Arc::clone(&listener), closed, stop));
        Ok(Self {
            listener,
            port: address.port(),
            close,
            serving,
        })
    }

    /// Ends every connection, requests in progress included, and returns
    /// once they have ended.
    pub(super) async fn close(self) {
        // The task may have ended already with the service.
        let _ = self.close.send(());
        report_a_panic(self.serving.await);
    }

    /// Waits for the requests in progress, once the service's stop signal
    /// has been given.
    pub(super) async fn drained(self) {
        report_a_panic(self.serving.await);
        drop(self.close);
    }
}

fn report_a_panic(ended: Result<(), tokio::task::JoinError>) {
    if let Err(error) = ended
        && !error.is_cancelled()
    {
        tracing::error!(%error, "a task of the editors' address panicked");
    }
}

struct Connections {
    address: SocketAddr,
    owner: PeerAccount,
    refused: Arc<RefusedRequests>,
    router: Router,
    next_id: u64,
    open: JoinSet<()>,
}

impl Connections {
    async fn serve(
        mut self,
        listener: Arc<TcpListener>,
        mut closed: oneshot::Receiver<()>,
        stop: watch::Receiver<bool>,
    ) {
        let mut stopping = std::pin::pin!(stopped(stop.clone()));
        loop {
            tokio::select! {
                biased;
                _ = &mut closed => {
                    self.open.shutdown().await;
                    return;
                }
                () = stopping.as_mut() => break,
                Some(ended) = self.open.join_next() => report_a_panic(ended),
                accepted = accept_without_delay(&listener) => match accepted {
                    Ok((stream, remote)) => self.take(stream, remote, &stop),
                    Err(error) => accept_backoff(error).await,
                },
            }
        }
        // Given back before the requests in progress end, so that the next
        // service can have the port.
        drop(listener);
        tokio::select! {
            _ = &mut closed => self.open.shutdown().await,
            () = async { while let Some(ended) = self.open.join_next().await { report_a_panic(ended) } } => {}
        }
    }

    /// A connection over the bound is closed at once.
    fn take(&mut self, stream: TcpStream, remote: SocketAddr, stop: &watch::Receiver<bool>) {
        if self.open.len() >= MOST_CONNECTIONS {
            return;
        }
        if loopback::SUPPORTED && !self.is_from_the_owner(remote) {
            self.refused.note(TurnedAway::OtherAccount);
            return;
        }
        let connection = ConnectionInfo {
            id: self.next_id,
            peer: PeerIdentity {
                account: self.owner.clone(),
                pid: None,
                network_address: None,
            },
            entry: Entry::EditorPort,
        };
        self.next_id += 1;
        let router = self
            .router
            .clone()
            .layer(axum::Extension(ConnectInfo(connection)));
        self.open
            .spawn(serve_connection(stream, router, stop.clone()));
    }

    fn is_from_the_owner(&self, remote: SocketAddr) -> bool {
        match loopback::connection_owner(remote, self.address) {
            Ok(account) => account == self.owner,
            Err(error) => {
                tracing::debug!(%error, "a connection to the editors' address has no known account");
                false
            }
        }
    }
}

async fn serve_connection(stream: TcpStream, router: Router, stop: watch::Receiver<bool>) {
    let stream = TokioIo::new(FirstRequestDeadline::new(stream, FIRST_REQUEST_DEADLINE));
    let serving = http1::Builder::new().serve_connection(stream, TowerToHyperService::new(router));
    let mut serving = std::pin::pin!(serving);
    let served = tokio::select! {
        served = serving.as_mut() => served,
        () = stopped(stop) => {
            serving.as_mut().graceful_shutdown();
            serving.await
        }
    };
    if let Err(error) = served {
        tracing::debug!(%error, "a connection to the editors' address ended early");
    }
}
