//! One HTTP/1.1 connection to the service's socket or pipe (specs/0059,
//! RS-1, RS-2), kept for the client's whole life because a person's token is
//! valid on the connection that logged in only.

use crate::errors::{AntinetError, refusal};
use bytes::Bytes;
use http_body_util::BodyExt;
use http_body_util::combinators::UnsyncBoxBody;
use hyper::body::Incoming;
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[cfg(unix)]
pub const DEFAULT_SOCKET: &str = "/var/run/anet/anet.sock";
#[cfg(windows)]
pub const DEFAULT_SOCKET: &str = r"\\.\pipe\anet";

/// Where the service is and how long a call may take.
#[derive(Debug, Clone)]
pub struct ConnectOptions {
    /// The service's socket or pipe; `None` means `ANET_SOCKET`, else this
    /// account's personal site, else the platform's default.
    pub socket: Option<PathBuf>,
    /// How long opening the socket or pipe may take.
    pub connect_timeout: Duration,
    /// How long a request may wait for its answer, and a stream for each
    /// part of it. Generation and blocking explanations can take minutes on
    /// the CPU floor.
    pub request_timeout: Duration,
}

impl Default for ConnectOptions {
    fn default() -> Self {
        Self {
            socket: None,
            connect_timeout: Duration::from_secs(10),
            request_timeout: Duration::from_secs(600),
        }
    }
}

impl ConnectOptions {
    /// The options' socket, else `ANET_SOCKET`, else this account's
    /// personal site's socket or pipe where it has one (specs/0151, QIN-4,
    /// QIN-9), else the platform's default.
    pub fn resolved_socket(&self) -> Result<PathBuf, AntinetError> {
        if let Some(socket) = &self.socket {
            return Ok(socket.clone());
        }
        match std::env::var_os("ANET_SOCKET") {
            Some(from_environment) if !from_environment.is_empty() => {
                Ok(PathBuf::from(from_environment))
            }
            _ => Ok(personal_socket()?.unwrap_or_else(|| PathBuf::from(DEFAULT_SOCKET))),
        }
    }
}

/// Where this account's personal site listens, when its default home says
/// so: with the socket itself on Unix, and on Windows, where a pipe is in no
/// folder, with the file that names it (specs/0151).
fn personal_socket() -> Result<Option<PathBuf>, AntinetError> {
    let Some(site_home) = std::env::home_dir()
        .filter(|home| !home.as_os_str().is_empty())
        .and_then(|account_home| crate::default_site_home(&account_home))
    else {
        return Ok(None);
    };
    #[cfg(unix)]
    {
        let socket = site_home.join(PERSONAL_SOCKET);
        Ok(socket.exists().then_some(socket))
    }
    #[cfg(windows)]
    {
        crate::personal_pipe::read_pipe_name(&site_home)
    }
}

/// A personal site's socket in its home (specs/0147).
#[cfg(unix)]
pub const PERSONAL_SOCKET: &str = "anet.sock";

/// A request body: whole bytes for most calls, a stream read from disk for
/// a model import (specs/0067, TMF-9).
pub(crate) type RequestBody = UnsyncBoxBody<Bytes, std::io::Error>;

pub(crate) struct Connection {
    pub path: String,
    pub request_timeout: Duration,
    sender: http1::SendRequest<RequestBody>,
    /// Why the connection ended, kept by the task that drives it, so the
    /// next request reports the cause instead of a bare "closed".
    ended: Arc<Mutex<Option<String>>>,
}

/// An open socket or pipe of the service.
#[cfg(unix)]
pub type ServiceStream = tokio::net::UnixStream;
#[cfg(windows)]
pub type ServiceStream = tokio::net::windows::named_pipe::NamedPipeClient;

/// Opens the options' socket or pipe within their connect bound, for a
/// caller that speaks HTTP on it itself.
pub async fn open_service(options: &ConnectOptions) -> Result<ServiceStream, AntinetError> {
    let socket = options.resolved_socket()?;
    tokio::time::timeout(options.connect_timeout, open(&socket))
        .await
        .map_err(|_| AntinetError::Timeout {
            path: socket.display().to_string(),
            bound: options.connect_timeout,
        })?
        .map_err(|source| AntinetError::Connect {
            path: socket.display().to_string(),
            source,
        })
}

#[cfg(unix)]
async fn open(path: &Path) -> std::io::Result<ServiceStream> {
    tokio::net::UnixStream::connect(path).await
}

/// A pipe whose instances are all taken answers `ERROR_PIPE_BUSY` until the
/// server makes the next one, so that is retried until the connect bound
/// (the same wait as `anet-test-support::connect_local`).
#[cfg(windows)]
async fn open(path: &Path) -> std::io::Result<ServiceStream> {
    const ERROR_PIPE_BUSY: i32 = 231;
    loop {
        match tokio::net::windows::named_pipe::ClientOptions::new().open(path) {
            Err(error) if error.raw_os_error() == Some(ERROR_PIPE_BUSY) => {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            result => return result,
        }
    }
}

impl Connection {
    pub async fn open(options: &ConnectOptions) -> Result<Self, AntinetError> {
        let path = options.resolved_socket()?.display().to_string();
        let stream = open_service(options).await?;
        let (sender, connection) =
            http1::handshake(TokioIo::new(stream))
                .await
                .map_err(|error| AntinetError::Connection {
                    path: path.clone(),
                    reason: error.to_string(),
                })?;
        let ended = Arc::new(Mutex::new(None));
        let ending = Arc::clone(&ended);
        tokio::spawn(async move {
            if let Err(error) = connection.await {
                *ending
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(error.to_string());
            }
        });
        Ok(Self {
            path,
            request_timeout: options.request_timeout,
            sender,
            ended,
        })
    }

    fn failed(&self, error: hyper::Error) -> AntinetError {
        let ended = self
            .ended
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        AntinetError::Connection {
            path: self.path.clone(),
            reason: match ended {
                Some(cause) => format!("{error} (the connection ended: {cause})"),
                None => error.to_string(),
            },
        }
    }

    fn timed_out(&self) -> AntinetError {
        AntinetError::Timeout {
            path: self.path.clone(),
            bound: self.request_timeout,
        }
    }

    /// Sends a request and waits for the head of its answer.
    pub async fn send(
        &mut self,
        request: hyper::Request<RequestBody>,
    ) -> Result<hyper::Response<Incoming>, AntinetError> {
        let bound = self.request_timeout;
        // hyper refuses a request at once with "connection was not ready"
        // until its connection task has taken in the previous answer's end,
        // which on a busy machine comes after the caller has read the body
        // (specs/0134, FLR-3).
        let sender = &mut self.sender;
        let sent = async move {
            sender.ready().await?;
            sender.send_request(request).await
        };
        match tokio::time::timeout(bound, sent).await {
            Err(_) => Err(self.timed_out()),
            Ok(Err(error)) => Err(self.failed(error)),
            Ok(Ok(response)) => Ok(response),
        }
    }

    /// Sends a request and reads its whole answer; a status other than 2xx
    /// is a refusal.
    pub async fn exchange(
        &mut self,
        request: hyper::Request<RequestBody>,
    ) -> Result<Bytes, AntinetError> {
        let response = self.send(request).await?;
        let status = response.status();
        let bound = self.request_timeout;
        let body = match tokio::time::timeout(bound, response.into_body().collect()).await {
            Err(_) => return Err(self.timed_out()),
            Ok(Err(error)) => return Err(self.failed(error)),
            Ok(Ok(collected)) => collected.to_bytes(),
        };
        if !status.is_success() {
            return Err(refusal(status.as_u16(), &body));
        }
        Ok(body)
    }

    /// The next part of a streamed answer, within the request bound.
    pub async fn next_frame(&self, body: &mut Incoming) -> Result<Option<Bytes>, AntinetError> {
        loop {
            match tokio::time::timeout(self.request_timeout, body.frame()).await {
                Err(_) => return Err(self.timed_out()),
                Ok(None) => return Ok(None),
                Ok(Some(Err(error))) => return Err(self.failed(error)),
                Ok(Some(Ok(frame))) => {
                    if let Ok(data) = frame.into_data() {
                        return Ok(Some(data));
                    }
                }
            }
        }
    }

    /// Reads a refused stream's body into its refusal.
    pub async fn refused(&self, response: hyper::Response<Incoming>) -> AntinetError {
        let status = response.status().as_u16();
        match tokio::time::timeout(self.request_timeout, response.into_body().collect()).await {
            Err(_) => self.timed_out(),
            Ok(Err(error)) => self.failed(error),
            Ok(Ok(collected)) => refusal(status, &collected.to_bytes()),
        }
    }
}
