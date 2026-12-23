//! The HTTP address a coding agent is given (specs/0171, CDA-8 to CDA-12):
//! open while the command runs, on loopback, for one model and the holder
//! of its key. Each request goes to the site on a connection of its own, as
//! the account that runs the command, so the site's roles, queue and records
//! are what they are for any other caller.

use crate::{CliError, io_error};
use anet_client::ConnectOptions;
use anet_serve::caller_check::{CallerCheck, CallerKey, CallerRefusal};
use anet_trust::ServeSettings;
use bytes::Bytes;
use http_body_util::combinators::UnsyncBoxBody;
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use hyper::body::{Body, Frame, Incoming, SizeHint};
use hyper::header::{ACCEPT, CONNECTION, CONTENT_TYPE, HOST, HeaderName, TRANSFER_ENCODING};
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use serde_json::json;
use std::convert::Infallible;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll};
use tokio::net::TcpListener;
use tokio::task::JoinSet;

/// Asks the site to refuse a conversation that is too long instead of
/// dropping its oldest turns, so that the agent shortens it (CDA-22).
const LONG_CONVERSATION: (&str, &str) = ("anet-long-conversation", "refuse");

/// The site applies its own bound, which is never above this one.
const MAX_REQUEST_BYTES: usize = ServeSettings::MAX_REQUEST_BYTES as usize;

type BridgeBody = UnsyncBoxBody<Bytes, hyper::Error>;

/// What of the site an agent may ask.
#[derive(Clone, Copy, Debug)]
pub struct AgentRoutes {
    pub chat: &'static str,
    /// Asks about a conversation without an answer to it, such as a count.
    pub others: &'static [&'static str],
}

struct Shared {
    check: CallerCheck,
    routes: AgentRoutes,
    socket: PathBuf,
    model: String,
    chat_requests: AtomicU64,
}

pub struct Bridge {
    address: SocketAddr,
    key: CallerKey,
    shared: Arc<Shared>,
    /// Holds the listener and every connection, which end with it.
    _serving: JoinSet<()>,
}

impl Bridge {
    pub async fn open(
        socket: PathBuf,
        model: String,
        routes: AgentRoutes,
    ) -> Result<Self, CliError> {
        let place = Path::new("a port of 127.0.0.1");
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .await
            .map_err(io_error("listen on", place))?;
        let address = listener.local_addr().map_err(io_error("read", place))?;
        let key = CallerKey::random()?;
        let shared = Arc::new(Shared {
            check: CallerCheck::new(key.sha256(), address),
            routes,
            socket,
            model,
            chat_requests: AtomicU64::new(0),
        });
        let mut serving = JoinSet::new();
        serving.spawn(accept_all(listener, Arc::clone(&shared)));
        Ok(Self {
            address,
            key,
            shared,
            _serving: serving,
        })
    }

    pub fn url(&self) -> String {
        format!("http://{}", self.address)
    }

    pub fn key(&self) -> &CallerKey {
        &self.key
    }

    /// The chat requests the agent has sent here, answered or not.
    pub fn chat_requests(&self) -> u64 {
        self.shared.chat_requests.load(Ordering::Relaxed)
    }
}

async fn accept_all(listener: TcpListener, shared: Arc<Shared>) {
    const PAUSE_AFTER_A_FAILED_ACCEPT: std::time::Duration = std::time::Duration::from_millis(100);
    let mut connections = JoinSet::new();
    loop {
        tokio::select! {
            accepted = listener.accept() => match accepted {
                Ok((stream, _)) => {
                    connections.spawn(serve_one(stream, Arc::clone(&shared)));
                }
                Err(error) => {
                    tracing::warn!(%error, "the bridge could not accept a connection");
                    tokio::time::sleep(PAUSE_AFTER_A_FAILED_ACCEPT).await;
                }
            },
            Some(_ended) = connections.join_next() => {}
        }
    }
}

/// One request and its answer. Without keep-alive a connection the agent
/// closes belongs to the one request it gave up, whose forwarding is then
/// dropped, and with it the connection to the site.
async fn serve_one(stream: tokio::net::TcpStream, shared: Arc<Shared>) {
    let service = hyper::service::service_fn(move |request| {
        let shared = Arc::clone(&shared);
        async move { Ok::<_, Infallible>(shared.answer(request).await) }
    });
    let served = hyper::server::conn::http1::Builder::new()
        .timer(TokioTimer::new())
        .keep_alive(false)
        .serve_connection(TokioIo::new(stream), service)
        .await;
    if let Err(error) = served {
        tracing::debug!(%error, "a connection to the bridge ended early");
    }
}

/// Why the bridge answers a request itself.
#[derive(Debug, thiserror::Error)]
enum Refusal {
    #[error(transparent)]
    Caller(#[from] CallerRefusal),
    #[error("anet serves {served} to this agent, not {asked}; start another run for another model")]
    OtherModel { served: String, asked: String },
    #[error("anet has no {method} {path} for this agent")]
    NoSuchRoute { method: Method, path: String },
    #[error("the request is larger than {MAX_REQUEST_BYTES} bytes")]
    TooLarge,
    #[error("the request could not be read: {0}")]
    Unreadable(String),
    #[error("the anet service cannot be reached: {0}")]
    SiteUnreachable(String),
}

impl Refusal {
    fn status(&self) -> StatusCode {
        match self {
            Self::Caller(CallerRefusal::NoKey) => StatusCode::UNAUTHORIZED,
            Self::Caller(_) => StatusCode::FORBIDDEN,
            Self::OtherModel { .. } | Self::NoSuchRoute { .. } => StatusCode::NOT_FOUND,
            Self::TooLarge => StatusCode::PAYLOAD_TOO_LARGE,
            Self::Unreadable(_) => StatusCode::BAD_REQUEST,
            Self::SiteUnreachable(_) => StatusCode::BAD_GATEWAY,
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Self::Caller(CallerRefusal::NoKey) => "authentication_error",
            Self::Caller(_) => "permission_error",
            Self::OtherModel { .. } | Self::NoSuchRoute { .. } => "not_found_error",
            Self::TooLarge => "request_too_large",
            Self::Unreadable(_) => "invalid_request_error",
            Self::SiteUnreachable(_) => "api_error",
        }
    }

    fn into_response(self) -> Response<BridgeBody> {
        let body = json!({
            "type": "error",
            "error": { "type": self.kind(), "message": self.to_string() },
        });
        json_response(self.status(), &body)
    }
}

fn json_response(status: StatusCode, body: &serde_json::Value) -> Response<BridgeBody> {
    let bytes = Full::new(Bytes::from(body.to_string()))
        .map_err(|never| match never {})
        .boxed_unsync();
    let mut response = Response::new(bytes);
    *response.status_mut() = status;
    response.headers_mut().insert(
        CONTENT_TYPE,
        hyper::header::HeaderValue::from_static("application/json"),
    );
    response
}

impl Shared {
    async fn answer(&self, request: Request<Incoming>) -> Response<BridgeBody> {
        self.forwarded_or_refused(request)
            .await
            .unwrap_or_else(Refusal::into_response)
    }

    async fn forwarded_or_refused(
        &self,
        request: Request<Incoming>,
    ) -> Result<Response<BridgeBody>, Refusal> {
        self.check.check(request.headers())?;
        let path = request.uri().path().to_string();
        if request.method() == Method::GET && path == "/v1/models" {
            return Ok(json_response(StatusCode::OK, &self.model_list()));
        }
        let is_chat = path == self.routes.chat;
        if request.method() != Method::POST || !(is_chat || self.routes.others.contains(&&*path)) {
            return Err(Refusal::NoSuchRoute {
                method: request.method().clone(),
                path,
            });
        }
        if is_chat {
            self.chat_requests.fetch_add(1, Ordering::Relaxed);
        }
        let (head, body) = request.into_parts();
        if body.size_hint().lower() > ServeSettings::MAX_REQUEST_BYTES {
            return Err(Refusal::TooLarge);
        }
        let body = Limited::new(body, MAX_REQUEST_BYTES)
            .collect()
            .await
            .map_err(|error| {
                if error.is::<LengthLimitError>() {
                    Refusal::TooLarge
                } else {
                    Refusal::Unreadable(error.to_string())
                }
            })?
            .to_bytes();
        self.check_model(&body)?;

        let mut forwarded = Request::post(path).header(HOST, "anet");
        for name in [CONTENT_TYPE, ACCEPT] {
            if let Some(value) = head.headers.get(&name) {
                forwarded = forwarded.header(name, value);
            }
        }
        if is_chat {
            forwarded = forwarded.header(LONG_CONVERSATION.0, LONG_CONVERSATION.1);
        }
        let forwarded = forwarded
            .body(Full::new(body))
            .map_err(|error| Refusal::Unreadable(error.to_string()))?;
        self.ask_site(forwarded).await
    }

    fn check_model(&self, body: &[u8]) -> Result<(), Refusal> {
        #[derive(serde::Deserialize)]
        struct Named {
            model: String,
        }
        let named: Named =
            serde_json::from_slice(body).map_err(|error| Refusal::Unreadable(error.to_string()))?;
        if named.model == self.model {
            return Ok(());
        }
        Err(Refusal::OtherModel {
            served: self.model.clone(),
            asked: named.model,
        })
    }

    fn model_list(&self) -> serde_json::Value {
        json!({
            "object": "list",
            "data": [{
                "id": self.model,
                "object": "model",
                "type": "model",
                "display_name": self.model,
            }],
            "has_more": false,
            "first_id": self.model,
            "last_id": self.model,
        })
    }

    async fn ask_site(
        &self,
        request: Request<Full<Bytes>>,
    ) -> Result<Response<BridgeBody>, Refusal> {
        let unreachable =
            |error: &dyn std::fmt::Display| Refusal::SiteUnreachable(error.to_string());
        let stream = anet_client::open_service(&ConnectOptions {
            socket: Some(self.socket.clone()),
            ..ConnectOptions::default()
        })
        .await
        .map_err(|error| unreachable(&error))?;
        let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .map_err(|error| unreachable(&error))?;
        let mut driver = JoinSet::new();
        driver.spawn(async move {
            if let Err(error) = connection.await {
                tracing::debug!(%error, "a connection from the bridge to the service ended early");
            }
        });
        let (mut head, answer) = sender
            .send_request(request)
            .await
            .map_err(|error| unreachable(&error))?
            .into_parts();
        for hop_by_hop in [
            CONNECTION,
            TRANSFER_ENCODING,
            HeaderName::from_static("keep-alive"),
        ] {
            head.headers.remove(hop_by_hop);
        }
        let body = AnswerInProgress {
            answer,
            _driver: driver,
        };
        Ok(Response::from_parts(head, body.boxed_unsync()))
    }
}

/// The site's answer as it comes, which closes the connection to the site
/// when the agent no longer reads it.
struct AnswerInProgress {
    answer: Incoming,
    _driver: JoinSet<()>,
}

impl Body for AnswerInProgress {
    type Data = Bytes;
    type Error = hyper::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, hyper::Error>>> {
        Pin::new(&mut self.answer).poll_frame(context)
    }

    fn is_end_stream(&self) -> bool {
        self.answer.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.answer.size_hint()
    }
}

#[cfg(all(test, unix))]
#[path = "bridge_tests.rs"]
mod tests;
