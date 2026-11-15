//! One HTTP/1.1 connection to the service's socket or pipe, kept for the
//! whole command because a person's token is valid on the connection that
//! logged in only (specs/0015, SRV-6).

use anet_trust::Password;
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use std::path::Path;

#[cfg(unix)]
pub const DEFAULT_SOCKET: &str = "/var/run/anet/anet.sock";
#[cfg(windows)]
pub const DEFAULT_SOCKET: &str = r"\\.\pipe\anet";

#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    #[error("Could not connect to the service at {path}: {source}")]
    Connect {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("The connection to the service failed: {0}")]
    Http(#[from] hyper::Error),
    #[error("The request could not be built: {0}")]
    Request(#[from] hyper::http::Error),
    #[error("The service's answer was not JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("The service answered {status}")]
    Refused {
        status: u16,
        body: serde_json::Value,
    },
    #[error("The service closed the stream before the answer ended")]
    StreamCut,
}

pub struct Client {
    sender: http1::SendRequest<Full<Bytes>>,
    token: Option<String>,
    _connection: tokio::task::JoinHandle<()>,
}

impl Client {
    pub async fn connect(path: &Path) -> Result<Self, ClientError> {
        let connect_error = |source| ClientError::Connect {
            path: path.display().to_string(),
            source,
        };
        #[cfg(unix)]
        let stream = tokio::net::UnixStream::connect(path)
            .await
            .map_err(connect_error)?;
        #[cfg(windows)]
        let stream = tokio::net::windows::named_pipe::ClientOptions::new()
            .open(path)
            .map_err(connect_error)?;
        let (sender, connection) = http1::handshake(TokioIo::new(stream)).await?;
        let connection = tokio::spawn(async move {
            if let Err(error) = connection.await {
                eprintln!("anet: the connection ended: {error}");
            }
        });
        Ok(Self {
            sender,
            token: None,
            _connection: connection,
        })
    }

    pub async fn login(&mut self, name: &str, password: &Password) -> Result<(), ClientError> {
        let (status, body) = self
            .json(
                "POST",
                "/v1/login",
                Some(serde_json::json!({ "name": name, "password": password.as_str() })),
            )
            .await?;
        if status != 200 {
            return Err(ClientError::Refused { status, body });
        }
        self.token = body["token"].as_str().map(str::to_string);
        Ok(())
    }

    fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<serde_json::Value>,
    ) -> Result<hyper::Request<Full<Bytes>>, ClientError> {
        let mut request = hyper::Request::builder()
            .method(method)
            .uri(path)
            .header("host", "anet");
        if let Some(token) = &self.token {
            request = request.header("authorization", format!("Bearer {token}"));
        }
        let bytes = match body {
            Some(value) => {
                request = request.header("content-type", "application/json");
                Bytes::from(serde_json::to_vec(&value)?)
            }
            None => Bytes::new(),
        };
        Ok(request.body(Full::new(bytes))?)
    }

    pub async fn json(
        &mut self,
        method: &str,
        path: &str,
        body: Option<serde_json::Value>,
    ) -> Result<(u16, serde_json::Value), ClientError> {
        let response = self
            .sender
            .send_request(self.request(method, path, body)?)
            .await?;
        let status = response.status().as_u16();
        let bytes = response.into_body().collect().await?.to_bytes();
        let value = if bytes.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::from_slice(&bytes)?
        };
        Ok((status, value))
    }

    /// A request with a body of the caller's own type and headers, such as
    /// a vision bundle (specs/0032, VMT-5).
    pub async fn bytes(
        &mut self,
        method: &str,
        path: &str,
        headers: &[(&str, String)],
        body: Vec<u8>,
    ) -> Result<(u16, serde_json::Value), ClientError> {
        let mut request = hyper::Request::builder()
            .method(method)
            .uri(path)
            .header("host", "anet");
        if let Some(token) = &self.token {
            request = request.header("authorization", format!("Bearer {token}"));
        }
        for (name, value) in headers {
            request = request.header(*name, value);
        }
        let response = self
            .sender
            .send_request(request.body(Full::new(Bytes::from(body)))?)
            .await?;
        let status = response.status().as_u16();
        let bytes = response.into_body().collect().await?.to_bytes();
        let value = if bytes.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::from_slice(&bytes)?
        };
        Ok((status, value))
    }

    /// Streams a chat completion, handing each piece of text to `emit`,
    /// and returns the whole answer.
    pub async fn stream_chat(
        &mut self,
        body: serde_json::Value,
        mut emit: impl FnMut(&str),
    ) -> Result<String, ClientError> {
        let response = self
            .sender
            .send_request(self.request("POST", "/v1/chat/completions", Some(body))?)
            .await?;
        let status = response.status().as_u16();
        if status != 200 {
            let bytes = response.into_body().collect().await?.to_bytes();
            let body = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
            return Err(ClientError::Refused { status, body });
        }
        let mut body = response.into_body();
        let mut buffer = String::new();
        let mut answer = String::new();
        while let Some(frame) = body.frame().await {
            let frame = frame?;
            if let Some(data) = frame.data_ref() {
                buffer.push_str(&String::from_utf8_lossy(data));
            }
            while let Some(end) = buffer.find("\n\n") {
                let event = buffer[..end].to_string();
                buffer.drain(..end + 2);
                for line in event.lines() {
                    let Some(data) = line.strip_prefix("data:") else {
                        continue;
                    };
                    let data = data.trim();
                    if data == "[DONE]" {
                        return Ok(answer);
                    }
                    let chunk: serde_json::Value = serde_json::from_str(data)?;
                    if let Some(text) = chunk["choices"][0]["delta"]["content"].as_str() {
                        answer.push_str(text);
                        emit(text);
                    }
                }
            }
        }
        Err(ClientError::StreamCut)
    }
}
