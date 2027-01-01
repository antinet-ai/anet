use crate::PullError;
use bytes::Bytes;
use http::{Request, Response, StatusCode, Uri, header};
use http_body_util::{BodyExt, Empty};
use hyper::body::Incoming;
use hyper_util::rt::TokioIo;
use rustls_platform_verifier::BuilderVerifierExt;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;
use tokio_rustls::rustls::ClientConfig;
use tokio_rustls::rustls::pki_types::ServerName;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
pub(crate) const IDLE_TIMEOUT: Duration = Duration::from_secs(60);
const MAX_REDIRECTS: usize = 5;
const USER_AGENT: &str = concat!("anet/", env!("CARGO_PKG_VERSION"));

/// A file's bytes from `starts_at`: to its end, or to the end of the part
/// that was asked for.
pub(crate) struct RangeAnswer<B> {
    pub starts_at: u64,
    /// The body ends with the part that was asked for and not with the
    /// file.
    pub is_part: bool,
    pub body: B,
}

/// The bytes asked of a file: from `from` on, as far as `last` where one is
/// given.
#[derive(Clone, Copy)]
struct ByteRange {
    from: u64,
    last: Option<u64>,
}

impl ByteRange {
    const WHOLE: Self = Self {
        from: 0,
        last: None,
    };

    fn from(from: u64) -> Self {
        Self { from, last: None }
    }

    /// What the request says, and nothing for a whole file.
    fn header(self) -> Option<String> {
        match (self.from, self.last) {
            (0, None) => None,
            (from, None) => Some(format!("bytes={from}-")),
            (from, Some(last)) => Some(format!("bytes={from}-{last}")),
        }
    }
}

/// An HTTPS-only client that trusts what the operating system trusts
/// (TWI-17), so a company's own authority works without a setting.
pub struct HttpsClient {
    connector: TlsConnector,
}

impl HttpsClient {
    pub fn new() -> Result<Self, PullError> {
        let provider = Arc::new(tokio_rustls::rustls::crypto::aws_lc_rs::default_provider());
        let mut config = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .and_then(|builder| builder.with_platform_verifier())
            .map_err(|error| PullError::Tls(error.to_string()))?
            .with_no_client_auth();
        config.alpn_protocols = vec![b"http/1.1".to_vec()];
        Ok(Self {
            connector: TlsConnector::from(Arc::new(config)),
        })
    }

    /// GETs `url`, following HTTPS redirects only, and returns the final
    /// response whatever its status, for the caller to judge.
    pub async fn get(&self, url: &str) -> Result<Response<Incoming>, PullError> {
        self.get_ranged(url, ByteRange::WHOLE).await
    }

    /// At most `bytes` of the `size` bytes at `url` from byte `from`, so
    /// that a server sends no more than was asked for (specs/0192, FAM-11),
    /// or the whole file where the server gives no ranges.
    pub(crate) async fn get_part(
        &self,
        url: &str,
        repository: &str,
        from: u64,
        bytes: u64,
        size: u64,
    ) -> Result<RangeAnswer<Incoming>, PullError> {
        let last = from.saturating_add(bytes).min(size).saturating_sub(1);
        let range = ByteRange {
            from,
            last: Some(last),
        };
        let response = self.get_ranged(url, range).await?;
        if response.status() == StatusCode::PARTIAL_CONTENT {
            if !is_range(&response, from, last, size) {
                return Err(PullError::Connection {
                    host: repository.to_string(),
                    reason: "the server answered with another range than was asked for".to_string(),
                });
            }
            return Ok(RangeAnswer {
                starts_at: from,
                is_part: true,
                body: response.into_body(),
            });
        }
        check_status(&response, url, repository)?;
        Ok(RangeAnswer {
            starts_at: 0,
            is_part: false,
            body: response.into_body(),
        })
    }

    /// The `size` bytes at `url` from byte `from`, or from the first where
    /// the server gives no such range (specs/0161, PFR-5).
    pub(crate) async fn get_range(
        &self,
        url: &str,
        repository: &str,
        from: u64,
        size: u64,
    ) -> Result<RangeAnswer<Incoming>, PullError> {
        if from > 0 {
            let response = self.get_ranged(url, ByteRange::from(from)).await?;
            let last = size.saturating_sub(1);
            if response.status() == StatusCode::PARTIAL_CONTENT
                && is_range(&response, from, last, size)
            {
                return Ok(RangeAnswer {
                    starts_at: from,
                    is_part: false,
                    body: response.into_body(),
                });
            }
            if !matches!(
                response.status(),
                StatusCode::PARTIAL_CONTENT | StatusCode::RANGE_NOT_SATISFIABLE
            ) {
                check_status(&response, url, repository)?;
                return Ok(RangeAnswer {
                    starts_at: 0,
                    is_part: false,
                    body: response.into_body(),
                });
            }
        }
        let response = self.get(url).await?;
        check_status(&response, url, repository)?;
        Ok(RangeAnswer {
            starts_at: 0,
            is_part: false,
            body: response.into_body(),
        })
    }

    async fn get_ranged(
        &self,
        url: &str,
        range: ByteRange,
    ) -> Result<Response<Incoming>, PullError> {
        let mut uri = parse_https(url)?;
        for _ in 0..=MAX_REDIRECTS {
            let response = self.get_once(&uri, range).await?;
            if !response.status().is_redirection() {
                return Ok(response);
            }
            let location = response
                .headers()
                .get(header::LOCATION)
                .and_then(|value| value.to_str().ok())
                .ok_or_else(|| PullError::Status {
                    url: uri.to_string(),
                    status: response.status().as_u16(),
                })?;
            uri = redirect_target(&uri, location)?;
        }
        Err(PullError::TooManyRedirects(MAX_REDIRECTS))
    }

    async fn get_once(&self, uri: &Uri, range: ByteRange) -> Result<Response<Incoming>, PullError> {
        let host = uri
            .host()
            .ok_or_else(|| PullError::Reference(format!("{uri} has no host")))?;
        let port = uri.port_u16().unwrap_or(443);
        let failed = |reason: String| PullError::Connection {
            host: host.to_string(),
            reason,
        };
        let tcp = tokio::time::timeout(CONNECT_TIMEOUT, TcpStream::connect((host, port)))
            .await
            .map_err(|_| failed(format!("no answer within {} s", CONNECT_TIMEOUT.as_secs())))?
            .map_err(|error| failed(error.to_string()))?;
        let server_name = ServerName::try_from(host.to_string())
            .map_err(|error| failed(format!("not a server name: {error}")))?;
        let tls = tokio::time::timeout(CONNECT_TIMEOUT, self.connector.connect(server_name, tcp))
            .await
            .map_err(|_| failed("the TLS handshake took too long".to_string()))?
            .map_err(|error| failed(error.to_string()))?;
        let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(tls))
            .await
            .map_err(|error| failed(error.to_string()))?;
        // A connection error also ends the response body with an error, which
        // the reader reports; the task only drives the connection.
        tokio::spawn(connection);
        let path = uri.path_and_query().map_or("/", |path| path.as_str());
        let authority = uri.authority().map_or(host, |authority| authority.as_str());
        let mut request = Request::get(path);
        if let Some(asked) = range.header() {
            request = request.header(header::RANGE, asked);
        }
        let request = request
            .header(header::HOST, authority)
            .header(header::USER_AGENT, USER_AGENT)
            .header(header::ACCEPT_ENCODING, "identity")
            .body(Empty::<Bytes>::new())
            .map_err(|error| failed(error.to_string()))?;
        tokio::time::timeout(IDLE_TIMEOUT, sender.send_request(request))
            .await
            .map_err(|_| PullError::Stalled {
                host: host.to_string(),
                seconds: IDLE_TIMEOUT.as_secs(),
            })?
            .map_err(|error| failed(error.to_string()))
    }
}

/// Whether the answer says it holds bytes `from` to `last` of a file of
/// `size` bytes.
fn is_range<B>(response: &Response<B>, from: u64, last: u64, size: u64) -> bool {
    response
        .headers()
        .get(header::CONTENT_RANGE)
        .is_some_and(|range| range.as_bytes() == format!("bytes {from}-{last}/{size}").as_bytes())
}

/// Reads a whole small body, such as a listing, refusing more than `limit`.
pub(crate) async fn read_small_body(
    response: Response<Incoming>,
    url: &str,
    limit: usize,
) -> Result<Vec<u8>, PullError> {
    let mut body = response.into_body();
    let mut bytes = Vec::new();
    loop {
        let frame = tokio::time::timeout(IDLE_TIMEOUT, body.frame())
            .await
            .map_err(|_| PullError::Stalled {
                host: url.to_string(),
                seconds: IDLE_TIMEOUT.as_secs(),
            })?;
        let Some(frame) = frame else { return Ok(bytes) };
        let frame = frame.map_err(|error| PullError::Connection {
            host: url.to_string(),
            reason: error.to_string(),
        })?;
        if let Some(data) = frame.data_ref() {
            if bytes.len() + data.len() > limit {
                return Err(PullError::Connection {
                    host: url.to_string(),
                    reason: format!("the answer is longer than {limit} bytes"),
                });
            }
            bytes.extend_from_slice(data);
        }
    }
}

pub(crate) fn check_status(
    response: &Response<Incoming>,
    url: &str,
    repository: &str,
) -> Result<(), PullError> {
    match response.status() {
        StatusCode::OK => Ok(()),
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => Err(PullError::NeedsSignIn {
            repository: repository.to_string(),
            status: response.status().as_u16(),
        }),
        status => Err(PullError::Status {
            url: url.to_string(),
            status: status.as_u16(),
        }),
    }
}

fn parse_https(url: &str) -> Result<Uri, PullError> {
    let uri: Uri = url
        .parse()
        .map_err(|error| PullError::Reference(format!("{url:?} is not a URL: {error}")))?;
    if uri.scheme_str() != Some("https") || uri.host().is_none() {
        return Err(PullError::InsecureRedirect(url.to_string()));
    }
    Ok(uri)
}

fn redirect_target(from: &Uri, location: &str) -> Result<Uri, PullError> {
    if location.starts_with('/') && !location.starts_with("//") {
        let authority = from
            .authority()
            .ok_or_else(|| PullError::Reference(format!("{from} has no host")))?;
        return parse_https(&format!("https://{authority}{location}"));
    }
    parse_https(location)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redirects_stay_on_https() {
        let from: Uri = "https://huggingface.co/o/r/resolve/x/m.gguf"
            .parse()
            .unwrap();
        assert_eq!(
            redirect_target(&from, "/api/x?y=1").unwrap().to_string(),
            "https://huggingface.co/api/x?y=1"
        );
        assert_eq!(
            redirect_target(&from, "https://cdn.example/a?b=c")
                .unwrap()
                .host(),
            Some("cdn.example")
        );
        for refused in [
            "http://cdn.example/a",
            "//cdn.example/a",
            "ftp://x/y",
            "relative/path",
        ] {
            assert!(redirect_target(&from, refused).is_err(), "{refused}");
        }
    }

    #[test]
    fn only_the_asked_range_counts() {
        let answer = |range: &str| {
            Response::builder()
                .header(header::CONTENT_RANGE, range)
                .body(())
                .unwrap()
        };
        assert!(is_range(&answer("bytes 100-999/1000"), 100, 999, 1000));
        assert!(is_range(&answer("bytes 100-899/1000"), 100, 899, 1000));
        for other in [
            "bytes 0-999/1000",
            "bytes 100-899/1000",
            "bytes 100-999/2000",
            "bytes 100-999/*",
        ] {
            assert!(!is_range(&answer(other), 100, 999, 1000), "{other}");
        }
        assert!(!is_range(&Response::new(()), 100, 999, 1000));
    }

    #[test]
    fn a_request_names_the_bytes_it_asks_for() {
        assert_eq!(ByteRange::WHOLE.header(), None);
        assert_eq!(ByteRange::from(7).header().as_deref(), Some("bytes=7-"));
        let part = ByteRange {
            from: 0,
            last: Some(65_535),
        };
        assert_eq!(part.header().as_deref(), Some("bytes=0-65535"));
    }

    #[test]
    fn the_client_builds_with_the_system_trust_store() {
        HttpsClient::new().unwrap();
    }
}
