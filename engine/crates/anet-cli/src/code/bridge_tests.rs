//! The bridge between a client of its port and a site that is a script on
//! a socket, which shows what of a request reaches the site and when its
//! connection ends (specs/0171, CDA-8 to CDA-11).

use super::*;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpStream, UnixListener, UnixStream};

const ROUTES: AgentRoutes = AgentRoutes {
    chat: "/v1/messages",
    others: &["/v1/messages/count_tokens"],
};
const ANSWER: &str = "HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok";
const PATIENCE: Duration = Duration::from_secs(10);

struct Setup {
    _folder: tempfile::TempDir,
    site: UnixListener,
    bridge: Bridge,
}

impl Setup {
    async fn new() -> Self {
        let folder = anet_test_support::private_temp_dir();
        let socket = folder.path().join("s");
        let site = UnixListener::bind(&socket).unwrap();
        let bridge = Bridge::open(socket, "m".to_string(), ROUTES).await.unwrap();
        Self {
            _folder: folder,
            site,
            bridge,
        }
    }

    fn request(&self, line: &str, headers: &str, body: &str) -> String {
        format!(
            "{line} HTTP/1.1\r\nhost: {}\r\nauthorization: Bearer {}\r\ncontent-length: {}\r\n{headers}\r\n{body}",
            self.bridge.address,
            self.bridge.key().reveal(),
            body.len()
        )
    }

    fn chat(&self) -> String {
        self.request("POST /v1/messages?beta=true", "", r#"{"model":"m"}"#)
    }

    async fn send(&self, request: &str) -> TcpStream {
        let mut stream = TcpStream::connect(self.bridge.address).await.unwrap();
        stream.write_all(request.as_bytes()).await.unwrap();
        stream
    }

    async fn answer_to(&self, request: &str) -> String {
        let mut stream = self.send(request).await;
        let mut answer = String::new();
        tokio::time::timeout(PATIENCE, stream.read_to_string(&mut answer))
            .await
            .unwrap()
            .unwrap();
        answer
    }

    /// The next request at the site: its head, and the connection.
    async fn at_site(&self) -> (String, BufReader<UnixStream>) {
        let (stream, _) = tokio::time::timeout(PATIENCE, self.site.accept())
            .await
            .unwrap()
            .unwrap();
        let mut stream = BufReader::new(stream);
        let mut head = String::new();
        while !head.ends_with("\r\n\r\n") {
            assert!(stream.read_line(&mut head).await.unwrap() > 0, "{head}");
        }
        (head.to_ascii_lowercase(), stream)
    }

    async fn nothing_reached_the_site(&self) {
        let waited = tokio::time::timeout(Duration::from_millis(50), self.site.accept()).await;
        assert!(waited.is_err());
    }
}

async fn ends(stream: &mut BufReader<UnixStream>) {
    let mut rest = Vec::new();
    tokio::time::timeout(PATIENCE, stream.read_to_end(&mut rest))
        .await
        .expect("the bridge closes its connection to the site")
        .unwrap();
}

#[tokio::test]
async fn a_chat_reaches_the_site_without_any_credential() {
    let setup = Setup::new().await;
    let request = setup.request(
        "POST /v1/messages?beta=true",
        "x-api-key: second\r\ncookie: a=b\r\ncontent-type: application/json\r\n",
        r#"{"model":"m"}"#,
    );
    let site = async {
        let (head, mut stream) = setup.at_site().await;
        stream.write_all(ANSWER.as_bytes()).await.unwrap();
        head
    };
    let (answer, head) = tokio::join!(setup.answer_to(&request), site);
    assert!(
        answer.starts_with("HTTP/1.1 200") && answer.ends_with("ok"),
        "{answer}"
    );
    assert!(head.starts_with("post /v1/messages http/1.1"), "{head}");
    assert!(head.contains("anet-long-conversation: refuse"), "{head}");
    assert!(head.contains("content-type: application/json"), "{head}");
    for kept_back in ["authorization", "x-api-key", "cookie", "second"] {
        assert!(!head.contains(kept_back), "{kept_back} in {head}");
    }
    assert!(!head.contains(setup.bridge.key().reveal()));
    assert_eq!(setup.bridge.chat_requests(), 1);
}

#[tokio::test]
async fn what_is_not_the_agents_is_refused_before_the_site_is_asked() {
    let setup = Setup::new().await;
    let good = setup.chat();
    let key = setup.bridge.key().reveal().to_string();
    let host = format!("host: {}", setup.bridge.address);
    for (request, status) in [
        (good.replace(&key, "wrong"), 401),
        (
            good.replace(&format!("authorization: Bearer {key}\r\n"), ""),
            401,
        ),
        (good.replace("authorization: Bearer", "x-api-key:"), 401),
        (good.replace(&host, "host: evil.example"), 403),
        (
            setup.request("POST /v1/messages", "origin: http://127.0.0.1\r\n", "{}"),
            403,
        ),
        (
            setup.request("POST /v1/messages", "", r#"{"model":"other"}"#),
            404,
        ),
        (
            setup.request("POST /v1/messages", "", r#"{"max_tokens":1}"#),
            400,
        ),
        (setup.request("GET /v1/messages", "", ""), 404),
        (
            setup.request("POST /v1/chat/completions", "", r#"{"model":"m"}"#),
            404,
        ),
        (setup.request("GET /v1/status", "", ""), 404),
        (setup.request("DELETE /v1/models/m", "", ""), 404),
        (setup.request("POST /v1/messages/../status", "", "{}"), 404),
    ] {
        let answer = setup.answer_to(&request).await;
        assert!(
            answer.starts_with(&format!("HTTP/1.1 {status}")),
            "{answer}"
        );
        assert!(!answer.contains(&key), "{answer}");
    }
    let too_large = setup.request("POST /v1/messages", "", "").replace(
        "content-length: 0",
        &format!("content-length: {}", MAX_REQUEST_BYTES + 1),
    );
    assert!(
        setup
            .answer_to(&too_large)
            .await
            .starts_with("HTTP/1.1 413")
    );
    setup.nothing_reached_the_site().await;
}

#[tokio::test]
async fn the_one_model_is_listed_without_asking_the_site() {
    let setup = Setup::new().await;
    let answer = setup
        .answer_to(&setup.request("GET /v1/models?limit=1000", "", ""))
        .await;
    let (_, body) = answer.split_once("\r\n\r\n").unwrap();
    let list: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(list["data"].as_array().unwrap().len(), 1);
    assert_eq!(list["data"][0]["id"], "m");
    setup.nothing_reached_the_site().await;
    assert_eq!(setup.bridge.chat_requests(), 0);
}

#[tokio::test]
async fn requests_have_connections_of_their_own_and_none_waits_for_another() {
    let setup = Setup::new().await;
    let mut agents = Vec::new();
    let mut at_site = Vec::new();
    for _ in 0..3 {
        agents.push(setup.send(&setup.chat()).await);
        at_site.push(setup.at_site().await.1);
    }
    for (mut agent, mut site) in agents.into_iter().zip(at_site).rev() {
        site.write_all(ANSWER.as_bytes()).await.unwrap();
        let mut answer = String::new();
        agent.read_to_string(&mut answer).await.unwrap();
        assert!(answer.ends_with("ok"), "{answer}");
    }
}

#[tokio::test]
async fn an_agent_that_leaves_ends_the_sites_connection() {
    let setup = Setup::new().await;
    let waiting = setup.send(&setup.chat()).await;
    let (_, mut site) = setup.at_site().await;
    drop(waiting);
    ends(&mut site).await;

    let mut reading = setup.send(&setup.chat()).await;
    let (_, mut site) = setup.at_site().await;
    site.write_all(b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\n2\r\nab\r\n")
        .await
        .unwrap();
    let mut some = [0u8; 16];
    assert!(reading.read(&mut some).await.unwrap() > 0);
    drop(reading);
    ends(&mut site).await;
}

#[tokio::test]
async fn a_site_that_is_gone_is_an_error_and_the_port_closes_with_the_bridge() {
    let setup = Setup::new().await;
    let request = setup.chat();
    let Setup {
        _folder: folder,
        site,
        bridge,
    } = setup;
    drop(site);
    let mut stream = TcpStream::connect(bridge.address).await.unwrap();
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).await.unwrap();
    assert!(answer.starts_with("HTTP/1.1 502"), "{answer}");

    let address = bridge.address;
    drop(bridge);
    let closed = async {
        while TcpStream::connect(address).await.is_ok() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::time::timeout(PATIENCE, closed).await.unwrap();
    drop(folder);
}
