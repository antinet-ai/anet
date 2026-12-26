//! The port for apps built for a local model service, and the port for
//! editors where the system names each caller's account (specs/0172,
//! FIM-39, FIM-43).

use crate::common::Running;
use crate::common::scripted_engine::{MODEL, Written};
use crate::site::{Editor, Site, free_port};
use serde_json::json;
use std::net::{Ipv4Addr, SocketAddrV4};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const LOGIN: &str = "login_succeeded";
const SESSION_END: &str = "session_ended";

async fn models_over(port: u16) -> u16 {
    let mut app = Editor::connect(port).await;
    app.send("GET", "/v1/models", &[], None).await.0
}

async fn start(site: &Site, port: u16, answers: Vec<Vec<Written>>) -> Running {
    let address = SocketAddrV4::new(Ipv4Addr::LOCALHOST, port);
    site.start_with(Some(address), answers).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_hundred_connections_write_one_login_and_one_end_a_minute_later() {
    let site = Site::personal();
    let port = free_port();
    let running = start(&site, port, Vec::new()).await;
    let [logins, ends] = [LOGIN, SESSION_END].map(|event| site.count(&running.log, event));
    for _ in 0..100 {
        assert_eq!(models_over(port).await, 200);
    }
    tokio::time::sleep(Duration::from_secs(50)).await;
    assert_eq!(site.count(&running.log, LOGIN), logins + 1);
    assert_eq!(site.count(&running.log, SESSION_END), ends);
    tokio::time::sleep(Duration::from_secs(20)).await;
    assert_eq!(site.count(&running.log, SESSION_END), ends + 1);

    assert_eq!(models_over(port).await, 200);
    assert_eq!(site.count(&running.log, LOGIN), logins + 2);
    running.stop().await;
}

/// A session of its own for each connection used to bound the requests of
/// one app; the shared session must not bound those of all of them together.
#[tokio::test(flavor = "multi_thread")]
async fn apps_do_not_share_the_limit_on_requests_at_once() {
    let site = Site::personal();
    let port = free_port();
    let answers = vec![vec![Written::Waits]; 40];
    let running = start(&site, port, answers).await;
    let (_, settings) = running
        .connect()
        .await
        .request("GET", "/v1/settings", None)
        .await;
    let limit = settings["serve"]["max_requests_per_session"]
        .as_u64()
        .unwrap_or_else(|| panic!("{settings}"));
    let asked = |stream: bool| json!({ "model": MODEL, "stream": stream, "messages": [{ "role": "user", "content": "hi" }] });

    let mut waiting = Vec::new();
    for _ in 0..=limit {
        let mut app = tokio::net::TcpStream::connect((Ipv4Addr::LOCALHOST, port))
            .await
            .unwrap();
        let body = asked(true).to_string();
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        app.write_all(request.as_bytes()).await.unwrap();
        let mut start = [0; 12];
        app.read_exact(&mut start).await.unwrap();
        assert_eq!(&start, b"HTTP/1.1 200", "of {limit} at once");
        waiting.push(app);
    }
    drop(waiting);
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_program_with_a_socket_for_both_versions_of_ip_is_known_by_its_account() {
    use crate::site::{EDITOR, opened};
    use serde_json::Value;
    let site = Site::personal();
    let port = free_port();
    let running = start(&site, port, Vec::new()).await;
    let mut owner = running.connect().await;
    let (editor_port, key) = opened(&mut owner, json!({ "port": free_port() })).await;
    let bearer = format!("Authorization: Bearer {}\r\n", key.unwrap());
    for (port, credential) in [(port, ""), (editor_port, bearer.as_str())] {
        let answer = tokio::task::spawn_blocking({
            let credential = credential.to_string();
            move || models_over_ipv6_socket(port, &credential)
        })
        .await
        .unwrap();
        assert!(answer.starts_with("HTTP/1.1 200"), "{port}: {answer}");
    }
    owner.request("DELETE", EDITOR, None).await;
    let (_, status): (u16, Value) = owner.request("GET", "/v1/status", None).await;
    assert_eq!(status["editor"], Value::Null);
    running.stop().await;
}

#[cfg(target_os = "linux")]
fn models_over_ipv6_socket(port: u16, credential: &str) -> String {
    use std::io::{Read, Write};
    let mapped = Ipv4Addr::LOCALHOST.to_ipv6_mapped();
    let mut stream = std::net::TcpStream::connect((mapped, port)).unwrap();
    assert!(stream.local_addr().unwrap().is_ipv6());
    let request = format!(
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{credential}Connection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    answer
}

/// An IPv6 socket of this system reaches an IPv4 address only once it is told
/// to serve both versions, which the standard library has no call for.
#[cfg(windows)]
fn models_over_ipv6_socket(port: u16, credential: &str) -> String {
    const CLIENT: &str = "
        $ErrorActionPreference = 'Stop'
        $socket = [Net.Sockets.Socket]::new('InterNetworkV6', 'Stream', 'Tcp')
        $socket.DualMode = $true
        $socket.Connect([Net.IPAddress]::Parse('::ffff:127.0.0.1'), [int]$env:PORT)
        if ($socket.LocalEndPoint.AddressFamily -ne 'InterNetworkV6') { throw 'not an IPv6 socket' }
        $sent = $socket.Send([Text.Encoding]::ASCII.GetBytes($env:REQUEST))
        [IO.StreamReader]::new([Net.Sockets.NetworkStream]::new($socket)).ReadToEnd()";
    let request = format!(
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{credential}Connection: close\r\n\r\n"
    );
    let output = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", CLIENT])
        .env("PORT", port.to_string())
        .env("REQUEST", request)
        .output()
        .unwrap();
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{errors}");
    String::from_utf8(output.stdout).unwrap()
}
