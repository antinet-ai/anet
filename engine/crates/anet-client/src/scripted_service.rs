//! A stand-in for the service on a Unix socket, for the tests of what the
//! client does when an answer goes wrong: it takes one connection and
//! answers each request with the next of the bytes it was given.

use std::io::{Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::thread::JoinHandle;

pub(crate) struct ScriptedService {
    pub socket: PathBuf,
    /// The head of every request it read, once it has answered them all.
    served: JoinHandle<Vec<String>>,
    _directory: tempfile::TempDir,
}

impl ScriptedService {
    /// Listens and, on a thread, answers one request with each of
    /// `answers`, then closes the connection.
    pub fn start(answers: Vec<Vec<u8>>) -> Self {
        let directory = tempfile::tempdir().expect("a directory for the socket");
        let socket = directory.path().join("service.sock");
        let listener = UnixListener::bind(&socket).expect("the socket binds");
        let served = std::thread::spawn(move || {
            let (mut connection, _) = listener.accept().expect("the client connects");
            let mut request_heads = Vec::new();
            for answer in answers {
                request_heads.push(read_request(&mut connection));
                connection.write_all(&answer).expect("the answer is sent");
            }
            request_heads
        });
        Self {
            socket,
            served,
            _directory: directory,
        }
    }

    pub fn request_heads(self) -> Vec<String> {
        self.served.join().expect("the service thread ends")
    }
}

/// Reads one request, its body included, and returns its head.
fn read_request(connection: &mut UnixStream) -> String {
    let mut received = Vec::new();
    let mut byte = [0_u8; 1];
    while !received.ends_with(b"\r\n\r\n") {
        connection
            .read_exact(&mut byte)
            .expect("the request head arrives");
        received.push(byte[0]);
    }
    let head = String::from_utf8(received).expect("a request head is text");
    let body_bytes = head
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().expect("a length"))
        })
        .unwrap_or(0);
    let mut body = vec![0_u8; body_bytes];
    connection
        .read_exact(&mut body)
        .expect("the request body arrives");
    head
}

/// A whole answer with a body of known length.
pub(crate) fn answer(status: &str, content_type: &str, body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

/// The start of a chunked answer that never ends: the service closes the
/// connection after `body`, as a service that stopped mid-answer does.
pub(crate) fn answer_cut_after(body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n{:x}\r\n{body}\r\n",
        body.len()
    )
    .into_bytes()
}
