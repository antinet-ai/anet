//! A stand-in for the service: it answers the routes the screen uses from
//! fixed figures and keeps what it was asked.

use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

const GIB: u64 = 1 << 30;

/// A service that answers from fixed figures and remembers every request.
pub struct StandInService {
    pub socket: PathBuf,
    asked: Arc<Mutex<Vec<String>>>,
    _folder: tempfile::TempDir,
}

impl StandInService {
    /// `fits` is what `POST /v1/models/fit` says of any model.
    pub fn start(fits: bool) -> Self {
        let folder = tempfile::Builder::new()
            .prefix("anet-s")
            .tempdir_in("/tmp")
            .unwrap();
        let socket = folder.path().join("s");
        let listener = UnixListener::bind(&socket).unwrap();
        let asked = Arc::new(Mutex::new(Vec::new()));
        let heard = Arc::clone(&asked);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { return };
                let heard = Arc::clone(&heard);
                std::thread::spawn(move || serve(stream, &heard, fits));
            }
        });
        Self {
            socket,
            asked,
            _folder: folder,
        }
    }

    pub fn count(&self, request: &str) -> usize {
        self.asked
            .lock()
            .unwrap()
            .iter()
            .filter(|asked| asked.as_str() == request)
            .count()
    }
}

fn model(name: &str, role: &str, loaded: bool) -> serde_json::Value {
    serde_json::json!({
        "id": name, "object": "model", "created": 0, "owned_by": "site", "role": role,
        "digest": "0".repeat(64), "files": [], "version": 1, "bytes": 2_500_000_000u64,
        "estimated_bytes": 3 * GIB, "media": [], "loaded": loaded,
        "context_follows_the_machine": false,
    })
}

fn answer_of(request: &str, fits: bool) -> String {
    let answer = match request {
        "GET /v1/status" => serde_json::json!({
            "uptime_seconds": 5, "budget_bytes": 24 * GIB, "reserved_bytes": 3 * GIB,
            "threads": 4, "waiting": 0, "allow_pull": true, "store_free_bytes": 212_000_000_000u64,
            "apps": { "address": "http://127.0.0.1:11434", "open": true },
            "loaded": [{ "name": "qwen3-4b", "in_flight": 0, "idle_seconds": 240,
                         "pinned": false, "reserved_bytes": 3 * GIB, "answer_tokens": 0 }],
        }),
        "GET /v1/models" => serde_json::json!({ "object": "list", "data": [
            model("qwen3-4b", "explanation", true),
            model("reranker", "reranking", false),
        ]}),
        "POST /v1/models/fit" => serde_json::json!({ "model": {
            "fits": fits,
            "reason": if fits { serde_json::Value::Null } else { "it needs more than is free".into() },
        }, "companion": null }),
        _ => serde_json::json!({ "error": { "message": "the stand-in has no such route" } }),
    };
    answer.to_string()
}

/// One connection: requests are answered one after the other until the
/// caller closes it. A chat is answered as a stream and ends the connection.
fn serve(stream: UnixStream, heard: &Mutex<Vec<String>>, fits: bool) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut stream = stream;
    loop {
        let mut request_line = String::new();
        if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
            return;
        }
        let mut words = request_line.split_whitespace();
        let request = format!(
            "{} {}",
            words.next().unwrap_or(""),
            words.next().unwrap_or("")
        );
        let mut body_bytes = 0usize;
        loop {
            let mut header = String::new();
            if reader.read_line(&mut header).unwrap_or(0) == 0 {
                return;
            }
            if header == "\r\n" {
                break;
            }
            if let Some(length) = header.to_ascii_lowercase().strip_prefix("content-length:") {
                body_bytes = length.trim().parse().unwrap();
            }
        }
        let mut body = vec![0; body_bytes];
        if reader.read_exact(&mut body).is_err() {
            return;
        }
        heard.lock().unwrap().push(request.clone());
        if request == "POST /v1/chat/completions" {
            let chunk = |content: &str| {
                format!(
                    "data: {}\n\n",
                    serde_json::json!({ "id": "c", "model": "qwen3-4b", "choices": [
                        { "index": 0, "delta": { "content": content }, "finish_reason": null }
                    ]})
                )
            };
            let events = format!(
                "{}{}data: [DONE]\n\n",
                chunk("Two things:\n\n1. **Answering"),
                chunk(" questions**: yes\n")
            );
            let head =
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n";
            let _ = stream.write_all(format!("{head}{events}").as_bytes());
            return;
        }
        let answer = answer_of(&request, fits);
        let status = if answer.contains("no such route") {
            "404 Not Found"
        } else {
            "200 OK"
        };
        let response = format!(
            "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{answer}",
            answer.len()
        );
        if stream.write_all(response.as_bytes()).is_err() {
            return;
        }
    }
}
