//! A stand-in for the service: it answers the routes the screen uses from
//! fixed figures and keeps what it was asked.

use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const GIB: u64 = 1 << 30;

/// What the stand-in answers.
#[derive(Clone)]
pub struct Behaviour {
    /// What `POST /v1/models/fit` says of any model.
    pub fits: bool,
    /// The status's `caller_may`; `None` leaves the field out, as a service
    /// of an older release does.
    pub caller_may: Option<Vec<&'static str>>,
    /// Each listed model's `may_chat`.
    pub may_chat: bool,
    pub sign_in_is_refused: bool,
    /// After this many requests every further one is answered that the
    /// session has ended.
    pub session_ends_after: Option<usize>,
    /// The service's reason for refusing every load.
    pub load_is_refused_with: Option<&'static str>,
    /// How long a sign-in takes to be answered.
    pub sign_in_takes: Duration,
    /// A load that takes this long and is then answered that the session
    /// has ended, as a session does that ends while its model loads.
    pub load_outlives_the_session_by: Option<Duration>,
    /// The status's `session_idle_seconds`.
    pub session_idle_seconds: u64,
}

impl Behaviour {
    /// A caller who may do everything, on a service that refuses nothing.
    pub fn of_an_owner(fits: bool) -> Self {
        Self {
            fits,
            caller_may: Some(vec![
                "LoadModel",
                "UnloadModel",
                "ImportBundle",
                "ManageConnections",
            ]),
            may_chat: true,
            sign_in_is_refused: false,
            session_ends_after: None,
            load_is_refused_with: None,
            sign_in_takes: Duration::ZERO,
            load_outlives_the_session_by: None,
            session_idle_seconds: 900,
        }
    }
}

/// A service that answers from fixed figures and remembers every request.
pub struct StandInService {
    pub socket: PathBuf,
    asked: Arc<Mutex<Vec<String>>>,
    connections: Arc<Mutex<usize>>,
    _folder: tempfile::TempDir,
}

impl StandInService {
    /// `fits` is what `POST /v1/models/fit` says of any model.
    pub fn start(fits: bool) -> Self {
        Self::start_with(Behaviour::of_an_owner(fits))
    }

    pub fn start_with(behaviour: Behaviour) -> Self {
        let folder = tempfile::Builder::new()
            .prefix("anet-s")
            .tempdir_in("/tmp")
            .unwrap();
        let socket = folder.path().join("s");
        let listener = UnixListener::bind(&socket).unwrap();
        let asked = Arc::new(Mutex::new(Vec::new()));
        let connections = Arc::new(Mutex::new(0));
        let (heard, opened) = (Arc::clone(&asked), Arc::clone(&connections));
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { return };
                *opened.lock().unwrap() += 1;
                let (heard, behaviour) = (Arc::clone(&heard), behaviour.clone());
                std::thread::spawn(move || serve(stream, &heard, &behaviour));
            }
        });
        Self {
            socket,
            asked,
            connections,
            _folder: folder,
        }
    }

    /// How many connections were opened to the service.
    pub fn connections(&self) -> usize {
        *self.connections.lock().unwrap()
    }

    pub fn requests(&self) -> Vec<String> {
        self.asked.lock().unwrap().clone()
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

fn refusal(kind: &str, message: &str) -> serde_json::Value {
    serde_json::json!({ "error": { "message": message, "type": kind } })
}

/// The status line and the body of the answer to one request.
fn answer_of(
    request: &str,
    body: &[u8],
    requests_so_far: usize,
    behaviour: &Behaviour,
) -> (&'static str, String) {
    if request == "POST /v1/login" {
        std::thread::sleep(behaviour.sign_in_takes);
        return if behaviour.sign_in_is_refused {
            (
                "401 Unauthorized",
                refusal("invalid_credentials", "the name or the password is wrong").to_string(),
            )
        } else {
            (
                "200 OK",
                serde_json::json!({ "token": "a-token" }).to_string(),
            )
        };
    }
    if behaviour
        .session_ends_after
        .is_some_and(|kept| requests_so_far > kept)
    {
        return (
            "401 Unauthorized",
            refusal("session_ended", "the session has ended").to_string(),
        );
    }
    let mut status = "200 OK";
    let answer = match request {
        "GET /v1/status" => {
            let mut answer = serde_json::json!({
                "uptime_seconds": 5, "budget_bytes": 24 * GIB, "reserved_bytes": 3 * GIB,
                "threads": 4, "waiting": 0, "allow_pull": true,
                "session_idle_seconds": behaviour.session_idle_seconds,
                "store_free_bytes": 212_000_000_000u64,
                "apps": { "address": "http://127.0.0.1:11434", "open": true },
                "loaded": [{ "name": "qwen3-4b", "in_flight": 0, "idle_seconds": 240,
                             "pinned": false, "reserved_bytes": 3 * GIB, "answer_tokens": 0 }],
            });
            if let Some(caller_may) = &behaviour.caller_may {
                answer["caller_may"] = serde_json::json!(caller_may);
            }
            answer
        }
        "GET /v1/models" => {
            let mut models = [
                model("qwen3-4b", "explanation", true),
                model("reranker", "reranking", false),
            ];
            for model in &mut models {
                model["may_chat"] = serde_json::json!(behaviour.may_chat);
            }
            serde_json::json!({ "object": "list", "data": models })
        }
        "POST /v1/models/fit" => serde_json::json!({ "model": {
            "fits": behaviour.fits,
            "reason": if behaviour.fits {
                serde_json::Value::Null
            } else {
                "it needs more than is free".into()
            },
        }, "companion": null }),
        "POST /v1/logout" => serde_json::json!({}),
        "POST /v1/models/load" if behaviour.load_outlives_the_session_by.is_some() => {
            std::thread::sleep(behaviour.load_outlives_the_session_by.unwrap_or_default());
            status = "401 Unauthorized";
            refusal("session_ended", "the session has ended")
        }
        "POST /v1/models/load" => match behaviour.load_is_refused_with {
            Some(reason) => {
                status = "403 Forbidden";
                refusal("refused", reason)
            }
            None => {
                let asked: serde_json::Value = serde_json::from_slice(body).unwrap();
                model(asked["model"].as_str().unwrap(), "reranking", true)
            }
        },
        _ => {
            status = "404 Not Found";
            refusal("not_found", "the stand-in has no such route")
        }
    };
    (status, answer.to_string())
}

/// A body sent in chunks: each with its size in hexadecimal on a line of its
/// own, ended by a chunk of no bytes.
fn chunked_body(reader: &mut BufReader<UnixStream>) -> Option<Vec<u8>> {
    let mut body = Vec::new();
    loop {
        let mut size = String::new();
        if reader.read_line(&mut size).ok()? == 0 {
            return None;
        }
        let size = usize::from_str_radix(size.trim(), 16).ok()?;
        let mut chunk = vec![0; size + 2];
        reader.read_exact(&mut chunk).ok()?;
        if size == 0 {
            return Some(body);
        }
        body.extend_from_slice(&chunk[..size]);
    }
}

/// One connection: requests are answered one after the other until the
/// caller closes it. A chat is answered as a stream and ends the connection.
fn serve(stream: UnixStream, heard: &Mutex<Vec<String>>, behaviour: &Behaviour) {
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
        let mut is_chunked = false;
        loop {
            let mut header = String::new();
            if reader.read_line(&mut header).unwrap_or(0) == 0 {
                return;
            }
            if header == "\r\n" {
                break;
            }
            let header = header.to_ascii_lowercase();
            if let Some(length) = header.strip_prefix("content-length:") {
                body_bytes = length.trim().parse().unwrap();
            }
            if header.starts_with("transfer-encoding:") && header.contains("chunked") {
                is_chunked = true;
            }
        }
        let body = if is_chunked {
            match chunked_body(&mut reader) {
                Some(body) => body,
                None => return,
            }
        } else {
            let mut body = vec![0; body_bytes];
            if reader.read_exact(&mut body).is_err() {
                return;
            }
            body
        };
        let requests_so_far = {
            let mut heard = heard.lock().unwrap();
            heard.push(request.clone());
            heard
                .iter()
                .filter(|asked| asked.as_str() != "POST /v1/login")
                .count()
        };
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
        let (status, answer) = answer_of(&request, &body, requests_so_far, behaviour);
        let response = format!(
            "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{answer}",
            answer.len()
        );
        if stream.write_all(response.as_bytes()).is_err() {
            return;
        }
    }
}
