//! The vision worker behind the service (specs/0031). Every test needs a
//! cgroup directory delegated to the test's account with the memory and cpu
//! controllers enabled for its children, named by `ANET_TEST_VISION_CGROUP`,
//! because the service refuses a vision worker it cannot cap (VW-1). The
//! worker is this test binary run again through a script as
//! `stub_vision_worker`, speaking the real protocol; the last test runs the
//! real `anet-vision` installed at `ANET_TEST_VISION_INSTALL`.
#![cfg(target_os = "linux")]

use anet_serve::vision::VisionConfig;
use anet_serve::vision::protocol::{
    MediaDirectory, VisionServiceMessage, VisionWorkerMessage, WireAnswerRange, WireFailure,
    WireLiveEnd, WireModelRefusal, WireRange, read_message, write_message,
};
use anet_serve::worker::protocol::{ProtocolError, WireIdentity};
use anet_serve::{ServeConfig, ServeError, Service};
use anet_test_support::{AccessFixture, PERSON_PASSWORD, private_directory};
use anet_trust::access::Binding;
use anet_trust::{
    BundleKind, SecurityLog, SecurityLogConfig, SignerKeyPair, SiteKey, TrustAnchor, security_log,
};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use std::io::Write;
use std::num::NonZeroU32;
use std::os::fd::AsFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const NEEDS_CGROUP: &str = "needs ANET_TEST_VISION_CGROUP";
const STUB_MODE: &str = "ANET_VISION_STUB_MODE";
const BODY_MARKER: &str = "BODY-MARKER-4f1a9c";
const UPLOAD_MARKER: &str = "UPLOAD-MARKER-8b22e0";
const ANSWER_MARKER: &str = "ANSWER-MARKER-5d1e73";
const EVENT_MARKER: &str = "EVENT-MARKER-77aa02";

fn site_key() -> SiteKey {
    SiteKey::from_bytes([9u8; 32])
}

// ---------------------------------------------------------------- the stub worker

/// The worker side of the protocol, run when the script below starts this
/// binary with `STUB_MODE` set; otherwise a test that does nothing.
#[test]
fn stub_vision_worker() {
    let Ok(mode) = std::env::var(STUB_MODE) else {
        return;
    };
    let inherited = std::io::stdin().as_fd().try_clone_to_owned().unwrap();
    let stream = UnixStream::from(inherited);
    let writer = Arc::new(Mutex::new(stream.try_clone().unwrap()));
    let mut reader = DescriptorReader {
        stream,
        descriptors: Vec::new(),
    };
    let hello = read_message::<VisionServiceMessage>(&mut reader).unwrap();
    let VisionServiceMessage::Hello {
        piece_bytes,
        egress,
        discovery_interface,
        listeners,
        openvino_device,
        secret_key,
        media_key,
        retention_days,
        ..
    } = hello.message
    else {
        panic!("the first message is not a hello");
    };
    let hello_seen = serde_json::json!({
        "egress": egress,
        "discovery_interface": discovery_interface,
        "listeners": listeners,
        "openvino_device": openvino_device,
        "secret_key_hex_bytes": secret_key.len(),
        "media_key_differs": media_key.len() == 64 && media_key != secret_key,
        "retention_days": retention_days,
    });
    let mut streams = StubStreams {
        piece_bytes,
        open: std::collections::HashMap::new(),
        live: std::collections::HashMap::new(),
        cancelled: Vec::new(),
    };
    let me = anet_host::ProcessIdentity::current().unwrap();
    let send = |request: u64, message: &VisionWorkerMessage, part: Option<Vec<u8>>| {
        write_message(&mut *writer.lock().unwrap(), request, message, part).unwrap();
    };
    send(
        0,
        &VisionWorkerMessage::Started {
            version: 1,
            worker: WireIdentity {
                process_id: me.process_id(),
                creation_stamp: me.creation_stamp(),
            },
            chip: if mode == "wrong-chip" {
                "rk3576"
            } else {
                "rv1126b"
            }
            .to_string(),
        },
        None,
    );
    if mode == "exit-after-hello" {
        std::process::exit(0);
    }
    let handed = receive_models(&mut reader);
    if mode == "refuse-models" && !handed.is_empty() {
        let digest = handed[0]["digest"].as_str().unwrap().to_string();
        send(
            0,
            &VisionWorkerMessage::ModelsRefused {
                refusals: vec![WireModelRefusal {
                    digest,
                    reason: "refused by the stub".to_string(),
                }],
            },
            None,
        );
        std::thread::sleep(Duration::from_secs(600));
        std::process::exit(0);
    }
    send(0, &VisionWorkerMessage::ModelsAccepted {}, None);
    if mode == "never-ready" {
        std::thread::sleep(Duration::from_secs(600));
        std::process::exit(0);
    }
    send(0, &VisionWorkerMessage::Ready {}, None);
    if mode == "unknown-answer" {
        send(
            9999,
            &VisionWorkerMessage::Answer { status: 200 },
            Some(b"{}".to_vec()),
        );
    }
    let mut seen = 0u64;
    loop {
        let received = match read_message::<VisionServiceMessage>(&mut reader) {
            Ok(received) => received,
            Err(ProtocolError::Closed) => std::process::exit(0),
            Err(error) => panic!("the stub could not read: {error}"),
        };
        if !matches!(
            received.message,
            VisionServiceMessage::Credit { .. } | VisionServiceMessage::Cancel {}
        ) {
            seen += 1;
        }
        let request = received.request;
        match received.message {
            VisionServiceMessage::Shutdown {} => std::process::exit(0),
            VisionServiceMessage::Media {
                directory,
                path,
                range,
            } => {
                if path.ends_with("missing.jpg") || directory == MediaDirectory::Web {
                    send(
                        request,
                        &VisionWorkerMessage::Answer { status: 404 },
                        Some(b"{}".to_vec()),
                    );
                } else {
                    let content = match path
                        .strip_prefix("big-")
                        .and_then(|rest| rest.strip_suffix(".bin"))
                    {
                        Some(bytes) => StubContent::Pattern(bytes.parse().unwrap()),
                        None => StubContent::Bytes(
                            format!("media:{}/{path}", directory.name()).into_bytes(),
                        ),
                    };
                    streams.start(&send, request, &path, content, range);
                }
            }
            VisionServiceMessage::Credit { pieces } => {
                if let Some(stream) = streams.open.get_mut(&request) {
                    stream.credit += u64::from(pieces);
                }
                if let Some(live) = streams.live.get_mut(&request) {
                    live.credit += u64::from(pieces);
                }
                streams.pump(&send, request);
                streams.pump_live(&send, request);
            }
            VisionServiceMessage::Cancel {} => {
                streams.cancelled.push(request);
                if streams.open.remove(&request).is_some() {
                    send(
                        request,
                        &VisionWorkerMessage::AnswerEnd { sha256: None },
                        None,
                    );
                }
                if streams.live.remove(&request).is_some() {
                    send(
                        request,
                        &VisionWorkerMessage::LiveEnd {
                            reason: WireLiveEnd::Cancelled,
                        },
                        None,
                    );
                }
            }
            VisionServiceMessage::Live { channel, algorithm } => {
                streams.start_live(&send, request, &channel, &algorithm);
            }
            VisionServiceMessage::Request {
                ref route,
                ref method,
                ref caller,
                ref body_type,
                ref content_type,
                ref upload,
            } => {
                if mode == "bad-frame" {
                    writer.lock().unwrap().write_all(&[0xff; 16]).unwrap();
                    std::thread::sleep(Duration::from_secs(5));
                    std::process::exit(0);
                }
                let body = received.part.clone().unwrap_or_default();
                match route.as_str() {
                    "/gtw/vision/system/debugquit" => std::process::exit(3),
                    "/gtw/vision/system/threaddebuginfo" => {
                        let late = Arc::clone(&writer);
                        std::thread::spawn(move || {
                            std::thread::sleep(Duration::from_secs(4));
                            write_message(
                                &mut *late.lock().unwrap(),
                                request,
                                &VisionWorkerMessage::Answer { status: 200 },
                                Some(b"{\"late\":true}".to_vec()),
                            )
                            .unwrap();
                        });
                    }
                    "/gtw/vision/system/querydebugmode" => send(
                        request,
                        &VisionWorkerMessage::Failed {
                            reason: WireFailure::Busy,
                        },
                        None,
                    ),
                    "/gtw/vision/algorithm/layout/export" => streams.start(
                        &send,
                        request,
                        "lay\"out\r\n.tar.gz",
                        StubContent::Bytes(b"file-bytes".to_vec()),
                        None,
                    ),
                    _ => {
                        if route == "/gtw/vision/event/page" {
                            let asked: serde_json::Value =
                                serde_json::from_slice(&body).unwrap_or_default();
                            if let Some(digest) = asked["alarm_digest"].as_str() {
                                let alarm = serde_json::json!({
                                    "messageId": "m-1",
                                    "videoChannelId": "cam-1",
                                    "algorithmCode": "15",
                                    "category": "helmet",
                                    "targets": [{"label": "no-helmet", "confidence": 0.9}],
                                    "decision": {
                                        "models": [{"code": "7982161", "digest": digest, "version": asked["alarm_version"]}],
                                        "confidence": 0.9,
                                        "threshold": 0.5
                                    }
                                });
                                send(
                                    0,
                                    &VisionWorkerMessage::Event {},
                                    Some(alarm.to_string().into_bytes()),
                                );
                            }
                            if let Some(kind) = asked["egress"].as_str() {
                                send(
                                    0,
                                    &VisionWorkerMessage::Egress {
                                        kind: kind.to_string(),
                                        host: "192.0.2.7".to_string(),
                                        uses: 3,
                                    },
                                    None,
                                );
                            }
                            for index in 0..asked["push"].as_u64().unwrap_or(0) {
                                let event = format!(
                                    "{{\n \"index\": {index},\n \"text\": \"a\\nb\",\n \"marker\": \"{EVENT_MARKER}\"\n}}"
                                );
                                send(0, &VisionWorkerMessage::Event {}, Some(event.into_bytes()));
                            }
                        }
                        let status = std::fs::read_to_string("/proc/self/status").unwrap();
                        let no_new_privileges = status
                            .lines()
                            .find_map(|line| line.strip_prefix("NoNewPrivs:"))
                            .map(|value| value.trim().to_string());
                        let echo = serde_json::json!({
                            "marker": ANSWER_MARKER,
                            "route": route,
                            "method": method,
                            "caller": caller,
                            "body_type": body_type,
                            "content_type": content_type,
                            "upload": upload,
                            "body_bytes": body.len(),
                            "seen": seen,
                            "environment": std::env::vars().collect::<std::collections::BTreeMap<_, _>>(),
                            "directory": std::env::current_dir().unwrap(),
                            "user": unsafe { libc::getuid() },
                            "no_new_privileges": no_new_privileges,
                            "cgroup": std::fs::read_to_string("/proc/self/cgroup").unwrap(),
                            "models": handed,
                            "cancelled": streams.cancelled,
                            "hello": hello_seen,
                        });
                        send(
                            request,
                            &VisionWorkerMessage::Answer { status: 200 },
                            Some(serde_json::to_vec(&echo).unwrap()),
                        );
                    }
                }
            }
            VisionServiceMessage::Hello { .. } => panic!("a second hello"),
            other => panic!("a handover message after the handover: {other:?}"),
        }
    }
}

/// A stub file's bytes: given, or `(position % 251)` for a size named in
/// the path (`big-<bytes>.bin`).
enum StubContent {
    Bytes(Vec<u8>),
    Pattern(u64),
}

impl StubContent {
    fn total(&self) -> u64 {
        match self {
            StubContent::Bytes(bytes) => bytes.len() as u64,
            StubContent::Pattern(total) => *total,
        }
    }

    fn slice(&self, at: u64, length: u64) -> Vec<u8> {
        match self {
            StubContent::Bytes(bytes) => bytes[at as usize..(at + length) as usize].to_vec(),
            StubContent::Pattern(_) => (at..at + length)
                .map(|position| (position % 251) as u8)
                .collect(),
        }
    }
}

struct StubStream {
    name: String,
    content: StubContent,
    offset: u64,
    length: u64,
    sent: u64,
    credit: u64,
    hasher: aws_lc_rs::digest::Context,
}

/// File answers as the worker streams them (specs/0038). A file's name
/// picks a misbehaviour: `stall.bin` never sends, `eager.bin` sends before
/// credit, `bad-digest.bin` ends with another digest, `short.bin` declares
/// a byte more than it sends.
struct StubStreams {
    piece_bytes: u64,
    open: std::collections::HashMap<u64, StubStream>,
    live: std::collections::HashMap<u64, StubLive>,
    cancelled: Vec<u64>,
}

/// A live view as the worker streams it (specs/0043): an FLV header, then
/// numbered tags while credit lasts. The camera's name picks the answer:
/// `missing` is 404, `busy` is the encoder cap, `eager` sends without
/// credit, `ending` stops after three tags.
struct StubLive {
    channel: String,
    sent: u64,
    credit: u64,
}

/// The first bytes of every stub live stream, then the tags.
const STUB_LIVE_HEADER: &[u8] = b"FLV\x01\x01";

fn stub_live_piece(index: u64, algorithm: &str) -> Vec<u8> {
    if index == 0 {
        return STUB_LIVE_HEADER.to_vec();
    }
    format!("tag-{algorithm}-{index};").into_bytes()
}

type StubSend<'a> = dyn Fn(u64, &VisionWorkerMessage, Option<Vec<u8>>) + 'a;

impl StubStreams {
    fn start(
        &mut self,
        send: &StubSend<'_>,
        request: u64,
        name: &str,
        content: StubContent,
        range: Option<WireRange>,
    ) {
        let total = content.total();
        let (offset, length) = match range {
            _ if total == 0 => (0, 0),
            None => (0, total),
            Some(WireRange::Suffix { length: 0 }) => (total, 0),
            Some(WireRange::Suffix { length }) => (total - length.min(total), length.min(total)),
            Some(WireRange::Bytes { first, .. }) if first >= total => (total, 0),
            Some(WireRange::Bytes { first, last }) => {
                (first, last.unwrap_or(total - 1).min(total - 1) - first + 1)
            }
        };
        let answer_range = range
            .filter(|_| total > 0)
            .map(|_| WireAnswerRange { offset, total });
        let declared = length + u64::from(name == "short.bin");
        send(
            request,
            &VisionWorkerMessage::AnswerStart {
                name: name.to_string(),
                size: declared,
                range: answer_range,
            },
            None,
        );
        self.open.insert(
            request,
            StubStream {
                name: name.to_string(),
                content,
                offset,
                length,
                sent: 0,
                credit: u64::from(name == "eager.bin"),
                hasher: aws_lc_rs::digest::Context::new(&aws_lc_rs::digest::SHA256),
            },
        );
        self.pump(send, request);
    }

    fn start_live(&mut self, send: &StubSend<'_>, request: u64, channel: &str, algorithm: &str) {
        match channel {
            "missing" => {
                send(
                    request,
                    &VisionWorkerMessage::Answer { status: 404 },
                    Some(b"{}".to_vec()),
                );
                return;
            }
            "busy" => {
                send(
                    request,
                    &VisionWorkerMessage::Failed {
                        reason: WireFailure::Busy,
                    },
                    None,
                );
                return;
            }
            _ => {}
        }
        send(request, &VisionWorkerMessage::LiveStart {}, None);
        if channel == "eager" {
            send(
                request,
                &VisionWorkerMessage::LivePiece {},
                Some(stub_live_piece(0, algorithm)),
            );
            return;
        }
        self.live.insert(
            request,
            StubLive {
                channel: format!("{channel}/{algorithm}"),
                sent: 0,
                credit: 0,
            },
        );
    }

    fn pump_live(&mut self, send: &StubSend<'_>, request: u64) {
        let Some(live) = self.live.get_mut(&request) else {
            return;
        };
        let algorithm = live
            .channel
            .split('/')
            .nth(1)
            .unwrap_or_default()
            .to_string();
        while live.credit > 0 {
            send(
                request,
                &VisionWorkerMessage::LivePiece {},
                Some(stub_live_piece(live.sent, &algorithm)),
            );
            live.sent += 1;
            live.credit -= 1;
            if live.channel.starts_with("ending/") && live.sent == 4 {
                self.live.remove(&request);
                send(
                    request,
                    &VisionWorkerMessage::LiveEnd {
                        reason: WireLiveEnd::Stopped,
                    },
                    None,
                );
                return;
            }
        }
    }

    fn pump(&mut self, send: &StubSend<'_>, request: u64) {
        let Some(stream) = self.open.get_mut(&request) else {
            return;
        };
        if stream.name == "stall.bin" {
            return;
        }
        while stream.credit > 0 && stream.sent < stream.length {
            let size = self.piece_bytes.min(stream.length - stream.sent);
            let piece = stream.content.slice(stream.offset + stream.sent, size);
            stream.hasher.update(&piece);
            send(request, &VisionWorkerMessage::AnswerPiece {}, Some(piece));
            stream.sent += size;
            stream.credit -= 1;
        }
        if stream.sent < stream.length {
            return;
        }
        let stream = self.open.remove(&request).unwrap();
        let digest = if stream.name == "bad-digest.bin" {
            "00".repeat(32)
        } else {
            stream
                .hasher
                .finish()
                .as_ref()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect()
        };
        send(
            request,
            &VisionWorkerMessage::AnswerEnd {
                sha256: Some(digest),
            },
            None,
        );
    }
}

/// The stub's reader, which takes the descriptors that arrive with the
/// bytes as the real worker does.
struct DescriptorReader {
    stream: UnixStream,
    descriptors: Vec<std::os::fd::OwnedFd>,
}

impl std::io::Read for DescriptorReader {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        use std::os::fd::{AsRawFd, FromRawFd};
        #[repr(C, align(8))]
        struct Control([u8; 64]);
        let mut control = Control([0; 64]);
        let mut data = libc::iovec {
            iov_base: buffer.as_mut_ptr().cast(),
            iov_len: buffer.len(),
        };
        let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
        message.msg_iov = &mut data;
        message.msg_iovlen = 1;
        message.msg_control = control.0.as_mut_ptr().cast();
        message.msg_controllen = control.0.len();
        let received = unsafe {
            libc::recvmsg(
                self.stream.as_raw_fd(),
                &mut message,
                libc::MSG_CMSG_CLOEXEC,
            )
        };
        if received < 0 {
            return Err(std::io::Error::last_os_error());
        }
        let mut header = unsafe { libc::CMSG_FIRSTHDR(&message) };
        while !header.is_null() {
            let (level, kind, length) = unsafe {
                (
                    (*header).cmsg_level,
                    (*header).cmsg_type,
                    (*header).cmsg_len,
                )
            };
            if level == libc::SOL_SOCKET && kind == libc::SCM_RIGHTS {
                let payload = unsafe { libc::CMSG_DATA(header) };
                let count = (length - (payload as usize - header as usize)) / 4;
                for index in 0..count {
                    let descriptor = unsafe {
                        std::ptr::read_unaligned(payload.add(index * 4).cast::<libc::c_int>())
                    };
                    self.descriptors
                        .push(unsafe { std::os::fd::OwnedFd::from_raw_fd(descriptor) });
                }
            }
            header = unsafe { libc::CMSG_NXTHDR(&message, header) };
        }
        Ok(received as usize)
    }
}

/// The handover as the stub saw it: each model's announcement and, per
/// file, its size, whether every seal is set and a digest of its bytes.
fn receive_models(reader: &mut DescriptorReader) -> Vec<serde_json::Value> {
    use std::os::fd::AsRawFd;
    let mut models: Vec<serde_json::Value> = Vec::new();
    loop {
        let received = read_message::<VisionServiceMessage>(reader).unwrap();
        let descriptors = std::mem::take(&mut reader.descriptors);
        match received.message {
            VisionServiceMessage::Model {
                role,
                digest,
                version,
                signer,
            } => {
                assert!(descriptors.is_empty());
                models.push(serde_json::json!({
                    "role": role, "digest": digest, "version": version,
                    "signer": signer, "files": [],
                }));
            }
            VisionServiceMessage::ModelFile { name, bytes } => {
                assert_eq!(descriptors.len(), 1, "one descriptor per model file");
                let descriptor = descriptors[0].as_raw_fd();
                let seals = unsafe { libc::fcntl(descriptor, libc::F_GET_SEALS) };
                let all = libc::F_SEAL_SEAL
                    | libc::F_SEAL_SHRINK
                    | libc::F_SEAL_GROW
                    | libc::F_SEAL_WRITE;
                let contents = std::fs::read(format!("/proc/self/fd/{descriptor}")).unwrap();
                models.last_mut().unwrap()["files"]
                    .as_array_mut()
                    .unwrap()
                    .push(serde_json::json!({
                        "name": name,
                        "bytes": bytes,
                        "size": contents.len(),
                        "sealed": seals >= 0 && seals & all == all,
                        "sha256": anet_trust::Sha256Digest::of_bytes(&contents).to_string(),
                    }));
            }
            VisionServiceMessage::ModelsEnd {} => return models,
            other => panic!("{other:?} before the end of the models"),
        }
    }
}

// ---------------------------------------------------------------- the site

struct Site {
    store_root: PathBuf,
    access_directory: PathBuf,
    log_directory: PathBuf,
    records_directory: PathBuf,
    socket_path: PathBuf,
    vision: VisionConfig,
    vendor: SignerKeyPair,
    _workspace: tempfile::TempDir,
}

fn cgroup_directory() -> PathBuf {
    PathBuf::from(std::env::var_os("ANET_TEST_VISION_CGROUP").expect(NEEDS_CGROUP))
}

impl Site {
    /// A site whose vision worker is the stub in `mode`.
    fn with_stub(mode: &str, configure: impl FnOnce(&AccessFixture)) -> Self {
        let workspace = anet_test_support::private_temp_dir();
        let install = workspace.path().join("install");
        std::fs::create_dir_all(install.join("bin")).unwrap();
        std::fs::create_dir_all(install.join("lib")).unwrap();
        let executable = install.join("bin/anet-vision");
        let test_binary = std::env::current_exe().unwrap();
        std::fs::write(
            &executable,
            format!(
                "#!/bin/sh\n{STUB_MODE}={mode} exec {} --exact stub_vision_worker --nocapture --test-threads 1\n",
                test_binary.display()
            ),
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o755)).unwrap();
        Self::prepare(workspace, executable, install, configure)
    }

    fn prepare(
        workspace: tempfile::TempDir,
        executable: PathBuf,
        install: PathBuf,
        configure: impl FnOnce(&AccessFixture),
    ) -> Self {
        let root = workspace.path().to_path_buf();
        let store_root = root.join("store");
        let access_directory = root.join("access");
        let log_directory = root.join("log");
        let socket_directory = root.join("run");
        let data_directory = root.join("vision-data");
        let records_directory = root.join("records");
        for directory in [
            &store_root,
            &access_directory,
            &log_directory,
            &socket_directory,
            &data_directory,
            &records_directory,
        ] {
            private_directory(directory);
        }
        let (log, _) = SecurityLog::create(SecurityLogConfig::new(&log_directory)).unwrap();
        let fixture = AccessFixture::create(&access_directory, log, site_key());
        fixture
            .control
            .set_binding(
                &fixture.security_admin,
                Binding {
                    principal: "vendor-product".to_string(),
                    account: anet_test_support::current_peer_account(),
                    executable_sha256: None,
                },
            )
            .unwrap();
        configure(&fixture);
        // Every alarm is recorded, so a vision site has records (specs/0034).
        anet_records::DecisionRecords::create(
            &records_directory,
            site_key(),
            30,
            Arc::clone(&fixture.control),
        )
        .unwrap();
        drop(fixture);
        let socket_path = anet_test_support::listener_path(&socket_directory, &root);
        Self {
            vision: VisionConfig {
                executable,
                data_directory,
                install_directory: install,
                memory_bytes: 2 << 30,
                cpu_cores: 1.0,
                cgroup_directory: cgroup_directory(),
                chip: anet_trust::VisionChip::Rv1126b,
                host_helper: None,
            },
            store_root,
            access_directory,
            log_directory,
            records_directory,
            socket_path,
            vendor: SignerKeyPair::generate().unwrap(),
            _workspace: workspace,
        }
    }

    fn config(&self) -> ServeConfig {
        ServeConfig {
            listener_path: self.socket_path.clone(),
            store_root: self.store_root.clone(),
            access_directory: self.access_directory.clone(),
            security_log_directory: self.log_directory.clone(),
            records_directory: Some(self.records_directory.clone()),
            site_key: site_key(),
            vendor_anchors: vec![
                TrustAnchor::new(
                    "vendor",
                    self.vendor.public_keys().unwrap(),
                    [BundleKind::Base],
                    anet_trust::RolePatterns::parse("vision-*,explanation").unwrap(),
                )
                .unwrap(),
            ],
            memory_bytes: 1 << 30,
            threads: NonZeroU32::new(2).unwrap(),
            tasks: Vec::new(),
            worker: None,
            vision: Some(self.vision.clone()),
            network: None,
            console: None,
            typed_runner: None,
            npu_card: None,
            lm_worker: None,
            npu_lm_worker: None,
            socket_group: None,
            board_port: None,
            release: None,
        }
    }

    fn events_named(&self, log: &SecurityLog, name: &str) -> Vec<serde_json::Value> {
        let head = log.head().unwrap();
        let mut exported = Vec::new();
        security_log::export_records(&self.log_directory, 1, head.seq, &mut exported).unwrap();
        exported
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice::<serde_json::Value>(line).unwrap())
            .filter(|record| record["event"] == name)
            .collect()
    }
}

struct Running {
    log: Arc<SecurityLog>,
    socket_path: PathBuf,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<Result<(), ServeError>>>,
}

impl Running {
    async fn start(site: &Site) -> Self {
        let service = Service::open(site.config()).unwrap();
        let log = Arc::clone(&service.state().log);
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(service.run(async move {
            let _ = shutdown_rx.await;
        }));
        for _ in 0..200 {
            if anet_test_support::listener_ready(&site.socket_path) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(anet_test_support::listener_ready(&site.socket_path));
        Self {
            log,
            socket_path: site.socket_path.clone(),
            shutdown: Some(shutdown_tx),
            task: Some(task),
        }
    }

    async fn client(&self) -> Client {
        Client::connect(&self.socket_path).await
    }

    async fn stop(mut self) {
        let _ = self.shutdown.take().unwrap().send(());
        self.task.take().unwrap().await.unwrap().unwrap();
    }

    /// Waits until the worker serves, as a bound program sees it.
    async fn wait_until_serving(&self, within: Duration) {
        let deadline = Instant::now() + within;
        loop {
            let mut client = self.client().await;
            let (status, _, _) = client
                .send("POST", "/v1/vision/api/event/page", None, json_body("{}"))
                .await;
            if status == 200 {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "the worker did not serve in time ({status})"
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
}

struct Response {
    status: u16,
    headers: hyper::HeaderMap,
    body: Bytes,
}

impl Response {
    fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|_| panic!("not JSON: {}", String::from_utf8_lossy(&self.body)))
    }

    fn header(&self, name: &str) -> String {
        self.headers
            .get(name)
            .map(|value| value.to_str().unwrap().to_string())
            .unwrap_or_default()
    }
}

struct Client {
    sender: http1::SendRequest<Full<Bytes>>,
    _connection: tokio::task::JoinHandle<()>,
}

fn json_body(text: &str) -> Option<(&'static str, Bytes)> {
    Some(("application/json", Bytes::from(text.to_string())))
}

impl Client {
    async fn connect(socket_path: &Path) -> Self {
        let stream = anet_test_support::connect_local(socket_path).await.unwrap();
        let (sender, connection) = http1::handshake(TokioIo::new(stream)).await.unwrap();
        let connection = tokio::spawn(async move {
            let _ = connection.await;
        });
        Self {
            sender,
            _connection: connection,
        }
    }

    async fn request(
        &mut self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<(&str, Bytes)>,
    ) -> hyper::Response<hyper::body::Incoming> {
        let mut request = hyper::Request::builder()
            .method(method)
            .uri(path)
            .header("host", "anet");
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        let bytes = match body {
            Some((content_type, bytes)) => {
                request = request.header("content-type", content_type);
                bytes
            }
            None => Bytes::new(),
        };
        self.sender.ready().await.unwrap();
        self.sender
            .send_request(request.body(Full::new(bytes)).unwrap())
            .await
            .unwrap()
    }

    async fn send_with_headers(
        &mut self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<(&str, Bytes)>,
    ) -> Response {
        let response = self.request(method, path, headers, body).await;
        let status = response.status().as_u16();
        let headers = response.headers().clone();
        let body = response.into_body().collect().await.unwrap().to_bytes();
        Response {
            status,
            headers,
            body,
        }
    }

    async fn send(
        &mut self,
        method: &str,
        path: &str,
        token: Option<&str>,
        body: Option<(&str, Bytes)>,
    ) -> (u16, serde_json::Value, Response) {
        let bearer = token.map(|token| format!("Bearer {token}"));
        let headers: Vec<(&str, &str)> = bearer
            .iter()
            .map(|value| ("authorization", value.as_str()))
            .collect();
        let response = self.send_with_headers(method, path, &headers, body).await;
        let value = serde_json::from_slice(&response.body).unwrap_or(serde_json::Value::Null);
        (response.status, value, response)
    }

    async fn login(&mut self, name: &str) -> String {
        let body = serde_json::json!({ "name": name, "password": PERSON_PASSWORD }).to_string();
        let (status, value, _) = self.send("POST", "/v1/login", None, json_body(&body)).await;
        assert_eq!(status, 200, "{value}");
        value["token"].as_str().unwrap().to_string()
    }
}

/// Reads server-sent events until `count` arrive or the stream ends.
async fn read_events(
    response: hyper::Response<hyper::body::Incoming>,
    count: usize,
    within: Duration,
) -> Vec<(String, serde_json::Value)> {
    let mut body = response.into_body();
    let mut text = String::new();
    let mut events = Vec::new();
    let deadline = tokio::time::Instant::now() + within;
    while events.len() < count {
        let frame = match tokio::time::timeout_at(deadline, body.frame()).await {
            Ok(Some(frame)) => frame.unwrap(),
            Ok(None) | Err(_) => break,
        };
        if let Ok(data) = frame.into_data() {
            text.push_str(std::str::from_utf8(&data).unwrap());
        }
        while let Some(end) = text.find("\n\n") {
            let block: String = text.drain(..end + 2).collect();
            let mut name = String::new();
            let mut data = String::new();
            for line in block.lines() {
                if let Some(value) = line.strip_prefix("event: ") {
                    name = value.to_string();
                } else if let Some(value) = line.strip_prefix("data: ") {
                    data.push_str(value);
                }
            }
            if !data.is_empty() {
                events.push((name, serde_json::from_str(&data).unwrap()));
            }
        }
    }
    events
}

fn multipart(boundary: &str, file: &[u8]) -> Bytes {
    let mut body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"uploadId\"\r\n\r\n\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"pic.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n"
    )
    .into_bytes();
    body.extend_from_slice(file);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    Bytes::from(body)
}

/// A chip as a role, a `config.json` and a model file name it.
type Chip<'name> = (&'name str, &'name str, &'name str);

const RV1126B: Chip<'static> = ("rv1126b", "RV1126B", ".rknn");

/// A signed vision model bundle in a new directory under `root`.
fn vision_bundle(
    root: &Path,
    name: &str,
    signer: &SignerKeyPair,
    code: &str,
    (chip, chip_label, extension): Chip<'_>,
    version: u64,
    weights: &[u8],
) -> PathBuf {
    let directory = root.join(name);
    std::fs::create_dir(&directory).unwrap();
    std::fs::write(
        directory.join("config.json"),
        serde_json::json!({
            "algorithm_code": code,
            "chip_type": chip_label,
            "models": [{"name": "helmet", "file_name": ""}],
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(directory.join(format!("model{extension}")), weights).unwrap();
    std::fs::write(
        directory.join("change-report.md"),
        format!("Version {version}: {name}. Tests: 40 of 40 passed on the vendor's set."),
    )
    .unwrap();
    anet_trust::sign::sign_bundle_directory(
        &directory,
        &anet_trust::sign::BundleSpec {
            role: anet_trust::ModelRole::new(format!("vision-{code}-{chip}")).unwrap(),
            kind: BundleKind::Base,
            version,
            base_bundle: None,
            entry: "config.json".to_string(),
        },
        signer,
    )
    .unwrap();
    directory
}

/// A bundle as the import route reads it: the envelope, then each file in
/// its manifest's order. Returns the body and the envelope's length.
fn import_body(directory: &Path) -> (Vec<u8>, usize) {
    let envelope = std::fs::read(directory.join(anet_trust::ENVELOPE_FILE_NAME)).unwrap();
    let manifest = anet_trust::envelope::unverified_manifest(&envelope).unwrap();
    let mut body = envelope.clone();
    for file in &manifest.files {
        body.extend_from_slice(&std::fs::read(directory.join(&file.name)).unwrap());
    }
    (body, envelope.len())
}

fn bundle_digest(directory: &Path) -> String {
    let envelope = std::fs::read(directory.join(anet_trust::ENVELOPE_FILE_NAME)).unwrap();
    let manifest = anet_trust::envelope::unverified_manifest(&envelope).unwrap();
    anet_trust::Sha256Digest::of_bytes(&manifest.to_json().unwrap()).to_string()
}

impl Client {
    async fn import(
        &mut self,
        token: &str,
        body: Vec<u8>,
        envelope_bytes: usize,
    ) -> (u16, serde_json::Value) {
        let bearer = format!("Bearer {token}");
        let length = envelope_bytes.to_string();
        let response = self
            .send_with_headers(
                "POST",
                "/v1/vision/bundles",
                &[
                    ("authorization", &bearer),
                    ("x-anet-envelope-bytes", &length),
                ],
                Some(("application/octet-stream", Bytes::from(body))),
            )
            .await;
        let value = serde_json::from_slice(&response.body).unwrap_or(serde_json::Value::Null);
        (response.status, value)
    }

    async fn activate(
        &mut self,
        token: &str,
        current: &[&str],
        active: &[&str],
    ) -> (u16, serde_json::Value) {
        let body = serde_json::json!({ "current": current, "active": active }).to_string();
        let (status, value, _) = self
            .send("PUT", "/v1/vision/models", Some(token), json_body(&body))
            .await;
        (status, value)
    }
}

impl Running {
    /// The models the stub worker reports it was handed, once it serves.
    async fn handed_models(&self, within: Duration) -> Vec<serde_json::Value> {
        self.wait_until_serving(within).await;
        let mut client = self.client().await;
        let admin = client.login("configure-admin").await;
        let (status, echo, _) = client
            .send(
                "POST",
                "/v1/vision/api/event/page",
                Some(&admin),
                json_body("{}"),
            )
            .await;
        assert_eq!(status, 200, "{echo}");
        echo["models"].as_array().unwrap().clone()
    }

    async fn wait_for_worker_state(&self, prefix: &str, within: Duration) -> serde_json::Value {
        let deadline = Instant::now() + within;
        loop {
            let mut client = self.client().await;
            let observer = client.login("observer").await;
            let (status, listed, _) = client
                .send("GET", "/v1/vision/models", Some(&observer), None)
                .await;
            assert_eq!(status, 200, "{listed}");
            if listed["worker"].as_str().unwrap().starts_with(prefix) {
                return listed;
            }
            assert!(
                Instant::now() < deadline,
                "the worker never reached {prefix}: {listed}"
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
}

// ---------------------------------------------------------------- the tests

/// VW-8, VW-9: every request is authenticated and authorised before the
/// worker hears of it, and the worker sees a pseudonym, never a name or a
/// token. VW-17: no body reaches the service's own records.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn requests_are_authorised_before_the_worker() {
    let site = Site::with_stub("normal", |_| {});
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut client = running.client().await;
    let observer = client.login("observer").await;
    let mut engineer_client = running.client().await;
    let engineer = engineer_client.login("engineer").await;

    let (status, value, _) = client
        .send(
            "POST",
            "/v1/vision/api/camera/add",
            Some(&observer),
            json_body("{\"secret\":\"p4ss\"}"),
        )
        .await;
    assert_eq!(status, 403, "{value}");
    let refused = site.events_named(&running.log, "access_refused");
    assert!(
        refused
            .iter()
            .any(|event| event["fields"]["action"] == "ManageCameras")
    );

    let (status, echo, _) = engineer_client
        .send(
            "POST",
            "/v1/vision/api/Camera/Add",
            Some(&engineer),
            json_body("{\"secret\":\"p4ss\"}"),
        )
        .await;
    assert_eq!(status, 200, "{echo}");
    assert_eq!(echo["route"], "/gtw/vision/camera/add");
    assert_eq!(echo["caller"]["kind"], "person");
    let pseudonym = echo["caller"]["id"].as_str().unwrap();
    assert!(!pseudonym.is_empty() && !pseudonym.contains("engineer"));
    let seen_before = echo["seen"].as_u64().unwrap();
    let packet_text = echo.to_string();
    assert!(!packet_text.contains(&engineer) && !packet_text.contains(PERSON_PASSWORD));
    let permitted = site.events_named(&running.log, "access_permitted");
    assert!(
        permitted
            .iter()
            .any(|event| event["fields"]["action"] == "ManageCameras")
    );

    // A ViewVision read is permitted and not recorded.
    let (status, _, _) = client
        .send(
            "POST",
            "/v1/vision/api/event/page",
            Some(&observer),
            json_body("{}"),
        )
        .await;
    assert_eq!(status, 200);
    let permitted = site.events_named(&running.log, "access_permitted");
    assert!(
        !permitted
            .iter()
            .any(|event| event["fields"]["action"] == "ViewVision")
    );

    // A bound program is the product; its kind reaches the worker.
    let mut program = running.client().await;
    let (status, echo, _) = program
        .send(
            "POST",
            "/v1/vision/api/task/modifyparam",
            None,
            json_body("{}"),
        )
        .await;
    assert_eq!(status, 200, "{echo}");
    assert_eq!(echo["caller"]["kind"], "program");

    // No session, an unknown route, a refused method: the worker hears
    // nothing of them.
    let mut stranger = running.client().await;
    let (status, _, _) = stranger
        .send(
            "POST",
            "/v1/vision/api/camera/add",
            Some("not-a-token"),
            json_body("{}"),
        )
        .await;
    assert_eq!(status, 401);
    let (status, value, _) = engineer_client
        .send(
            "POST",
            "/v1/vision/api/login/dologin",
            Some(&engineer),
            json_body("{}"),
        )
        .await;
    assert_eq!(
        (status, value["error"]["type"].as_str()),
        (404, Some("unknown_route"))
    );
    let (status, _, _) = engineer_client
        .send(
            "PUT",
            "/v1/vision/api/camera/add",
            Some(&engineer),
            json_body("{}"),
        )
        .await;
    assert_eq!(status, 405);
    let (_, echo, _) = engineer_client
        .send(
            "POST",
            "/v1/vision/api/camera/page",
            Some(&engineer),
            json_body("{}"),
        )
        .await;
    assert_eq!(echo["seen"].as_u64().unwrap(), seen_before + 3);

    // VW-17: the body's secret is nowhere in the security log.
    let head = running.log.head().unwrap();
    let mut exported = Vec::new();
    security_log::export_records(&site.log_directory, 1, head.seq, &mut exported).unwrap();
    assert!(!String::from_utf8_lossy(&exported).contains("p4ss"));
    running.stop().await;
}

/// VW-11: bodies pass through unparsed within their bounds, file answers
/// are attachments that cannot break their header, and the chunk upload
/// carries its position.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn bodies_and_files_cross_the_boundary_within_their_bounds() {
    let site = Site::with_stub("normal", |fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.vision_max_upload_bytes = 4096;
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    });
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut client = running.client().await;
    let admin = client.login("configure-admin").await;
    let bearer = format!("Bearer {admin}");

    let content_type = "multipart/form-data; boundary=edge42";
    let response = client
        .send_with_headers(
            "POST",
            "/v1/vision/api/visionhost/ptaskdetectpic",
            &[("authorization", &bearer)],
            Some((content_type, multipart("edge42", &[1u8; 1000]))),
        )
        .await;
    assert_eq!(response.status, 200);
    let echo = response.json();
    assert_eq!(echo["body_type"], "multipart");
    assert_eq!(echo["content_type"], content_type);
    assert_eq!(echo["route"], "/v1/vision/visionhost/ptaskdetectpic");
    let seen = echo["seen"].as_u64().unwrap();

    let too_large = client
        .send_with_headers(
            "POST",
            "/v1/vision/api/visionhost/ptaskdetectpic",
            &[("authorization", &bearer)],
            Some((content_type, multipart("edge42", &[1u8; 5000]))),
        )
        .await;
    assert_eq!(too_large.status, 413);
    assert!(
        !site
            .events_named(&running.log, "request_refused")
            .is_empty()
    );
    for refused_type in ["text/html", "multipart/form-data"] {
        let response = client
            .send_with_headers(
                "POST",
                "/v1/vision/api/camera/add",
                &[("authorization", &bearer)],
                Some((refused_type, Bytes::from_static(b"x"))),
            )
            .await;
        assert_eq!(response.status, 415, "{refused_type}");
    }

    let file = client
        .send_with_headers(
            "POST",
            "/v1/vision/api/algorithm/layout/export",
            &[("authorization", &bearer)],
            json_body("{}"),
        )
        .await;
    assert_eq!(file.status, 200);
    assert_eq!(file.body.as_ref(), b"file-bytes");
    assert_eq!(file.header("content-type"), "application/octet-stream");
    assert_eq!(file.header("x-content-type-options"), "nosniff");
    assert_eq!(
        file.header("content-disposition"),
        "attachment; filename=\"layout.tar.gz\""
    );

    let chunk = client
        .send_with_headers(
            "PUT",
            "/v1/vision/api/management/uploadchunk",
            &[
                ("authorization", &bearer),
                ("x-upload-id", "u-1"),
                ("x-upload-offset", "0"),
            ],
            Some(("application/octet-stream", Bytes::from_static(b"chunk"))),
        )
        .await;
    assert_eq!(chunk.status, 200);
    let echo = chunk.json();
    assert_eq!(echo["method"], "put");
    assert_eq!(
        echo["upload"],
        serde_json::json!({"id": "u-1", "offset": "0"})
    );
    assert_eq!(echo["body_bytes"], 5);
    assert_eq!(echo["seen"].as_u64().unwrap(), seen + 2);
    let missing_position = client
        .send_with_headers(
            "PUT",
            "/v1/vision/api/management/uploadchunk",
            &[("authorization", &bearer)],
            Some(("application/octet-stream", Bytes::from_static(b"chunk"))),
        )
        .await;
    assert_eq!(missing_position.status, 400);

    // A full worker answers busy at once (VW-20).
    let busy = client
        .send_with_headers(
            "POST",
            "/v1/vision/api/system/querydebugmode",
            &[("authorization", &bearer)],
            json_body("{}"),
        )
        .await;
    assert_eq!(busy.status, 503);
    assert_eq!(busy.json()["error"]["type"], "vision_worker_busy");
    running.stop().await;
}

/// VW-14: media is classed by directory, refused paths never reach the
/// worker, and the content type comes from the extension.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn media_is_authorised_per_directory() {
    let site = Site::with_stub("normal", |_| {});
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut client = running.client().await;
    let observer = client.login("observer").await;
    let mut admin_client = running.client().await;
    let admin = admin_client.login("configure-admin").await;

    let (status, _, response) = client
        .send(
            "GET",
            "/v1/vision/media/event/20261114/snap.jpg",
            Some(&observer),
            None,
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(response.body.as_ref(), b"media:event/20261114/snap.jpg");
    assert_eq!(response.header("content-type"), "image/jpeg");
    assert_eq!(response.header("x-content-type-options"), "nosniff");

    let (status, _, _) = client
        .send(
            "GET",
            "/v1/vision/media/weblibPic/facePicture/1.jpg",
            Some(&observer),
            None,
        )
        .await;
    assert_eq!(status, 403);
    let (status, _, _) = admin_client
        .send(
            "GET",
            "/v1/vision/media/weblibPic/facePicture/1.jpg",
            Some(&admin),
            None,
        )
        .await;
    assert_eq!(status, 200);
    let (status, _, _) = client
        .send(
            "GET",
            "/v1/vision/media/web/IedLog.tar",
            Some(&observer),
            None,
        )
        .await;
    assert_eq!(status, 403);

    for refused in [
        "/v1/vision/media/event/..%2Fdb%2Fvision.db",
        "/v1/vision/media/event/../../conf/auth.json",
        "/v1/vision/media/conf/auth.json",
        "/v1/vision/media/event",
    ] {
        let (status, _, _) = client.send("GET", refused, Some(&observer), None).await;
        assert!(status == 404, "{refused}: {status}");
    }
    let (status, value, _) = client
        .send(
            "GET",
            "/v1/vision/media/event/missing.jpg",
            Some(&observer),
            None,
        )
        .await;
    assert_eq!(
        (status, value["error"]["type"].as_str()),
        (404, Some("unknown_media"))
    );

    // CON-4: the console's data paths answer as the media route, with the
    // same authorisation, refusals and ranges.
    let (status, _, response) = client
        .send("GET", "/event/20261114/snap.jpg", Some(&observer), None)
        .await;
    assert_eq!(status, 200);
    assert_eq!(response.body.as_ref(), b"media:event/20261114/snap.jpg");
    assert_eq!(response.header("content-type"), "image/jpeg");
    let bearer = format!("Bearer {observer}");
    let ranged = client
        .send_with_headers(
            "GET",
            "/event/20261114/snap.jpg",
            &[("authorization", &bearer), ("range", "bytes=6-10")],
            None,
        )
        .await;
    assert_eq!(ranged.status, 206);
    assert_eq!(ranged.body.as_ref(), b"event");
    let (status, _, _) = client
        .send("GET", "/weblibPic/facePicture/1.jpg", Some(&observer), None)
        .await;
    assert_eq!(status, 403);
    let (status, _, response) = admin_client
        .send("GET", "/weblibPic/facePicture/1.jpg", Some(&admin), None)
        .await;
    assert_eq!(status, 200);
    assert_eq!(response.body.as_ref(), b"media:weblibPic/facePicture/1.jpg");
    for refused in ["/event/..%2Fdb%2Fvision.db", "/event/../../conf/auth.json"] {
        let (status, _, _) = client.send("GET", refused, Some(&observer), None).await;
        assert_eq!(status, 404, "{refused}");
    }
    running.stop().await;
}

fn pattern_digest(offset: u64, length: u64) -> String {
    let mut hasher = aws_lc_rs::digest::Context::new(&aws_lc_rs::digest::SHA256);
    let mut position = offset;
    while position < offset + length {
        let end = (position + (1 << 20)).min(offset + length);
        let piece: Vec<u8> = (position..end).map(|at| (at % 251) as u8).collect();
        hasher.update(&piece);
        position = end;
    }
    hex_of(hasher.finish().as_ref())
}

fn hex_of(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn resident_bytes() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let kilobytes: u64 = status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .and_then(|value| value.trim().strip_suffix("kB"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    kilobytes * 1024
}

/// Reads a body to its end, hashing it and noting the most resident memory
/// seen; an error is a body that ended short of its length.
async fn hash_body(
    response: hyper::Response<hyper::body::Incoming>,
) -> Result<(String, u64, u64), String> {
    let mut body = response.into_body();
    let mut hasher = aws_lc_rs::digest::Context::new(&aws_lc_rs::digest::SHA256);
    let mut length = 0u64;
    let mut most_resident = resident_bytes();
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(|error| error.to_string())?;
        if let Some(data) = frame.data_ref() {
            hasher.update(data);
            length += data.len() as u64;
            if length % (16 << 20) < data.len() as u64 {
                most_resident = most_resident.max(resident_bytes());
            }
        }
    }
    Ok((hex_of(hasher.finish().as_ref()), length, most_resident))
}

/// VMF-1, VMF-4: a bundle of several data files is imported, activated and
/// handed over file by file, each a sealed copy of the signed bytes.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn a_model_of_several_files_is_handed_over_whole() {
    let site = Site::with_stub("normal", |_| {});
    let sources = anet_test_support::private_temp_dir();
    let directory = sources.path().join("vlm");
    std::fs::create_dir(&directory).unwrap();
    std::fs::write(
        directory.join("config.json"),
        r#"{"algorithm_code":"3612265","chip_type":"RV1126B","models":[{"name":"encoder","file_name":"vision.rknn"}]}"#,
    )
    .unwrap();
    std::fs::write(directory.join("vision.rknn"), b"encoder").unwrap();
    std::fs::write(directory.join("model.rkllm"), b"language model").unwrap();
    std::fs::write(directory.join("tokenizer.json"), b"{}").unwrap();
    std::fs::write(
        directory.join("change-report.md"),
        b"Version 1. Tests: 10 of 10 passed.",
    )
    .unwrap();
    anet_trust::sign::sign_bundle_directory(
        &directory,
        &anet_trust::sign::BundleSpec {
            role: anet_trust::ModelRole::new("vision-3612265-rv1126b").unwrap(),
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry: "config.json".to_string(),
        },
        &site.vendor,
    )
    .unwrap();
    let digest = bundle_digest(&directory);
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut client = running.client().await;
    let admin = client.login("configure-admin").await;
    let (body, envelope) = import_body(&directory);
    let (status, value) = client.import(&admin, body, envelope).await;
    assert_eq!(status, 200, "{value}");
    let (status, value) = client.activate(&admin, &[], &[&digest]).await;
    assert_eq!(status, 200, "{value}");
    let handed = running.handed_models(Duration::from_secs(20)).await;
    assert_eq!(handed.len(), 1);
    let files = handed[0]["files"].as_array().unwrap();
    let names: Vec<&str> = files
        .iter()
        .map(|file| file["name"].as_str().unwrap())
        .collect();
    assert_eq!(names[..2], ["config.json", "vision.rknn"]);
    let mut others = names[2..].to_vec();
    others.sort_unstable();
    assert_eq!(others, ["model.rkllm", "tokenizer.json"]);
    for file in files {
        assert_eq!(file["sealed"], true, "{file}");
        let source = std::fs::read(directory.join(file["name"].as_str().unwrap())).unwrap();
        assert_eq!(
            file["sha256"],
            anet_trust::Sha256Digest::of_bytes(&source)
                .to_string()
                .as_str()
        );
    }
    running.stop().await;
}

/// VDE-6: a vision service without a records directory does not open.
#[test]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
fn a_vision_service_needs_records() {
    let site = Site::with_stub("normal", |_| {});
    let mut config = site.config();
    config.records_directory = None;
    let Err(error) = Service::open(config) else {
        panic!("a vision service opened without records");
    };
    assert!(error.to_string().contains("records directory"), "{error}");
}

/// VDE-3, VDE-4, VDE-7: an alarm naming a handed model is recorded as a
/// decision, streamed with its id and acted on by an operator; one naming a
/// model the worker was not handed ends the worker.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn alarms_are_recorded_as_decisions_and_acted_on() {
    let site = Site::with_stub("normal", |_| {});
    let sources = anet_test_support::private_temp_dir();
    let bundle = vision_bundle(
        sources.path(),
        "helmet",
        &site.vendor,
        "7982161",
        RV1126B,
        4,
        b"weights",
    );
    let digest = bundle_digest(&bundle);
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut admin_client = running.client().await;
    let admin = admin_client.login("configure-admin").await;
    let (body, envelope) = import_body(&bundle);
    let (status, value) = admin_client.import(&admin, body, envelope).await;
    assert_eq!(status, 200, "{value}");
    let (status, value) = admin_client.activate(&admin, &[], &[&digest]).await;
    assert_eq!(status, 200, "{value}");
    running.wait_until_serving(Duration::from_secs(20)).await;

    let mut events_client = running.client().await;
    let events_bearer = format!("Bearer {}", events_client.login("observer").await);
    let events = events_client
        .request(
            "GET",
            "/v1/vision/events",
            &[("authorization", &events_bearer)],
            None,
        )
        .await;
    let alarm = serde_json::json!({"alarm_digest": digest, "alarm_version": 4}).to_string();
    let (status, _, _) = admin_client
        .send(
            "POST",
            "/v1/vision/api/event/page",
            Some(&admin),
            json_body(&alarm),
        )
        .await;
    assert_eq!(status, 200);
    let streamed = read_events(events, 1, Duration::from_secs(10)).await;
    assert_eq!(streamed.len(), 1);
    let decision = &streamed[0].1["decision"];
    let id = decision["id"]
        .as_str()
        .unwrap_or_else(|| panic!("{decision}"))
        .to_string();
    assert_eq!(decision["models"][0]["digest"], digest.as_str());

    let mut reader = running.client().await;
    let supervisor = reader.login("supervisor").await;
    let (status, records, _) = reader
        .send("GET", "/v1/records", Some(&supervisor), None)
        .await;
    assert_eq!(status, 200, "{records}");
    let recorded = records["records"]
        .as_array()
        .unwrap()
        .iter()
        .find(|record| record["id"] == id.as_str())
        .unwrap_or_else(|| panic!("{records}"))
        .clone();
    assert_eq!(recorded["input"]["task"], "vision:15");
    assert_eq!(recorded["input"]["reference"], "cam-1/m-1");
    assert_eq!(recorded["model_digest"], digest.as_str());
    assert_eq!(recorded["model_version"], 4);
    assert_eq!(recorded["confidence"], 0.9);
    assert_eq!(recorded["threshold"], 0.5);
    assert_eq!(recorded["sent_to_person"], true);
    assert_eq!(recorded["answer"]["label"], "helmet");

    let path = format!("/v1/vision/decisions/{id}/actions");
    let mut observer_client = running.client().await;
    let observer = observer_client.login("observer").await;
    let (status, _, _) = observer_client
        .send(
            "POST",
            &path,
            Some(&observer),
            json_body(r#"{"action":"confirm"}"#),
        )
        .await;
    assert_eq!(status, 403);
    let mut operator_client = running.client().await;
    let operator = operator_client.login("operator").await;
    let (status, value, _) = operator_client
        .send(
            "POST",
            &path,
            Some(&operator),
            json_body(r#"{"action":"dismiss","comment":"a shadow"}"#),
        )
        .await;
    assert_eq!(status, 204, "{value}");
    let (_, records, _) = reader
        .send("GET", "/v1/records", Some(&supervisor), None)
        .await;
    let action = records["records"]
        .as_array()
        .unwrap()
        .iter()
        .find(|record| record["decision"] == id.as_str() && record["action"] == "dismiss")
        .unwrap_or_else(|| panic!("{records}"))
        .clone();
    assert_eq!(action["operator"].as_str().unwrap().len(), 64);
    assert!(!action.to_string().contains("operator\":\"operator"));

    let unknown =
        serde_json::json!({"alarm_digest": "ab".repeat(32), "alarm_version": 4}).to_string();
    admin_client
        .send(
            "POST",
            "/v1/vision/api/event/page",
            Some(&admin),
            json_body(&unknown),
        )
        .await;
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(event) = site
            .events_named(&running.log, "vision_worker_exited")
            .first()
        {
            let reason = event["fields"]["reason"].as_str().unwrap();
            assert!(reason.contains("was not handed"), "{reason}");
            break;
        }
        assert!(Instant::now() < deadline, "the worker was not ended");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    running.stop().await;
}

/// GBR-1, GBR-2: the listeners are read and changed only through their
/// route by a ConfigureAdmin, checked, recorded and handed to a restarted
/// worker in its hello; they are off by default.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn listeners_are_opened_only_by_the_site_and_recorded() {
    let site = Site::with_stub("normal", |_| {});
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut client = running.client().await;
    let admin = client.login("configure-admin").await;
    let mut engineer_client = running.client().await;
    let engineer = engineer_client.login("engineer").await;

    let off = serde_json::json!({"gb28181": null, "responder_interface": null});
    let (status, value, _) = client
        .send("GET", "/v1/vision/listeners", Some(&admin), None)
        .await;
    assert_eq!((status, &value), (200, &off), "{value}");
    let (_, echo, _) = client
        .send(
            "POST",
            "/v1/vision/api/event/page",
            Some(&admin),
            json_body("{}"),
        )
        .await;
    assert_eq!(echo["hello"]["listeners"], off);
    assert_eq!(echo["hello"]["openvino_device"], "cpu");

    let wanted = r#"{"gb28181":{"sip_address":"10.0.0.2:5060","media_address":"10.0.0.2:9000"},"responder_interface":"eth0"}"#;
    let (status, _, _) = engineer_client
        .send(
            "PUT",
            "/v1/vision/listeners",
            Some(&engineer),
            json_body(wanted),
        )
        .await;
    assert_eq!(status, 403);
    for refused in [
        r#"{"gb28181":{"sip_address":"0.0.0.0:5060","media_address":"10.0.0.2:9000"},"responder_interface":null}"#,
        r#"{"gb28181":{"sip_address":"10.0.0.2:5060","media_address":"10.0.0.2:5060"},"responder_interface":null}"#,
        r#"{"gb28181":{"sip_address":"10.0.0.2:80","media_address":"10.0.0.2:9000"},"responder_interface":null}"#,
        r#"{"gb28181":null,"responder_interface":"eth0;rm"}"#,
        r#"{"gb28181":null,"responder_interface":null,"port":5060}"#,
    ] {
        let (status, value, _) = client
            .send(
                "PUT",
                "/v1/vision/listeners",
                Some(&admin),
                json_body(refused),
            )
            .await;
        assert_eq!(status, 400, "{refused}: {value}");
    }
    assert!(
        site.events_named(&running.log, "vision_listeners_changed")
            .is_empty()
    );
    let (status, value, _) = client
        .send(
            "PUT",
            "/v1/vision/listeners",
            Some(&admin),
            json_body(wanted),
        )
        .await;
    assert_eq!(status, 200, "{value}");
    let changed = site.events_named(&running.log, "vision_listeners_changed");
    assert_eq!(changed.len(), 1);
    assert_eq!(changed[0]["fields"]["before"], "gb28181 off, responder off");
    assert_eq!(
        changed[0]["fields"]["after"],
        "gb28181 sip 10.0.0.2:5060 media 10.0.0.2:9000, responder eth0"
    );

    let mut settings = client
        .send("GET", "/v1/settings", Some(&admin), None)
        .await
        .1;
    settings["serve"]["vision_gb28181"] = serde_json::Value::Null;
    let (status, value, _) = client
        .send(
            "PUT",
            "/v1/settings",
            Some(&admin),
            json_body(&settings.to_string()),
        )
        .await;
    assert_eq!(
        (status, value["error"]["type"].as_str()),
        (400, Some("vision_listeners_refused"))
    );

    running.wait_until_serving(Duration::from_secs(20)).await;
    let (status, echo, _) = client
        .send(
            "POST",
            "/v1/vision/api/event/page",
            Some(&admin),
            json_body("{}"),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(
        echo["hello"]["listeners"],
        serde_json::from_str::<serde_json::Value>(wanted).unwrap()
    );
    running.stop().await;
}

/// OVN-5: an ONNX file of a vision bundle that keeps data outside itself is
/// refused at import with its name; a clean one is taken.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn vision_onnx_files_are_guarded_at_import() {
    let mut site = Site::with_stub("normal", |_| {});
    site.vision.chip = anet_trust::VisionChip::X86;
    let x86: Chip<'static> = ("x86", "X86", ".onnx");
    let sources = anet_test_support::private_temp_dir();
    // A ModelProto whose graph is empty, and one whose only initializer has
    // data_location EXTERNAL.
    let clean = vision_bundle(
        sources.path(),
        "clean",
        &site.vendor,
        "7982161",
        x86,
        1,
        &[0x3A, 0x00],
    );
    let external = vision_bundle(
        sources.path(),
        "external",
        &site.vendor,
        "7982161",
        x86,
        2,
        &[0x3A, 0x04, 0x2A, 0x02, 0x70, 0x01],
    );
    let running = Running::start(&site).await;
    let mut client = running.client().await;
    let admin = client.login("configure-admin").await;
    let (body, envelope_bytes) = import_body(&external);
    let (status, value) = client.import(&admin, body, envelope_bytes).await;
    assert_eq!(status, 400, "{value}");
    let message = value["error"]["message"].as_str().unwrap();
    assert!(message.contains("model.onnx"), "{message}");
    assert!(message.contains("outside the file"), "{message}");
    let (body, envelope_bytes) = import_body(&clean);
    let (status, value) = client.import(&admin, body, envelope_bytes).await;
    assert_eq!(status, 200, "{value}");
    running.stop().await;
}

/// VEG-1, VEG-2, VEG-4, VEG-6: the outbound set is read and changed only
/// through its route by a ConfigureAdmin, recorded, handed to a restarted
/// worker with the secrets key, and the worker's reports of uses are
/// recorded; a report of a kind the site did not switch on ends the worker.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn outbound_connections_are_chosen_by_the_site_and_recorded() {
    let site = Site::with_stub("normal", |_| {});
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut client = running.client().await;
    let admin = client.login("configure-admin").await;
    let mut engineer_client = running.client().await;
    let engineer = engineer_client.login("engineer").await;

    let (status, value, _) = client
        .send("GET", "/v1/vision/egress", Some(&admin), None)
        .await;
    assert_eq!(status, 200, "{value}");
    assert_eq!(
        value,
        serde_json::json!({"egress": [], "discovery_interface": null})
    );
    let (status, echo, _) = client
        .send(
            "POST",
            "/v1/vision/api/event/page",
            Some(&admin),
            json_body("{}"),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(echo["hello"]["egress"], serde_json::json!([]));
    assert_eq!(echo["hello"]["secret_key_hex_bytes"], 64);
    assert_eq!(echo["hello"]["media_key_differs"], true);
    assert_eq!(echo["hello"]["retention_days"], 30);

    let wanted = r#"{"egress":["mqtt","onvif_discovery"],"discovery_interface":"eth0"}"#;
    let (status, _, _) = engineer_client
        .send(
            "PUT",
            "/v1/vision/egress",
            Some(&engineer),
            json_body(wanted),
        )
        .await;
    assert_eq!(status, 403);
    let (status, _, _) = client
        .send(
            "PUT",
            "/v1/vision/egress",
            Some(&admin),
            json_body(r#"{"egress":["telnet"],"discovery_interface":null}"#),
        )
        .await;
    assert_eq!(status, 400);
    let (status, value, _) = client
        .send("PUT", "/v1/vision/egress", Some(&admin), json_body(wanted))
        .await;
    assert_eq!(status, 200, "{value}");
    let changed = site.events_named(&running.log, "vision_egress_changed");
    assert_eq!(changed.len(), 1);
    assert_eq!(
        changed[0]["fields"]["after"],
        "[mqtt,onvif_discovery] interface eth0"
    );

    let mut settings = client
        .send("GET", "/v1/settings", Some(&admin), None)
        .await
        .1;
    settings["serve"]["vision_egress"] = serde_json::json!([]);
    let (status, value, _) = client
        .send(
            "PUT",
            "/v1/settings",
            Some(&admin),
            json_body(&settings.to_string()),
        )
        .await;
    assert_eq!(
        (status, value["error"]["type"].as_str()),
        (400, Some("vision_egress_refused"))
    );

    running.wait_until_serving(Duration::from_secs(20)).await;
    let (status, echo, _) = client
        .send(
            "POST",
            "/v1/vision/api/event/page",
            Some(&admin),
            json_body(r#"{"egress":"mqtt"}"#),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(
        echo["hello"]["egress"],
        serde_json::json!(["mqtt", "onvif_discovery"])
    );
    assert_eq!(echo["hello"]["discovery_interface"], "eth0");
    let deadline = Instant::now() + Duration::from_secs(5);
    while site.events_named(&running.log, "vision_egress").is_empty() {
        assert!(Instant::now() < deadline, "the report was not recorded");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let used = &site.events_named(&running.log, "vision_egress")[0]["fields"];
    assert_eq!(
        (
            used["kind"].as_str(),
            used["host"].as_str(),
            used["uses"].as_u64()
        ),
        (Some("mqtt"), Some("192.0.2.7"), Some(3))
    );
    assert!(
        site.events_named(&running.log, "vision_worker_exited")
            .is_empty()
    );

    client
        .send(
            "POST",
            "/v1/vision/api/event/page",
            Some(&admin),
            json_body(r#"{"egress":"webhook"}"#),
        )
        .await;
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(event) = site
            .events_named(&running.log, "vision_worker_exited")
            .first()
        {
            let reason = event["fields"]["reason"].as_str().unwrap();
            assert!(reason.contains("did not switch on"), "{reason}");
            break;
        }
        assert!(Instant::now() < deadline, "the worker was not ended");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    running.stop().await;
}

/// VSA-1, VSA-5: a 1 GiB file crosses the service intact, in pieces, with
/// its length declared, while the service's memory stays near the window.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn a_large_file_streams_intact_in_bounded_memory() {
    const SIZE: u64 = 1 << 30;
    let site = Site::with_stub("normal", |_| {});
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut client = running.client().await;
    let bearer = format!("Bearer {}", client.login("observer").await);
    let before = resident_bytes();
    let response = client
        .request(
            "GET",
            &format!("/v1/vision/media/event/big-{SIZE}.bin"),
            &[("authorization", &bearer)],
            None,
        )
        .await;
    assert_eq!(response.status(), 200);
    assert_eq!(
        response.headers()["content-length"],
        SIZE.to_string().as_str()
    );
    assert_eq!(response.headers()["accept-ranges"], "bytes");
    let (digest, length, most_resident) = hash_body(response).await.unwrap();
    assert_eq!(length, SIZE);
    assert_eq!(digest, pattern_digest(0, SIZE));
    let growth = most_resident.saturating_sub(before);
    eprintln!("resident growth while streaming 1 GiB: {growth} bytes");
    assert!(growth < 32 << 20, "the service grew by {growth} bytes");
    running.stop().await;
}

/// VSA-10: single ranges give 206 with their bytes, a range past the end
/// 416, and several ranges or a malformed header the whole file.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn byte_ranges_are_answered_from_their_offset() {
    const SIZE: u64 = 3_000_000;
    let site = Site::with_stub("normal", |_| {});
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut client = running.client().await;
    let bearer = format!("Bearer {}", client.login("observer").await);
    let path = format!("/v1/vision/media/event/big-{SIZE}.bin");
    for (range, offset, length) in [
        ("bytes=0-99", 0, 100),
        ("bytes=1500000-2600000", 1_500_000, 1_100_001),
        ("bytes=-100", SIZE - 100, 100),
        ("bytes=2999990-", SIZE - 10, 10),
        ("bytes=0-", 0, SIZE),
        ("bytes=1048576-", 1 << 20, SIZE - (1 << 20)),
        ("bytes=2000000-9999999", 2_000_000, 1_000_000),
    ] {
        let response = client
            .request(
                "GET",
                &path,
                &[("authorization", &bearer), ("range", range)],
                None,
            )
            .await;
        assert_eq!(response.status(), 206, "{range}");
        assert_eq!(
            response.headers()["content-range"],
            format!("bytes {offset}-{}/{SIZE}", offset + length - 1).as_str(),
            "{range}"
        );
        assert_eq!(
            response.headers()["content-length"],
            length.to_string().as_str()
        );
        let (digest, received, _) = hash_body(response).await.unwrap();
        assert_eq!(
            (received, digest),
            (length, pattern_digest(offset, length)),
            "{range}"
        );
    }
    for past_the_end in ["bytes=3000000-", "bytes=-0"] {
        let response = client
            .send_with_headers(
                "GET",
                &path,
                &[("authorization", &bearer), ("range", past_the_end)],
                None,
            )
            .await;
        assert_eq!(response.status, 416, "{past_the_end}");
        assert_eq!(response.header("content-range"), format!("bytes */{SIZE}"));
        assert!(response.body.is_empty());
    }
    for whole in ["bytes=0-1,5-6", "bytes=9-1", "pages=1-2"] {
        let response = client
            .request(
                "GET",
                &path,
                &[("authorization", &bearer), ("range", whole)],
                None,
            )
            .await;
        assert_eq!(response.status(), 200, "{whole}");
        assert!(response.headers().get("content-range").is_none());
        let (digest, received, _) = hash_body(response).await.unwrap();
        assert_eq!(
            (received, digest),
            (SIZE, pattern_digest(0, SIZE)),
            "{whole}"
        );
    }
    running.stop().await;
}

/// VSA-3, VSA-4, VSA-6, VSA-8: a caller that does not read holds only its
/// own stream while requests and events go on; streams beyond the most at
/// once are 503; a caller that leaves and a worker that stalls each cancel
/// their stream, and the worker keeps serving.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn streams_are_bounded_and_end_alone() {
    let site = Site::with_stub("normal", |fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.vision_max_streams = 2;
        settings.serve.vision_stream_idle_seconds = 5;
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    });
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let big = "/v1/vision/media/event/big-104857600.bin";
    // Logins come first: the held streams below must not wait past the idle
    // bound before the bound on streams is checked. A person keeps at most
    // two sessions, so the callers are different people.
    let mut clients = Vec::new();
    for person in ["observer", "operator"] {
        let mut client = running.client().await;
        let bearer = format!("Bearer {}", client.login(person).await);
        clients.push((client, bearer));
    }
    let mut client = running.client().await;
    let observer = client.login("engineer").await;
    let mut events_client = running.client().await;
    let events_bearer = format!("Bearer {}", events_client.login("engineer").await);
    let mut admin_client = running.client().await;
    let admin = admin_client.login("configure-admin").await;
    let events = events_client
        .request(
            "GET",
            "/v1/vision/events",
            &[("authorization", &events_bearer)],
            None,
        )
        .await;

    let mut held = Vec::new();
    for (mut held_client, bearer) in clients {
        let response = held_client
            .request("GET", big, &[("authorization", &bearer)], None)
            .await;
        assert_eq!(response.status(), 200);
        held.push((held_client, response));
    }
    let (status, value, _) = client.send("GET", big, Some(&observer), None).await;
    assert_eq!(
        (status, value["error"]["type"].as_str()),
        (503, Some("vision_streams_full"))
    );
    let (status, _, _) = admin_client
        .send(
            "POST",
            "/v1/vision/api/event/page",
            Some(&admin),
            json_body("{\"push\":1}"),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(
        read_events(events, 1, Duration::from_secs(10)).await.len(),
        1
    );

    drop(held);
    tokio::time::sleep(Duration::from_millis(500)).await;
    let started = Instant::now();
    let response = client
        .request(
            "GET",
            "/v1/vision/media/event/stall.bin",
            &[("authorization", &format!("Bearer {observer}"))],
            None,
        )
        .await;
    assert_eq!(response.status(), 200);
    assert!(
        hash_body(response).await.is_err(),
        "a stalled stream ended whole"
    );
    assert!(started.elapsed() >= Duration::from_secs(5));
    tokio::time::sleep(Duration::from_millis(500)).await;

    let (status, echo, _) = admin_client
        .send(
            "POST",
            "/v1/vision/api/event/page",
            Some(&admin),
            json_body("{}"),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(echo["cancelled"].as_array().unwrap().len(), 3, "{echo}");
    assert!(
        site.events_named(&running.log, "vision_worker_exited")
            .is_empty()
    );
    running.stop().await;
}

/// VSA-2: a worker that streams beyond its credit, past or short of its
/// size, or with another digest is ended with the reason recorded.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn a_worker_that_streams_falsely_is_ended() {
    for (file, reason) in [
        ("eager.bin", "without credit"),
        ("bad-digest.bin", "digest does not match"),
        ("short.bin", "ended at"),
    ] {
        let site = Site::with_stub("normal", |_| {});
        let running = Running::start(&site).await;
        running.wait_until_serving(Duration::from_secs(20)).await;
        let mut client = running.client().await;
        let bearer = format!("Bearer {}", client.login("observer").await);
        let response = client
            .request(
                "GET",
                &format!("/v1/vision/media/event/{file}"),
                &[("authorization", &bearer)],
                None,
            )
            .await;
        if response.status() == 200 {
            assert!(hash_body(response).await.is_err(), "{file} ended whole");
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(event) = site
                .events_named(&running.log, "vision_worker_exited")
                .first()
            {
                let recorded = event["fields"]["reason"].as_str().unwrap();
                assert!(recorded.contains(reason), "{file}: {recorded}");
                break;
            }
            assert!(
                Instant::now() < deadline,
                "{file}: the worker was not ended"
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        running.stop().await;
    }
}

/// VW-2, VW-5, VW-13: the worker starts capped, without privileges and
/// with only its environment; its events reach every stream as one line
/// each; when it exits the requests and streams in flight fail, the exit is
/// recorded and it is started again; a stop is recorded.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn the_worker_is_capped_streams_events_and_is_restarted() {
    let site = Site::with_stub("normal", |_| {});
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut client = running.client().await;
    let admin = client.login("configure-admin").await;

    let (status, echo, _) = client
        .send(
            "POST",
            "/v1/vision/api/system/querydeviceinfo",
            Some(&admin),
            json_body("{}"),
        )
        .await;
    assert_eq!(status, 200, "{echo}");
    let environment = echo["environment"].as_object().unwrap();
    // The shell of the stub's script adds PWD; everything else is what the
    // service gave the worker, and the script's mode.
    // The development switch passes through only when the service has it.
    let names: std::collections::BTreeSet<&str> = environment
        .keys()
        .map(String::as_str)
        .filter(|name| *name != "PWD")
        .collect();
    let expected: std::collections::BTreeSet<&str> = [
        "ANET_VISION_APP_DATA_DIR",
        "ANET_VISION_DATA_DIR",
        STUB_MODE,
        "LD_LIBRARY_PATH",
    ]
    .into_iter()
    .collect();
    assert_eq!(names, expected);
    assert_eq!(
        environment["LD_LIBRARY_PATH"],
        site.vision
            .install_directory
            .join("lib")
            .display()
            .to_string()
    );
    assert_eq!(
        echo["directory"],
        site.vision
            .install_directory
            .join("bin")
            .display()
            .to_string()
    );
    assert_eq!(echo["no_new_privileges"], "1");
    assert_eq!(echo["user"], unsafe { libc::getuid() });
    let started = site.events_named(&running.log, "vision_worker_started");
    assert_eq!(started.len(), 1);
    let fields = &started[0]["fields"];
    let process = fields["process"].as_u64().unwrap();
    let cap = fields["cap"].as_str().unwrap();
    assert!(
        cap.contains("memory.max 2147483648") && cap.contains("cpu.max 100000 100000"),
        "{cap}"
    );
    assert_eq!(fields["executable"].as_str().unwrap().len(), 64);
    let group = site
        .vision
        .cgroup_directory
        .join(format!("anet-vision-{process}"));
    assert_eq!(
        std::fs::read_to_string(group.join("memory.max"))
            .unwrap()
            .trim(),
        "2147483648"
    );
    assert_eq!(
        std::fs::read_to_string(group.join("memory.swap.max"))
            .unwrap()
            .trim(),
        "0"
    );
    assert_eq!(
        std::fs::read_to_string(group.join("cpu.max"))
            .unwrap()
            .trim(),
        "100000 100000"
    );
    assert!(
        echo["cgroup"]
            .as_str()
            .unwrap()
            .contains(&format!("anet-vision-{process}"))
    );

    // Two streams receive the same events, each as one parsed line.
    // A person's token belongs to the connection it logged in on.
    let mut first_client = running.client().await;
    let first_bearer = format!("Bearer {}", first_client.login("observer").await);
    let first = first_client
        .request(
            "GET",
            "/v1/vision/events",
            &[("authorization", &first_bearer)],
            None,
        )
        .await;
    assert_eq!(first.status(), 200);
    let mut second_client = running.client().await;
    let second_bearer = format!("Bearer {}", second_client.login("observer").await);
    let second = second_client
        .request(
            "GET",
            "/v1/vision/events",
            &[("authorization", &second_bearer)],
            None,
        )
        .await;
    assert_eq!(second.status(), 200);
    let (status, _, _) = client
        .send(
            "POST",
            "/v1/vision/api/event/page",
            Some(&admin),
            json_body("{\"push\":2}"),
        )
        .await;
    assert_eq!(status, 200);
    let first_events = read_events(first, 2, Duration::from_secs(10)).await;
    assert_eq!(first_events.len(), 2);
    assert_eq!(first_events[1].0, "vision");
    assert_eq!(
        first_events[1].1,
        serde_json::json!({"index": 1, "text": "a\nb", "marker": EVENT_MARKER})
    );

    // The worker exits: the stream ends with its error, a request is 503,
    // the exit is recorded, and the worker comes back.
    let (status, value, _) = client
        .send(
            "POST",
            "/v1/vision/api/system/debugquit",
            Some(&admin),
            json_body("{}"),
        )
        .await;
    assert_eq!(
        (status, value["error"]["type"].as_str()),
        (503, Some("vision_worker_unavailable"))
    );
    let second_events = read_events(second, 3, Duration::from_secs(10)).await;
    let last = second_events.last().unwrap();
    assert_eq!(last.0, "error");
    assert_eq!(last.1["error"]["type"], "vision_worker_exited");
    let exited = site.events_named(&running.log, "vision_worker_exited");
    assert_eq!(exited.len(), 1);
    assert!(
        exited[0]["fields"]["status"]
            .as_str()
            .unwrap()
            .contains('3')
    );
    let mut login_client = running.client().await;
    login_client.login("observer").await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    assert_eq!(
        site.events_named(&running.log, "vision_worker_started")
            .len(),
        2
    );
    assert!(
        !group.exists(),
        "the exited worker's cgroup was not removed"
    );
    let log = Arc::clone(&running.log);
    running.stop().await;
    assert_eq!(site.events_named(&log, "vision_worker_stopped").len(), 1);
}

/// VW-3: a malformed frame or an answer to a request never sent ends the
/// worker, recorded with the reason.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn a_worker_that_breaks_the_protocol_is_ended() {
    for (mode, reason) in [
        ("bad-frame", "could not be read"),
        ("unknown-answer", "no request waits for"),
    ] {
        let site = Site::with_stub(mode, |_| {});
        let running = Running::start(&site).await;
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut client = running.client().await;
        loop {
            // The bad-frame worker breaks the protocol at its first request.
            client
                .send("POST", "/v1/vision/api/event/page", None, json_body("{}"))
                .await;
            let exited = site.events_named(&running.log, "vision_worker_exited");
            if let Some(event) = exited.first() {
                let recorded = event["fields"]["reason"].as_str().unwrap();
                assert!(recorded.contains(reason), "{mode}: {recorded}");
                break;
            }
            assert!(
                Instant::now() < deadline,
                "{mode}: the worker was not ended"
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        running.stop().await;
    }
}

/// VW-20: a request the worker does not answer in time is 504, its late
/// answer is dropped, and the worker keeps serving.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn a_request_the_worker_does_not_answer_times_out() {
    let site = Site::with_stub("normal", |fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.vision_request_seconds = 2;
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    });
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut client = running.client().await;
    let admin = client.login("configure-admin").await;
    let started = Instant::now();
    let (status, value, _) = client
        .send(
            "POST",
            "/v1/vision/api/system/threaddebuginfo",
            Some(&admin),
            json_body("{}"),
        )
        .await;
    assert_eq!(
        (status, value["error"]["type"].as_str()),
        (504, Some("vision_worker_timeout"))
    );
    assert!(started.elapsed() < Duration::from_secs(4));
    tokio::time::sleep(Duration::from_secs(4)).await;
    let (status, _, _) = client
        .send(
            "POST",
            "/v1/vision/api/event/page",
            Some(&admin),
            json_body("{}"),
        )
        .await;
    assert_eq!(status, 200);
    assert!(
        site.events_named(&running.log, "vision_worker_exited")
            .is_empty()
    );
    running.stop().await;
}

/// VW-4: a worker that never reports readiness is ended after two minutes
/// and recorded; requests meanwhile are 503.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP; takes two minutes"]
async fn a_worker_that_never_becomes_ready_is_ended() {
    let site = Site::with_stub("never-ready", |_| {});
    let running = Running::start(&site).await;
    let mut client = running.client().await;
    let (status, value, _) = client
        .send("POST", "/v1/vision/api/event/page", None, json_body("{}"))
        .await;
    assert_eq!(
        (status, value["error"]["type"].as_str()),
        (503, Some("vision_worker_unavailable"))
    );
    let deadline = Instant::now() + Duration::from_secs(150);
    loop {
        let exited = site.events_named(&running.log, "vision_worker_exited");
        if let Some(event) = exited.first() {
            assert!(
                event["fields"]["reason"]
                    .as_str()
                    .unwrap()
                    .contains("readiness")
            );
            break;
        }
        assert!(Instant::now() < deadline, "the worker was not ended");
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
    running.stop().await;
}

/// Sockets a process holds in a listening or bound state, from the kernel's
/// tables and its descriptors.
fn listening_sockets(process: u64) -> Vec<String> {
    let descriptors: std::collections::HashSet<String> =
        std::fs::read_dir(format!("/proc/{process}/fd"))
            .unwrap()
            .filter_map(|entry| std::fs::read_link(entry.unwrap().path()).ok())
            .filter_map(|target| {
                target
                    .to_str()
                    .and_then(|text| text.strip_prefix("socket:["))
                    .and_then(|text| text.strip_suffix(']'))
                    .map(str::to_string)
            })
            .collect();
    let mut found = Vec::new();
    for table in ["tcp", "tcp6", "udp", "udp6"] {
        let text = std::fs::read_to_string(format!("/proc/{process}/net/{table}")).unwrap();
        for line in text.lines().skip(1) {
            let columns: Vec<&str> = line.split_whitespace().collect();
            // TCP state 0A is LISTEN. A UDP socket with no remote address
            // takes datagrams from anyone; a connected one is a client.
            let unconnected = columns[2].trim_start_matches(['0', ':']).is_empty();
            let listening = if table.starts_with("udp") {
                unconnected
            } else {
                columns[3] == "0A"
            };
            if listening && descriptors.contains(columns[9]) {
                found.push(format!(
                    "{table} local {} remote {}",
                    columns[1], columns[2]
                ));
            }
        }
    }
    let unix = std::fs::read_to_string(format!("/proc/{process}/net/unix")).unwrap();
    for line in unix.lines().skip(1) {
        let columns: Vec<&str> = line.split_whitespace().collect();
        // State 01 with the accepting flag (0x10000) is a listening socket.
        let flags = u32::from_str_radix(columns[3], 16).unwrap();
        if flags & 0x10000 != 0 && descriptors.contains(columns[6]) {
            found.push(format!("unix {}", columns.get(7).unwrap_or(&"")));
        }
    }
    found
}

/// VW-2, VW-6, VW-10, VW-12, VW-15, GBR-2: the real `anet-vision` starts under the
/// service, opens no listener and no watchdog, runs as the service's
/// account without privileges, and refuses what this spec holds back.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP and ANET_TEST_VISION_INSTALL"]
async fn the_real_worker_listens_on_nothing_and_refuses_what_waits() {
    let install = PathBuf::from(
        std::env::var_os("ANET_TEST_VISION_INSTALL").expect("needs ANET_TEST_VISION_INSTALL"),
    );
    let workspace = anet_test_support::private_temp_dir();
    let site = Site::prepare(workspace, install.join("bin/anet-vision"), install, |_| {});
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(120)).await;
    let mut client = running.client().await;
    let admin = client.login("configure-admin").await;

    let started = site.events_named(&running.log, "vision_worker_started");
    let process = started[0]["fields"]["process"].as_u64().unwrap();
    assert_eq!(listening_sockets(process), Vec::<String>::new());
    let open_files: Vec<PathBuf> = std::fs::read_dir(format!("/proc/{process}/fd"))
        .unwrap()
        .filter_map(|entry| std::fs::read_link(entry.unwrap().path()).ok())
        .collect();
    assert!(
        !open_files
            .iter()
            .any(|path| path.starts_with("/dev/watchdog"))
    );
    let status = std::fs::read_to_string(format!("/proc/{process}/status")).unwrap();
    assert!(
        status.lines().any(|line| line == "NoNewPrivs:\t1"),
        "{status}"
    );
    let user = unsafe { libc::getuid() }.to_string();
    let uid_line = status
        .lines()
        .find(|line| line.starts_with("Uid:"))
        .unwrap();
    assert!(
        uid_line.split_whitespace().skip(1).all(|id| id == user),
        "{uid_line}"
    );

    let (status, value, _) = client
        .send(
            "POST",
            "/v1/vision/api/system/querydeviceinfo",
            Some(&admin),
            json_body("{}"),
        )
        .await;
    assert_eq!(status, 200, "{value}");
    assert!(value.get("resCode").is_some(), "{value}");

    for (route, spec) in [
        ("system/ntpdate", "specs/0039"),
        ("camera/gb28181manage", "specs/0044"),
        ("livestream/streamkeepalive", "specs/0043"),
        ("livestream/streamstop", "specs/0043"),
        ("atomic/model/importmodel", "signed bundles"),
        ("atomic/model/saveconfig", "signed bundles"),
        ("atomic/model/delete", "signed bundles"),
        ("system/upgrade", "specs/0036"),
    ] {
        let (status, value, _) = client
            .send(
                "POST",
                &format!("/v1/vision/api/{route}"),
                Some(&admin),
                json_body("{}"),
            )
            .await;
        assert_eq!(status, 200, "{route}: {value}");
        assert_eq!(value["resCode"], 0, "{route}: {value}");
        assert!(value.to_string().contains(spec), "{route}: {value}");
    }
    // HHL-5, HHL-6: a clock change reaches the service as a host change on
    // behalf of the person who asked, and without a helper it is refused and
    // recorded; the worker changes nothing itself.
    let (status, value, _) = client
        .send(
            "POST",
            "/v1/vision/api/system/modifytime",
            Some(&admin),
            json_body(r#"{"timestamp":1800000000000,"timeZoneId":75}"#),
        )
        .await;
    assert_eq!(status, 200, "{value}");
    assert_eq!(value["resCode"], 0, "{value}");
    let changes = site.events_named(&running.log, "vision_host_change");
    assert_eq!(changes.len(), 1, "{changes:?}");
    let fields = &changes[0]["fields"];
    assert_eq!(fields["change"], "time");
    assert_eq!(fields["outcome"], "refused");
    assert!(
        fields["reason"]
            .as_str()
            .unwrap()
            .contains("anet service install --with-host-helper")
    );
    let principal = fields["principal"].as_str().unwrap();
    assert!(
        principal != "worker" && !principal.is_empty(),
        "{principal}"
    );
    let (status, _, _) = client
        .send(
            "POST",
            "/v1/vision/api/login/dologin",
            Some(&admin),
            json_body("{}"),
        )
        .await;
    assert_eq!(status, 404);
    let (status, _, _) = client
        .send(
            "GET",
            "/v1/vision/media/event/missing.jpg",
            Some(&admin),
            None,
        )
        .await;
    assert_eq!(status, 404);
    assert_eq!(listening_sockets(process), Vec::<String>::new());

    // GBR-2: once the site names GB28181's addresses, the restarted worker
    // listens on exactly those: SIP and media, each over TCP and UDP.
    let (status, value, _) = client
        .send(
            "PUT",
            "/v1/vision/listeners",
            Some(&admin),
            json_body(
                r#"{"gb28181":{"sip_address":"127.0.0.1:15060","media_address":"127.0.0.1:19000"},"responder_interface":null}"#,
            ),
        )
        .await;
    assert_eq!(status, 200, "{value}");
    let expected = [
        "tcp local 0100007F:3AD4 remote 00000000:0000",
        "tcp local 0100007F:4A38 remote 00000000:0000",
        "udp local 0100007F:3AD4 remote 00000000:0000",
        "udp local 0100007F:4A38 remote 00000000:0000",
    ];
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let started = site.events_named(&running.log, "vision_worker_started");
        if started.len() == 2 {
            let restarted = started[1]["fields"]["process"].as_u64().unwrap();
            let mut sockets = listening_sockets(restarted);
            sockets.sort();
            if sockets == expected {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "the restarted worker listens on {sockets:?}"
            );
        }
        assert!(Instant::now() < deadline, "the worker was not restarted");
        tokio::time::sleep(Duration::from_millis(500)).await;
    }

    let log = Arc::clone(&running.log);
    running.stop().await;
    assert_eq!(site.events_named(&log, "vision_worker_stopped").len(), 2);

    // VEG-6, VEV-1: the keys that seal the worker's credentials and media
    // are in no file it wrote or was installed with, in either form.
    let keys: Vec<(Vec<u8>, String)> = [&b"anet-vision secrets v1"[..], b"anet-vision media v1"]
        .into_iter()
        .map(|label| {
            let key = site_key().derive_bytes(label).unwrap();
            let hex = key.iter().map(|byte| format!("{byte:02x}")).collect();
            (key.to_vec(), hex)
        })
        .collect();
    let mut pending = vec![
        site.vision.data_directory.clone(),
        site.vision.install_directory.clone(),
    ];
    let mut files = 0;
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(&directory).unwrap() {
            let entry = entry.unwrap();
            let kind = entry.file_type().unwrap();
            if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() {
                let bytes = std::fs::read(entry.path()).unwrap();
                files += 1;
                for (key, hex) in &keys {
                    assert!(
                        !bytes
                            .windows(key.len())
                            .any(|window| window == key.as_slice())
                            && !bytes
                                .windows(hex.len())
                                .any(|window| window == hex.as_bytes()),
                        "{} holds a key",
                        entry.path().display()
                    );
                }
            }
        }
    }
    assert!(files > 0);
}

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<u8>>>);

impl Write for Capture {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// specs/0120 LCS-25: a stop is not held back by an open events stream, which
/// only the worker ends: the worker is stopped as soon as the service is told
/// to stop, beside the wait for the open connections.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn a_stop_is_not_held_by_an_open_events_stream() {
    let site = Site::with_stub("normal", |_| {});
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut stream_client = running.client().await;
    let bearer = format!("Bearer {}", stream_client.login("observer").await);
    let stream = stream_client
        .request(
            "GET",
            "/v1/vision/events",
            &[("authorization", &bearer)],
            None,
        )
        .await;
    assert_eq!(stream.status(), 200);
    let log = Arc::clone(&running.log);

    tokio::time::timeout(Duration::from_secs(30), running.stop())
        .await
        .expect("the stop waited for the open events stream");

    assert_eq!(site.events_named(&log, "serve_stopped").len(), 1);
    drop(stream);
}

/// VW-17: a subscriber at `trace` captures everything the service logs while
/// a body, an upload, an answer, a file and an event each carrying a marker
/// cross it; the capture holds none of them.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn vision_traffic_reaches_no_log() {
    let capture = Capture::default();
    let writer = capture.clone();
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::TRACE)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .init();
    let site = Site::with_stub("normal", |_| {});
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut client = running.client().await;
    let admin = client.login("configure-admin").await;
    let bearer = format!("Bearer {admin}");
    let mut stream_client = running.client().await;
    let stream_bearer = format!("Bearer {}", stream_client.login("observer").await);
    let stream = stream_client
        .request(
            "GET",
            "/v1/vision/events",
            &[("authorization", &stream_bearer)],
            None,
        )
        .await;

    let body = format!("{{\"push\":1,\"note\":\"{BODY_MARKER}\"}}");
    let (status, echo, _) = client
        .send(
            "POST",
            "/v1/vision/api/event/page",
            Some(&admin),
            json_body(&body),
        )
        .await;
    assert_eq!(status, 200);
    assert_eq!(echo["marker"], ANSWER_MARKER);
    assert_eq!(
        read_events(stream, 1, Duration::from_secs(10)).await.len(),
        1
    );
    let upload = client
        .send_with_headers(
            "POST",
            "/v1/vision/api/visionhost/ptaskdetectpic",
            &[("authorization", &bearer)],
            Some((
                "multipart/form-data; boundary=edge42",
                multipart("edge42", UPLOAD_MARKER.as_bytes()),
            )),
        )
        .await;
    assert_eq!(upload.status, 200);
    let file = client
        .send_with_headers(
            "POST",
            "/v1/vision/api/algorithm/layout/export",
            &[("authorization", &bearer)],
            json_body("{}"),
        )
        .await;
    assert_eq!(file.body.as_ref(), b"file-bytes");
    running.stop().await;

    let logged = String::from_utf8_lossy(&capture.0.lock().unwrap()).into_owned();
    assert!(
        !logged.is_empty(),
        "the capture recorded nothing of the run"
    );
    for marker in [
        BODY_MARKER,
        UPLOAD_MARKER,
        ANSWER_MARKER,
        EVENT_MARKER,
        "file-bytes",
    ] {
        assert!(!logged.contains(marker), "{marker} reached the log");
    }
}

/// VMT-1, VMT-4 to VMT-8, VMT-14: a vision bundle reaches the worker only
/// imported over the connection with its signature checked first, made
/// active by a person, verified again at the start and handed over as
/// sealed copies; a change is recorded and restarts the worker; a stored
/// file changed afterwards keeps the worker down and the site rolls back.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn vision_bundles_are_imported_activated_handed_over_and_rolled_back() {
    let mut site_signer = None;
    let site = Site::with_stub("normal", |fixture| {
        fixture
            .control
            .create_site_signing_key(&fixture.security_admin)
            .unwrap();
        site_signer = Some(
            fixture
                .control
                .site_signing_key_pair(&fixture.engineer)
                .unwrap(),
        );
    });
    let sources = anet_test_support::private_temp_dir();
    let make = |name: &str, signer: &SignerKeyPair, chip: Chip<'_>, version: u64| {
        vision_bundle(
            sources.path(),
            name,
            signer,
            "7982161",
            chip,
            version,
            format!("weights of {name}").as_bytes(),
        )
    };
    let rv1126b = RV1126B;
    let first = make("first", &site.vendor, rv1126b, 1);
    let second = make("second", &site.vendor, rv1126b, 2);
    let other_chip = make("other-chip", &site.vendor, ("rk3576", "RK3576", ".rknn"), 3);
    let site_signed = make("site-signed", site_signer.as_ref().unwrap(), rv1126b, 4);
    let stranger = make("stranger", &SignerKeyPair::generate().unwrap(), rv1126b, 5);
    let explanation = sources.path().join("explanation");
    std::fs::create_dir(&explanation).unwrap();
    std::fs::write(explanation.join("model.gguf"), b"weights").unwrap();
    anet_trust::sign::sign_bundle_directory(
        &explanation,
        &anet_trust::sign::BundleSpec {
            role: anet_trust::ModelRole::explanation(),
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry: "model.gguf".to_string(),
        },
        &site.vendor,
    )
    .unwrap();
    let first_digest = bundle_digest(&first);
    let second_digest = bundle_digest(&second);

    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut admin_client = running.client().await;
    let admin = admin_client.login("configure-admin").await;
    let mut operator_client = running.client().await;
    let operator = operator_client.login("operator").await;

    let (body, envelope) = import_body(&first);
    let (status, value) = operator_client.import(&operator, body, envelope).await;
    assert_eq!(status, 403, "{value}");

    // An unknown signer is refused from the envelope alone, before any file
    // byte is read.
    let envelope_only = std::fs::read(stranger.join(anet_trust::ENVELOPE_FILE_NAME)).unwrap();
    let length = envelope_only.len();
    let (status, value) = admin_client.import(&admin, envelope_only, length).await;
    assert_eq!(status, 400, "{value}");
    assert_eq!(value["error"]["type"], "vision_bundle_refused");
    assert!(!value.to_string().contains("ended"), "{value}");

    let (body, envelope) = import_body(&first);
    let (status, value) = admin_client.import(&admin, body.clone(), 2 << 20).await;
    assert_eq!(status, 400, "an oversized envelope: {value}");
    let (status, value) = admin_client
        .import(&admin, body[..body.len() - 5].to_vec(), envelope)
        .await;
    assert_eq!(status, 400, "a short body: {value}");
    assert!(value.to_string().contains("ended"), "{value}");
    let mut longer = body.clone();
    longer.extend_from_slice(b"more");
    let (status, value) = admin_client.import(&admin, longer, envelope).await;
    assert_eq!(status, 400, "a long body: {value}");
    assert!(value.to_string().contains("longer"), "{value}");
    for (source, expected) in [
        (&other_chip, "rk3576"),
        (&explanation, "not a vision role"),
        (&site_signed, "role_not_allowed"),
    ] {
        let (body, envelope) = import_body(source);
        let (status, value) = admin_client.import(&admin, body, envelope).await;
        assert_eq!(status, 400, "{value}");
        assert!(value.to_string().contains(expected), "{expected}: {value}");
    }

    let (status, value) = admin_client.import(&admin, body.clone(), envelope).await;
    assert_eq!(status, 200, "{value}");
    assert_eq!(value["digest"], first_digest.as_str());
    assert_eq!(value["role"], "vision-7982161-rv1126b");
    assert_eq!(value["already_imported"], false);
    let imported = site.events_named(&running.log, "bundle_imported");
    assert_eq!(
        imported.last().unwrap()["fields"]["principal"]
            .as_str()
            .unwrap()
            .len(),
        64
    );
    let (status, value) = admin_client.import(&admin, body, envelope).await;
    assert_eq!(
        (status, &value["already_imported"]),
        (200, &serde_json::json!(true))
    );

    // The import bound is a setting.
    let (status, mut settings, _) = admin_client
        .send("GET", "/v1/settings", Some(&admin), None)
        .await;
    assert_eq!(status, 200);
    settings["serve"]["vision_max_import_bytes"] = serde_json::json!(100);
    let (status, value, _) = admin_client
        .send(
            "PUT",
            "/v1/settings",
            Some(&admin),
            json_body(&settings.to_string()),
        )
        .await;
    assert_eq!(status, 200, "{value}");
    let (body, envelope) = import_body(&second);
    let (status, value) = admin_client.import(&admin, body.clone(), envelope).await;
    assert_eq!(status, 413, "{value}");
    settings["serve"]["vision_max_import_bytes"] = serde_json::json!(256 << 20);
    let (status, _, _) = admin_client
        .send(
            "PUT",
            "/v1/settings",
            Some(&admin),
            json_body(&settings.to_string()),
        )
        .await;
    assert_eq!(status, 200);
    let (status, value) = admin_client.import(&admin, body, envelope).await;
    assert_eq!(status, 200, "{value}");

    let refusals = site.events_named(&running.log, "vision_bundle_import_refused");
    assert!(refusals.len() >= 7, "{refusals:?}");
    assert!(
        refusals
            .iter()
            .all(|event| { event["fields"]["principal"].as_str().map(str::len) == Some(64) })
    );
    assert!(
        refusals
            .iter()
            .any(|event| event["fields"]["role"] == "vision-7982161-rk3576")
    );
    let imports = site.store_root.join("imports");
    assert_eq!(
        std::fs::read_dir(&imports).unwrap().count(),
        0,
        "a staging directory was left"
    );

    // The list answers what is imported; nothing is active yet.
    let mut observer_client = running.client().await;
    let observer = observer_client.login("observer").await;
    let (status, listed, _) = observer_client
        .send("GET", "/v1/vision/models", Some(&observer), None)
        .await;
    assert_eq!(status, 200, "{listed}");
    assert_eq!(listed["chip"], "rv1126b");
    assert_eq!(listed["models"].as_array().unwrap().len(), 2);
    assert!(listed["active"].as_array().unwrap().is_empty());
    assert!(
        listed["models"][0]["change_report"]
            .as_str()
            .unwrap()
            .contains("Tests: 40 of 40")
    );
    assert!(
        running
            .handed_models(Duration::from_secs(20))
            .await
            .is_empty()
    );

    let mut engineer_client = running.client().await;
    let engineer = engineer_client.login("engineer").await;
    let (status, value) = engineer_client
        .activate(&engineer, &[], &[&first_digest])
        .await;
    assert_eq!(status, 403, "{value}");

    let (status, value) = admin_client.activate(&admin, &[], &[&first_digest]).await;
    assert_eq!(status, 200, "{value}");
    assert_eq!(value["active"], serde_json::json!([first_digest]));
    let changed = site.events_named(&running.log, "vision_models_changed");
    let fields = &changed.last().unwrap()["fields"];
    assert_eq!(fields["principal"].as_str().unwrap().len(), 64);
    assert_eq!(fields["before"], "");
    assert_eq!(
        fields["after"],
        format!("{first_digest} vision-7982161-rv1126b v1").as_str()
    );
    let handed = running.handed_models(Duration::from_secs(20)).await;
    assert_eq!(handed.len(), 1);
    assert_eq!(handed[0]["digest"], first_digest.as_str());
    assert_eq!(handed[0]["version"], 1);
    let files = handed[0]["files"].as_array().unwrap();
    let names: Vec<&str> = files
        .iter()
        .map(|file| file["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["config.json", "model.rknn"]);
    for file in files {
        assert_eq!(file["sealed"], true, "{file}");
        assert_eq!(file["size"], file["bytes"], "{file}");
        let source = std::fs::read(first.join(file["name"].as_str().unwrap())).unwrap();
        assert_eq!(
            file["sha256"],
            anet_trust::Sha256Digest::of_bytes(&source)
                .to_string()
                .as_str()
        );
    }
    let started = site.events_named(&running.log, "vision_worker_started");
    assert_eq!(
        started.last().unwrap()["fields"]["models"],
        first_digest.as_str()
    );

    let (status, value) = admin_client.activate(&admin, &[], &[&second_digest]).await;
    assert_eq!(
        (status, value["error"]["type"].as_str()),
        (409, Some("vision_models_stale"))
    );
    for refused in [
        vec![first_digest.as_str(), second_digest.as_str()],
        vec![&"ab".repeat(32)],
    ] {
        let (status, value) = admin_client
            .activate(&admin, &[&first_digest], &refused)
            .await;
        assert_eq!(status, 400, "{refused:?}: {value}");
    }
    let many: Vec<String> = (0..33u8)
        .map(|index| anet_trust::Sha256Digest::of_bytes(&[index]).to_string())
        .collect();
    let many: Vec<&str> = many.iter().map(String::as_str).collect();
    let (status, value) = admin_client.activate(&admin, &[&first_digest], &many).await;
    assert_eq!(status, 400, "{value}");
    let (status, mut settings, _) = admin_client
        .send("GET", "/v1/settings", Some(&admin), None)
        .await;
    assert_eq!(status, 200);
    settings["serve"]["vision_models"] = serde_json::json!([second_digest]);
    let (status, value, _) = admin_client
        .send(
            "PUT",
            "/v1/settings",
            Some(&admin),
            json_body(&settings.to_string()),
        )
        .await;
    assert_eq!(status, 400, "{value}");
    assert_eq!(value["error"]["type"], "vision_models_refused");

    // Forward to the second version and back, one request each.
    let (status, value) = admin_client
        .activate(&admin, &[&first_digest], &[&second_digest])
        .await;
    assert_eq!(status, 200, "{value}");
    let handed = running.handed_models(Duration::from_secs(20)).await;
    assert_eq!(handed[0]["digest"], second_digest.as_str());
    let (status, value) = admin_client
        .activate(&admin, &[&second_digest], &[&first_digest])
        .await;
    assert_eq!(status, 200, "{value}");
    let handed = running.handed_models(Duration::from_secs(20)).await;
    assert_eq!(handed[0]["digest"], first_digest.as_str());
    let changed = site.events_named(&running.log, "vision_models_changed");
    assert_eq!(
        changed.last().unwrap()["fields"]["before"],
        format!("{second_digest} vision-7982161-rv1126b v2").as_str()
    );

    // A stored file changed by one byte keeps the worker down at its next
    // start; the list still answers, and a rollback starts it again.
    let stored = site
        .store_root
        .join("bundles")
        .join(&first_digest)
        .join("model.rknn");
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&stored, std::fs::Permissions::from_mode(0o600)).unwrap();
    let mut bytes = std::fs::read(&stored).unwrap();
    bytes[0] ^= 1;
    std::fs::write(&stored, bytes).unwrap();
    let (status, _, _) = admin_client
        .send(
            "POST",
            "/v1/vision/api/system/debugquit",
            Some(&admin),
            json_body("{}"),
        )
        .await;
    assert_eq!(status, 503);
    let listed = running
        .wait_for_worker_state("refused", Duration::from_secs(20))
        .await;
    assert!(
        listed["worker"].as_str().unwrap().contains(&first_digest),
        "{listed}"
    );
    let refused = site.events_named(&running.log, "vision_worker_start_refused");
    assert_eq!(
        refused.last().unwrap()["fields"]["bundle"],
        first_digest.as_str()
    );
    let (status, value, _) = admin_client
        .send(
            "POST",
            "/v1/vision/api/event/page",
            Some(&admin),
            json_body("{}"),
        )
        .await;
    assert_eq!(
        (status, value["error"]["type"].as_str()),
        (503, Some("vision_worker_unavailable"))
    );
    let starts = site
        .events_named(&running.log, "vision_worker_started")
        .len();
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert_eq!(
        site.events_named(&running.log, "vision_worker_started")
            .len(),
        starts,
        "a refused worker was started again without a change"
    );
    let (status, value) = admin_client
        .activate(&admin, &[&first_digest], &[&second_digest])
        .await;
    assert_eq!(status, 200, "{value}");
    let handed = running.handed_models(Duration::from_secs(20)).await;
    assert_eq!(handed[0]["digest"], second_digest.as_str());
    running.stop().await;
}

/// VMT-4, VMT-8: a worker built for another chip, or one that refuses the
/// models it was handed, is ended and kept down, recorded, until the active
/// set changes.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn a_refused_start_keeps_the_worker_down_until_the_set_changes() {
    let site = Site::with_stub("wrong-chip", |_| {});
    let running = Running::start(&site).await;
    let listed = running
        .wait_for_worker_state("refused", Duration::from_secs(20))
        .await;
    assert!(
        listed["worker"].as_str().unwrap().contains("rk3576"),
        "{listed}"
    );
    let refused = site.events_named(&running.log, "vision_worker_start_refused");
    assert_eq!(refused.len(), 1);
    assert!(
        site.events_named(&running.log, "vision_worker_started")
            .is_empty()
    );
    running.stop().await;

    let site = Site::with_stub("refuse-models", |_| {});
    let sources = anet_test_support::private_temp_dir();
    let bundle = vision_bundle(
        sources.path(),
        "helmet",
        &site.vendor,
        "7982161",
        RV1126B,
        1,
        b"weights",
    );
    let digest = bundle_digest(&bundle);
    let running = Running::start(&site).await;
    let mut client = running.client().await;
    let admin = client.login("configure-admin").await;
    let (body, envelope) = import_body(&bundle);
    let (status, value) = client.import(&admin, body, envelope).await;
    assert_eq!(status, 200, "{value}");
    let (status, value) = client.activate(&admin, &[], &[&digest]).await;
    assert_eq!(status, 200, "{value}");
    let listed = running
        .wait_for_worker_state("refused", Duration::from_secs(20))
        .await;
    assert!(
        listed["worker"]
            .as_str()
            .unwrap()
            .contains("refused by the stub"),
        "{listed}"
    );
    let refused = site.events_named(&running.log, "vision_worker_start_refused");
    assert!(
        refused.last().unwrap()["fields"]["reason"]
            .as_str()
            .unwrap()
            .contains(&digest)
    );
    let starts = site
        .events_named(&running.log, "vision_worker_started")
        .len();
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert_eq!(
        site.events_named(&running.log, "vision_worker_started")
            .len(),
        starts
    );
    let (status, value) = client.activate(&admin, &[&digest], &[]).await;
    assert_eq!(status, 200, "{value}");
    running.wait_until_serving(Duration::from_secs(20)).await;
    running.stop().await;
}

/// specs/0144 LCF-6: a worker that ended while starting is reported as
/// restarting, the state requests are refused with, not as starting.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn a_worker_that_ended_while_starting_is_reported_as_restarting() {
    let site = Site::with_stub("exit-after-hello", |_| {});
    let running = Running::start(&site).await;
    running
        .wait_for_worker_state("restarting", Duration::from_secs(20))
        .await;
    running.stop().await;
}

/// HHL-5, HHL-6: with `--host-helper`, a clock change asked through the
/// console reaches the helper as a typed change and is recorded as done with
/// the person who asked; the worker changes nothing itself.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP and ANET_TEST_VISION_INSTALL"]
async fn a_host_change_reaches_the_helper_and_is_recorded() {
    use std::io::{Read, Write};
    let install = PathBuf::from(
        std::env::var_os("ANET_TEST_VISION_INSTALL").expect("needs ANET_TEST_VISION_INSTALL"),
    );
    let workspace = anet_test_support::private_temp_dir();
    let helper_directory = workspace.path().join("helper");
    std::fs::create_dir(&helper_directory).unwrap();
    let helper_socket = helper_directory.join("socket");
    let listener = std::os::unix::net::UnixListener::bind(&helper_socket).unwrap();
    let (received_sender, received) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = Vec::new();
        stream.read_to_end(&mut request).unwrap();
        stream.write_all(br#"{"ok":true,"error":null}"#).unwrap();
        received_sender.send(request).unwrap();
    });
    let mut site = Site::prepare(workspace, install.join("bin/anet-vision"), install, |_| {});
    site.vision.host_helper = Some(helper_socket);
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(120)).await;
    let mut client = running.client().await;
    let admin = client.login("configure-admin").await;

    let (status, value, _) = client
        .send(
            "POST",
            "/v1/vision/api/system/modifytime",
            Some(&admin),
            json_body(r#"{"timestamp":1800000000000,"timeZoneId":75}"#),
        )
        .await;
    assert_eq!(status, 200, "{value}");
    let request = received.recv_timeout(Duration::from_secs(30)).unwrap();
    let request: serde_json::Value = serde_json::from_slice(&request).unwrap();
    assert_eq!(
        request,
        serde_json::json!({"change": "time", "unix_seconds": 1_800_000_000})
    );
    let changes = site.events_named(&running.log, "vision_host_change");
    assert_eq!(changes.len(), 1, "{changes:?}");
    let fields = &changes[0]["fields"];
    assert_eq!(fields["change"], "time");
    assert_eq!(fields["outcome"], "done");
    let principal = fields["principal"].as_str().unwrap();
    assert!(
        principal != "worker" && !principal.is_empty(),
        "{principal}"
    );
    running.stop().await;
}

/// VMT-10, VMT-11, VMT-13: the real RV1126B worker loads only the presets
/// it is handed as signed bundles, lists them with their bundle, and never
/// reads a model directory, even one planted where it used to look. Needs
/// `ANET_TEST_VISION_PRESETS`, a directory of the build's preset model
/// directories.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP, ANET_TEST_VISION_INSTALL and ANET_TEST_VISION_PRESETS"]
async fn the_real_worker_loads_only_the_bundles_it_is_handed() {
    let install = PathBuf::from(
        std::env::var_os("ANET_TEST_VISION_INSTALL").expect("needs ANET_TEST_VISION_INSTALL"),
    );
    let presets = PathBuf::from(
        std::env::var_os("ANET_TEST_VISION_PRESETS").expect("needs ANET_TEST_VISION_PRESETS"),
    );
    assert!(
        !install.join("resource/models").exists(),
        "the package installs no model"
    );
    let workspace = anet_test_support::private_temp_dir();
    let site = Site::prepare(
        workspace,
        install.join("bin/anet-vision"),
        install.clone(),
        |_| {},
    );

    let planted_name = "prod_RV1126B_1111111_planted_V1.0.0";
    let plant = |root: &Path| {
        let directory = root.join("resource/models").join(planted_name);
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(
            directory.join("config.json"),
            r#"{"algorithm_code":"1111111","chip_type":"RV1126B","models":[{"name":"planted"}]}"#,
        )
        .unwrap();
        std::fs::write(directory.join("model.rknn"), b"planted weights").unwrap();
        directory
    };
    let planted = [plant(&site.vision.data_directory), plant(&install)];

    let sources = anet_test_support::private_temp_dir();
    let mut bundles = Vec::new();
    for entry in std::fs::read_dir(&presets).unwrap() {
        let preset = entry.unwrap().path();
        let name = preset.file_name().unwrap().to_string_lossy().into_owned();
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(preset.join("config.json")).unwrap()).unwrap();
        let code = config["algorithm_code"].as_str().unwrap().to_string();
        let directory = sources.path().join(&name);
        std::fs::create_dir(&directory).unwrap();
        std::fs::copy(preset.join("config.json"), directory.join("config.json")).unwrap();
        std::fs::copy(preset.join("model.rknn"), directory.join("model.rknn")).unwrap();
        std::fs::write(
            directory.join("change-report.md"),
            format!("{name}: the preset as built."),
        )
        .unwrap();
        anet_trust::sign::sign_bundle_directory(
            &directory,
            &anet_trust::sign::BundleSpec {
                role: anet_trust::ModelRole::new(format!("vision-{code}-rv1126b")).unwrap(),
                kind: BundleKind::Base,
                version: 1,
                base_bundle: None,
                entry: "config.json".to_string(),
            },
            &site.vendor,
        )
        .unwrap();
        bundles.push((code, bundle_digest(&directory), directory));
    }
    assert_eq!(bundles.len(), 2);

    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(120)).await;
    let mut client = running.client().await;
    let admin = client.login("configure-admin").await;
    for (_, _, directory) in &bundles {
        let (body, envelope) = import_body(directory);
        let (status, value) = client.import(&admin, body, envelope).await;
        assert_eq!(status, 200, "{value}");
    }
    let digests: Vec<&str> = bundles
        .iter()
        .map(|(_, digest, _)| digest.as_str())
        .collect();
    let (status, value) = client.activate(&admin, &[], &digests).await;
    assert_eq!(status, 200, "{value}");
    running
        .wait_for_worker_state("serving", Duration::from_secs(120))
        .await;
    let mut client = running.client().await;
    let admin = client.login("configure-admin").await;

    let (status, page, _) = client
        .send(
            "POST",
            "/v1/vision/api/atomic/model/page",
            Some(&admin),
            json_body(r#"{"pageNum":1,"pageSize":50}"#),
        )
        .await;
    assert_eq!(status, 200, "{page}");
    let rows = page["resData"]["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2, "{page}");
    for (code, digest, _) in &bundles {
        let row = rows
            .iter()
            .find(|row| row["bundleDigest"] == digest.as_str())
            .unwrap_or_else(|| panic!("{code} is not listed: {page}"));
        assert_eq!(row["bundleVersion"], 1, "{row}");
        assert_eq!(row["bundleSigner"], "vendor", "{row}");
    }
    assert!(!page.to_string().contains("1111111"), "{page}");

    let (status, value, _) = client
        .send(
            "POST",
            "/v1/vision/api/atomic/model/list",
            Some(&admin),
            json_body(r#"{"filePath":"/etc"}"#),
        )
        .await;
    assert_eq!(status, 200, "{value}");
    assert_ne!(value["resCode"], 1, "a filePath was scanned: {value}");

    let started = site.events_named(&running.log, "vision_worker_started");
    let process = started.last().unwrap()["fields"]["process"]
        .as_u64()
        .unwrap();
    let open_files: Vec<String> = std::fs::read_dir(format!("/proc/{process}/fd"))
        .unwrap()
        .filter_map(|entry| std::fs::read_link(entry.unwrap().path()).ok())
        .map(|path| path.display().to_string())
        .collect();
    assert!(
        !open_files
            .iter()
            .any(|path| path.contains("resource/models") || path.contains("/store/")),
        "{open_files:?}"
    );
    assert!(
        open_files
            .iter()
            .filter(|path| path.starts_with("/memfd:"))
            .count()
            >= 4,
        "{open_files:?}"
    );
    running.stop().await;
    // The plant made `resource/models` too; the install tree is left as found.
    for directory in planted {
        std::fs::remove_dir_all(directory.parent().unwrap()).unwrap();
    }
}

/// What the stub saw, as its echo answer reports it.
async fn stub_echo(client: &mut Client, token: &str) -> serde_json::Value {
    client
        .send(
            "POST",
            "/v1/vision/api/event/page",
            Some(token),
            json_body("{}"),
        )
        .await
        .1
}

/// Reads a live body until `wanted` bytes arrived or it ended.
async fn read_live(
    response: &mut hyper::Response<hyper::body::Incoming>,
    wanted: usize,
) -> Vec<u8> {
    let mut bytes = Vec::new();
    while bytes.len() < wanted {
        let frame = tokio::time::timeout(Duration::from_secs(10), response.body_mut().frame())
            .await
            .expect("the live body stalled");
        match frame {
            Some(Ok(frame)) => {
                if let Some(data) = frame.data_ref() {
                    bytes.extend_from_slice(data);
                }
            }
            Some(Err(error)) => panic!("the live body failed: {error}"),
            None => break,
        }
    }
    bytes
}

/// LIV-1, LIV-2, LIV-5, LIV-6: a live view streams as FLV under credit, holds
/// a stream permit for its life, and a caller that leaves cancels it.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn live_views_stream_through_the_service() {
    let site = Site::with_stub("normal", |fixture| {
        let mut settings = fixture.control.settings();
        settings.serve.vision_max_streams = 1;
        fixture
            .control
            .set_settings(&fixture.configure_admin, settings)
            .unwrap();
    });
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut live_client = running.client().await;
    let live_bearer = format!("Bearer {}", live_client.login("observer").await);
    let mut other = running.client().await;
    let operator = other.login("operator").await;
    let mut admin_client = running.client().await;
    let admin = admin_client.login("configure-admin").await;
    let seen_before = stub_echo(&mut admin_client, &admin).await["seen"]
        .as_u64()
        .unwrap();

    // A person without ViewVision is refused before the worker hears of it.
    let mut security_client = running.client().await;
    let body = serde_json::json!({
        "name": anet_test_support::SECURITY_ADMIN,
        "password": anet_test_support::SECURITY_ADMIN_PASSWORD,
    })
    .to_string();
    let (status, value, _) = security_client
        .send("POST", "/v1/login", None, json_body(&body))
        .await;
    assert_eq!(status, 200, "{value}");
    let security_admin = value["token"].as_str().unwrap().to_string();
    let (status, value, _) = security_client
        .send(
            "GET",
            "/v1/vision/live/cam/77777.flv",
            Some(&security_admin),
            None,
        )
        .await;
    assert_eq!(status, 403, "{value}");

    for malformed in [
        "/v1/vision/live/cam/77777",
        "/v1/vision/live/cam/.flv",
        "/v1/vision/live/cam/a.b.flv",
        "/v1/vision/live/c%2Fd/77777.flv",
    ] {
        let (status, value, _) = other.send("GET", malformed, Some(&operator), None).await;
        assert_eq!(
            (status, value["error"]["type"].as_str()),
            (404, Some("unknown_live_view")),
            "{malformed}"
        );
    }
    let seen = stub_echo(&mut admin_client, &admin).await["seen"]
        .as_u64()
        .unwrap();
    assert_eq!(
        seen,
        seen_before + 1,
        "malformed names never reach the worker"
    );

    let mut live = live_client
        .request(
            "GET",
            "/v1/vision/live/cam/77777.flv",
            &[("authorization", &live_bearer)],
            None,
        )
        .await;
    assert_eq!(live.status(), 200);
    assert_eq!(live.headers()["content-type"], "video/x-flv");
    assert_eq!(live.headers()["cache-control"], "no-store");
    assert_eq!(live.headers()["x-content-type-options"], "nosniff");
    assert!(live.headers().get("content-length").is_none());
    let expected = b"FLV\x01\x01tag-77777-1;tag-77777-2;tag-77777-3;";
    let bytes = read_live(&mut live, expected.len()).await;
    assert_eq!(&bytes[..expected.len()], expected);

    let (status, value, _) = other
        .send("GET", "/v1/vision/live/cam/-.flv", Some(&operator), None)
        .await;
    assert_eq!(
        (status, value["error"]["type"].as_str()),
        (503, Some("vision_streams_full")),
        "a live view holds its stream permit"
    );

    drop(live);
    drop(live_client);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let value = stub_echo(&mut admin_client, &admin).await;
        if value["cancelled"].as_array().unwrap().len() == 1 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the live view was not cancelled: {value}"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    let mut no_task = other
        .request(
            "GET",
            "/v1/vision/live/cam/-.flv",
            &[("authorization", &format!("Bearer {operator}"))],
            None,
        )
        .await;
    assert_eq!(no_task.status(), 200, "the permit came back");
    let expected = b"FLV\x01\x01tag--1;";
    assert_eq!(
        &read_live(&mut no_task, expected.len()).await[..expected.len()],
        expected
    );
    drop(no_task);
    drop(other);
    tokio::time::sleep(Duration::from_millis(500)).await;

    let mut client = running.client().await;
    let engineer = client.login("engineer").await;
    let (status, value, _) = client
        .send(
            "GET",
            "/v1/vision/live/missing/1.flv",
            Some(&engineer),
            None,
        )
        .await;
    assert_eq!(
        (status, value["error"]["type"].as_str()),
        (404, Some("unknown_live_view"))
    );
    let (status, value, _) = client
        .send("GET", "/v1/vision/live/busy/1.flv", Some(&engineer), None)
        .await;
    assert_eq!(
        (status, value["error"]["type"].as_str()),
        (503, Some("vision_worker_busy"))
    );
    let (status, _, response) = client
        .send("GET", "/v1/vision/live/ending/1.flv", Some(&engineer), None)
        .await;
    assert_eq!(status, 200);
    assert_eq!(
        response.body.as_ref(),
        b"FLV\x01\x01tag-1-1;tag-1-2;tag-1-3;",
        "a stopped view ends the body"
    );
    running.stop().await;
}

/// LIV-2: a live piece sent without credit ends the worker as a violation.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs ANET_TEST_VISION_CGROUP"]
async fn a_live_piece_without_credit_ends_the_worker() {
    let site = Site::with_stub("normal", |_| {});
    let running = Running::start(&site).await;
    running.wait_until_serving(Duration::from_secs(20)).await;
    let mut client = running.client().await;
    let observer = client.login("observer").await;
    let mut live = client
        .request(
            "GET",
            "/v1/vision/live/eager/1.flv",
            &[("authorization", &format!("Bearer {observer}"))],
            None,
        )
        .await;
    if live.status() == 200 {
        assert!(
            read_live(&mut live, 1).await.is_empty(),
            "no byte sent without credit reaches the caller"
        );
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(event) = site
            .events_named(&running.log, "vision_worker_exited")
            .first()
        {
            let recorded = event["fields"]["reason"].as_str().unwrap();
            assert!(recorded.contains("without credit"), "{recorded}");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the worker was not ended for the violation"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    running.stop().await;
}
