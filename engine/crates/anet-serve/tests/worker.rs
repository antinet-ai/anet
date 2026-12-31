//! The worker engine (specs/0028) on the signed test model: what the load
//! records, what the worker holds, what happens when it is killed, and the
//! worker executable driven by hand. Needs `TEST_MODEL`. The cgroup tests
//! run on Linux when `ANET_TEST_WORKER_CGROUP` names a writable cgroup
//! directory. On Windows the worker's channel is its standard input and
//! output (specs/0028, WRK-2), which the hand-driven tests drive as pipes.

mod common;

use anet_host::{ProcessIdentity, ProcessWatch, ProcessWatchError};
use anet_serve::worker::protocol::{
    PROTOCOL_VERSION, Packet, PacketLimits, ProtocolError, ServiceMessage, WireIdentity,
    WorkerMessage, read_packet, write_packet,
};
use anet_serve::{ServeConfig, ServeError, Service, WorkerConfig};
use anet_test_support::{SIGNED_MODEL_NAME as MODEL_NAME, SignedModelSite as Site};
use common::{Running, events_named};
use http_body_util::BodyExt;
use std::num::NonZeroU32;
#[cfg(unix)]
use std::os::fd::OwnedFd;
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const WORKER_EXECUTABLE: &str = env!("CARGO_BIN_EXE_anet-worker");
const LARGE_BUDGET: u64 = 16 << 30;
const LIMITS: PacketLimits = PacketLimits {
    max_bytes: 1 << 20,
    max_parts: 2,
};

fn worker_config(site: &Site, memory_bytes: u64) -> ServeConfig {
    let mut config = common::config(site, memory_bytes);
    config.worker = Some(WorkerConfig {
        executable: PathBuf::from(WORKER_EXECUTABLE),
        cgroup_directory: None,
    });
    config
}

fn in_process_config(site: &Site, memory_bytes: u64) -> ServeConfig {
    let mut config = common::config(site, memory_bytes);
    config.worker = None;
    config
}

fn chat(content: &str, max_tokens: u32) -> serde_json::Value {
    serde_json::json!({
        "model": MODEL_NAME,
        "messages": [{ "role": "user", "content": content }],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": { "enable_thinking": false }
    })
}

fn field_u64(event: &serde_json::Value, name: &str) -> u64 {
    event["fields"][name]
        .as_u64()
        .unwrap_or_else(|| panic!("{name} is not a number in {event}"))
}

/// The identity `worker_started` recorded for its `index`-th worker.
fn started_worker(site: &Site, running: &Running, index: usize) -> ProcessIdentity {
    let started = events_named(site, &running.log, "worker_started");
    let event = started
        .get(index)
        .unwrap_or_else(|| panic!("no worker_started number {index} in {started:?}"));
    ProcessIdentity::new(
        u32::try_from(field_u64(event, "process")).unwrap(),
        field_u64(event, "creation_stamp"),
    )
    .unwrap()
}

fn assert_gone(identity: ProcessIdentity) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match ProcessWatch::new(identity) {
            Err(ProcessWatchError::Stale { .. }) => return,
            Ok(mut watch) => {
                if watch
                    .wait_until(Instant::now() + Duration::from_millis(100))
                    .unwrap()
                {
                    return;
                }
            }
            Err(error) => panic!("the worker could not be watched: {error}"),
        }
        assert!(Instant::now() < deadline, "the worker is still running");
    }
}

fn event_names(site: &Site, running: &Running) -> Vec<String> {
    common::records(site, &running.log)
        .iter()
        .map(|record| record["event"].as_str().unwrap().to_string())
        .collect()
}

/// WRK-4, WRK-11: a load through the worker leaves the records an
/// in-process load leaves, with the worker's start before them, its
/// process in the load record and its stop at the end.
#[tokio::test]
async fn a_worker_load_is_recorded_like_an_in_process_one() {
    let load = serde_json::json!({ "model": MODEL_NAME });

    let plain_site = Site::prepare(|_| {});
    let plain = Running::start(in_process_config(&plain_site, LARGE_BUDGET)).await;
    let (status, body) = plain
        .connect()
        .await
        .request("POST", "/v1/models/load", Some(load.clone()))
        .await;
    assert_eq!(status, 200, "{body}");
    let plain_names = event_names(&plain_site, &plain);
    let plain_loaded = events_named(&plain_site, &plain.log, "model_loaded");
    plain.stop().await;

    let site = Site::prepare(|_| {});
    let running = Running::start(worker_config(&site, LARGE_BUDGET)).await;
    let (status, body) = running
        .connect()
        .await
        .request("POST", "/v1/models/load", Some(load))
        .await;
    assert_eq!(status, 200, "{body}");
    let names = event_names(&site, &running);
    let without_worker: Vec<&String> = names
        .iter()
        .filter(|name| !name.starts_with("worker_"))
        .collect();
    assert_eq!(without_worker, plain_names.iter().collect::<Vec<_>>());

    let worker = started_worker(&site, &running, 0);
    let started = &events_named(&site, &running.log, "worker_started")[0];
    let executable = std::fs::read(WORKER_EXECUTABLE).unwrap();
    assert_eq!(
        started["fields"]["executable"],
        anet_trust::Sha256Digest::of_bytes(&executable).to_string()
    );
    // On Windows the worker always runs in a job object capped at the
    // engine's budget (WRK-12); elsewhere only a site's cgroup caps it.
    #[cfg(windows)]
    assert_eq!(
        started["fields"]["cap"],
        format!("job_object memory {LARGE_BUDGET}")
    );
    #[cfg(not(windows))]
    assert_eq!(started["fields"]["cap"], "none");
    let loaded = events_named(&site, &running.log, "model_loaded");
    assert_eq!(loaded.len(), 1, "{loaded:?}");
    assert_eq!(
        field_u64(&loaded[0], "worker_process"),
        u64::from(worker.process_id())
    );
    for name in ["bundle", "role", "kind", "version", "signer", "device"] {
        assert_eq!(
            loaded[0]["fields"][name], plain_loaded[0]["fields"][name],
            "{name}"
        );
    }
    assert!(plain_loaded[0]["fields"]["worker_process"].is_null());
    let position = |name: &str| names.iter().position(|event| event == name).unwrap();
    assert!(position("worker_started") < position("model_loaded"));

    let log = std::sync::Arc::clone(&running.log);
    running.stop().await;
    let after = common::records(&site, &log);
    let stopped: Vec<&serde_json::Value> = after
        .iter()
        .filter(|record| record["event"] == "worker_stopped")
        .collect();
    assert_eq!(stopped.len(), 1, "{after:?}");
    assert_eq!(
        field_u64(stopped[0], "process"),
        u64::from(worker.process_id())
    );
    assert!(
        after
            .iter()
            .all(|record| record["event"] != "worker_exited")
    );
    assert_gone(worker);
}

/// WRK-4: the budget refuses in the service, before any worker exists.
#[tokio::test]
async fn a_load_the_budget_refuses_starts_no_worker() {
    let site = Site::prepare(|_| {});
    let running = Running::start(worker_config(&site, 64 << 20)).await;
    let mut connection = running.connect().await;
    let (status, body) = connection
        .request("POST", "/v1/chat/completions", Some(chat("Say hello.", 4)))
        .await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["type"], "budget");
    assert!(events_named(&site, &running.log, "worker_started").is_empty());
    let (status, state) = connection.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["reserved_bytes"], 0);
    running.stop().await;
}

/// WRK-6: the same request gives the same text from both engines.
#[tokio::test]
async fn both_engines_give_the_same_answer() {
    let mut answers = Vec::new();
    for worker in [false, true] {
        let site = Site::prepare(|_| {});
        let config = if worker {
            worker_config(&site, LARGE_BUDGET)
        } else {
            in_process_config(&site, LARGE_BUDGET)
        };
        let running = Running::start(config).await;
        let (status, body) = running
            .connect()
            .await
            .request(
                "POST",
                "/v1/chat/completions",
                Some(chat("Name three colours of the rainbow.", 24)),
            )
            .await;
        assert_eq!(status, 200, "{body}");
        answers.push((
            body["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .to_string(),
            body["usage"].clone(),
            body["choices"][0]["finish_reason"].clone(),
        ));
        running.stop().await;
    }
    assert!(!answers[0].0.is_empty());
    assert_eq!(answers[0], answers[1]);
}

/// specs/0015 SRV-25: both engines draw with the request's seed, and a
/// request without one draws its own.
#[tokio::test]
async fn both_engines_draw_with_the_seed_of_the_request() {
    let mut drawn_by_engine = Vec::new();
    for worker in [false, true] {
        let site = Site::prepare(|_| {});
        let config = if worker {
            worker_config(&site, LARGE_BUDGET)
        } else {
            in_process_config(&site, LARGE_BUDGET)
        };
        let running = Running::start(config).await;
        let mut connection = running.connect().await;
        let mut seeded = Vec::new();
        let mut unseeded = Vec::new();
        for seed in [Some(1), Some(2), Some(3), Some(4), None, None, None, None] {
            let mut request = chat("Write one sentence about any animal.", 24);
            request["temperature"] = serde_json::json!(1.5);
            request["seed"] = serde_json::json!(seed);
            let (status, body) = connection
                .request("POST", "/v1/chat/completions", Some(request))
                .await;
            assert_eq!(status, 200, "{body}");
            let answer = body["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .to_string();
            match seed {
                Some(_) => seeded.push(answer),
                None => unseeded.push(answer),
            }
        }
        for answers in [&seeded, &unseeded] {
            let different: std::collections::HashSet<&String> = answers.iter().collect();
            assert!(different.len() > 1, "worker {worker}: {answers:?}");
        }
        drawn_by_engine.push(seeded);
        running.stop().await;
    }
    assert_eq!(drawn_by_engine[0], drawn_by_engine[1]);
}

/// specs/0063 PCH-8: the worker drops a gone principal's cached prefixes
/// when the service tells it to.
#[tokio::test]
async fn a_worker_drops_the_cached_prefixes_of_a_gone_principal() {
    let site = Site::prepare(|_| {});
    let running = Running::start(worker_config(&site, LARGE_BUDGET)).await;
    let request = serde_json::json!({
        "model": MODEL_NAME,
        "instructions": "You are a helpful assistant.",
        "input": "Name one kind of pump. Answer with one word.",
        "max_output_tokens": 16,
        "temperature": 0,
        "chat_template_kwargs": { "enable_thinking": false }
    });
    let cached_tokens = |body: &serde_json::Value| {
        body["usage"]["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
    };
    let mut connection = running.connect().await;

    for _ in 0..2 {
        let (status, body) = connection
            .request("POST", "/v1/responses", Some(request.clone()))
            .await;
        assert_eq!(status, 200, "{body}");
    }
    let (status, repeated) = connection
        .request("POST", "/v1/responses", Some(request.clone()))
        .await;
    assert_eq!(status, 200, "{repeated}");
    assert!(cached_tokens(&repeated) > 0, "{repeated}");

    let gone = running.engine.forget_owners(&|_| true).unwrap();
    assert_eq!(gone.len(), 1, "{gone:?}");
    let (status, after) = connection
        .request("POST", "/v1/responses", Some(request))
        .await;
    assert_eq!(status, 200, "{after}");
    assert_eq!(cached_tokens(&after), 0, "{after}");
    running.stop().await;
}

/// The worker's open descriptors as the paths they name.
#[cfg(target_os = "linux")]
fn open_files(process_id: u32) -> Vec<String> {
    std::fs::read_dir(format!("/proc/{process_id}/fd"))
        .unwrap()
        .filter_map(|entry| std::fs::read_link(entry.unwrap().path()).ok())
        .map(|target| target.to_string_lossy().into_owned())
        .collect()
}

/// WRK-2, WRK-3, WRK-5 on Linux: the worker was started with no argument
/// and no environment, holds a socket and no listener, has no file of the
/// engine's state open, and maps nothing of the site. Where the build
/// repacks the model's weights the worker read the sealed copy it was
/// handed and holds none of it; otherwise it maps that copy (specs/0126,
/// MOE-17).
#[cfg(target_os = "linux")]
#[tokio::test]
async fn the_worker_holds_the_model_and_nothing_of_the_engine() {
    let site = Site::prepare(|_| {});
    let running = Running::start(worker_config(&site, LARGE_BUDGET)).await;
    let (status, body) = running
        .connect()
        .await
        .request("POST", "/v1/chat/completions", Some(chat("Say hello.", 4)))
        .await;
    assert_eq!(status, 200, "{body}");
    let worker = started_worker(&site, &running, 0).process_id();

    let command_line = std::fs::read(format!("/proc/{worker}/cmdline")).unwrap();
    let arguments: Vec<&[u8]> = command_line
        .split(|byte| *byte == 0)
        .filter(|argument| !argument.is_empty())
        .collect();
    assert_eq!(arguments, [WORKER_EXECUTABLE.as_bytes()]);
    assert!(
        std::fs::read(format!("/proc/{worker}/environ"))
            .unwrap()
            .is_empty()
    );

    let files = open_files(worker);
    let workspace = site
        .store_root
        .parent()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    for file in &files {
        assert!(!file.starts_with(&workspace), "the worker has {file} open");
    }
    assert!(
        files.iter().any(|file| file.starts_with("socket:")),
        "{files:?}"
    );

    let maps = std::fs::read_to_string(format!("/proc/{worker}/maps")).unwrap();
    let maps_the_copy = maps.contains("memfd:anet-bundle-file");
    if common::build_repacks_the_test_model() {
        assert!(!maps_the_copy, "the worker maps the sealed copy it read");
        assert!(
            !files
                .iter()
                .any(|file| file.contains("memfd:anet-bundle-file")),
            "the worker holds the sealed copy it read: {files:?}"
        );
    } else {
        assert!(
            maps_the_copy,
            "the model is not mapped from its sealed copy"
        );
    }
    assert!(
        !maps.contains(&workspace),
        "the worker maps a file of the site"
    );
    running.stop().await;
}

async fn wait_for_generation(connection: &mut common::Connection) {
    for _ in 0..500 {
        let (status, state) = connection.request("GET", "/v1/status", None).await;
        assert_eq!(status, 200, "{state}");
        if state["loaded"]
            .as_array()
            .unwrap()
            .iter()
            .any(|model| model["in_flight"].as_u64().unwrap() > 0)
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("no generation started");
}

#[cfg(unix)]
fn kill(identity: ProcessIdentity) {
    let process_id = libc::pid_t::try_from(identity.process_id()).unwrap();
    assert_eq!(unsafe { libc::kill(process_id, libc::SIGKILL) }, 0);
}

#[cfg(windows)]
fn kill(identity: ProcessIdentity) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_TERMINATE, TerminateProcess};
    let process = unsafe { OpenProcess(PROCESS_TERMINATE, 0, identity.process_id()) };
    assert!(!process.is_null(), "{}", std::io::Error::last_os_error());
    let terminated = unsafe { TerminateProcess(process, 1) };
    let error = std::io::Error::last_os_error();
    unsafe { CloseHandle(process) };
    assert_ne!(terminated, 0, "{error}");
}

/// WRK-10: a worker killed in the middle of an answer fails that request
/// with 503, gives its memory back and is recorded; the service keeps
/// answering, and the next request is served by a new worker that loaded
/// the model again.
#[tokio::test]
async fn a_killed_worker_fails_its_request_and_the_next_one_is_served() {
    let site = Site::prepare(|_| {});
    let running = Running::start(worker_config(&site, LARGE_BUDGET)).await;
    let mut control = running.connect().await;
    let (status, body) = control
        .request(
            "POST",
            "/v1/models/load",
            Some(serde_json::json!({ "model": MODEL_NAME })),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    let first_worker = started_worker(&site, &running, 0);

    let mut asking = running.connect().await;
    let long_answer = tokio::spawn(async move {
        asking
            .request(
                "POST",
                "/v1/chat/completions",
                Some(chat("Count from one to five hundred in words.", 2000)),
            )
            .await
    });
    wait_for_generation(&mut control).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    kill(first_worker);
    let (status, body) = long_answer.await.unwrap();
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["type"], "worker_exited");

    let (status, _) = control.request("GET", "/health", None).await;
    assert_eq!(status, 200);
    let (status, state) = control.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["reserved_bytes"], 0, "{state}");
    let exited = events_named(&site, &running.log, "worker_exited");
    assert_eq!(exited.len(), 1, "{exited:?}");
    assert_eq!(
        field_u64(&exited[0], "process"),
        u64::from(first_worker.process_id())
    );
    assert_eq!(exited[0]["fields"]["models"], MODEL_NAME);
    // SIGKILL on Unix; `TerminateProcess` with exit code 1 on Windows.
    let killed_status = if cfg!(windows) { "exit code: 1" } else { "9" };
    assert!(
        exited[0]["fields"]["status"]
            .as_str()
            .unwrap()
            .contains(killed_status),
        "{exited:?}"
    );
    assert_gone(first_worker);

    let (status, body) = control
        .request("POST", "/v1/chat/completions", Some(chat("Say hello.", 4)))
        .await;
    assert_eq!(status, 200, "{body}");
    let second_worker = started_worker(&site, &running, 1);
    assert_ne!(second_worker, first_worker);
    let loaded = events_named(&site, &running.log, "model_loaded");
    assert_eq!(loaded.len(), 2, "{loaded:?}");
    assert_eq!(
        field_u64(&loaded[1], "worker_process"),
        u64::from(second_worker.process_id())
    );
    let (status, state) = control.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    assert!(state["reserved_bytes"].as_u64().unwrap() > 0, "{state}");
    // specs/0199, TSC-20: a model in a worker is on its own account too.
    assert_eq!(
        state["loaded"][0]["reserved_bytes"], state["reserved_bytes"],
        "{state}"
    );

    // A streamed answer that loses its worker ends without `[DONE]`. The
    // worker is killed once the stream has sent its first event, so the
    // test holds however slowly the machine reads the prompt (a fixed wait
    // failed on Linux arm64 in Docker, 2026-12-09).
    let mut streaming = running.connect().await;
    let mut request = chat("Count from one to five hundred in words.", 2000);
    request["stream"] = serde_json::json!(true);
    let response = streaming
        .open_request("POST", "/v1/chat/completions", Some(request))
        .await;
    assert_eq!(response.status().as_u16(), 200);
    let mut body_stream = response.into_body();
    let mut received = Vec::new();
    while !String::from_utf8_lossy(&received).contains("data:") {
        let frame = body_stream
            .frame()
            .await
            .expect("the stream sends an event before it ends")
            .unwrap();
        if let Ok(data) = frame.into_data() {
            received.extend_from_slice(&data);
        }
    }
    kill(second_worker);
    let rest = body_stream.collect().await.unwrap().to_bytes();
    received.extend_from_slice(&rest);
    let body = received;
    let text = String::from_utf8_lossy(&body);
    assert!(text.contains("data:"), "{text}");
    assert!(!text.contains("[DONE]"), "{text}");
    assert_eq!(events_named(&site, &running.log, "worker_exited").len(), 2);
    running.stop().await;
}

/// WRK-1: the worker's executable must be an absolute path to a regular
/// file, and a cgroup directory is refused where there is no cgroup.
#[tokio::test]
async fn a_worker_that_cannot_be_what_it_says_is_refused_at_the_start() {
    let site = Site::prepare(|_| {});
    let refused = |worker: WorkerConfig| {
        let mut config = common::config(&site, LARGE_BUDGET);
        config.worker = Some(worker);
        match Service::open(config) {
            Err(ServeError::WorkerConfig(reason)) => reason,
            Err(other) => panic!("expected a configuration error, got {other}"),
            Ok(_) => panic!("the service opened"),
        }
    };
    assert!(
        refused(WorkerConfig {
            executable: PathBuf::from("anet-worker"),
            cgroup_directory: None,
        })
        .contains("absolute")
    );
    assert!(
        refused(WorkerConfig {
            executable: site.store_root.clone(),
            cgroup_directory: None,
        })
        .contains("regular file")
    );
    assert!(
        refused(WorkerConfig {
            executable: site.store_root.join("no-such-worker"),
            cgroup_directory: None,
        })
        .contains("inspected")
    );
    #[cfg(not(target_os = "linux"))]
    assert!(
        refused(WorkerConfig {
            executable: PathBuf::from(WORKER_EXECUTABLE),
            cgroup_directory: Some(PathBuf::from("/sys/fs/cgroup/anet")),
        })
        .contains("Linux")
    );
}

/// WRK-17: a machine too busy to start the worker at once still gets its
/// answer. The worker here is a shell script that waits before it becomes
/// the real one, so this runs on Unix.
#[cfg(unix)]
#[tokio::test]
async fn a_worker_that_is_slow_to_start_is_waited_for() {
    use std::os::unix::fs::PermissionsExt;

    let site = Site::prepare(|_| {});
    let slow_worker = site.store_root.parent().unwrap().join("slow-worker");
    std::fs::write(
        &slow_worker,
        format!("#!/bin/sh\n/bin/sleep 15\nexec '{WORKER_EXECUTABLE}'\n"),
    )
    .unwrap();
    std::fs::set_permissions(&slow_worker, std::fs::Permissions::from_mode(0o700)).unwrap();
    let mut config = common::config(&site, LARGE_BUDGET);
    config.worker = Some(WorkerConfig {
        executable: slow_worker,
        cgroup_directory: None,
    });
    let running = Running::start(config).await;
    let (status, answer) = running
        .connect()
        .await
        .request("POST", "/v1/chat/completions", Some(chat("Say hello.", 4)))
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(
        events_named(&site, &running.log, "worker_exited"),
        Vec::<serde_json::Value>::new()
    );
    running.stop().await;
}

/// WRK-17: a worker that takes the hello and exits is not waited for. It
/// reads first, so it cannot be gone before the service greets it.
#[cfg(unix)]
#[tokio::test]
async fn a_worker_that_exits_unanswered_fails_its_load_without_the_wait() {
    use std::os::unix::fs::PermissionsExt;

    let site = Site::prepare(|_| {});
    let script = site.store_root.parent().unwrap().join("leaving-worker");
    std::fs::write(
        &script,
        "#!/bin/sh\n/usr/bin/head -c 1 >/dev/null\nexit 7\n",
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
    let mut config = common::config(&site, LARGE_BUDGET);
    config.worker = Some(WorkerConfig {
        executable: script,
        cgroup_directory: None,
    });
    let running = Running::start(config).await;
    let asked = Instant::now();
    let (status, body) = running
        .connect()
        .await
        .request(
            "POST",
            "/v1/models/load",
            Some(serde_json::json!({ "model": MODEL_NAME })),
        )
        .await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["type"], "worker_exited");
    assert!(
        asked.elapsed() < Duration::from_secs(30),
        "{:?}",
        asked.elapsed()
    );
    assert_eq!(events_named(&site, &running.log, "worker_exited").len(), 1);
    running.stop().await;
}

/// WRK-7: a worker that sends a frame no worker may send is ended, the
/// load that waited on it fails with 503, the exit is recorded with the
/// violation, and the service keeps answering. The fake worker is a shell
/// script, so this runs on Unix.
#[cfg(unix)]
#[tokio::test]
async fn a_worker_that_breaks_the_protocol_is_ended() {
    use std::os::unix::fs::PermissionsExt;
    let site = Site::prepare(|_| {});
    let script = site.store_root.parent().unwrap().join("bad-worker");
    // A frame header whose kind byte is 9, written to the inherited
    // channel; `read` then waits on the channel so the process stays.
    std::fs::write(
        &script,
        "#!/bin/sh\nprintf '\\000\\000\\000\\000\\000\\000\\000\\000\\011\\000\\000\\000\\000\\000\\000\\000' >&0\nread -r line\n",
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
    let mut config = common::config(&site, LARGE_BUDGET);
    config.worker = Some(WorkerConfig {
        executable: script,
        cgroup_directory: None,
    });
    let running = Running::start(config).await;
    let mut connection = running.connect().await;
    let (status, body) = connection
        .request(
            "POST",
            "/v1/models/load",
            Some(serde_json::json!({ "model": MODEL_NAME })),
        )
        .await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["type"], "worker_exited");
    let exited = events_named(&site, &running.log, "worker_exited");
    assert_eq!(exited.len(), 1, "{exited:?}");
    assert!(
        exited[0]["fields"]["reason"]
            .as_str()
            .unwrap()
            .contains("kind 9"),
        "{exited:?}"
    );
    assert!(events_named(&site, &running.log, "model_loaded").is_empty());
    let (status, state) = connection.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["reserved_bytes"], 0);
    running.stop().await;
}

/// WRK-7 on Windows: the fake worker is `tasklist.exe`, which writes its
/// table to its standard output, the channel, as soon as it starts; the
/// service reads the first bytes as a frame header whose kind no frame may
/// have, ends the worker and keeps answering.
#[cfg(windows)]
#[tokio::test]
async fn a_worker_that_breaks_the_protocol_is_ended() {
    let system_root = PathBuf::from(std::env::var_os("SystemRoot").unwrap());
    let site = Site::prepare(|_| {});
    let mut config = common::config(&site, LARGE_BUDGET);
    config.worker = Some(WorkerConfig {
        executable: system_root.join("System32").join("tasklist.exe"),
        cgroup_directory: None,
    });
    let running = Running::start(config).await;
    let mut connection = running.connect().await;
    let (status, body) = connection
        .request(
            "POST",
            "/v1/models/load",
            Some(serde_json::json!({ "model": MODEL_NAME })),
        )
        .await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["type"], "worker_exited");
    let exited = events_named(&site, &running.log, "worker_exited");
    assert_eq!(exited.len(), 1, "{exited:?}");
    assert!(
        exited[0]["fields"]["reason"]
            .as_str()
            .unwrap()
            .contains("which no frame may have"),
        "{exited:?}"
    );
    assert!(events_named(&site, &running.log, "model_loaded").is_empty());
    let (status, state) = connection.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["reserved_bytes"], 0);
    running.stop().await;
}

/// WRK-12 on Windows: a worker that outgrows its job object's memory limit
/// is stopped by the operating system, its load fails with 503 and is
/// recorded, and the service keeps answering. The worker is the
/// `memory_hog_worker` example, which answers the hello and then commits
/// memory until the limit stops it.
#[cfg(windows)]
#[tokio::test]
async fn a_worker_over_its_job_memory_limit_is_ended() {
    // Room for the test model's load with its prefix store (specs/0065),
    // which took the load past 2 GiB.
    const BUDGET: u64 = 3 << 30;
    let examples = std::env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("examples");
    let hog = examples.join("memory_hog_worker.exe");
    assert!(hog.is_file(), "{} was not built", hog.display());
    let site = Site::prepare(|_| {});
    let mut config = common::config(&site, BUDGET);
    config.worker = Some(WorkerConfig {
        executable: hog,
        cgroup_directory: None,
    });
    let running = Running::start(config).await;
    let mut connection = running.connect().await;
    let started = Instant::now();
    let (status, body) = connection
        .request(
            "POST",
            "/v1/models/load",
            Some(serde_json::json!({ "model": MODEL_NAME })),
        )
        .await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["type"], "worker_exited");
    assert!(
        started.elapsed() < Duration::from_secs(120),
        "{:?}",
        started.elapsed()
    );
    let worker_started = &events_named(&site, &running.log, "worker_started")[0];
    assert_eq!(
        worker_started["fields"]["cap"],
        format!("job_object memory {BUDGET}")
    );
    let exited = events_named(&site, &running.log, "worker_exited");
    assert_eq!(exited.len(), 1, "{exited:?}");
    eprintln!("worker over its job memory limit: {}", exited[0]["fields"]);
    // A commit past the job's limit fails, and the worker aborts on it.
    assert_ne!(exited[0]["fields"]["status"], "exit code: 0", "{exited:?}");
    let (status, state) = connection.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["reserved_bytes"], 0);
    running.stop().await;
}

/// The worker executable driven by this test in the service's place: on
/// Unix one end of a socket pair is its standard input; on Windows its
/// standard input and output are pipes, as the service starts it.
struct HandDrivenWorker {
    child: Child,
    #[cfg(unix)]
    channel: UnixStream,
    #[cfg(windows)]
    channel: PipeChannel,
}

/// The test's end of a Windows worker's channel: writes go to the worker's
/// standard input, reads come from its standard output, and shutting down
/// the write side closes its input.
#[cfg(windows)]
struct PipeChannel {
    to_worker: Option<std::process::ChildStdin>,
    from_worker: std::process::ChildStdout,
}

#[cfg(windows)]
impl PipeChannel {
    fn shutdown(&mut self, how: std::net::Shutdown) -> std::io::Result<()> {
        if matches!(how, std::net::Shutdown::Write | std::net::Shutdown::Both) {
            self.to_worker = None;
        }
        Ok(())
    }
}

#[cfg(windows)]
impl std::io::Read for PipeChannel {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        self.from_worker.read(buffer)
    }
}

#[cfg(windows)]
impl std::io::Write for PipeChannel {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.to_worker
            .as_mut()
            .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::BrokenPipe))?
            .write(bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self.to_worker.as_mut() {
            Some(to_worker) => to_worker.flush(),
            None => Ok(()),
        }
    }
}

impl HandDrivenWorker {
    #[cfg(unix)]
    fn start() -> Self {
        let (channel, worker_end) = UnixStream::pair().unwrap();
        let child = Command::new(WORKER_EXECUTABLE)
            .env_clear()
            .stdin(Stdio::from(OwnedFd::from(worker_end)))
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        Self { child, channel }
    }

    /// As the service starts it: only `SystemRoot` in its environment.
    #[cfg(windows)]
    fn start() -> Self {
        let mut command = Command::new(WORKER_EXECUTABLE);
        command.env_clear();
        if let Some(system_root) = std::env::var_os("SystemRoot") {
            command.env("SystemRoot", system_root);
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let channel = PipeChannel {
            to_worker: child.stdin.take(),
            from_worker: child.stdout.take().unwrap(),
        };
        Self { child, channel }
    }

    fn hello(&mut self, version: u32, service: ProcessIdentity) {
        let hello = Packet::message(
            0,
            &ServiceMessage::Hello {
                version,
                memory_bytes: 1 << 30,
                threads: NonZeroU32::new(1).unwrap(),
                service: WireIdentity {
                    process_id: service.process_id(),
                    creation_stamp: service.creation_stamp(),
                },
            },
            Vec::new(),
        )
        .unwrap();
        write_packet(&mut self.channel, &hello).unwrap();
    }

    fn exit_code_within(&mut self, limit: Duration) -> Option<i32> {
        let deadline = Instant::now() + limit;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status.code();
            }
            assert!(
                Instant::now() < deadline,
                "the worker is still running after {limit:?}"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for HandDrivenWorker {
    fn drop(&mut self) {
        // The worker has exited in every test that passes.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn sleeping_process() -> Child {
    #[cfg(unix)]
    let mut command = {
        let mut command = Command::new("sleep");
        command.arg("120");
        command
    };
    #[cfg(windows)]
    let mut command = {
        let mut command = Command::new("powershell.exe");
        command.args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Start-Sleep 120",
        ]);
        command
    };
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap()
}

/// WRK-8: a worker whose channel is not a channel, or closes before a
/// hello, exits at once.
#[test]
fn a_worker_without_a_service_exits() {
    let mut no_channel = Command::new(WORKER_EXECUTABLE)
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let started = Instant::now();
    let status = no_channel.wait().unwrap();
    // On Unix a null standard input is not a socket and is refused; on
    // Windows the channel is the standard handles, and the null device
    // reads as a channel that closed, which ends the worker in order.
    #[cfg(unix)]
    assert!(!status.success());
    #[cfg(windows)]
    let _ = status;
    assert!(started.elapsed() < Duration::from_secs(5));

    let mut closed = HandDrivenWorker::start();
    closed.channel.shutdown(std::net::Shutdown::Both).unwrap();
    assert_eq!(closed.exit_code_within(Duration::from_secs(5)), Some(0));
}

/// WRK-8: a worker nobody says hello to exits at its deadline.
#[test]
fn a_worker_nobody_greets_exits_at_its_deadline() {
    let mut silent = HandDrivenWorker::start();
    let started = Instant::now();
    assert_eq!(silent.exit_code_within(Duration::from_secs(90)), Some(3));
    assert!(
        started.elapsed() >= Duration::from_secs(44),
        "{:?}",
        started.elapsed()
    );
}

/// WRK-7, WRK-8: another protocol version ends the worker; a greeted
/// worker answers with its own identity and exits in order when the
/// channel closes.
#[test]
fn a_greeted_worker_answers_and_exits_with_its_channel() {
    let this_process = ProcessIdentity::current().unwrap();

    for version in (1..PROTOCOL_VERSION).chain([PROTOCOL_VERSION + 1]) {
        let mut other_version = HandDrivenWorker::start();
        other_version.hello(version, this_process);
        assert_eq!(
            other_version.exit_code_within(Duration::from_secs(5)),
            Some(1),
            "version {version}"
        );
    }

    let mut stale_service = HandDrivenWorker::start();
    let wrong_stamp =
        ProcessIdentity::new(this_process.process_id(), this_process.creation_stamp() + 1).unwrap();
    stale_service.hello(PROTOCOL_VERSION, wrong_stamp);
    assert_eq!(
        stale_service.exit_code_within(Duration::from_secs(5)),
        Some(1)
    );

    let mut greeted = HandDrivenWorker::start();
    greeted.hello(PROTOCOL_VERSION, this_process);
    let ready = read_packet(&mut greeted.channel, &LIMITS).unwrap();
    let WorkerMessage::Ready { version, worker } = ready.parse().unwrap() else {
        panic!("the worker did not answer ready");
    };
    assert_eq!(version, PROTOCOL_VERSION);
    assert_eq!(
        ProcessIdentity::new(worker.process_id, worker.creation_stamp).unwrap(),
        ProcessIdentity::of_running(greeted.child.id()).unwrap()
    );
    greeted.channel.shutdown(std::net::Shutdown::Write).unwrap();
    assert_eq!(greeted.exit_code_within(Duration::from_secs(10)), Some(0));
    assert!(matches!(
        read_packet(&mut greeted.channel, &LIMITS),
        Err(ProtocolError::Closed)
    ));
}

/// WRK-9: the worker exits within two seconds of the service's exit even
/// though the channel stays open. The service here is a process this test
/// starts and kills, while the test itself keeps the channel.
#[test]
fn a_worker_exits_when_its_service_does_though_the_channel_is_open() {
    let mut service = sleeping_process();
    let service_identity = ProcessIdentity::of_running(service.id()).unwrap();
    let mut worker = HandDrivenWorker::start();
    worker.hello(PROTOCOL_VERSION, service_identity);
    let ready = read_packet(&mut worker.channel, &LIMITS).unwrap();
    assert!(matches!(
        ready.parse::<WorkerMessage>().unwrap(),
        WorkerMessage::Ready { .. }
    ));
    std::thread::sleep(Duration::from_millis(300));
    assert!(worker.child.try_wait().unwrap().is_none());

    service.kill().unwrap();
    let killed = Instant::now();
    service.wait().unwrap();
    assert_eq!(worker.exit_code_within(Duration::from_secs(2)), Some(0));
    assert!(killed.elapsed() < Duration::from_secs(2));
}

/// WRK-12 on Linux: the worker is in the cgroup the site named, under the
/// engine's budget, before it loads; and a cap it exceeds ends the worker
/// while the service keeps answering. Needs `ANET_TEST_WORKER_CGROUP`.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn the_worker_runs_under_the_cgroup_the_site_named() {
    let directory = PathBuf::from(
        std::env::var_os("ANET_TEST_WORKER_CGROUP")
            .expect("Set ANET_TEST_WORKER_CGROUP to a writable cgroup directory"),
    );
    let site = Site::prepare(|_| {});
    let mut config = common::config(&site, LARGE_BUDGET);
    config.worker = Some(WorkerConfig {
        executable: PathBuf::from(WORKER_EXECUTABLE),
        cgroup_directory: Some(directory.clone()),
    });
    let running = Running::start(config).await;
    let mut connection = running.connect().await;
    let (status, body) = connection
        .request("POST", "/v1/chat/completions", Some(chat("Say hello.", 4)))
        .await;
    assert_eq!(status, 200, "{body}");
    let worker = started_worker(&site, &running, 0);
    let cgroup = directory.join(format!("anet-worker-{}", worker.process_id()));
    let read = |file: &str| std::fs::read_to_string(cgroup.join(file)).unwrap();
    assert_eq!(read("memory.max").trim(), LARGE_BUDGET.to_string());
    assert!(
        read("cgroup.procs")
            .lines()
            .any(|line| line == worker.process_id().to_string())
    );
    let started = &events_named(&site, &running.log, "worker_started")[0];
    assert_eq!(
        started["fields"]["cap"],
        format!("cgroup {} memory.max {LARGE_BUDGET}", cgroup.display())
    );

    // The cap is lowered under what the worker holds in the middle of an
    // answer, as a wrong estimate would leave it. Without swap the kernel
    // cannot reclaim the worker's anonymous memory, so it ends the worker
    // inside the write to `memory.max` (measured on x86-64 Linux,
    // 2026-11-12); lowering it between answers raced the next request
    // against the service's exit handling, and the request then started a
    // new worker and was answered.
    let mut asking = running.connect().await;
    let long_answer = tokio::spawn(async move {
        asking
            .request(
                "POST",
                "/v1/chat/completions",
                Some(chat("Count from one to five hundred in words.", 2000)),
            )
            .await
    });
    wait_for_generation(&mut connection).await;
    std::fs::write(cgroup.join("memory.max"), (8u64 << 20).to_string()).unwrap();
    let (status, body) = long_answer.await.unwrap();
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["type"], "worker_exited");
    let (status, _) = connection.request("GET", "/health", None).await;
    assert_eq!(status, 200);
    let (status, state) = connection.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["reserved_bytes"], 0, "{state}");
    let exited = events_named(&site, &running.log, "worker_exited");
    assert_eq!(exited.len(), 1, "{exited:?}");
    // The kernel's out-of-memory kill is a SIGKILL.
    assert!(
        exited[0]["fields"]["status"]
            .as_str()
            .unwrap()
            .contains('9'),
        "{exited:?}"
    );
    assert!(!cgroup.exists(), "the worker's cgroup was left behind");
    running.stop().await;
}

/// WRK-12: a cgroup directory that cannot be used refuses the load, naming
/// the file, and leaves no worker.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_cgroup_that_cannot_be_used_refuses_the_load() {
    let site = Site::prepare(|_| {});
    let mut config = common::config(&site, LARGE_BUDGET);
    config.worker = Some(WorkerConfig {
        executable: PathBuf::from(WORKER_EXECUTABLE),
        cgroup_directory: Some(PathBuf::from("/sys/fs/cgroup/anet-no-such-directory")),
    });
    let running = Running::start(config).await;
    let mut connection = running.connect().await;
    let (status, body) = connection
        .request(
            "POST",
            "/v1/models/load",
            Some(serde_json::json!({ "model": MODEL_NAME })),
        )
        .await;
    assert_eq!(status, 500, "{body}");
    assert_eq!(body["error"]["type"], "worker_cap");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("anet-no-such-directory/anet-worker-"),
        "{body}"
    );
    assert!(events_named(&site, &running.log, "worker_started").is_empty());
    let (status, state) = connection.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["reserved_bytes"], 0);
    running.stop().await;
}

/// WRK-13 on Linux: while the worker generates, its inference threads are
/// in the idle scheduling class.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn the_worker_infers_in_the_idle_class() {
    const SCHED_IDLE_POLICY: &str = "5";
    const POLICY_FIELD: usize = 41;
    const FIRST_FIELD_AFTER_NAME: usize = 3;
    let site = Site::prepare(|_| {});
    let running = Running::start(worker_config(&site, LARGE_BUDGET)).await;
    let mut control = running.connect().await;
    let mut asking = running.connect().await;
    let answer = tokio::spawn(async move {
        asking
            .request(
                "POST",
                "/v1/chat/completions",
                Some(chat("Count from one to one hundred in words.", 300)),
            )
            .await
    });
    wait_for_generation(&mut control).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let worker = started_worker(&site, &running, 0).process_id();
    let mut idle_threads = 0;
    for entry in std::fs::read_dir(format!("/proc/{worker}/task")).unwrap() {
        let Ok(stat) = std::fs::read_to_string(entry.unwrap().path().join("stat")) else {
            continue;
        };
        let after_name = &stat[stat.rfind(')').unwrap() + 1..];
        let policy = after_name
            .split_whitespace()
            .nth(POLICY_FIELD - FIRST_FIELD_AFTER_NAME)
            .unwrap();
        if policy == SCHED_IDLE_POLICY {
            idle_threads += 1;
        }
    }
    // The chat worker and the compute threads it started (specs/0004,
    // CAP-6 and CAP-7); the service was given two threads.
    assert!(
        idle_threads >= 2,
        "{idle_threads} threads are in the idle class"
    );
    let (status, body) = answer.await.unwrap();
    assert_eq!(status, 200, "{body}");
    running.stop().await;
}

/// The class of `process_id` as the system reports it.
#[cfg(windows)]
fn priority_class(process_id: u32) -> u32 {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        GetPriorityClass, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    let process = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, process_id) };
    assert!(!process.is_null(), "{}", std::io::Error::last_os_error());
    let class = unsafe { GetPriorityClass(process) };
    let error = std::io::Error::last_os_error();
    unsafe { CloseHandle(process) };
    assert_ne!(class, 0, "{error}");
    class
}

/// Every thread of `process_id` with its base priority, from a snapshot.
#[cfg(windows)]
fn threads_with_base_priority(process_id: u32) -> Vec<(u32, i32)> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    assert_ne!(
        snapshot,
        INVALID_HANDLE_VALUE,
        "{}",
        std::io::Error::last_os_error()
    );
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = u32::try_from(std::mem::size_of::<THREADENTRY32>()).unwrap();
    let mut threads = Vec::new();
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process_id {
            threads.push((entry.th32ThreadID, entry.tpBasePri));
        }
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    unsafe { CloseHandle(snapshot) };
    assert!(!threads.is_empty(), "no thread of {process_id} was listed");
    threads
}

/// The memory priority of `thread_id`, or `None` for a thread that ended
/// after the snapshot that listed it.
#[cfg(windows)]
fn memory_priority(thread_id: u32) -> Option<u32> {
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_INVALID_PARAMETER};
    use windows_sys::Win32::System::Threading::{
        GetThreadInformation, MEMORY_PRIORITY_INFORMATION, OpenThread,
        THREAD_QUERY_LIMITED_INFORMATION, ThreadMemoryPriority,
    };
    let thread = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, thread_id) };
    if thread.is_null() {
        let error = std::io::Error::last_os_error();
        assert_eq!(
            error.raw_os_error(),
            Some(i32::try_from(ERROR_INVALID_PARAMETER).unwrap()),
            "{error}"
        );
        return None;
    }
    let mut information = MEMORY_PRIORITY_INFORMATION { MemoryPriority: 0 };
    let read = unsafe {
        GetThreadInformation(
            thread,
            ThreadMemoryPriority,
            (&raw mut information).cast(),
            u32::try_from(std::mem::size_of::<MEMORY_PRIORITY_INFORMATION>()).unwrap(),
        )
    };
    let error = std::io::Error::last_os_error();
    unsafe { CloseHandle(thread) };
    assert_ne!(read, 0, "{error}");
    Some(information.MemoryPriority)
}

/// specs/0029 PRI-1 to PRI-4 on Windows: the worker is created in the idle
/// class and recorded so; while it decodes, every thread it has, the
/// OpenMP runtime's among them, has a base priority of at most 4, under the
/// vendor's normal (8) and below-normal (7) threads; and the chat worker
/// thread, the only one here that enters background mode, still has its
/// lowered memory priority after the decode.
#[cfg(windows)]
#[tokio::test]
async fn the_worker_and_every_thread_it_has_run_in_the_idle_class() {
    use windows_sys::Win32::System::Threading::{IDLE_PRIORITY_CLASS, MEMORY_PRIORITY_NORMAL};
    const IDLE_CLASS_NORMAL_THREAD_BASE: i32 = 4;
    let site = Site::prepare(|_| {});
    let running = Running::start(worker_config(&site, LARGE_BUDGET)).await;
    let mut control = running.connect().await;
    let (status, body) = control
        .request(
            "POST",
            "/v1/models/load",
            Some(serde_json::json!({ "model": MODEL_NAME })),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    let worker = started_worker(&site, &running, 0);
    assert_eq!(priority_class(worker.process_id()), IDLE_PRIORITY_CLASS);
    let started = &events_named(&site, &running.log, "worker_started")[0];
    assert_eq!(started["fields"]["priority_class"], "IDLE_PRIORITY_CLASS");

    let mut asking = running.connect().await;
    let answer = tokio::spawn(async move {
        asking
            .request(
                "POST",
                "/v1/chat/completions",
                Some(chat("Count from one to five hundred in words.", 400)),
            )
            .await
    });
    wait_for_generation(&mut control).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    let during = threads_with_base_priority(worker.process_id());
    eprintln!("the worker's threads during a decode: {during:?}");
    for (thread, base) in &during {
        assert!(
            *base <= IDLE_CLASS_NORMAL_THREAD_BASE,
            "thread {thread} of the worker has base priority {base}"
        );
    }
    let in_background_mode: Vec<u32> = during
        .iter()
        .filter(|(thread, _)| {
            memory_priority(*thread).is_some_and(|priority| priority < MEMORY_PRIORITY_NORMAL)
        })
        .map(|(thread, _)| *thread)
        .collect();
    assert!(
        !in_background_mode.is_empty(),
        "no thread of the worker has a lowered memory priority"
    );
    let (status, body) = answer.await.unwrap();
    assert_eq!(status, 200, "{body}");
    for thread in in_background_mode {
        let priority = memory_priority(thread)
            .unwrap_or_else(|| panic!("the chat worker thread {thread} ended with the decode"));
        assert!(
            priority < MEMORY_PRIORITY_NORMAL,
            "thread {thread} left background mode during the decode (memory priority {priority})"
        );
    }
    running.stop().await;
}

/// specs/0029 PRI-7 on Windows: a worker that moves itself to the high
/// class, which needs no privilege, is ended when the service reads its
/// next packet; the load fails as for a broken worker, the exit names the
/// class, and the service keeps answering with nothing reserved.
#[cfg(windows)]
#[tokio::test]
async fn a_worker_that_raises_its_priority_class_is_ended() {
    let raiser = std::env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("examples")
        .join("priority_raising_worker.exe");
    assert!(raiser.is_file(), "{} was not built", raiser.display());
    let site = Site::prepare(|_| {});
    let mut config = common::config(&site, LARGE_BUDGET);
    config.worker = Some(WorkerConfig {
        executable: raiser,
        cgroup_directory: None,
    });
    let running = Running::start(config).await;
    let mut connection = running.connect().await;
    let (status, body) = connection
        .request(
            "POST",
            "/v1/models/load",
            Some(serde_json::json!({ "model": MODEL_NAME })),
        )
        .await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["type"], "worker_exited");
    let exited = events_named(&site, &running.log, "worker_exited");
    assert_eq!(exited.len(), 1, "{exited:?}");
    assert!(
        exited[0]["fields"]["reason"]
            .as_str()
            .unwrap()
            .contains("HIGH_PRIORITY_CLASS"),
        "{exited:?}"
    );
    let (status, state) = connection.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{state}");
    assert_eq!(state["reserved_bytes"], 0);
    running.stop().await;
}

/// specs/0077 EFM-12 on Windows: before each load the worker is put in the
/// class the site's `compute_priority` names, the normal class for `normal`
/// and the idle class for `idle`, and a later load follows a changed setting.
#[cfg(windows)]
#[tokio::test]
async fn the_worker_class_follows_the_compute_priority_setting() {
    use windows_sys::Win32::System::Threading::{IDLE_PRIORITY_CLASS, NORMAL_PRIORITY_CLASS};
    let site = Site::prepare(|_| {});
    let running = Running::start(worker_config(&site, LARGE_BUDGET)).await;
    let mut admin = running.connect().await;
    admin.login("configure-admin").await;
    let mut control = running.connect().await;
    let load = serde_json::json!({ "model": MODEL_NAME });
    for (priority, class) in [
        ("normal", NORMAL_PRIORITY_CLASS),
        ("idle", IDLE_PRIORITY_CLASS),
        ("normal", NORMAL_PRIORITY_CLASS),
    ] {
        let (status, mut settings) = admin.request("GET", "/v1/settings", None).await;
        assert_eq!(status, 200, "{settings}");
        settings["serve"]["compute_priority"] = serde_json::json!(priority);
        let (status, body) = admin.request("PUT", "/v1/settings", Some(settings)).await;
        assert_eq!(status, 200, "{body}");
        let (status, body) = control
            .request("POST", "/v1/models/load", Some(load.clone()))
            .await;
        assert_eq!(status, 200, "{body}");
        // An unload ends the worker, so each load starts one in the idle
        // class and moves it to the setting's class before loading.
        let started = events_named(&site, &running.log, "worker_started").len();
        let worker = started_worker(&site, &running, started - 1);
        assert_eq!(
            priority_class(worker.process_id()),
            class,
            "the worker is not in the class {priority} names"
        );
        let (status, body) = control
            .request("POST", "/v1/models/unload", Some(load.clone()))
            .await;
        assert_eq!(status, 200, "{body}");
    }
    running.stop().await;
}
