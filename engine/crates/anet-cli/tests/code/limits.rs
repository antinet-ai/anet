//! CDA-15: a model with other limits than the agent needs, while another
//! caller is being answered and while the load fails.

use crate::MODEL;
use crate::place::{Place, stderr};
use crate::stand_in::Service;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const SITES_OWN: &str = "a context of 4096 tokens";
const THE_AGENTS: &str = "a context of 32768 tokens";

/// Another caller's long answer, which ends with this.
struct LongAnswer(Child);

impl LongAnswer {
    fn begin(place: &Place, model: &str) -> Self {
        let question = "Write a long story about a lighthouse keeper, chapter by chapter.";
        let asked = serde_json::json!({
            "model": model, "stream": true, "max_tokens": 2048,
            "messages": [{ "role": "user", "content": question }],
        });
        let answer = curl(place, "/v1/chat/completions")
            .args(["-N", "-d", &asked.to_string()])
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        let answer = Self(answer);
        wait_until(|| in_flight(place, model) == Some(1));
        answer
    }
}

impl Drop for LongAnswer {
    fn drop(&mut self) {
        self.0.kill().unwrap();
        self.0.wait().unwrap();
    }
}

fn curl(place: &Place, path: &str) -> Command {
    let mut curl = Command::new("/usr/bin/curl");
    curl.args([
        "-s",
        "-H",
        "content-type: application/json",
        "--unix-socket",
    ])
    .arg(place.path("site/anet.sock"))
    .arg(format!("http://site{path}"));
    curl
}

fn curl_text(place: &Place, path: &str) -> String {
    String::from_utf8(curl(place, path).output().unwrap().stdout).unwrap()
}

fn in_flight(place: &Place, model: &str) -> Option<u64> {
    let status: serde_json::Value = serde_json::from_str(&curl_text(place, "/v1/status")).unwrap();
    let loaded = status["loaded"].as_array().unwrap().clone();
    loaded.iter().find(|running| running["name"] == model)?["in_flight"].as_u64()
}

fn wait_until(holds: impl Fn() -> bool) {
    let started = Instant::now();
    while !holds() {
        assert!(started.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn another_callers_answer_is_never_cut() {
    let place = Place::new().with_model();
    place.install("2.1.281", "exit 0");
    let run = ["code", "claude", MODEL];

    let answer = LongAnswer::begin(&place, MODEL);
    let refused = place.anet(&run);
    assert_eq!(refused.status.code(), Some(1));
    let said = stderr(&refused);
    assert!(said.contains("is answering another request"), "{said}");
    let shown = place.done(&["show", MODEL]);
    assert!(
        shown.contains(SITES_OWN) && !shown.contains(THE_AGENTS),
        "{shown}"
    );
    let unload = curl(&place, "/v1/models/unload")
        .args(["-w", "%{http_code}", "-d"])
        .arg(format!(r#"{{"model": "{MODEL}", "only_when_idle": true}}"#))
        .output()
        .unwrap();
    let unload = String::from_utf8(unload.stdout).unwrap();
    assert!(
        unload.contains("model_answering") && unload.ends_with("409"),
        "{unload}"
    );
    assert_eq!(in_flight(&place, MODEL), Some(1));
    drop(answer);
    wait_until(|| in_flight(&place, MODEL) == Some(0));

    // Only what is stored for the next load differs, so nothing is loaded.
    place.done(&run);
    let answer = LongAnswer::begin(&place, MODEL);
    place.done(&["code", "--reset", MODEL]);
    place.done(&run);
    assert_eq!(in_flight(&place, MODEL), Some(1));
    drop(answer);
    let shown = place.done(&["show", MODEL]);
    assert!(
        shown.contains(THE_AGENTS) && !shown.contains(SITES_OWN),
        "{shown}"
    );

    // A run killed between storing and loading leaves this behind.
    wait_until(|| in_flight(&place, MODEL) == Some(0));
    place.done(&["code", "--reset", MODEL]);
    place.done(&["stop", MODEL]);
    place.done(&["code", "--prepare", MODEL]);
    place.done(&run);
    assert_eq!(in_flight(&place, MODEL), Some(0));
}

#[test]
fn the_earlier_limits_come_back_when_the_load_fails() {
    const OTHER: &str = "other";
    let place = Place::new();
    place.install("2.1.281", "exit 0");
    // Room for one model with the agent's context, and for nothing beside it.
    place.done(&["setup"]);
    place.done(&["stop"]);
    let _service = Service(
        place
            .command(&["serve", "--memory-mib", "6144", "--threads", "4"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    place.wait_for("site/anet.sock");
    place.import(MODEL);
    place.import(OTHER);
    let answer = LongAnswer::begin(&place, OTHER);
    let failed = place.anet(&["code", "claude", MODEL]);
    assert_eq!(
        failed.status.code(),
        Some(1),
        "{} {}",
        stderr(&failed),
        curl_text(&place, "/v1/status")
    );
    let shown = place.done(&["show", MODEL]);
    assert!(
        shown.contains(SITES_OWN) && !shown.contains(THE_AGENTS),
        "{shown}"
    );
    assert_eq!(in_flight(&place, OTHER), Some(1));
    drop(answer);
    wait_until(|| in_flight(&place, OTHER) == Some(0));
    place.done(&["code", "claude", MODEL]);
    assert!(place.done(&["show", MODEL]).contains(THE_AGENTS));
}
