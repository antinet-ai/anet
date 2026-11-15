//! The decision loop over the socket on the sensor task (specs/0023, VEN-1
//! to VEN-11, VEN-27, VEN-29). Needs `TEST_MODEL` (the explanation model),
//! `ANET_TEST_OPENVINO_DIR` (the unpacked OpenVINO archive) and
//! `ANET_TEST_SENSOR_MODEL_DIR` (the exported sensor model), as the sensor
//! tests do.

mod common;

use anet_decide::{Platform, write_runtime_bundle};
use anet_explain::EngineBudget;
use anet_explain::llm::{ComputeDevice, get_model};
use anet_pipeline::{
    EXPLANATION_GRAMMAR, Explainer, ExplainerConfig, ExplanationRequest, ModelExplainer, Task,
    Verdict,
};
use anet_records::{Answer, DecisionRecords};
use anet_sensors::{
    NoiseFloor, PatternTask, PatternTaskConfig, ScoringModes, SensorWindow, TASK_NAME,
    UrgencyBands, WINDOW_LENGTH,
};
use anet_serve::{ServeConfig, TaskRegistration};
use anet_test_support::SignedModelSite as Site;
use anet_trust::sign::BundleSpec;
use anet_trust::{BundleKind, ModelRole, Settings, Sha256Digest};
use chrono::{DateTime, TimeZone, Utc};
use common::{Connection, Running, config, events_named, import_bundle, site_directory};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

const OPENVINO_DIR_VARIABLE: &str = "ANET_TEST_OPENVINO_DIR";
const SENSOR_MODEL_DIR_VARIABLE: &str = "ANET_TEST_SENSOR_MODEL_DIR";
const BUNDLE_FILES: [&str; 3] = ["model.xml", "model.bin", "provenance.json"];
const MODEL_ALLOWANCE: u64 = 256 << 20;
const REFERENCE_SAMPLES: usize = 2048;
const THRESHOLD: f64 = 0.5;
const EXPLANATION_MODEL: &str = "test-model";

fn directory_from(variable: &str, what: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(variable).unwrap_or_else(|| panic!("Set {variable} to {what}")))
}

/// xorshift64* with Box-Muller, as the sensor tests use.
struct Noise(u64);

impl Noise {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (bits >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let first = self.uniform().max(f64::MIN_POSITIVE);
        let second = self.uniform();
        (-2.0 * first.ln()).sqrt() * (std::f64::consts::TAU * second).cos()
    }
}

fn signal(noise: &mut Noise, count: usize, start: usize) -> Vec<f32> {
    (start..start + count)
        .map(|index| {
            let phase = std::f64::consts::TAU * index as f64 / 64.0;
            (10.0 + 3.0 * phase.sin() + 0.2 * noise.normal()) as f32
        })
        .collect()
}

fn at(minute: u32) -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2026, 11, 6, 10, minute, 0).unwrap()
}

/// The reference series, a window that continues it and a window whose
/// last 40 samples carry a burst of ±6.
struct Signals {
    reference: Vec<f32>,
    normal: Vec<f32>,
    burst: Vec<f32>,
}

fn signals() -> Signals {
    let mut noise = Noise(0x9E37_79B9_7F4A_7C15);
    let reference = signal(&mut noise, REFERENCE_SAMPLES, 0);
    let normal = signal(&mut noise, WINDOW_LENGTH, REFERENCE_SAMPLES);
    let mut burst = signal(&mut noise, WINDOW_LENGTH, REFERENCE_SAMPLES + WINDOW_LENGTH);
    for sample in &mut burst[WINDOW_LENGTH - 40..] {
        *sample += if noise.uniform() < 0.5 { -6.0 } else { 6.0 };
    }
    Signals {
        reference,
        normal,
        burst,
    }
}

fn task_config(reference: &[f32]) -> serde_json::Value {
    serde_json::json!({
        "floor": { "reference": reference, "scale": 1.0 },
        "bands": { "medium": 2.0, "high": 5.0 },
        "modes": { "forecast": true, "time": true, "frequency": false }
    })
}

fn task_settings(reference: &[f32], threshold: f64) -> serde_json::Value {
    serde_json::json!({
        "threshold": threshold,
        "model_allowance_bytes": MODEL_ALLOWANCE,
        "config": task_config(reference)
    })
}

fn case(sensor: &str, minute: u32, samples: &[f32]) -> serde_json::Value {
    serde_json::json!({
        "case": {
            "sensor": sensor,
            "next_sample_time": at(minute).to_rfc3339(),
            "samples": samples
        }
    })
}

/// A site with the records stream, the runtime and sensor bundles, and
/// the settings `configure` leaves (VEN-3).
struct DecisionSite {
    site: Site,
    records_directory: PathBuf,
}

impl DecisionSite {
    fn prepare(configure: impl FnOnce(&mut Settings)) -> Self {
        let site = Site::prepare(|fixture| {
            let mut settings = fixture.control.settings();
            configure(&mut settings);
            fixture
                .control
                .set_settings(&fixture.configure_admin, settings)
                .unwrap();
        });
        let records_directory = site_directory(&site, "records");
        {
            let opened = site.open();
            DecisionRecords::create(
                &records_directory,
                Site::site_key(),
                30,
                Arc::clone(&opened.access),
            )
            .unwrap();
        }
        let runtime_source = site.workspace.path().join("runtime-source");
        write_runtime_bundle(
            &directory_from(OPENVINO_DIR_VARIABLE, "the unpacked OpenVINO archive"),
            Platform::host().unwrap(),
            anet_decide::DeviceSet::CPU_ONLY,
            &runtime_source,
        )
        .unwrap();
        import_bundle(
            &site,
            &runtime_source,
            &BundleSpec {
                role: ModelRole::inference_runtime(),
                kind: BundleKind::Base,
                version: 1,
                base_bundle: None,
                entry: "runtime.json".to_string(),
            },
        );
        let model_source = site_directory(&site, "sensor-source");
        let export = directory_from(SENSOR_MODEL_DIR_VARIABLE, "the exported sensor model");
        for name in BUNDLE_FILES {
            std::fs::copy(export.join(name), model_source.join(name)).unwrap();
        }
        import_bundle(
            &site,
            &model_source,
            &BundleSpec {
                role: ModelRole::new(TASK_NAME).unwrap(),
                kind: BundleKind::Base,
                version: 1,
                base_bundle: None,
                entry: "model.xml".to_string(),
            },
        );
        Self {
            site,
            records_directory,
        }
    }

    fn config(&self) -> ServeConfig {
        let mut config = config(&self.site, 16 << 30);
        config.records_directory = Some(self.records_directory.clone());
        config.tasks = vec![TaskRegistration::of::<PatternTask>()];
        config
    }
}

fn matches_grammar(text: &str) -> bool {
    let sentences: Vec<&str> = text.split(". ").collect();
    !text.is_empty()
        && sentences.len() <= 3
        && text
            .chars()
            .all(|c| !c.is_control() && !matches!(c, '*' | '#' | '`' | '<' | '>' | '|'))
        && text.ends_with(['.', '!', '?'])
        && EXPLANATION_GRAMMAR.starts_with("root ::= sentence")
}

async fn decide(client: &mut Connection, body: serde_json::Value) -> (u16, serde_json::Value) {
    client
        .request(
            "POST",
            &format!("/v1/tasks/{TASK_NAME}/decisions"),
            Some(body),
        )
        .await
}

fn explanation_path(id: &str) -> String {
    format!("/v1/tasks/{TASK_NAME}/decisions/{id}/explanation")
}

fn actions_path(id: &str) -> String {
    format!("/v1/tasks/{TASK_NAME}/decisions/{id}/actions")
}

/// One process loads one decision runtime, from one store, so the whole
/// loop runs as phases on one site and one service: the listing and the
/// loads, the decisions with their explanations, actions and records, and
/// the explainer's refusals; the in-process comparison runs once the
/// service has released the site.
#[tokio::test]
async fn the_decision_loop_runs_over_the_socket() {
    let signals = signals();
    let site = DecisionSite::prepare(|settings| {
        settings.serve.keep_alive_seconds = 0;
    });
    let running = Running::start(site.config()).await;
    tasks_are_listed_configured_loaded_and_unloaded(&signals, &site, &running).await;
    let (calm_request, calm_text, marker_sensor) =
        decisions_are_recorded_and_explained(&signals, &site, &running).await;
    a_task_on_a_device_the_runtime_does_not_have_is_refused(&signals, &site, &running).await;
    the_engine_explainer_refuses_what_does_not_fit_and_waits_its_turn(&signals, &site, &running)
        .await;
    let log = Arc::clone(&running.log);
    running.stop().await;
    drop(log);
    nothing_of_a_case_reaches_a_file(&site, marker_sensor, &calm_text);
    // The model explainer blocks on its worker, which tokio forbids on a
    // runtime thread, so it runs on a thread of its own.
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                the_in_process_explainer_gives_the_same_text(&site, &calm_request, &calm_text)
            })
            .join()
            .unwrap();
    });
}

/// VEN-1, VEN-2, VEN-3, VEN-11, VEN-29: the listing before and after the
/// settings, the loads and their refusals, the pinned explanation model,
/// the settings route, the unload.
async fn tasks_are_listed_configured_loaded_and_unloaded(
    signals: &Signals,
    site: &DecisionSite,
    running: &Running,
) {
    let mut product = running.connect().await;

    let (status, body) = product.request("GET", "/v1/tasks", None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["data"][0]["name"], TASK_NAME);
    assert_eq!(body["data"][0]["configured"], false);
    assert_eq!(body["data"][0]["threshold"], serde_json::Value::Null);
    assert_eq!(body["data"][0]["loaded"], false);
    assert!(body["data"][0]["bundle"]["digest"].is_string(), "{body}");
    assert_eq!(body["data"][0]["bundle"]["version"], 1);

    let load_path = format!("/v1/tasks/{TASK_NAME}/load");
    let (status, body) = product.request("POST", &load_path, None).await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body["error"]["type"], "task_not_ready");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no task settings")
    );

    // The settings route (VEN-11).
    let mut engineer = running.connect().await;
    engineer.login("engineer").await;
    let (status, body) = engineer.request("GET", "/v1/settings", None).await;
    assert_eq!(status, 403, "{body}");
    let mut admin = running.connect().await;
    admin.login("configure-admin").await;
    let (status, mut settings) = admin.request("GET", "/v1/settings", None).await;
    assert_eq!(status, 200, "{settings}");
    assert_eq!(settings["tasks"], serde_json::json!({}));
    let mut unknown = settings.clone();
    unknown["serve"]["unknown_field"] = serde_json::json!(1);
    let (status, body) = admin.request("PUT", "/v1/settings", Some(unknown)).await;
    assert_eq!(status, 400, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("unknown_field"),
        "{body}"
    );
    let mut out_of_range = settings.clone();
    out_of_range["tasks"][TASK_NAME] = task_settings(&signals.reference, 1.5);
    let (status, body) = admin
        .request("PUT", "/v1/settings", Some(out_of_range))
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["type"], "settings");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("threshold"),
        "{body}"
    );
    settings["tasks"][TASK_NAME] = task_settings(&signals.reference, THRESHOLD);
    let (status, body) = admin
        .request("PUT", "/v1/settings", Some(settings.clone()))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["tasks"][TASK_NAME]["threshold"], THRESHOLD);
    assert_eq!(
        events_named(&site.site, &running.log, "settings_changed").len(),
        2
    );

    let (status, body) = product.request("POST", &load_path, None).await;
    assert_eq!(status, 404, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no explanation model"),
        "{body}"
    );
    settings["serve"]["explanation_model"] = serde_json::json!(EXPLANATION_MODEL);
    let (status, body) = admin
        .request("PUT", "/v1/settings", Some(settings.clone()))
        .await;
    assert_eq!(status, 200, "{body}");

    let mut observer = running.connect().await;
    observer.login("observer").await;
    let (status, body) = observer.request("POST", &load_path, None).await;
    assert_eq!(status, 403, "{body}");
    assert_eq!(body["error"]["type"], "refused");

    let (status, body) = product.request("POST", &load_path, None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["name"], TASK_NAME);
    assert_eq!(body["loaded"], true);
    assert_eq!(body["threshold"], THRESHOLD);
    assert!(body["model"]["digest"].is_string(), "{body}");
    assert!(body["runtime_digest"].is_string(), "{body}");
    assert_eq!(body["explanation_model"], EXPLANATION_MODEL);
    assert_eq!(
        events_named(&site.site, &running.log, "runtime_loaded").len(),
        1
    );
    assert_eq!(
        events_named(&site.site, &running.log, "model_loaded").len(),
        2
    );
    let loaded = events_named(&site.site, &running.log, "task_loaded");
    assert_eq!(loaded.len(), 1, "{loaded:?}");
    assert_eq!(loaded[0]["fields"]["task"], TASK_NAME);
    assert_eq!(loaded[0]["fields"]["explanation_model"], EXPLANATION_MODEL);
    let (status, body) = product.request("POST", &load_path, None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        events_named(&site.site, &running.log, "model_loaded").len(),
        2
    );
    let (status, body) = product.request("GET", "/v1/tasks", None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["data"][0]["loaded"], true);
    assert_eq!(body["data"][0]["configured"], true);
    assert_eq!(body["data"][0]["threshold"], THRESHOLD);
    assert_eq!(body["data"][0]["device"], "cpu");

    // The explanation model is pinned (VEN-29).
    tokio::time::sleep(Duration::from_secs(3)).await;
    let (status, body) = product.request("GET", "/v1/status", None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["loaded"][0]["name"], EXPLANATION_MODEL, "{body}");
    assert_eq!(body["loaded"][0]["pinned"], true, "{body}");
    let (status, body) = engineer
        .request(
            "POST",
            "/v1/models/unload",
            Some(serde_json::json!({ "model": EXPLANATION_MODEL })),
        )
        .await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body["error"]["type"], "model_pinned");
    assert!(events_named(&site.site, &running.log, "model_unloaded").is_empty());

    // Settings that do not build the task are named at load (VEN-1).
    let unload_path = format!("/v1/tasks/{TASK_NAME}/unload");
    let (status, body) = product.request("POST", &unload_path, None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["unloaded"], true);
    assert_eq!(
        events_named(&site.site, &running.log, "task_unloaded").len(),
        1
    );
    let mut broken = settings.clone();
    broken["tasks"][TASK_NAME]["config"]["floor"]["scale"] = serde_json::json!(0.0);
    let (status, body) = admin.request("PUT", "/v1/settings", Some(broken)).await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = product.request("POST", &load_path, None).await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body["error"]["type"], "task_not_ready");
    assert!(
        body["error"]["message"].as_str().unwrap().contains("floor"),
        "{body}"
    );
    let (status, body) = decide(&mut product, case("TIC-101", 1, &signals.normal)).await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body["error"]["type"], "task_not_loaded");
    let (status, body) = product.request("POST", &unload_path, None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["unloaded"], false);

    // Unpinned, the keep-alive of zero unloads the explanation model.
    let mut unloaded = Vec::new();
    for _ in 0..30 {
        unloaded = events_named(&site.site, &running.log, "model_unloaded");
        if !unloaded.is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    // Once after the task's unload, and once more after the load that its
    // broken settings refused, which had pinned and unpinned the model.
    assert!(!unloaded.is_empty(), "{unloaded:?}");
    for event in &unloaded {
        assert_eq!(event["fields"]["model"], EXPLANATION_MODEL);
        assert_eq!(event["fields"]["reason"], "idle");
    }
}

/// Replaces the site settings as the ConfigureAdmin, over the socket.
async fn put_settings(running: &Running, change: impl FnOnce(&mut serde_json::Value)) {
    let mut admin = running.connect().await;
    admin.login("configure-admin").await;
    let (status, mut settings) = admin.request("GET", "/v1/settings", None).await;
    assert_eq!(status, 200, "{settings}");
    change(&mut settings);
    let (status, body) = admin.request("PUT", "/v1/settings", Some(settings)).await;
    assert_eq!(status, 200, "{body}");
}

/// VEN-4 to VEN-7, VEN-9: decisions, explanations, actions and the
/// records. Returns what the in-process comparison needs.
async fn decisions_are_recorded_and_explained(
    signals: &Signals,
    site: &DecisionSite,
    running: &Running,
) -> (ExplanationRequest, String, &'static str) {
    put_settings(running, |settings| {
        settings["tasks"][TASK_NAME] = task_settings(&signals.reference, THRESHOLD);
        settings["serve"]["max_retained_explanations"] = serde_json::json!(2);
    })
    .await;
    let mut product = running.connect().await;
    let (status, body) = product
        .request("POST", &format!("/v1/tasks/{TASK_NAME}/load"), None)
        .await;
    assert_eq!(status, 200, "{body}");
    let model_digest = body["model"]["digest"].as_str().unwrap().to_string();
    let marker_sensor = "MARKER-SENSOR-5e2d";

    // A calm window sits near half the floor, so its confidence is below
    // the threshold and it goes to a person; the burst is certain.
    let (status, calm) = decide(&mut product, case(marker_sensor, 1, &signals.normal)).await;
    assert_eq!(status, 200, "{calm}");
    assert_eq!(calm["task"], TASK_NAME);
    assert_eq!(calm["route"], "to_person", "{calm}");
    assert_eq!(calm["answer"]["label"], "not-real");
    assert_eq!(calm["answer"]["attributes"]["urgency"], "none");
    assert_eq!(calm["threshold"], THRESHOLD);
    assert_eq!(calm["model"]["digest"], model_digest);
    assert!(calm["runtime_digest"].is_string());
    assert!(calm["confidence"].as_f64().unwrap() < THRESHOLD, "{calm}");
    assert!(calm["time"].as_str().unwrap().contains('T'));
    let calm_id = calm["id"].as_str().unwrap().to_string();
    assert_eq!(calm_id.len(), 64);
    let (status, burst) = decide(&mut product, case(marker_sensor, 2, &signals.burst)).await;
    assert_eq!(status, 200, "{burst}");
    assert_eq!(burst["route"], "advice", "{burst}");
    assert_eq!(burst["answer"]["label"], "real");
    assert_eq!(burst["answer"]["attributes"]["urgency"], "high");
    assert!(burst["confidence"].as_f64().unwrap() > 0.8, "{burst}");
    let burst_id = burst["id"].as_str().unwrap().to_string();

    // Bad cases are refused naming the field, with nothing recorded.
    let head_before = running.log.head().unwrap().seq;
    let refused = |mut client: Connection, body: serde_json::Value| async move {
        let (status, answer) = decide(&mut client, body).await;
        assert_eq!(status, 400, "{answer}");
        assert_eq!(answer["error"]["type"], "bound", "{answer}");
        answer["error"]["message"].as_str().unwrap().to_string()
    };
    let short = refused(
        running.connect().await,
        case("TIC-101", 3, &signals.normal[..WINDOW_LENGTH - 1]),
    )
    .await;
    assert!(short.contains("case") && short.contains("512"), "{short}");
    let mut not_numbers = case("TIC-101", 3, &signals.normal);
    not_numbers["case"]["samples"][7] = serde_json::json!("seven");
    assert!(
        refused(running.connect().await, not_numbers)
            .await
            .contains("case")
    );
    let mut bad_time = case("TIC-101", 3, &signals.normal);
    bad_time["case"]["next_sample_time"] = serde_json::json!("yesterday");
    assert!(
        refused(running.connect().await, bad_time)
            .await
            .contains("next_sample_time")
    );
    assert!(
        refused(running.connect().await, serde_json::json!({}))
            .await
            .contains("case")
    );
    let refusals = events_named(&site.site, &running.log, "request_refused");
    assert_eq!(refusals.len(), 4, "{refusals:?}");
    let mut operator = running.connect().await;
    operator.login("operator").await;
    let (status, body) = decide(&mut operator, case("TIC-101", 3, &signals.normal)).await;
    assert_eq!(status, 403, "{body}");
    assert_eq!(body["error"]["type"], "refused");
    assert!(
        running.log.head().unwrap().seq >= head_before,
        "the security log carries the refusals only"
    );

    // Explanations (VEN-5, VEN-7).
    let (status, body) = product
        .request("GET", &explanation_path(&calm_id), None)
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["outcome"], "written", "{body}");
    let text = body["text"].as_str().unwrap().to_string();
    assert!(matches_grammar(&text), "{text}");
    assert!(!text.contains("<think>"));
    println!("explanation: {text}");
    let (status, again) = product
        .request("GET", &explanation_path(&calm_id), None)
        .await;
    assert_eq!(status, 200, "{again}");
    assert_eq!(again["text"], text);
    let mut observer = running.connect().await;
    observer.login("observer").await;
    let (status, body) = observer
        .request("GET", &explanation_path(&calm_id), None)
        .await;
    assert_eq!(status, 200, "{body}");
    // A ConfigureAdmin holds no `ReadExplanation`.
    let mut configure_admin = running.connect().await;
    configure_admin.login("configure-admin").await;
    let (status, body) = configure_admin
        .request("GET", &explanation_path(&calm_id), None)
        .await;
    assert_eq!(status, 403, "{body}");
    let (status, body) = product
        .request("GET", &explanation_path(&burst_id), None)
        .await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body["error"]["type"], "no_explanation");
    let (status, body) = product
        .request("GET", &explanation_path(&"b".repeat(64)), None)
        .await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body["error"]["type"], "explanation_unknown");
    let (status, body) = product
        .request("GET", &explanation_path("not-an-id"), None)
        .await;
    assert_eq!(status, 400, "{body}");

    // What the in-process explainer is asked once the service has stopped.
    let task = PatternTask::new(PatternTaskConfig {
        floor: NoiseFloor::from_reference(&signals.reference, 1.0).unwrap(),
        bands: UrgencyBands::new(2.0, 5.0).unwrap(),
        modes: ScoringModes::new(true, true, false).unwrap(),
    });
    let window = SensorWindow::new(marker_sensor, at(1), signals.normal.clone()).unwrap();
    let calm_request = ExplanationRequest {
        summary: task.summarise(&window),
        verdict: Verdict {
            answer: Answer {
                label: "not-real".to_string(),
                attributes: [("urgency".to_string(), "none".to_string())].into(),
                assignee: None,
            },
            confidence: calm["confidence"].as_f64().unwrap(),
        },
        threshold: THRESHOLD,
    };

    // A third decision evicts the first explanation (two are retained).
    let (status, third) = decide(&mut product, case(marker_sensor, 4, &signals.normal)).await;
    assert_eq!(status, 200, "{third}");
    assert_eq!(third["route"], "to_person");
    let third_id = third["id"].as_str().unwrap().to_string();
    let (status, body) = product
        .request("GET", &explanation_path(&third_id), None)
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["outcome"], "written");
    let (status, body) = product
        .request("GET", &explanation_path(&calm_id), None)
        .await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body["error"]["type"], "explanation_unknown");

    // Actions under the operator's own login (VEN-6).
    for action in [
        serde_json::json!({ "action": "confirm" }),
        serde_json::json!({ "action": "dismiss", "comment": "false alarm" }),
        serde_json::json!({ "action": "reassign", "assignee": "night shift" }),
    ] {
        let (status, body) = operator
            .request("POST", &actions_path(&calm_id), Some(action))
            .await;
        assert_eq!(status, 204, "{body}");
    }
    let (status, body) = product
        .request(
            "POST",
            &actions_path(&calm_id),
            Some(serde_json::json!({ "action": "confirm" })),
        )
        .await;
    assert_eq!(status, 403, "{body}");
    assert_eq!(body["error"]["type"], "refused");
    for (body, field) in [
        (serde_json::json!({ "action": "reassign" }), "assignee"),
        (
            serde_json::json!({ "action": "dismiss", "comment": "x".repeat(2000) }),
            "comment",
        ),
        (serde_json::json!({ "action": "shelve" }), "action"),
    ] {
        let (status, answer) = operator
            .request("POST", &actions_path(&calm_id), Some(body))
            .await;
        assert_eq!(status, 400, "{answer}");
        assert!(
            answer["error"]["message"].as_str().unwrap().contains(field),
            "{answer}"
        );
    }
    let (status, answer) = operator
        .request(
            "POST",
            &actions_path("zz"),
            Some(serde_json::json!({ "action": "confirm" })),
        )
        .await;
    assert_eq!(status, 400, "{answer}");

    // The records read back (VEN-9).
    let (status, body) = product.request("GET", "/v1/records", None).await;
    assert_eq!(status, 403, "{body}");
    let (status, body) = observer.request("GET", "/v1/records", None).await;
    assert_eq!(status, 200, "{body}");
    let head = body["head"].as_u64().unwrap();
    assert!(head >= 7, "{body}");
    let records = body["records"].as_array().unwrap();
    let decision = records
        .iter()
        .find(|record| record["kind"] == "decision" && record["id"] == calm_id)
        .unwrap_or_else(|| panic!("no decision record for {calm_id} in {body}"));
    assert_eq!(decision["input"]["task"], TASK_NAME);
    assert_eq!(decision["confidence"], calm["confidence"]);
    assert_eq!(decision["threshold"], THRESHOLD);
    assert_eq!(decision["sent_to_person"], true);
    assert_eq!(decision["model_digest"], model_digest);
    let explanation = records
        .iter()
        .find(|record| record["kind"] == "explanation" && record["decision"] == calm_id)
        .unwrap();
    assert_eq!(explanation["outcome"], "written");
    assert_eq!(
        explanation["text_digest"],
        Sha256Digest::of_bytes(text.as_bytes()).to_string()
    );
    let actions: Vec<&serde_json::Value> = records
        .iter()
        .filter(|record| record["kind"] == "action" && record["decision"] == calm_id)
        .collect();
    assert_eq!(actions.len(), 3, "{body}");
    assert_eq!(actions[2]["action"], "reassign");
    assert_eq!(actions[2]["assignee"], "night shift");
    assert_eq!(actions[1]["comment"], "false alarm");
    assert_eq!(actions[0]["operator"].as_str().unwrap().len(), 64);
    let (status, body) = observer
        .request(
            "GET",
            &format!("/v1/records?from_seq=1&to_seq={}", head + 5),
            None,
        )
        .await;
    assert_eq!(status, 400, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("to_seq"),
        "{body}"
    );
    let (status, body) = observer
        .request("GET", "/v1/records?from_seq=5&to_seq=2", None)
        .await;
    assert_eq!(status, 400, "{body}");
    let (status, body) = observer
        .request("GET", "/v1/records?from_seq=1&to_seq=2", None)
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["records"].as_array().unwrap().len(), 2);
    (calm_request, text, marker_sensor)
}

/// VEN-27: nothing of a case or an explanation reaches a file.
fn nothing_of_a_case_reaches_a_file(site: &DecisionSite, marker_sensor: &str, text: &str) {
    let mut files = Vec::new();
    collect_files(site.site.workspace.path(), &mut files);
    for file in files {
        if file
            .extension()
            .is_some_and(|extension| extension == "gguf")
            || file.extension().is_some_and(|extension| extension == "bin")
            // A lock file holds no data, and Windows refuses to read the
            // byte range an open log or store keeps locked.
            || file.extension().is_some_and(|extension| extension == "lock")
        {
            continue;
        }
        let bytes = std::fs::read(&file).unwrap();
        let content = String::from_utf8_lossy(&bytes);
        assert!(
            !content.contains(marker_sensor),
            "{} holds the sensor name",
            file.display()
        );
        assert!(
            !content.contains(text),
            "{} holds the explanation",
            file.display()
        );
    }
}

/// VEN-7: the engine explainer and the model explainer give the same text
/// for the same request. The decision runtime, loaded once per process,
/// keeps the first site's log open through its verified bundle, so the
/// model explainer runs on a fresh site that signs the same model file.
fn the_in_process_explainer_gives_the_same_text(
    site: &DecisionSite,
    request: &ExplanationRequest,
    text: &str,
) {
    let other = Site::prepare(|_| {});
    assert_eq!(other.digest, site.site.digest, "the same model file");
    let opened = other.open();
    let budget = EngineBudget::new(16 << 30, NonZeroU32::new(2).unwrap()).unwrap();
    let model = Arc::new(
        get_model(
            &opened.product,
            opened.store.verified_bundle(other.digest).unwrap(),
            ComputeDevice::Cpu { repack: true },
            NonZeroU32::new(2).unwrap(),
            &budget,
        )
        .unwrap(),
    );
    let in_process = ModelExplainer::new(
        model,
        ExplainerConfig {
            language: "English".to_string(),
            context_tokens: 2048,
            max_explanation_tokens: NonZeroU32::new(160).unwrap(),
        },
    )
    .unwrap();
    let same = in_process.explain(&opened.product, request).unwrap();
    assert_eq!(
        same, text,
        "the engine explainer and the model explainer differ"
    );
}

fn collect_files(directory: &std::path::Path, files: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(directory).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        let file_type = entry.file_type().unwrap();
        if file_type.is_dir() {
            collect_files(&path, files);
        } else if file_type.is_file() {
            files.push(path);
        }
    }
}

/// specs/0025 DEV-7: a task whose settings name a device the runtime does
/// not find is refused at its load with 503 naming the device, the listing
/// shows the device, and the task loads again once the setting is back
/// on the CPU.
async fn a_task_on_a_device_the_runtime_does_not_have_is_refused(
    signals: &Signals,
    site: &DecisionSite,
    running: &Running,
) {
    let _ = (signals, site);
    let mut product = running.connect().await;
    let (status, body) = product
        .request("POST", &format!("/v1/tasks/{TASK_NAME}/unload"), None)
        .await;
    assert_eq!(status, 200, "{body}");
    put_settings(running, |settings| {
        settings["tasks"][TASK_NAME]["device"] = serde_json::json!("gpu");
    })
    .await;
    let (status, body) = product.request("GET", "/v1/tasks", None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["data"][0]["device"], "gpu");
    let (status, body) = product
        .request("POST", &format!("/v1/tasks/{TASK_NAME}/load"), None)
        .await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["type"], "device_not_available", "{body}");
    assert!(
        body["error"]["message"].as_str().unwrap().contains("gpu"),
        "{body}"
    );
    put_settings(running, |settings| {
        settings["tasks"][TASK_NAME]["device"] = serde_json::json!("cpu");
    })
    .await;
    let (status, body) = product
        .request("POST", &format!("/v1/tasks/{TASK_NAME}/load"), None)
        .await;
    assert_eq!(status, 200, "{body}");
}

/// VEN-7: a prompt that leaves no room for the cap is refused and the
/// record carries the error; an explanation waits behind a running chat
/// on the same model.
async fn the_engine_explainer_refuses_what_does_not_fit_and_waits_its_turn(
    signals: &Signals,
    site: &DecisionSite,
    running: &Running,
) {
    let _ = site;
    put_settings(running, |settings| {
        settings["serve"]["explanation_context_tokens"] = serde_json::json!(512);
        settings["serve"]["max_explanation_tokens"] = serde_json::json!(500);
    })
    .await;
    let mut product = running.connect().await;
    let (status, body) = product
        .request("POST", &format!("/v1/tasks/{TASK_NAME}/unload"), None)
        .await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = product
        .request("POST", &format!("/v1/tasks/{TASK_NAME}/load"), None)
        .await;
    assert_eq!(status, 200, "{body}");
    let long_sensor = "valve ".repeat(300);
    let (status, decided) = decide(&mut product, case(&long_sensor, 1, &signals.normal)).await;
    assert_eq!(status, 200, "{decided}");
    assert_eq!(decided["route"], "to_person");
    let id = decided["id"].as_str().unwrap().to_string();
    let (status, body) = product.request("GET", &explanation_path(&id), None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["outcome"], "failed", "{body}");
    assert!(
        body["error"]
            .as_str()
            .unwrap()
            .contains("exceeds the context of 512 tokens"),
        "{body}"
    );
    let mut observer = running.connect().await;
    observer.login("observer").await;
    let (status, records) = observer.request("GET", "/v1/records", None).await;
    assert_eq!(status, 200, "{records}");
    let explanation = records["records"]
        .as_array()
        .unwrap()
        .iter()
        .find(|record| record["kind"] == "explanation" && record["decision"] == id)
        .unwrap();
    assert_eq!(explanation["outcome"], "failed");
    assert!(explanation["error"].as_str().unwrap().contains("exceeds"));

    // A chat on the explanation model and a decision at once: both end,
    // the explanation after its turn.
    put_settings(running, |settings| {
        settings["serve"]["explanation_context_tokens"] = serde_json::json!(2048);
        settings["serve"]["max_explanation_tokens"] = serde_json::json!(160);
    })
    .await;
    let (status, body) = product
        .request("POST", &format!("/v1/tasks/{TASK_NAME}/unload"), None)
        .await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = product
        .request("POST", &format!("/v1/tasks/{TASK_NAME}/load"), None)
        .await;
    assert_eq!(status, 200, "{body}");
    let mut chatter = running.connect().await;
    let chat = chatter.request(
        "POST",
        "/v1/chat/completions",
        Some(serde_json::json!({
            "model": EXPLANATION_MODEL,
            "messages": [{ "role": "user", "content": "Describe a boiler feed pump in detail." }],
            "max_tokens": 48,
            "temperature": 0,
            "chat_template_kwargs": { "enable_thinking": false }
        })),
    );
    let decision = decide(&mut product, case("TIC-101", 2, &signals.normal));
    let ((chat_status, chat_body), (status, decided)) = tokio::join!(chat, decision);
    assert_eq!(chat_status, 200, "{chat_body}");
    assert_eq!(chat_body["usage"]["completion_tokens"], 48);
    assert_eq!(status, 200, "{decided}");
    let id = decided["id"].as_str().unwrap().to_string();
    let (status, body) = product.request("GET", &explanation_path(&id), None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["outcome"], "written", "{body}");
}
