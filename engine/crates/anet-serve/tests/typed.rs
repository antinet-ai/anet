//! Tests for specs/0047 and specs/0048 on a real typed-decision model. `ANET_TEST_TYPED_RUNNER`
//! names the `anet-typed` executable built with `runtime-from-bundle`, `ANET_TEST_TYPED_RUNTIME`
//! an unpacked official ONNX Runtime archive for this machine, and `ANET_TEST_TYPED_MODEL` a model
//! directory as `anet typed import` sends it: one `.onnx` graph, its weight files,
//! `tokenizer.json`, `decision.json` and `calibration.json`. `TEST_MODEL` is the site's
//! explanation model, as in the other suites.

mod common;

use anet_records::DecisionRecords;
use anet_test_support::SignedModelSite as Site;
use anet_trust::platform::Platform;
use anet_trust::sign::BundleSpec;
use anet_trust::typed::TYPED_RUNTIME_ENTRY_FILE;
use anet_trust::{BundleKind, ModelRole, Sha256Digest, TypedRuntimeEntry};
use common::sdk::{Sdk, run_sdk};
use common::{Connection, Running, config, events_named, import_bundle, site_directory};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const MODEL_NAME: &str = "largha:v1";

fn directory_from(variable: &str, what: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(variable).unwrap_or_else(|| panic!("Set {variable} to {what}")))
}

/// The body `anet typed import` sends: the JSON header, then each file in the header's order.
fn import_body(directory: &Path, name: &str, version: u64) -> (Vec<u8>, usize) {
    let mut files: Vec<(String, PathBuf)> = std::fs::read_dir(directory)
        .unwrap()
        .map(|entry| {
            let entry = entry.unwrap();
            (entry.file_name().into_string().unwrap(), entry.path())
        })
        .collect();
    files.sort();
    let header = json!({
        "name": name,
        "version": version,
        "description": "A typed-decision model for the tests.",
        "files": files
            .iter()
            .map(|(file, path)| json!({ "name": file, "size": std::fs::metadata(path).unwrap().len() }))
            .collect::<Vec<_>>(),
    });
    let mut body = serde_json::to_vec(&header).unwrap();
    let header_length = body.len();
    for (_, path) in &files {
        body.extend_from_slice(&std::fs::read(path).unwrap());
    }
    (body, header_length)
}

/// Packages the unpacked archive's library for this machine as `anet-sign typed-runtime` does and
/// imports it signed with the site's vendor keys (specs/0048).
fn import_runtime(site: &Site) -> Sha256Digest {
    let archive = directory_from(
        "ANET_TEST_TYPED_RUNTIME",
        "an unpacked ONNX Runtime archive",
    );
    let version = std::fs::read_to_string(archive.join("VERSION_NUMBER"))
        .unwrap()
        .trim()
        .to_string();
    let platform = Platform::host().expect("a supported host");
    let library = match platform {
        Platform::MacosAarch64 => format!("libonnxruntime.{version}.dylib"),
        Platform::WindowsX86_64 => "onnxruntime.dll".to_string(),
        Platform::LinuxX86_64 | Platform::LinuxAarch64 => format!("libonnxruntime.so.{version}"),
    };
    let source = site_directory(site, "runtime-source");
    std::fs::copy(archive.join("lib").join(&library), source.join(&library)).unwrap();
    let entry = TypedRuntimeEntry {
        format_version: 1,
        platform: platform.name().to_string(),
        version,
        library,
        cuda: None,
    };
    std::fs::write(
        source.join(TYPED_RUNTIME_ENTRY_FILE),
        serde_json::to_vec(&entry).unwrap(),
    )
    .unwrap();
    import_bundle(
        site,
        &source,
        &BundleSpec {
            role: ModelRole::typed_decision_runtime(),
            kind: BundleKind::Base,
            version: 1,
            base_bundle: None,
            entry: TYPED_RUNTIME_ENTRY_FILE.to_string(),
        },
    )
}

/// A site with its records stream, and the typed runtime when asked.
fn typed_site(with_runtime: bool) -> (Site, PathBuf, Option<Sha256Digest>) {
    let site = Site::prepare(|_| {});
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
    let runtime = with_runtime.then(|| import_runtime(&site));
    (site, records_directory, runtime)
}

async fn import_model(
    engineer: &mut Connection,
    directory: &Path,
    name: &str,
    version: u64,
) -> String {
    let (import, header_length) = import_body(directory, name, version);
    let (status, _, imported) = engineer
        .bytes(
            "POST",
            "/v1/typed/import",
            &[("x-anet-typed-header-bytes", header_length.to_string())],
            import,
        )
        .await;
    assert_eq!(status, 200, "{imported}");
    imported["digest"].as_str().unwrap().to_string()
}

fn questions() -> serde_json::Value {
    json!({
        "intent": {
            "type": "choice",
            "instructions": "What does the customer want?",
            "criteria": {"refund": "Wants money back", "invoice": "Needs an invoice", "other": "Anything else"}
        },
        "urgent": {"type": "noul", "instructions": "Is this urgent?"},
        "frustration": {"type": "score", "instructions": "How frustrated is the customer?", "criteria": ["calm", "annoyed", "angry"]}
    })
}

const STATE: &str =
    "Third time this year you've double-charged me. Refund it today or I'm cancelling.";

async fn person(running: &Running, name: &str) -> Connection {
    let mut connection = running.connect().await;
    connection.login(name).await;
    connection
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_typed_model_is_imported_loaded_decided_recorded_and_acted_on() {
    let runner = directory_from("ANET_TEST_TYPED_RUNNER", "the anet-typed executable");
    let model = directory_from("ANET_TEST_TYPED_MODEL", "a typed-decision model directory");
    let (site, records_directory, runtime) = typed_site(true);
    let runtime = runtime.unwrap().to_string();
    let mut config = config(&site, 16 << 30);
    config.records_directory = Some(records_directory);
    config.typed_runner = Some(runner);
    let running = Running::start(config).await;
    let mut engineer = person(&running, "engineer").await;
    let mut operator = person(&running, "operator").await;
    let mut observer = person(&running, "observer").await;
    let mut product = running.connect().await;

    // TSV-3: a malformed import is refused, then the model comes in over the connection.
    let (status, _, body) = engineer
        .bytes(
            "POST",
            "/v1/typed/import",
            &[("x-anet-typed-header-bytes", "0".into())],
            Vec::new(),
        )
        .await;
    assert_eq!(status, 400, "{body}");
    let (import, header_length) = import_body(&model, MODEL_NAME, 1);
    // The service answers before reading the refused body and closes that connection.
    let (status, _, body) = running
        .connect()
        .await
        .bytes(
            "POST",
            "/v1/typed/import",
            &[("x-anet-typed-header-bytes", header_length.to_string())],
            import.clone(),
        )
        .await;
    assert_eq!(status, 403, "a program imports nothing: {body}");
    let (status, _, imported) = engineer
        .bytes(
            "POST",
            "/v1/typed/import",
            &[("x-anet-typed-header-bytes", header_length.to_string())],
            import,
        )
        .await;
    assert_eq!(status, 200, "{imported}");
    assert_eq!(imported["name"], MODEL_NAME);
    let digest = imported["digest"].as_str().unwrap().to_string();

    // A second typed model must take a higher version: versions count per role.
    let (again, again_length) = import_body(&model, "largha:copy", 1);
    let mut refused_engineer = person(&running, "engineer").await;
    let (status, _, body) = refused_engineer
        .bytes(
            "POST",
            "/v1/typed/import",
            &[("x-anet-typed-header-bytes", again_length.to_string())],
            again,
        )
        .await;
    assert_eq!(status, 400, "{body}");
    assert!(
        body["error"].as_str().unwrap().contains("not above 1"),
        "{body}"
    );

    // TSV-4 and TSV-8: listed, and not yet loaded.
    let (status, listed) = engineer.request("GET", "/v1/typed/models", None).await;
    assert_eq!(status, 200, "{listed}");
    assert_eq!(listed["data"][0]["name"], MODEL_NAME);
    assert_eq!(listed["data"][0]["digest"], digest.as_str());
    assert_eq!(listed["data"][0]["loaded"], false);
    let request = json!({ "model": MODEL_NAME, "state": STATE, "questions": questions() });
    let (status, body) = product
        .request("POST", "/v1/systemone", Some(request.clone()))
        .await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body["code"], "MODEL_NOT_LOADED", "{body}");

    // TSV-5: loaded under `LoadModel`, which an observer does not hold.
    let load_path = format!("/v1/typed/models/{MODEL_NAME}/load");
    let (status, body) = observer.request("POST", &load_path, None).await;
    assert_eq!(status, 403, "{body}");
    let (status, body) = engineer.request("POST", &load_path, None).await;
    assert_eq!(status, 200, "{body}");
    let loaded = events_named(&site, &running.log, "model_loaded");
    let loaded_event = loaded
        .iter()
        .find(|event| {
            event["fields"]["role"] == "typed-decision"
                && event["fields"]["bundle"] == digest.as_str()
        })
        .unwrap_or_else(|| panic!("{loaded:?}"));
    // TRF-5: the load names the runtime bundle and the runner.
    assert_eq!(loaded_event["fields"]["runtime"], runtime.as_str());
    assert_eq!(loaded_event["fields"]["runtime_version"], "1.28.0");
    assert!(
        loaded_event["fields"]["runner"].as_str().is_some(),
        "{loaded_event}"
    );
    // TRF-6: the listing shows the reservation and a peak under it.
    let (status, listed) = engineer.request("GET", "/v1/typed/models", None).await;
    assert_eq!(status, 200, "{listed}");
    let reserved = listed["data"][0]["reserved_bytes"].as_u64().unwrap();
    let peak = listed["data"][0]["peak_bytes"].as_u64().unwrap();
    assert!(peak > 0 && peak <= reserved, "{listed}");

    // TSV-7: the wire-compatible answer, with the decision ids in the header.
    let (status, headers, answer) = product
        .bytes(
            "POST",
            "/v1/systemone",
            &[("content-type", "application/json".into())],
            serde_json::to_vec(&request).unwrap(),
        )
        .await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["model"], MODEL_NAME);
    let keys: Vec<&String> = answer.as_object().unwrap().keys().collect();
    assert_eq!(keys, ["model", "answers", "usage"], "{answer}");
    let intent = &answer["answers"]["intent"];
    assert_eq!(intent["type"], "choice");
    let probabilities = intent["probabilities"].as_object().unwrap();
    let option_order: Vec<&String> = probabilities.keys().collect();
    assert_eq!(option_order, ["refund", "invoice", "other"], "{answer}");
    let sum: f64 = probabilities.values().map(|p| p.as_f64().unwrap()).sum();
    assert!((sum - 1.0).abs() < 1e-3, "{answer}");
    assert_eq!(answer["answers"]["urgent"]["type"], "noul");
    assert_eq!(answer["answers"]["frustration"]["type"], "score");
    assert!(
        answer["usage"]["input_tokens"].as_u64().unwrap() > 0,
        "{answer}"
    );
    assert_eq!(answer["usage"]["output_tokens"], 0);
    let listed_decisions = headers
        .get("x-anet-decisions")
        .expect("the decisions header")
        .to_str()
        .unwrap()
        .to_string();
    let decisions: Vec<(&str, &str)> = listed_decisions
        .split(',')
        .map(|pair| pair.split_once('=').unwrap())
        .collect();
    assert_eq!(
        decisions
            .iter()
            .map(|(question, _)| *question)
            .collect::<Vec<_>>(),
        ["intent", "urgent", "frustration"]
    );

    // The alias answers the same way, and the native route returns the ids in its body.
    let (status, alias) = product
        .request("POST", "/v1/decisions", Some(request.clone()))
        .await;
    assert_eq!(status, 200, "{alias}");
    assert_eq!(alias["answers"]["intent"]["choice"], intent["choice"]);
    let (status, native) = product
        .request("POST", "/v1/typed/decide", Some(request.clone()))
        .await;
    assert_eq!(status, 200, "{native}");
    assert_eq!(native["state_truncated"], false);
    assert_eq!(
        native["decisions"].as_object().unwrap().len(),
        3,
        "{native}"
    );

    // TSV-7: the imported validator's refusals, in the imported error body.
    let (status, body) = product
        .request(
            "POST",
            "/v1/systemone",
            Some(json!({ "model": MODEL_NAME, "state": STATE, "questions": {} })),
        )
        .await;
    assert_eq!(status, 422, "{body}");
    assert_eq!(body["code"], "INVALID_REQUEST", "{body}");
    assert!(
        body["detail"]
            .as_array()
            .is_some_and(|detail| !detail.is_empty()),
        "{body}"
    );
    let (status, body) = product
        .request(
            "POST",
            "/v1/systemone",
            Some(json!({ "model": MODEL_NAME, "state": STATE })),
        )
        .await;
    assert_eq!(status, 422, "{body}");

    // TSV-9: each answer is a decision record with its label and the model's bundle.
    let (status, read) = observer.request("GET", "/v1/records", None).await;
    assert_eq!(status, 200, "{read}");
    let records = read["records"].as_array().unwrap();
    let (_, intent_id) = decisions[0];
    let recorded = records
        .iter()
        .find(|record| record["kind"] == "decision" && record["id"] == intent_id)
        .unwrap_or_else(|| panic!("no record {intent_id} in {read}"));
    assert_eq!(recorded["input"]["task"], format!("typed:{MODEL_NAME}"));
    assert_eq!(recorded["answer"]["label"], intent["choice"]);
    assert_eq!(recorded["model_digest"], digest.as_str());
    assert_eq!(recorded["runtime_digest"], runtime.as_str());
    assert_eq!(recorded["sent_to_person"], false);
    let typed_records = records
        .iter()
        .filter(|record| {
            record["kind"] == "decision" && record["input"]["task"] == format!("typed:{MODEL_NAME}")
        })
        .count();
    assert_eq!(
        typed_records, 9,
        "three requests of three questions: {read}"
    );

    // TSV-10: an operator acts on a decision; a program never does.
    let action_path = format!("/v1/typed/decisions/{intent_id}/actions");
    let action = json!({ "model": MODEL_NAME, "action": "confirm" });
    let (status, body) = product
        .request("POST", &action_path, Some(action.clone()))
        .await;
    assert_eq!(status, 403, "{body}");
    let (status, body) = operator.request("POST", &action_path, Some(action)).await;
    assert_eq!(status, 204, "{body}");

    // TSV-8: a runner that dies costs one answer, and the next request starts it again.
    #[cfg(unix)]
    {
        let killed = std::process::Command::new("pkill")
            .args(["-f", "runner --channel"])
            .status()
            .unwrap();
        assert!(killed.success(), "no runner process was found");
        let (status, body) = product
            .request("POST", "/v1/systemone", Some(request.clone()))
            .await;
        assert_eq!(status, 503, "{body}");
        assert_eq!(body["code"], "INFERENCE_FAILED", "{body}");
        let (status, body) = product
            .request("POST", "/v1/systemone", Some(request.clone()))
            .await;
        assert_eq!(status, 200, "{body}");
    }

    // TSV-5: unloaded by an engineer; then the model answers 409 again.
    let unload_path = format!("/v1/typed/models/{MODEL_NAME}/unload");
    let (status, body) = engineer.request("POST", &unload_path, None).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["unloaded"], true);
    let (status, body) = product
        .request("POST", "/v1/systemone", Some(request))
        .await;
    assert_eq!(status, 409, "{body}");
    let unloaded = events_named(&site, &running.log, "model_unloaded");
    assert!(
        unloaded
            .iter()
            .any(|event| event["fields"]["role"] == "typed-decision"),
        "{unloaded:?}"
    );
    running.stop().await;
}

/// TRF-4: without a runtime bundle for this machine, a typed model is not loaded.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_typed_model_without_a_runtime_bundle_is_refused() {
    let runner = directory_from("ANET_TEST_TYPED_RUNNER", "the anet-typed executable");
    let model = directory_from("ANET_TEST_TYPED_MODEL", "a typed-decision model directory");
    let (site, records_directory, _) = typed_site(false);
    let mut config = config(&site, 16 << 30);
    config.records_directory = Some(records_directory);
    config.typed_runner = Some(runner);
    let running = Running::start(config).await;
    let mut engineer = person(&running, "engineer").await;
    import_model(&mut engineer, &model, MODEL_NAME, 1).await;
    let (status, body) = engineer
        .request("POST", &format!("/v1/typed/models/{MODEL_NAME}/load"), None)
        .await;
    assert_eq!(status, 503, "{body}");
    assert!(
        body["error"].as_str().unwrap().contains("runtime"),
        "{body}"
    );
    running.stop().await;
}

fn five_questions() -> serde_json::Value {
    json!({
        "intent": {
            "type": "choice",
            "instructions": "What does the customer want?",
            "criteria": {"refund": "Wants money back", "invoice": "Needs an invoice", "cancel": "Wants to cancel", "other": "Anything else"}
        },
        "urgent": {"type": "noul", "instructions": "Is this urgent?"},
        "frustration": {"type": "score", "instructions": "How frustrated is the customer?", "criteria": ["calm", "annoyed", "angry", "furious"]},
        "refund_requested": {"type": "noul", "instructions": "Does the customer ask for a refund?"},
        "churn_risk": {"type": "noul", "instructions": "Is the customer likely to leave?"}
    })
}

/// The reservation and the peak the listing shows for one loaded model.
async fn reserved_and_peak(engineer: &mut Connection, name: &str) -> (u64, u64) {
    let (status, listed) = engineer.request("GET", "/v1/typed/models", None).await;
    assert_eq!(status, 200, "{listed}");
    let model = listed["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["name"] == name)
        .unwrap_or_else(|| panic!("{name} is not listed: {listed}"));
    (
        model["reserved_bytes"].as_u64().unwrap(),
        model["peak_bytes"].as_u64().unwrap(),
    )
}

/// Sets the typed settings through the route, as the configure admin.
async fn set_typed_settings(admin: &mut Connection, allowance: u64) {
    let (status, mut settings) = admin.request("GET", "/v1/settings", None).await;
    assert_eq!(status, 200, "{settings}");
    settings["serve"]["typed_model_allowance_bytes"] = json!(allowance);
    let (status, body) = admin.request("PUT", "/v1/settings", Some(settings)).await;
    assert_eq!(status, 200, "{body}");
}

/// TRF-7: each model named in `ANET_TEST_TYPED_MEASURE` (`<name>=<directory>` pairs, comma
/// separated) is loaded with three threads under its ordinary reservation, decided on a short and
/// a long state, timed over ten five-question decisions, then asked twenty questions about the long
/// state (specs/0169, TPM-4); one JSON line per model is appended to the file named by
/// `ANET_TEST_TYPED_RESULTS`. Run by hand.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "measures the models named in ANET_TEST_TYPED_MEASURE; run by hand"]
async fn measure_typed_models_on_the_cpu() {
    let runner = directory_from("ANET_TEST_TYPED_RUNNER", "the anet-typed executable");
    let models = std::env::var("ANET_TEST_TYPED_MEASURE").expect("Set ANET_TEST_TYPED_MEASURE");
    let results = directory_from("ANET_TEST_TYPED_RESULTS", "the results file to append to");
    let (site, records_directory, runtime) = typed_site(true);
    let runtime = runtime.unwrap().to_string();
    let mut config = config(&site, 16 << 30);
    config.records_directory = Some(records_directory);
    config.typed_runner = Some(runner);
    config.threads = std::num::NonZeroU32::new(3).unwrap();
    let running = Running::start(config).await;
    let mut engineer = person(&running, "engineer").await;
    let mut admin = person(&running, "configure-admin").await;
    let mut product = running.connect().await;
    let short = "Third time this year you've double-charged me. Refund it today or I'm cancelling.";
    let long = format!(
        "{short} {}",
        "I have been a customer for six years and every quarter something goes wrong with the invoices, the support tickets go unanswered for days, and the account manager changes without notice. ".repeat(24)
    );
    let mut imported = Vec::new();
    for (index, pair) in models.split(',').enumerate() {
        let (name, directory) = pair.split_once('=').expect("<name>=<directory>");
        let digest =
            import_model(&mut engineer, Path::new(directory), name, index as u64 + 1).await;
        imported.push((name.to_string(), digest));
    }
    set_typed_settings(&mut admin, 0).await;
    let twenty_questions: serde_json::Map<String, serde_json::Value> = (0..20)
        .map(|index| {
            let question = json!({ "type": "noul", "instructions": "Is this urgent?" });
            (format!("question_{index}"), question)
        })
        .collect();
    for (name, digest) in &imported {
        let started = std::time::Instant::now();
        let (status, body) = engineer
            .request("POST", &format!("/v1/typed/models/{name}/load"), None)
            .await;
        assert_eq!(status, 200, "{body}");
        let load_ms = started.elapsed().as_millis();
        let (reserved, peak_after_load) = reserved_and_peak(&mut engineer, name).await;
        for state in [short.to_string(), long.clone()] {
            let request = json!({ "model": name, "state": state, "questions": five_questions() });
            let (status, body) = product
                .request("POST", "/v1/typed/decide", Some(request))
                .await;
            assert_eq!(status, 200, "{body}");
        }
        let (_, peak_after_long) = reserved_and_peak(&mut engineer, name).await;
        let mut timings = Vec::new();
        for _ in 0..10 {
            let request = json!({ "model": name, "state": short, "questions": five_questions() });
            let started = std::time::Instant::now();
            let (status, body) = product
                .request("POST", "/v1/typed/decide", Some(request))
                .await;
            assert_eq!(status, 200, "{body}");
            timings.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        timings.sort_by(f64::total_cmp);
        let median_ms = (timings[4] + timings[5]) / 2.0;
        let request = json!({ "model": name, "state": long, "questions": twenty_questions });
        let (status, body) = product
            .request("POST", "/v1/typed/decide", Some(request))
            .await;
        assert_eq!(status, 200, "{body}");
        let (_, peak_after_twenty) = reserved_and_peak(&mut engineer, name).await;
        let line = json!({
            "model": name,
            "bundle": digest,
            "runtime": runtime,
            "onnx_runtime": "1.28.0",
            "machine": format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
            "threads": 3,
            "load_ms": load_ms,
            "reserved_bytes": reserved,
            "peak_bytes_after_load": peak_after_load,
            "peak_bytes_after_long_state": peak_after_long,
            "peak_bytes_after_twenty_questions": peak_after_twenty,
            "median_ms_five_questions_short_state": median_ms,
            "timings_ms": timings,
        });
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&results)
            .unwrap();
        std::io::Write::write_all(&mut file, format!("{line}\n").as_bytes()).unwrap();
        let (status, body) = engineer
            .request("POST", &format!("/v1/typed/models/{name}/unload"), None)
            .await;
        assert_eq!(status, 200, "{body}");
    }
    running.stop().await;
}

/// The SDK loads a typed model, asks three questions, has an Operator
/// confirm one answer and unloads it: specs/0055 PY-5, PY-6, PY-8 and
/// PY-12, specs/0056 NODE-5, NODE-6, NODE-8 and NODE-12, and specs/0057
/// CS-6, CS-7, CS-9 and CS-13. Each is ignored because its SDK's tool
/// fetches the locked packages on its first run; run it with `--ignored`.
async fn the_sdk_decides_typed(sdk: Sdk) {
    let runner = directory_from("ANET_TEST_TYPED_RUNNER", "the anet-typed executable");
    let model = directory_from("ANET_TEST_TYPED_MODEL", "a typed-decision model directory");
    let (site, records_directory, _) = typed_site(true);
    let mut config = config(&site, 16 << 30);
    config.records_directory = Some(records_directory);
    config.typed_runner = Some(runner);
    let running = Running::start(config).await;
    let mut engineer = person(&running, "engineer").await;
    import_model(&mut engineer, &model, MODEL_NAME, 1).await;
    run_sdk(
        sdk,
        &running.socket_path,
        "typed",
        &[
            ("ANET_TEST_TYPED_MODEL_NAME", MODEL_NAME.to_string()),
            ("ANET_TEST_OPERATOR", "operator".to_string()),
            (
                "ANET_TEST_PASSWORD",
                anet_test_support::PERSON_PASSWORD.to_string(),
            ),
        ],
    )
    .await;
    drop(engineer);
    running.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn the_python_sdk_decides_typed() {
    the_sdk_decides_typed(Sdk::Python).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn the_node_sdk_decides_typed() {
    the_sdk_decides_typed(Sdk::Node).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn the_dotnet_sdk_decides_typed() {
    the_sdk_decides_typed(Sdk::DotNet).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn the_cpp_sdk_decides_typed() {
    the_sdk_decides_typed(Sdk::Cpp).await;
}

/// specs/0059 RS-7, RC-1: the Rust SDK loads a typed model, asks three
/// questions built with its builders, has an Operator confirm one answer
/// while the program is refused, and unloads it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_rust_client_decides_typed() {
    use anet_client::{Action, Client, ConnectOptions, Question, TypedValue};
    let runner = directory_from("ANET_TEST_TYPED_RUNNER", "the anet-typed executable");
    let model = directory_from("ANET_TEST_TYPED_MODEL", "a typed-decision model directory");
    let (site, records_directory, _) = typed_site(true);
    let mut config = config(&site, 16 << 30);
    config.records_directory = Some(records_directory);
    config.typed_runner = Some(runner);
    let running = Running::start(config).await;
    let mut engineer = person(&running, "engineer").await;
    import_model(&mut engineer, &model, MODEL_NAME, 1).await;
    let options = ConnectOptions {
        socket: Some(running.socket_path.clone()),
        ..ConnectOptions::default()
    };
    let mut program = Client::connect(&options).await.unwrap();
    assert!(
        program
            .typed_models()
            .await
            .unwrap()
            .iter()
            .any(|listed| listed["name"] == MODEL_NAME)
    );
    program.load_typed(MODEL_NAME).await.unwrap();
    let decided = program
        .decide_typed(
            MODEL_NAME,
            &serde_json::json!(
                "Third time this year you've double-charged me. I want my money back today."
            ),
            &[
                (
                    "intent",
                    Question::choice([
                        ("refund", "Wants money back"),
                        ("invoice", "Needs an invoice"),
                        ("other", "Anything else"),
                    ])
                    .instructions("What does the customer want?"),
                ),
                (
                    "urgent",
                    Question::yes_or_no().instructions("Is this urgent?"),
                ),
                (
                    "frustration",
                    Question::score(["calm", "annoyed", "angry"])
                        .instructions("How frustrated is the customer?"),
                ),
            ],
        )
        .await
        .unwrap();
    assert_eq!(decided.model, MODEL_NAME);
    assert!(!decided.state_truncated && decided.input_tokens > 0);
    let intent = &decided.answers["intent"];
    assert!(
        matches!(&intent.value, TypedValue::Choice(label) if ["refund", "invoice", "other"].contains(&label.as_str()))
    );
    assert!((0.0..=1.0).contains(&intent.confidence.unwrap()));
    assert_eq!(intent.probabilities.as_ref().unwrap().len(), 3);
    assert!(
        matches!(decided.answers["urgent"].value, TypedValue::Noul(truth) if (0.0..=1.0).contains(&truth))
    );
    let frustration = &decided.answers["frustration"];
    assert!(matches!(frustration.value, TypedValue::Score(_)));
    assert_eq!(
        frustration
            .probabilities
            .as_ref()
            .unwrap()
            .keys()
            .collect::<Vec<_>>(),
        ["0", "1", "2"]
    );
    let refused = program
        .act_typed(MODEL_NAME, &intent.decision_id, &Action::Confirm, None)
        .await
        .unwrap_err();
    assert_eq!(refused.status(), Some(403), "{refused}");
    let mut operator = Client::connect(&options).await.unwrap();
    operator
        .login("operator", anet_test_support::PERSON_PASSWORD)
        .await
        .unwrap();
    operator
        .act_typed(
            MODEL_NAME,
            &intent.decision_id,
            &Action::Confirm,
            Some("checked"),
        )
        .await
        .unwrap();
    program.unload_typed(MODEL_NAME).await.unwrap();
    drop(engineer);
    running.stop().await;
}
