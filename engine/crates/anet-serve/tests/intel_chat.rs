//! Language models in OpenVINO IR on the Intel language worker (specs/0100), answered by the stub
//! worker of `common::card`. Needs `TEST_MODEL` and `ANET_TEST_NPU_CARD_CGROUP`.
#![cfg(target_os = "linux")]

mod common;

use anet_trust::ServeDevice;
use common::card::{self, *};

/// The stub worker, run when `stub_executable` starts this binary; otherwise a test that does
/// nothing.
#[test]
fn stub_card_chat_worker() {
    if std::env::var_os(card::STUB_VARIABLE).is_some() {
        card::stub_worker();
    }
}

fn intel_chat_body(content: &str) -> serde_json::Value {
    serde_json::json!({
        "model": INTEL_MODEL,
        "messages": [{ "role": "user", "content": content }],
        "max_tokens": 16,
        "temperature": 0,
    })
}

/// The site's default context, which the estimate's cache is reserved at.
fn context_tokens(site: &Site) -> u64 {
    u64::from(site.open().access.settings().serve.context_tokens)
}

/// ILM-4: the IR model is listed with twice its weights plus its cache; without `--lm-worker` it is
/// refused naming the option.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn ir_models_are_listed_and_refused_without_the_worker() {
    let site = intel_site(ServeDevice::Cpu);
    let context = context_tokens(&site);
    let running = start_intel(&site, None).await;
    let mut connection = running.connect().await;
    let (status, list) = connection.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{list}");
    let model = list["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|model| model["id"] == INTEL_MODEL)
        .unwrap_or_else(|| panic!("{INTEL_MODEL} is not listed: {list}"))
        .clone();
    // Two layers, two key-value heads of 16 values, a key and a value, four bytes each.
    let cache = 2 * 2 * 16 * 2 * context * 4;
    assert_eq!(
        model["estimated_bytes"],
        2 * INTEL_WEIGHTS_BYTES as u64 + cache
    );
    assert_eq!(model["media"], serde_json::json!([]));

    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(intel_chat_body("Which valve?")),
        )
        .await;
    assert_ne!(status, 200, "{body}");
    assert!(error_message(&body).contains("--lm-worker"), "{body}");
    running.stop().await;
}

/// ILM-4 and ILM-6: the worker is handed every file of the bundle as a sealed copy, on the site's
/// device with the engine's threads; whole and streamed answers carry its pieces; the load is
/// recorded with the device and the worker's SHA-256.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn the_intel_worker_answers_on_the_chat_routes() {
    let site = intel_site(ServeDevice::Cpu);
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start_intel(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;

    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(intel_chat_body("Which valve?")),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], ANSWER);
    assert_eq!(body["usage"]["prompt_tokens"], PROMPT_TOKENS_PER_MESSAGE);
    assert_eq!(body["usage"]["completion_tokens"], PIECES.len());

    let events = streamed(
        &mut connection,
        "/v1/chat/completions",
        intel_chat_body("And the pump?"),
    )
    .await;
    for piece in PIECES {
        assert!(
            events.contains(&format!("\"content\":\"{piece}\"")),
            "{events}"
        );
    }

    let asked = asked(&asked_path);
    let load = &asked[0];
    assert_eq!(load["entry"], format!("{INTEL_MODEL}.xml"));
    assert_eq!(load["device"], "CPU");
    assert!(load["threads"].as_u64().unwrap() >= 1, "{load}");
    let mut handed: Vec<String> = load["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap().to_string())
        .collect();
    handed.sort();
    let mut bundled: Vec<String> = intel_files().into_iter().map(|(name, _)| name).collect();
    bundled.sort();
    assert_eq!(handed, bundled);
    assert_eq!(load["descriptors"], bundled.len());
    assert_eq!(asked.len(), 3, "{asked:?}");

    let loads: Vec<serde_json::Value> = common::events_named(&site, &running.log, "model_loaded")
        .into_iter()
        .filter(|event| event["fields"]["device"] == "cpu")
        .collect();
    assert_eq!(loads.len(), 1, "{loads:?}");
    assert!(
        loads[0]["fields"]["runtime"].as_str().is_some(),
        "{loads:?}"
    );
    running.stop().await;
}

/// ILM-7: tools, images and counts are refused naming the Intel worker before it is asked.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn what_the_intel_worker_cannot_do_is_refused_before_it_is_asked() {
    let site = intel_site(ServeDevice::Cpu);
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start_intel(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;

    let mut with_tools = intel_chat_body(READ_TAG);
    with_tools["tools"] = read_tag_tool();
    let mut with_image = intel_chat_body("");
    with_image["messages"][0]["content"] = serde_json::json!([
        { "type": "text", "text": "Which gauge?" },
        { "type": "image_url", "image_url": { "url": png_data_url(8) } }
    ]);
    for (body, named) in [(with_tools, "call tools"), (with_image, "read images")] {
        let (status, answer) = connection
            .request("POST", "/v1/chat/completions", Some(body))
            .await;
        assert_eq!(status, 400, "{answer}");
        let message = error_message(&answer);
        assert!(message.contains("the Intel language worker"), "{message}");
        assert!(message.contains(named), "{message}");
    }
    let (status, answer) = connection
        .request(
            "POST",
            "/v1/messages/count_tokens",
            Some(serde_json::json!({
                "model": INTEL_MODEL,
                "messages": [{ "role": "user", "content": "Which valve?" }],
            })),
        )
        .await;
    assert_ne!(status, 200, "{answer}");
    assert!(
        error_message(&answer).contains("the Intel language worker"),
        "{answer}"
    );
    let generated = asked(&asked_path)
        .into_iter()
        .filter(|record| record.get("messages").is_some())
        .count();
    assert_eq!(generated, 0);
    running.stop().await;
}

/// A device the runtime does not list is the machine's state: answered 503 naming the worker.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn a_device_the_worker_lacks_is_refused_naming_it() {
    let site = intel_site(ServeDevice::Gpu);
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start_intel(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;
    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(intel_chat_body("Which valve?")),
        )
        .await;
    assert_eq!(status, 503, "{body}");
    let message = error_message(&body);
    assert!(
        message.contains("The Intel language worker refused"),
        "{message}"
    );
    assert!(message.contains("no-device"), "{message}");
    assert_eq!(asked(&asked_path)[0]["device"], "GPU");
    running.stop().await;
}

/// ILM-5 and ILM-6 with the real worker: Qwen3-0.6B converted by `anet-convert-lm` answers on the
/// CPU from the sealed copies, whole and streamed; a bundle without its detokenizer is refused
/// naming it. Needs `ANET_TEST_LM_WORKER` (the worker built by `build-lm-worker`, its libraries
/// beside it) and `ANET_TEST_LM_MODEL` (the converter's output folder).
#[tokio::test]
#[ignore = "needs TEST_MODEL, ANET_TEST_NPU_CARD_CGROUP, ANET_TEST_LM_WORKER and ANET_TEST_LM_MODEL"]
async fn the_real_worker_answers_from_a_converted_model() {
    let model = card::variable("ANET_TEST_LM_MODEL");
    let entry = std::fs::read_dir(&model)
        .unwrap()
        .map(|file| file.unwrap().file_name().to_string_lossy().into_owned())
        .find(|name| name.ends_with(".xml") && !name.starts_with("openvino_"))
        .expect("the converted model's <name>.xml");
    let name = entry.trim_end_matches(".xml").to_string();
    let site = Site::prepare(|_| {});
    let source = common::site_directory(&site, "source-real");
    for file in std::fs::read_dir(&model).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), source.join(file.file_name())).unwrap();
    }
    import_source(&site, &source, &entry, 2);
    let broken = common::site_directory(&site, "source-broken");
    for file in std::fs::read_dir(&model).unwrap() {
        let file = file.unwrap();
        if file.file_name() != "openvino_detokenizer.xml" {
            std::fs::hard_link(file.path(), broken.join(file.file_name()))
                .or_else(|_| std::fs::copy(file.path(), broken.join(file.file_name())).map(drop))
                .unwrap();
        }
    }
    let broken_entry = format!("{name}-broken.xml");
    std::fs::rename(broken.join(&entry), broken.join(&broken_entry)).unwrap();
    std::fs::rename(
        broken.join(format!("{name}.bin")),
        broken.join(format!("{name}-broken.bin")),
    )
    .unwrap();
    import_source(&site, &broken, &broken_entry, 3);

    let running = start_intel(&site, Some(card::variable("ANET_TEST_LM_WORKER"))).await;
    let mut connection = running.connect().await;
    let question = |model: &str| {
        serde_json::json!({
            "model": model,
            "messages": [{ "role": "user", "content": "What is the capital of France? Answer in one word." }],
            "max_tokens": 16,
            "temperature": 0,
            "chat_template_kwargs": { "enable_thinking": false },
        })
    };
    let (status, body) = connection
        .request("POST", "/v1/chat/completions", Some(question(&name)))
        .await;
    assert_eq!(status, 200, "{body}");
    let answer = body["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(answer.contains("Paris"), "{answer}");
    assert!(
        body["usage"]["prompt_tokens"].as_u64().unwrap() > 5,
        "{body}"
    );
    assert!(
        body["usage"]["completion_tokens"].as_u64().unwrap() >= 1,
        "{body}"
    );

    let events = streamed(&mut connection, "/v1/chat/completions", question(&name)).await;
    assert!(events.contains("Paris"), "{events}");

    let (status, body) = connection
        .request(
            "POST",
            "/v1/chat/completions",
            Some(question(&format!("{name}-broken"))),
        )
        .await;
    assert_eq!(status, 503, "{body}");
    assert!(
        error_message(&body).contains("openvino_detokenizer.xml"),
        "{body}"
    );
    running.stop().await;
}
