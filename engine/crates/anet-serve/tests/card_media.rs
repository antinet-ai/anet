//! Images and speech on the NPU card (specs/0096, specs/0097), answered by the stub worker of
//! `common::card`. Needs `TEST_MODEL` and `ANET_TEST_NPU_CARD_CGROUP`.
#![cfg(target_os = "linux")]

mod common;

use common::card::{self, *};

/// The stub worker, run when `stub_executable` starts this binary; otherwise a test that does
/// nothing.
#[test]
fn stub_card_chat_worker() {
    if std::env::var_os(card::STUB_VARIABLE).is_some() {
        card::stub_worker();
    }
}

/// The models `/v1/models` lists, by name.
async fn listed(
    connection: &mut common::Connection,
) -> std::collections::BTreeMap<String, serde_json::Value> {
    let (status, list) = connection.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{list}");
    list["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|model| (model["id"].as_str().unwrap().to_string(), model.clone()))
        .collect()
}

/// A clip of one of anet-media's reference fixtures.
fn media_fixture(name: &str) -> Vec<u8> {
    std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../anet-media/tests/fixtures")
            .join(name),
    )
    .unwrap()
}

/// specs/0096 CVL-3 and CVL-4: images reach a card vision-language model as frames of the size it
/// reported, each as an image part where it stood, on the three routes; audio and tools to it, and
/// images to a text model, are refused before the worker is asked.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn the_card_vision_model_reads_images_as_frames() {
    let site = vision_site();
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;
    // specs/0099 SPL-6: the configuration names the media before the model loads.
    let models = listed(&mut connection).await;
    assert_eq!(models[VISION_MODEL]["media"], serde_json::json!(["vision"]));
    assert_eq!(models[VISION_MODEL]["loaded"], false);
    assert_eq!(models[CARD_MODEL]["media"], serde_json::json!([]));
    let image = png_data_url(40);
    let frame_bytes = (STUB_FRAME.width * STUB_FRAME.height * 3) as u64;

    let chat = serde_json::json!({
        "model": VISION_MODEL,
        "messages": [{ "role": "user", "content": [
            { "type": "text", "text": "Which gauge reads high?" },
            { "type": "image_url", "image_url": { "url": image } },
            { "type": "image_url", "image_url": { "url": image } }
        ]}],
        "max_tokens": 16,
        "temperature": 0,
    });
    let (status, body) = connection
        .request("POST", "/v1/chat/completions", Some(chat.clone()))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], ANSWER);
    let asked_first = asked(&asked_path).pop().unwrap();
    assert_eq!(
        asked_first["frames"],
        serde_json::json!([frame_bytes, frame_bytes])
    );
    let sent: serde_json::Value =
        serde_json::from_str(asked_first["messages"][0].as_str().unwrap()).unwrap();
    assert_eq!(
        sent["content"],
        serde_json::json!([
            { "type": "text", "text": "Which gauge reads high?" },
            { "type": "image" },
            { "type": "image" }
        ])
    );

    let text = streamed(&mut connection, "/v1/chat/completions", chat).await;
    let deltas: String = common::sse_chunks(&text)
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(deltas, ANSWER);

    let (status, body) = connection
        .request(
            "POST",
            "/v1/messages",
            Some(serde_json::json!({
                "model": VISION_MODEL,
                "max_tokens": 16,
                "temperature": 0,
                "messages": [{ "role": "user", "content": [
                    { "type": "image", "source": { "type": "base64", "media_type": "image/png",
                      "data": image.trim_start_matches("data:image/png;base64,") } },
                    { "type": "text", "text": "Which gauge reads high?" }
                ]}]
            })),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["content"][0]["text"], ANSWER);

    let (status, body) = connection
        .request(
            "POST",
            "/v1/responses",
            Some(serde_json::json!({
                "model": VISION_MODEL,
                "max_output_tokens": 16,
                "temperature": 0,
                "input": [{ "role": "user", "content": [
                    { "type": "input_image", "image_url": image, "detail": "auto" },
                    { "type": "input_text", "text": "Which gauge reads high?" }
                ]}]
            })),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["output"][0]["content"][0]["text"], ANSWER);
    assert_eq!(asked(&asked_path).len(), 4);

    let mut with_tools = chat_body("Which gauge reads high?");
    with_tools["model"] = serde_json::json!(VISION_MODEL);
    with_tools["tools"] = read_tag_tool();
    let mut audio = chat_body("What does this pump sound like?");
    audio["model"] = serde_json::json!(VISION_MODEL);
    audio["messages"] = serde_json::json!([{ "role": "user", "content": [
        { "type": "input_audio", "input_audio": { "format": "wav", "data": silent_wav_base64() } }
    ]}]);
    let mut image_to_text = chat_body("Which gauge reads high?");
    image_to_text["messages"] = serde_json::json!([{ "role": "user", "content": [
        { "type": "image_url", "image_url": { "url": image } }
    ]}]);
    for body in [with_tools, audio, image_to_text] {
        let (status, answer) = connection
            .request("POST", "/v1/chat/completions", Some(body))
            .await;
        assert_eq!(status, 400, "{answer}");
        assert!(error_message(&answer).contains("NPU card"), "{answer}");
    }
    assert_eq!(asked(&asked_path).len(), 4);
    running.stop().await;
}

/// The form fields, the file and the word the refusal must name.
type Refusal<'a> = (&'a [(&'a str, &'a str)], Option<Vec<u8>>, &'a str);

async fn post_audio(
    connection: &mut common::Connection,
    path: &str,
    fields: &[(&str, &str)],
    wav: Option<&[u8]>,
) -> (u16, String, String) {
    let (content_type, body) = audio_form(fields, wav);
    let (status, headers, bytes) = connection
        .raw_bytes("POST", path, &[("content-type", content_type)], body)
        .await;
    let answer_type = headers
        .get("content-type")
        .map(|value| value.to_str().unwrap().to_string())
        .unwrap_or_default();
    (
        status,
        answer_type,
        String::from_utf8(bytes.to_vec()).unwrap(),
    )
}

/// specs/0097 CST-3 and CST-5: a WAV clip is transcribed and translated on the card through both
/// routes, in the three answer formats; the model loads once, recorded with its device.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn the_card_transcribes_and_translates_wav_clips() {
    let site = speech_site();
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;
    let clip = tone_wav(0.5, 16_000);
    // specs/0099 SPL-5: the speech model is listed before its first clip.
    let speech = listed(&mut connection).await[SPEECH_MODEL].clone();
    assert_eq!(speech["role"], "transcription");
    assert_eq!(speech["media"], serde_json::json!(["audio"]));
    assert_eq!(speech["loaded"], false);
    assert_eq!(speech["estimated_bytes"], 2 * STUB_MODEL_BYTES as u64);

    let (status, kind, body) = post_audio(
        &mut connection,
        "/v1/audio/transcriptions",
        &[("model", SPEECH_MODEL), ("language", "de")],
        Some(&clip),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert!(kind.starts_with("application/json"), "{kind}");
    let answer: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(answer, serde_json::json!({ "text": SPEECH_TEXT }));

    let (status, kind, body) = post_audio(
        &mut connection,
        "/v1/audio/transcriptions",
        &[("model", SPEECH_MODEL), ("response_format", "text")],
        Some(&clip),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert!(kind.starts_with("text/plain"), "{kind}");
    assert_eq!(body, SPEECH_TEXT);

    let (status, _, body) = post_audio(
        &mut connection,
        "/v1/audio/translations",
        &[("model", SPEECH_MODEL), ("response_format", "verbose_json")],
        Some(&clip),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let answer: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(answer["task"], "translate");
    assert_eq!(answer["duration"], 0.5);
    assert_eq!(answer["segments"][1]["start"], 1.5);
    assert_eq!(answer["segments"][1]["text"], " is leaking.");

    // specs/0099 SPL-3: a 44.1 kHz WAV and an M4A clip reach the worker resampled to 16 kHz.
    for (clip, samples) in [
        (tone_wav(0.5, 44_100), 8000),
        (media_fixture("tone-440.m4a"), 0),
    ] {
        let (status, _, body) = post_audio(
            &mut connection,
            "/v1/audio/transcriptions",
            &[("model", SPEECH_MODEL)],
            Some(&clip),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        let reached = asked(&asked_path).pop().unwrap()["samples"][0]
            .as_u64()
            .unwrap();
        if samples > 0 {
            assert!(reached.abs_diff(samples) <= 1, "{reached} samples");
        } else {
            assert!((15_000..=18_500).contains(&reached), "{reached} samples");
        }
    }
    assert_eq!(listed(&mut connection).await[SPEECH_MODEL]["loaded"], true);

    let asked = asked(&asked_path);
    assert_eq!(asked.len(), 5);
    assert_eq!(asked[0]["transcribe"], "transcribe");
    assert_eq!(asked[0]["language"], "de");
    assert_eq!(asked[0]["samples"], serde_json::json!([8000]));
    assert_eq!(asked[2]["transcribe"], "translate");
    let loads: Vec<serde_json::Value> = common::events_named(&site, &running.log, "model_loaded")
        .into_iter()
        .filter(|event| event["fields"]["role"] == "transcription")
        .collect();
    assert_eq!(loads.len(), 1, "{loads:?}");
    assert_eq!(loads[0]["fields"]["device"], "npu-card");
    running.stop().await;
}

/// specs/0097 CST-4 and CST-5: what the routes do not take is refused by name before the worker
/// is asked; a worker that exits fails its clip and the next clip starts a new one.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn speech_refusals_and_a_worker_that_dies() {
    let site = speech_site();
    let directory = common::site_directory(&site, "stub");
    let asked_path = directory.join("asked.jsonl");
    let running = start(&site, Some(stub_executable(&directory, &asked_path))).await;
    let mut connection = running.connect().await;
    let clip = tone_wav(0.5, 16_000);
    let refusals: [Refusal; 5] = [
        (
            &[("model", SPEECH_MODEL)],
            Some(media_fixture("tone-440.opus")),
            "Opus",
        ),
        (
            &[("model", SPEECH_MODEL)],
            Some(b"ID3\x04 not a wav clip".to_vec()),
            "file",
        ),
        (
            &[("model", SPEECH_MODEL)],
            Some(tone_wav(31.0, 16_000)),
            "seconds",
        ),
        (
            &[("model", SPEECH_MODEL), ("temperature", "0")],
            Some(clip.clone()),
            "temperature",
        ),
        (
            &[("model", SPEECH_MODEL), ("response_format", "srt")],
            Some(clip.clone()),
            "srt",
        ),
    ];
    for (fields, wav, named) in refusals {
        let (status, _, body) = post_audio(
            &mut connection,
            "/v1/audio/transcriptions",
            fields,
            wav.as_deref(),
        )
        .await;
        assert_eq!(status, 400, "{body}");
        assert!(body.contains(named), "{named}: {body}");
    }
    assert!(asked(&asked_path).is_empty());

    let (status, _, body) = post_audio(
        &mut connection,
        "/v1/audio/transcriptions",
        &[("model", SPEECH_MODEL), ("language", SPEECH_DIE)],
        Some(&clip),
    )
    .await;
    assert_ne!(status, 200, "{body}");
    assert!(body.contains("NPU card worker"), "{body}");
    let (status, _, body) = post_audio(
        &mut connection,
        "/v1/audio/transcriptions",
        &[("model", SPEECH_MODEL)],
        Some(&clip),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    running.stop().await;
}

/// specs/0097 CST-5: without the card worker a speech model is refused naming the option.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn speech_without_the_card_worker_is_refused() {
    let site = speech_site();
    let clip = tone_wav(0.5, 16_000);
    let running = start(&site, None).await;
    let mut connection = running.connect().await;
    let (status, _, body) = post_audio(
        &mut connection,
        "/v1/audio/transcriptions",
        &[("model", SPEECH_MODEL)],
        Some(&clip),
    )
    .await;
    assert_ne!(status, 200, "{body}");
    assert!(body.contains("--npu-card-worker"), "{body}");
    running.stop().await;
}

/// specs/0099 SPL-6: a card model whose configuration does not fit its role is left out of the
/// list, beside the models that are listed.
#[tokio::test]
#[ignore = "needs TEST_MODEL and ANET_TEST_NPU_CARD_CGROUP"]
async fn card_models_of_the_wrong_role_are_left_out_of_the_list() {
    use anet_npu_card::testing::{SPEECH_CONFIGURATION, TEXT_CONFIGURATION, compiled_model_bytes};
    use anet_trust::sign::BundleSpec;
    use anet_trust::{BundleKind, ModelRole};
    let site = speech_site();
    import_language_model(
        &site,
        "speech-as-chat.hef",
        4,
        &compiled_model_bytes(SPEECH_CONFIGURATION, 4096, 0),
    );
    let source = common::site_directory(&site, "source-chat-as-speech");
    std::fs::write(
        source.join("chat-as-speech.hef"),
        compiled_model_bytes(TEXT_CONFIGURATION, 4096, 0),
    )
    .unwrap();
    common::import_bundle(
        &site,
        &source,
        &BundleSpec {
            role: ModelRole::transcription(),
            kind: BundleKind::Base,
            version: 2,
            base_bundle: None,
            entry: "chat-as-speech.hef".to_string(),
        },
    );
    let running = start(&site, None).await;
    let mut connection = running.connect().await;
    let names: Vec<String> = listed(&mut connection).await.into_keys().collect();
    assert_eq!(
        names,
        [
            CARD_MODEL.to_string(),
            SPEECH_MODEL.to_string(),
            anet_test_support::SIGNED_MODEL_NAME.to_string()
        ]
    );
    running.stop().await;
}
