//! Images and audio on the chat routes (specs/0026, VIS-1, VIS-5 to
//! VIS-8). Needs `TEST_MODEL` (the text-only chat model the fixture
//! imports) and `ANET_TEST_VISION_MODEL`, a GGUF vision model whose
//! projector sits beside it as `<stem>.mmproj.gguf`.

mod common;

use anet_test_support::SignedModelSite as Site;
use anet_trust::sign::BundleSpec;
use anet_trust::{BundleKind, ModelRole, PROJECTOR_FILE_NAME};
use base64::Engine as _;
use common::{Connection, Running, config, events_named, import_bundle, site_directory};
use std::path::PathBuf;

const VISION_MODEL_VARIABLE: &str = "ANET_TEST_VISION_MODEL";
const VISION_MODEL: &str = "vision-model";
const TEXT_MODEL: &str = "test-model";

fn vision_model_path() -> PathBuf {
    PathBuf::from(std::env::var_os(VISION_MODEL_VARIABLE).unwrap_or_else(|| {
        panic!(
            "Set {VISION_MODEL_VARIABLE} to a vision model's GGUF file with its projector beside it"
        )
    }))
    .canonicalize()
    .unwrap()
}

fn projector_path() -> PathBuf {
    let model = vision_model_path();
    let stem = model.file_stem().unwrap().to_str().unwrap();
    model.with_file_name(format!("{stem}.mmproj.gguf"))
}

fn link_or_copy(source: &std::path::Path, target: &std::path::Path) {
    std::fs::hard_link(source, target)
        .or_else(|_| std::fs::copy(source, target).map(|_| ()))
        .unwrap();
}

/// The fixture's site with the vision model and its projector imported
/// beside the text model.
fn site_with_vision_model() -> Site {
    let site = Site::prepare(|_| {});
    let source = site_directory(&site, "vision-source");
    let entry = format!("{VISION_MODEL}.gguf");
    link_or_copy(&vision_model_path(), &source.join(&entry));
    link_or_copy(&projector_path(), &source.join(PROJECTOR_FILE_NAME));
    import_bundle(
        &site,
        &source,
        &BundleSpec {
            role: ModelRole::explanation(),
            kind: BundleKind::Base,
            // The fixture's text model is version 1 of the same role and
            // signer.
            version: 2,
            base_bundle: None,
            entry,
        },
    );
    site
}

/// A small PNG of `side` by `side` pixels with a red-to-blue gradient.
fn png_bytes(side: u32) -> Vec<u8> {
    png_bytes_with_green(side, 0)
}

/// The same gradient with every pixel's green set to `green`, so two
/// images of one size differ in their bytes and nothing else.
fn png_bytes_with_green(side: u32, green: u8) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((side * side * 3) as usize);
    for y in 0..side {
        for x in 0..side {
            rgb.push((x * 255 / side.max(2).saturating_sub(1)) as u8);
            rgb.push(green);
            rgb.push((y * 255 / side.max(2).saturating_sub(1)) as u8);
        }
    }
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, side, side);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&rgb).unwrap();
    }
    bytes
}

fn data_url(bytes: &[u8]) -> String {
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

fn image_part(url: &str) -> serde_json::Value {
    serde_json::json!({ "type": "image_url", "image_url": { "url": url } })
}

fn chat_with_parts(model: &str, parts: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "model": model,
        "max_tokens": 12,
        "temperature": 0,
        "messages": [{ "role": "user", "content": parts }]
    })
}

async fn refused(client: &mut Connection, path: &str, body: serde_json::Value) -> (String, String) {
    let (status, answer) = client.request("POST", path, Some(body)).await;
    assert_eq!(status, 400, "{answer}");
    (
        answer["error"]["type"].as_str().unwrap().to_string(),
        answer["error"]["message"].as_str().unwrap().to_string(),
    )
}

/// VIS-1, VIS-5, VIS-6, VIS-7, VIS-8 on the chat-completions route and
/// VIS-5 on the Messages route.
#[tokio::test]
async fn images_reach_the_projector_and_are_bounded() {
    let site = site_with_vision_model();
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut client = running.connect().await;

    // VIS-8: the listing says what each model reads.
    let (status, body) = client.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{body}");
    for model in body["data"].as_array().unwrap() {
        let expected = if model["id"] == VISION_MODEL {
            serde_json::json!(["vision"])
        } else {
            serde_json::json!([])
        };
        assert_eq!(model["media"], expected, "{model}");
    }

    // VIS-5: a data-URL image beside text is answered.
    let image = png_bytes(32);
    let (status, body) = client
        .request(
            "POST",
            "/v1/chat/completions",
            Some(chat_with_parts(
                VISION_MODEL,
                serde_json::json!([
                    image_part(&data_url(&image)),
                    { "type": "text", "text": "What colours are in this image?" }
                ]),
            )),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    let answer = body["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(!answer.trim().is_empty(), "{body}");
    let text_only_tokens = {
        let (status, text_body) = client
            .request(
                "POST",
                "/v1/chat/completions",
                Some(chat_with_parts(
                    VISION_MODEL,
                    serde_json::json!([{ "type": "text", "text": "What colours are in this image?" }]),
                )),
            )
            .await;
        assert_eq!(status, 200, "{text_body}");
        text_body["usage"]["prompt_tokens"].as_u64().unwrap()
    };
    assert!(
        body["usage"]["prompt_tokens"].as_u64().unwrap() > text_only_tokens,
        "the image added no prompt tokens: {body}"
    );

    // VIS-5: the Messages route takes an image block.
    let (status, body) = client
        .request(
            "POST",
            "/v1/messages",
            Some(serde_json::json!({
                "model": VISION_MODEL,
                "max_tokens": 12,
                "messages": [{ "role": "user", "content": [
                    { "type": "image", "source": { "type": "base64", "media_type": "image/png",
                      "data": base64::engine::general_purpose::STANDARD.encode(&image) } },
                    { "type": "text", "text": "Describe it." }
                ] }]
            })),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["content"][0]["type"], "text", "{body}");

    // VIS-5: a URL that is not a data URL, an unknown part and the marker
    // spelled in text are refused.
    let (kind, message) = refused(
        &mut client,
        "/v1/chat/completions",
        chat_with_parts(
            VISION_MODEL,
            serde_json::json!([image_part("https://example.com/a.png")]),
        ),
    )
    .await;
    assert_eq!(kind, "bound");
    assert!(message.contains("nothing is fetched"), "{message}");
    let (_, message) = refused(
        &mut client,
        "/v1/chat/completions",
        chat_with_parts(
            VISION_MODEL,
            serde_json::json!([{ "type": "video", "video": {} }]),
        ),
    )
    .await;
    assert!(message.contains("unknown part type"), "{message}");
    // specs/0171 CDA-21: on the Messages route a URL is not fetched either,
    // and a note stands in for the image.
    let request_with = |content: serde_json::Value| {
        serde_json::json!({
            "model": VISION_MODEL,
            "max_tokens": 12,
            "messages": [{ "role": "user", "content": content }]
        })
    };
    let mut input_tokens = Vec::new();
    for content in [
        serde_json::json!([
            { "type": "image", "source": { "type": "url", "url": "https://example.com/a.png" } }
        ]),
        serde_json::json!([
            { "type": "text", "text": "[An image was left out here, and you cannot see it.]\n" }
        ]),
    ] {
        let (status, body) = client
            .request("POST", "/v1/messages", Some(request_with(content)))
            .await;
        assert_eq!(status, 200, "{body}");
        let usage = &body["usage"];
        input_tokens.push(
            usage["input_tokens"].as_u64().unwrap()
                + usage["cache_read_input_tokens"].as_u64().unwrap(),
        );
    }
    assert_eq!(input_tokens[0], input_tokens[1]);
    let (_, message) = refused(
        &mut client,
        "/v1/chat/completions",
        chat_with_parts(VISION_MODEL, serde_json::json!("Say <__media__> please")),
    )
    .await;
    assert!(message.contains("media marker"), "{message}");

    // VIS-5, VIS-6: the media count and the pixel bound.
    let most_media = anet_trust::access::ServeSettings::default().max_media_per_request;
    let one_too_many: Vec<serde_json::Value> = (0..=most_media)
        .map(|_| image_part(&data_url(&image)))
        .collect();
    let (_, message) = refused(
        &mut client,
        "/v1/chat/completions",
        chat_with_parts(VISION_MODEL, serde_json::Value::Array(one_too_many)),
    )
    .await;
    assert!(
        message.contains(&format!("at most {most_media} media")),
        "{message}"
    );
    let mut admin = running.connect().await;
    admin.login("configure-admin").await;
    let (status, mut settings) = admin.request("GET", "/v1/settings", None).await;
    assert_eq!(status, 200, "{settings}");
    settings["serve"]["max_image_pixels"] = serde_json::json!(100);
    let (status, body) = admin.request("PUT", "/v1/settings", Some(settings)).await;
    assert_eq!(status, 200, "{body}");
    let (_, message) = refused(
        &mut client,
        "/v1/chat/completions",
        chat_with_parts(
            VISION_MODEL,
            serde_json::json!([image_part(&data_url(&image))]),
        ),
    )
    .await;
    assert!(
        message.contains("above the bound of 100 pixels"),
        "{message}"
    );

    // VIS-7: every refusal above was recorded against the field.
    let refusals = events_named(&site, &running.log, "request_refused");
    assert!(refusals.len() >= 5, "{refusals:?}");
    assert!(
        refusals
            .iter()
            .all(|event| event["fields"]["field"] == "messages"),
        "{refusals:?}"
    );

    // VIS-1: the text-only model refuses media with its own error.
    let (kind, _) = refused(
        &mut client,
        "/v1/chat/completions",
        chat_with_parts(
            TEXT_MODEL,
            serde_json::json!([image_part(&data_url(&png_bytes(8)))]),
        ),
    )
    .await;
    assert_eq!(kind, "media_not_supported");
}

/// specs/0050 RSP-2, RSP-12 with an image: a Responses request with an
/// `input_image` is answered on the vision model, its count equals the
/// run's input tokens, and the image's positions are part of both.
#[tokio::test]
async fn responses_count_images_as_the_run_reads_them() {
    let site = site_with_vision_model();
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut client = running.connect().await;
    let request = |with_image: bool| {
        let mut content = vec![
            serde_json::json!({ "type": "input_text", "text": "What colours are in this image?" }),
        ];
        if with_image {
            content.insert(
                0,
                serde_json::json!({ "type": "input_image", "image_url": data_url(&png_bytes(32)), "detail": "auto" }),
            );
        }
        serde_json::json!({
            "model": VISION_MODEL,
            "input": [{ "role": "user", "content": content }],
            "max_output_tokens": 8,
            "temperature": 0
        })
    };

    let (status, counted) = client
        .request("POST", "/v1/responses/input_tokens", Some(request(true)))
        .await;
    assert_eq!(status, 200, "{counted}");
    let (status, body) = client
        .request("POST", "/v1/responses", Some(request(true)))
        .await;
    assert_eq!(status, 200, "{body}");
    let text = body["output"][0]["content"][0]["text"].as_str().unwrap();
    assert!(!text.trim().is_empty(), "{body}");
    assert_eq!(
        counted["input_tokens"], body["usage"]["input_tokens"],
        "{body}"
    );

    let (status, text_only) = client
        .request("POST", "/v1/responses/input_tokens", Some(request(false)))
        .await;
    assert_eq!(status, 200, "{text_only}");
    assert!(
        counted["input_tokens"].as_u64().unwrap() > text_only["input_tokens"].as_u64().unwrap(),
        "the image added no tokens to the count"
    );

    // specs/0171 CDA-21: a note stands in for the image on the text-only
    // model, in the count as in the run.
    let mut on_text_model = request(true);
    on_text_model["model"] = serde_json::json!(TEXT_MODEL);
    let (status, counted) = client
        .request(
            "POST",
            "/v1/responses/input_tokens",
            Some(on_text_model.clone()),
        )
        .await;
    assert_eq!(status, 200, "{counted}");
    let (status, body) = client
        .request("POST", "/v1/responses", Some(on_text_model))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        counted["input_tokens"], body["usage"]["input_tokens"],
        "{body}"
    );
    running.stop().await;
}

/// specs/0063, PCH-3: a cached prefix is reused through an image only
/// where the image is the same one. A prompt that differs from a cached
/// one in its image alone starts anew at that image.
#[tokio::test]
async fn a_prompt_that_differs_in_one_image_reuses_nothing_past_it() {
    let site = site_with_vision_model();
    let running = Running::start(config(&site, 16 << 30)).await;
    let mut client = running.connect().await;
    let request = |image: Option<&[u8]>| {
        let mut content = vec![
            // Long enough that the run before the image is worth restoring
            // a stored state for (specs/0065, HPS-4).
            serde_json::json!({ "type": "input_text", "text": "Look carefully at the image that follows this sentence, and at every colour, shape and edge that you can find in it." }),
            serde_json::json!({ "type": "input_text", "text": "What colours are in it?" }),
        ];
        if let Some(image) = image {
            content.insert(
                1,
                serde_json::json!({ "type": "input_image", "image_url": data_url(image), "detail": "auto" }),
            );
        }
        serde_json::json!({
            "model": VISION_MODEL,
            "input": [{ "role": "user", "content": content }],
            "max_output_tokens": 8,
            "temperature": 0
        })
    };
    let input_and_cached = |body: &serde_json::Value| {
        let usage = &body["usage"];
        (
            usage["input_tokens"].as_u64().unwrap(),
            usage["input_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap(),
        )
    };
    let first_image = png_bytes_with_green(32, 0);
    let other_image = png_bytes_with_green(32, 200);

    let (status, with_image) = client
        .request(
            "POST",
            "/v1/responses/input_tokens",
            Some(request(Some(&first_image))),
        )
        .await;
    assert_eq!(status, 200, "{with_image}");
    let (status, text_only) = client
        .request("POST", "/v1/responses/input_tokens", Some(request(None)))
        .await;
    assert_eq!(status, 200, "{text_only}");
    let image_positions =
        with_image["input_tokens"].as_u64().unwrap() - text_only["input_tokens"].as_u64().unwrap();
    assert!(image_positions > 0);

    let (status, first) = client
        .request("POST", "/v1/responses", Some(request(Some(&first_image))))
        .await;
    assert_eq!(status, 200, "{first}");
    let (status, same_image) = client
        .request("POST", "/v1/responses", Some(request(Some(&first_image))))
        .await;
    assert_eq!(status, 200, "{same_image}");
    let (input, cached_with_the_same_image) = input_and_cached(&same_image);
    assert!(
        cached_with_the_same_image > image_positions,
        "the same image was read again: {same_image}"
    );

    let (status, another_image) = client
        .request("POST", "/v1/responses", Some(request(Some(&other_image))))
        .await;
    assert_eq!(status, 200, "{another_image}");
    let (other_input, cached_with_another_image) = input_and_cached(&another_image);
    assert_eq!(other_input, input, "the two images take the same positions");
    assert!(
        cached_with_another_image > 0,
        "the text before the image was read again: {another_image}"
    );
    assert!(
        cached_with_another_image + image_positions < input,
        "positions of another image were reused: {another_image}"
    );
    println!(
        "{input} input tokens, {image_positions} image positions: {cached_with_the_same_image} tokens cached with the same image, {cached_with_another_image} with another"
    );
    running.stop().await;
}
