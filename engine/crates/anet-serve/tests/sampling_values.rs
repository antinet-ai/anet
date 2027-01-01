//! The values an answer's words are drawn with, and the place each comes
//! from, over the running service on an engine that keeps what it was asked
//! for (specs/0202).

mod common;

use anet_catalog::Catalog;
use anet_explain::sampler_config::{SamplerConfig, TokenDraw};
use anet_gguf::{GgufHeader, MetadataValue};
use anet_serve::engine::ModelHost;
use anet_serve::sampling::ModelSampling;
use anet_trust::Sha256Digest;
use common::connected_site::{CONTEXT, Lab, chat, with};
use common::scripted_engine::{MODEL, Written};
use common::{Connection, events_named};
use serde_json::{Value, json};

const CHAT: &str = "/v1/chat/completions";
const RESPONSES: &str = "/v1/responses";
const MESSAGES: &str = "/v1/messages";
const LOCAL_CHAT: &str = "/api/chat";

fn catalogs(name: &str, tag: &str) -> ModelSampling {
    let catalog = Catalog::embedded().unwrap();
    let digest = &catalog.entry(name, Some(tag)).unwrap().sha256;
    ModelSampling::of(None, &[digest.parse().unwrap()], ModelHost::Engine).unwrap()
}

fn files(keys: &[(&str, MetadataValue)]) -> ModelSampling {
    let header = GgufHeader {
        version: 3,
        alignment: 32,
        metadata: keys
            .iter()
            .map(|(key, value)| (key.to_string(), value.clone()))
            .collect(),
        tensors: Vec::new(),
        data_offset: 0,
        data_size: 0,
        files: Vec::new(),
    };
    let digest = Sha256Digest::of_bytes(b"no model of the catalog");
    ModelSampling::of(Some(&header), &[digest], ModelHost::Engine).unwrap()
}

async fn lab_of(sampling: ModelSampling) -> Lab {
    let lab = Lab::new(Some(true), CONTEXT).await;
    lab.engine.draws_with(sampling);
    lab.engine
        .answer_with((0..12).map(|_| vec![Written::Text("yes")]).collect());
    lab
}

/// The settings the engine was given for `body`.
async fn drawn_with(lab: &Lab, client: &mut Connection, path: &str, body: Value) -> SamplerConfig {
    let (status, answer) = client.request("POST", path, Some(body)).await;
    assert_eq!(status, 200, "{answer}");
    lab.engine
        .options()
        .pop()
        .expect("the engine was asked")
        .sampler
}

fn local_chat() -> Value {
    json!({
        "model": MODEL, "stream": false,
        "messages": [{ "role": "user", "content": "Well?" }]
    })
}

/// SMP-1: every route that chats takes the model's own values, and SMP-2:
/// a request that names one value gets the others from the model.
#[tokio::test]
async fn every_chat_route_draws_with_the_models_values() {
    let lab = lab_of(catalogs("lfm2", "8b-a1b")).await;
    let mut client = lab.operator().await;
    let responses = json!({ "model": MODEL, "input": "Well?" });
    let messages = json!({
        "model": MODEL, "max_tokens": 64,
        "messages": [{ "role": "user", "content": "Well?" }]
    });
    for (path, body) in [
        (CHAT, chat("Well?")),
        (RESPONSES, responses),
        (MESSAGES, messages),
        (LOCAL_CHAT, local_chat()),
    ] {
        let sampler = drawn_with(&lab, &mut client, path, body).await;
        assert_eq!(sampler.temperature, Some(0.3), "{path}");
        assert_eq!(sampler.min_p, Some(0.15), "{path}");
        assert_eq!(sampler.top_k, None, "{path}");
        let penalties = sampler.penalties.expect("the maker's penalty");
        assert_eq!(penalties.repeat, 1.05, "{path}");
        assert_eq!(penalties.last_tokens, -1, "{path}");
    }
    let one_value = with(chat("Well?"), "temperature", json!(0.9));
    let sampler = drawn_with(&lab, &mut client, CHAT, one_value).await;
    assert_eq!(sampler.temperature, Some(0.9));
    assert_eq!(sampler.min_p, Some(0.15));
}

/// SMP-4: a catalog's penalty does not change an answer at temperature 0.
#[tokio::test]
async fn temperature_zero_takes_the_likeliest_word() {
    let lab = lab_of(catalogs("lfm2", "8b-a1b")).await;
    let mut client = lab.operator().await;
    let body = with(chat("Well?"), "temperature", json!(0));
    let sampler = drawn_with(&lab, &mut client, CHAT, body).await;
    assert_eq!(sampler.draw, TokenDraw::Likeliest);
    assert_eq!(sampler.penalties, None);
    assert_eq!(sampler.min_p, None);
}

/// SMP-10: the second set, whether the request, the effort it asks for or
/// the site's setting switches thinking off.
#[tokio::test]
async fn an_answer_without_thinking_draws_with_the_second_set() {
    let lab = lab_of(catalogs("qwen3", "4b")).await;
    let mut client = lab.operator().await;
    let thinking = drawn_with(&lab, &mut client, CHAT, chat("Well?")).await;
    assert_eq!(
        (thinking.temperature, thinking.top_p),
        (Some(0.6), Some(0.95))
    );

    let by_the_request = with(
        chat("Well?"),
        "chat_template_kwargs",
        json!({ "enable_thinking": false }),
    );
    let by_the_effort = with(chat("Well?"), "reasoning_effort", json!("none"));
    for body in [by_the_request, by_the_effort] {
        let sampler = drawn_with(&lab, &mut client, CHAT, body).await;
        assert_eq!((sampler.temperature, sampler.top_p), (Some(0.7), Some(0.8)));
    }

    client.login("configure-admin").await;
    let (_, mut settings) = client.request("GET", "/v1/settings", None).await;
    settings["serve"]["template_defaults"] = json!({ MODEL: { "enable_thinking": false } });
    let (status, answer) = client.request("PUT", "/v1/settings", Some(settings)).await;
    assert_eq!(status, 200, "{answer}");
    client.login("operator").await;
    let by_the_site = drawn_with(&lab, &mut client, CHAT, chat("Well?")).await;
    assert_eq!(
        (by_the_site.temperature, by_the_site.top_p),
        (Some(0.7), Some(0.8))
    );
}

/// SMP-17 and SMP-18: a named value is applied, a named 0 stands against
/// the catalog's penalty, and one out of bounds is refused by its name.
#[tokio::test]
async fn a_request_names_its_own_penalties_and_smallest_probability() {
    let lab = lab_of(catalogs("lfm2.5", "8b-a1b")).await;
    let mut client = lab.operator().await;
    let mut named = chat("Well?");
    named["min_p"] = json!(0.05);
    named["repeat_penalty"] = json!(1.2);
    named["presence_penalty"] = json!(0.5);
    named["frequency_penalty"] = json!(0.25);
    let sampler = drawn_with(&lab, &mut client, CHAT, named).await;
    let penalties = sampler.penalties.unwrap();
    assert_eq!(sampler.min_p, Some(0.05));
    assert_eq!(
        (penalties.repeat, penalties.presence, penalties.frequency),
        (1.2, 0.5, 0.25)
    );

    let off = with(chat("Well?"), "repeat_penalty", json!(1));
    assert_eq!(
        drawn_with(&lab, &mut client, CHAT, off).await.penalties,
        None
    );
    for options in [
        json!({ "repeat_penalty": 1.0 }),
        json!({ "repeat_last_n": 0 }),
    ] {
        let body = with(local_chat(), "options", options);
        let sampler = drawn_with(&lab, &mut client, LOCAL_CHAT, body).await;
        let is_off = sampler
            .penalties
            .is_none_or(|penalties| penalties.last_tokens == 0);
        assert!(is_off, "{:?}", sampler.penalties);
    }

    for (field, value) in [
        ("min_p", json!(1.0)),
        ("repeat_penalty", json!(2.5)),
        ("presence_penalty", json!(-3)),
        ("frequency_penalty", json!(3)),
    ] {
        let body = with(chat("Well?"), field, value);
        let (status, refused) = client.request("POST", CHAT, Some(body)).await;
        assert_eq!(status, 400, "{refused}");
        let message = refused["error"]["message"].as_str().unwrap();
        assert!(message.contains(field), "{message}");
    }
}

/// SMP-22: the values the answer was drawn with, whoever named them.
#[tokio::test]
async fn the_responses_route_states_the_values_of_its_answer() {
    let lab = lab_of(catalogs("qwen3", "4b")).await;
    let mut client = lab.operator().await;
    let body = json!({ "model": MODEL, "input": "Well?" });
    let (status, answer) = client.request("POST", RESPONSES, Some(body.clone())).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(
        (&answer["temperature"], &answer["top_p"]),
        (&json!(0.6), &json!(0.95))
    );
    let named = with(body, "temperature", json!(0.2));
    let (_, answer) = client.request("POST", RESPONSES, Some(named)).await;
    assert_eq!(
        (&answer["temperature"], &answer["top_p"]),
        (&json!(0.2), &json!(0.95))
    );
}

/// SMP-14 to SMP-16: the right needed, the refusal with the value's name,
/// the change and its removal in the log, and the site's value in use.
#[tokio::test]
async fn a_site_sets_and_removes_a_models_values() {
    let lab = lab_of(catalogs("qwen3", "4b")).await;
    let mut client = lab.operator().await;
    client.login("configure-admin").await;
    let (_, settings) = client.request("GET", "/v1/settings", None).await;
    let setting = |values: Value| {
        let mut changed = settings.clone();
        changed["serve"]["sampling_values"] = values;
        changed
    };
    let wanted = setting(json!({ MODEL: { "temperature": 0.1, "repeat_penalty": 1.1 } }));

    client.login("operator").await;
    let (status, refused) = client
        .request("PUT", "/v1/settings", Some(wanted.clone()))
        .await;
    assert_eq!(status, 403, "{refused}");

    client.login("configure-admin").await;
    let outside = setting(json!({ MODEL: { "min_p": 1.5 } }));
    let (status, refused) = client.request("PUT", "/v1/settings", Some(outside)).await;
    assert_eq!(status, 400, "{refused}");
    assert!(refused.to_string().contains("min_p"), "{refused}");

    let (status, answer) = client.request("PUT", "/v1/settings", Some(wanted)).await;
    assert_eq!(status, 200, "{answer}");
    client.login("operator").await;
    for thinking in [true, false] {
        let kwargs = json!({ "enable_thinking": thinking });
        let body = with(chat("Well?"), "chat_template_kwargs", kwargs);
        let sampler = drawn_with(&lab, &mut client, CHAT, body).await;
        assert_eq!(sampler.temperature, Some(0.1));
        assert_eq!(sampler.penalties.unwrap().repeat, 1.1);
        assert_eq!(sampler.top_k, Some(20));
    }

    client.login("configure-admin").await;
    let (status, answer) = client
        .request("PUT", "/v1/settings", Some(setting(json!({}))))
        .await;
    assert_eq!(status, 200, "{answer}");
    let changes: Vec<Value> = events_named(&lab.site, &lab.running.log, "settings_changed")
        .into_iter()
        .map(|event| event["fields"].clone())
        .filter(|fields| fields["model"] == MODEL)
        .collect();
    assert_eq!(changes.len(), 2, "{changes:?}");
    assert_eq!(changes[0]["change"], "sampling_values_set");
    assert_eq!(changes[0]["temperature"], "0.1");
    assert_eq!(changes[0]["repeat_penalty"], "1.1");
    assert_eq!(changes[1]["change"], "sampling_values_removed");
    assert_eq!(changes[1]["temperature"], "removed");
}

async fn listed(client: &mut Connection) -> Value {
    let (status, models) = client.request("GET", "/v1/models", None).await;
    assert_eq!(status, 200, "{models}");
    models["data"][0]["sampling"].clone()
}

/// SMP-19: both sets with the place of each value, in the listing and in
/// the local API's details.
#[tokio::test]
async fn the_details_state_both_sets_and_where_each_value_comes_from() {
    let lab = lab_of(catalogs("qwen3", "4b")).await;
    let mut client = lab.operator().await;
    let sampling = listed(&mut client).await;
    assert_eq!(
        sampling["values"]["temperature"],
        json!({ "value": 0.6, "from": "catalog" })
    );
    assert_eq!(
        sampling["without_thinking"]["top_p"],
        json!({ "value": 0.8, "from": "catalog" })
    );
    assert_eq!(sampling["values"]["repeat_last_n"]["value"], -1);
    let (status, shown) = client
        .request("POST", "/api/show", Some(json!({ "model": MODEL })))
        .await;
    assert_eq!(status, 200, "{shown}");
    assert_eq!(shown["sampling"], sampling);
    let parameters = shown["parameters"].as_str().unwrap();
    assert!(parameters.contains("temperature 0.6\n"), "{parameters}");
}

/// SMP-7, SMP-8 and SMP-20: a file's values out of bounds are named with
/// the number they held, and no text of the header is shown.
#[tokio::test]
async fn the_details_name_what_of_the_file_is_not_used() {
    let lab = lab_of(files(&[
        ("general.sampling.temp", MetadataValue::F32(50.0)),
        (
            "general.sampling.top_p",
            MetadataValue::String("\u{1b}[31mstolen words".to_string()),
        ),
        ("general.sampling.top_k", MetadataValue::I32(10)),
        ("general.sampling.mirostat", MetadataValue::I32(2)),
    ]))
    .await;
    let mut client = lab.operator().await;
    let sampling = listed(&mut client).await;
    assert_eq!(
        sampling["file_values_left_out"],
        json!([
            { "key": "general.sampling.temp", "held": 50.0 },
            { "key": "general.sampling.top_p" }
        ])
    );
    assert_eq!(
        sampling["file_keys_not_applied"],
        json!(["general.sampling.mirostat"])
    );
    assert_eq!(
        sampling["values"]["temperature"],
        json!({ "value": 0.8, "from": "engine" })
    );
    assert_eq!(
        sampling["values"]["top_k"],
        json!({ "value": 10, "from": "file" })
    );
    assert!(!sampling.to_string().contains("stolen"), "{sampling}");
}
