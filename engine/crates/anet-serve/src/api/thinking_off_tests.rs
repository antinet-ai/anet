//! Thinking switched off through each API reaches the model's chat template
//! (specs/0136, TBG-11 to TBG-13).

use std::collections::HashMap;

use anet_trust::ServeSettings;
use serde_json::{Value, json};

use super::super::bounds::{BoundedRequest, MAX_TEMPLATE_VARIABLES, bound_request};
use super::super::messages::{self, MessagesRequest};

const THINKING: &str = "enable_thinking";

fn with_fields(extra: Value) -> Value {
    let mut body = json!({
        "model": "assistant",
        "max_tokens": 512,
        "messages": [{ "role": "user", "content": "Name a pump." }]
    });
    for (key, value) in extra.as_object().expect("extra fields are an object") {
        body[key] = value.clone();
    }
    body
}

fn chat(extra: Value, settings: &ServeSettings) -> BoundedRequest {
    let request = serde_json::from_value(with_fields(extra)).unwrap();
    bound_request(request, settings).unwrap()
}

fn messages(extra: Value, settings: &ServeSettings) -> BoundedRequest {
    let request: MessagesRequest = serde_json::from_value(with_fields(extra)).unwrap();
    bound_request(messages::translate(request).unwrap(), settings).unwrap()
}

fn site_that_thinks() -> ServeSettings {
    let mut settings = ServeSettings::default();
    settings.template_defaults.insert(
        "assistant".to_string(),
        [(THINKING.to_string(), true), ("brief".to_string(), true)].into(),
    );
    settings
}

fn variables(bounded: BoundedRequest) -> HashMap<String, bool> {
    bounded.options.template_variables.unwrap_or_default()
}

/// TBG-11.
#[test]
fn thinking_switched_off_is_told_to_the_template() {
    let plain = ServeSettings::default();
    let thinks = site_that_thinks();
    for extra in [
        json!({ "reasoning_effort": "none" }),
        json!({ "reasoning_effort": "minimal" }),
        json!({ "thinking_budget_tokens": 0 }),
    ] {
        assert_eq!(
            variables(chat(extra.clone(), &plain)),
            HashMap::from([(THINKING.to_string(), false)]),
            "{extra}"
        );
        let over_the_site = variables(chat(extra.clone(), &thinks));
        assert!(!over_the_site[THINKING], "{extra}");
        assert!(over_the_site["brief"], "{extra}");
    }
    for extra in [
        json!({ "thinking": { "type": "disabled" } }),
        json!({ "thinking": { "type": "enabled", "budget_tokens": 0 } }),
        json!({ "output_config": { "effort": "none" } }),
    ] {
        for settings in [&plain, &thinks] {
            let told = variables(messages(extra.clone(), settings));
            assert!(!told[THINKING], "{extra}");
        }
    }
}

#[test]
fn any_other_budget_leaves_the_template_settings_as_they_were() {
    let plain = ServeSettings::default();
    let thinks = site_that_thinks();
    for extra in [
        json!({}),
        json!({ "reasoning_effort": "low" }),
        json!({ "thinking_budget_tokens": 1 }),
    ] {
        let bounded = chat(extra.clone(), &plain);
        assert_eq!(bounded.options.template_variables, None, "{extra}");
        assert!(variables(chat(extra, &thinks))[THINKING]);
    }
    let adaptive = json!({ "thinking": { "type": "adaptive" } });
    assert_eq!(messages(adaptive, &plain).options.template_variables, None);
}

/// TBG-12.
#[test]
fn a_request_that_names_the_template_setting_itself_keeps_it() {
    let extra = json!({
        "reasoning_effort": "none",
        "chat_template_kwargs": { "enable_thinking": true }
    });
    let bounded = chat(extra, &ServeSettings::default());
    assert_eq!(bounded.options.sampler.thinking_budget, Some(0));
    assert!(variables(bounded)[THINKING]);
}

/// TBG-13.
#[test]
fn a_request_with_every_template_setting_it_may_send_is_still_accepted() {
    let sent: HashMap<String, bool> = (0..MAX_TEMPLATE_VARIABLES)
        .map(|index| (format!("setting_{index}"), true))
        .collect();
    let extra = json!({ "reasoning_effort": "none", "chat_template_kwargs": sent });
    let applied = variables(chat(extra, &ServeSettings::default()));
    assert_eq!(applied.len(), MAX_TEMPLATE_VARIABLES + 1);
    assert!(!applied[THINKING]);
}
