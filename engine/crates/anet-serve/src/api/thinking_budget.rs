//! The thinking budget a chat request asks for, from whichever API shape it
//! arrived in, bounded before any token is chosen (specs/0136, TBG-4 and
//! TBG-5).

use anet_explain::sampler_config::ReasoningEffort;
use serde_json::Value;

use crate::errors::ServeError;

/// The budgets `reasoning_effort` names stand for. `high` and above set no
/// limit (TBG-4).
const EFFORT_BUDGETS: [(&str, Option<u32>); 7] = [
    ("none", Some(0)),
    ("minimal", Some(0)),
    ("low", Some(64)),
    ("medium", Some(256)),
    ("high", None),
    ("xhigh", None),
    ("max", None),
];

/// Where a request's budget came from, so a refusal names the field the
/// caller sent.
#[derive(Debug, Clone, PartialEq)]
pub enum ThinkingRequest {
    /// Chat Completions `thinking_budget_tokens`.
    Tokens(Value),
    /// Chat Completions `reasoning_effort`.
    Effort(Value),
    /// Messages `thinking`.
    Messages(Value),
}

fn refuse(field: &'static str, reason: impl Into<String>) -> ServeError {
    ServeError::Bound {
        field,
        reason: reason.into(),
    }
}

/// The one thinking request of a Chat Completions request, refusing one
/// that sends both fields (TBG-5).
pub fn from_chat_fields(
    thinking_budget_tokens: Option<Value>,
    reasoning_effort: Option<Value>,
) -> Result<Option<ThinkingRequest>, ServeError> {
    match (thinking_budget_tokens, reasoning_effort) {
        (Some(_), Some(_)) => Err(refuse(
            "thinking_budget_tokens",
            "cannot be given together with reasoning_effort; send one of the two",
        )),
        (Some(tokens), None) => Ok(Some(ThinkingRequest::Tokens(tokens))),
        (None, Some(effort)) => Ok(Some(ThinkingRequest::Effort(effort))),
        (None, None) => Ok(None),
    }
}

/// The budget in tokens, at most `max_tokens`; `None` sets no limit.
pub fn bound_thinking_budget(
    request: Option<ThinkingRequest>,
    max_tokens: u32,
) -> Result<Option<u32>, ServeError> {
    let Some(request) = request else {
        return Ok(None);
    };
    match request {
        ThinkingRequest::Tokens(value) => {
            token_count("thinking_budget_tokens", &value, max_tokens).map(Some)
        }
        ThinkingRequest::Effort(value) => effort_budget(&value, max_tokens),
        ThinkingRequest::Messages(value) => messages_budget(&value, max_tokens),
    }
}

/// The effort a chat template that reads `reasoning_effort` is given for
/// a request's `reasoning_effort`: `low` for `none`, `minimal` and `low`,
/// `medium`, and `high` for `high`, `xhigh` and `max` (specs/0139, RSN-9).
/// Any other request gives none; an unknown name is refused by
/// [`bound_thinking_budget`].
pub fn template_effort(request: &ThinkingRequest) -> Option<ReasoningEffort> {
    let ThinkingRequest::Effort(value) = request else {
        return None;
    };
    match value.as_str()? {
        "none" | "minimal" | "low" => Some(ReasoningEffort::Low),
        "medium" => Some(ReasoningEffort::Medium),
        "high" | "xhigh" | "max" => Some(ReasoningEffort::High),
        _ => None,
    }
}

fn token_count(field: &'static str, value: &Value, max_tokens: u32) -> Result<u32, ServeError> {
    let tokens = value
        .as_u64()
        .ok_or_else(|| refuse(field, "must be a whole number of tokens, 0 or more"))?;
    if tokens > u64::from(max_tokens) {
        return Err(refuse(
            field,
            format!("must be at most the answer's limit of {max_tokens} tokens"),
        ));
    }
    u32::try_from(tokens).map_err(|_| refuse(field, "is too large"))
}

fn effort_budget(value: &Value, max_tokens: u32) -> Result<Option<u32>, ServeError> {
    let name = value
        .as_str()
        .ok_or_else(|| refuse("reasoning_effort", "must be a string"))?;
    let budget = EFFORT_BUDGETS
        .iter()
        .find(|(effort, _)| *effort == name)
        .map(|(_, budget)| *budget)
        .ok_or_else(|| {
            refuse(
                "reasoning_effort",
                format!(
                    "unknown effort {name:?}; none, minimal, low, medium, high, xhigh and max are allowed"
                ),
            )
        })?;
    Ok(budget.map(|tokens| tokens.min(max_tokens)))
}

fn messages_budget(value: &Value, max_tokens: u32) -> Result<Option<u32>, ServeError> {
    let fields = value
        .as_object()
        .ok_or_else(|| refuse("thinking", "must be an object with a type"))?;
    let kind = fields
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse("thinking", "needs a type of enabled or disabled"))?;
    match kind {
        "disabled" => {
            if fields.len() > 1 {
                return Err(refuse(
                    "thinking",
                    "a disabled thinking takes no other field",
                ));
            }
            Ok(Some(0))
        }
        "enabled" => {
            if fields
                .keys()
                .any(|key| key != "type" && key != "budget_tokens")
            {
                return Err(refuse(
                    "thinking",
                    "an enabled thinking takes only type and budget_tokens",
                ));
            }
            let budget = fields.get("budget_tokens").ok_or_else(|| {
                refuse(
                    "thinking.budget_tokens",
                    "is required when thinking is enabled",
                )
            })?;
            token_count("thinking.budget_tokens", budget, max_tokens).map(Some)
        }
        other => Err(refuse(
            "thinking",
            format!("unknown type {other:?}; enabled and disabled are allowed"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn refused_field(result: Result<Option<u32>, ServeError>) -> &'static str {
        match result {
            Err(ServeError::Bound { field, .. }) => field,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn no_thinking_field_sets_no_budget() {
        assert_eq!(bound_thinking_budget(None, 512).unwrap(), None);
        assert_eq!(from_chat_fields(None, None).unwrap(), None);
    }

    #[test]
    fn an_exact_budget_is_read_from_thinking_budget_tokens() {
        let request = from_chat_fields(Some(json!(64)), None).unwrap();
        assert_eq!(bound_thinking_budget(request, 512).unwrap(), Some(64));
        let request = from_chat_fields(Some(json!(0)), None).unwrap();
        assert_eq!(bound_thinking_budget(request, 512).unwrap(), Some(0));
        let request = from_chat_fields(Some(json!(512)), None).unwrap();
        assert_eq!(bound_thinking_budget(request, 512).unwrap(), Some(512));
    }

    #[test]
    fn each_reasoning_effort_name_maps_to_its_budget() {
        let expected = [
            ("none", Some(0)),
            ("minimal", Some(0)),
            ("low", Some(64)),
            ("medium", Some(256)),
            ("high", None),
            ("xhigh", None),
            ("max", None),
        ];
        for (name, budget) in expected {
            let request = from_chat_fields(None, Some(json!(name))).unwrap();
            assert_eq!(
                bound_thinking_budget(request, 4096).unwrap(),
                budget,
                "{name}"
            );
        }
    }

    #[test]
    fn an_effort_budget_never_passes_the_answer_limit() {
        let request = from_chat_fields(None, Some(json!("medium"))).unwrap();
        assert_eq!(bound_thinking_budget(request, 100).unwrap(), Some(100));
    }

    #[test]
    fn the_two_messages_forms_are_read() {
        let enabled = Some(ThinkingRequest::Messages(
            json!({"type": "enabled", "budget_tokens": 128}),
        ));
        assert_eq!(bound_thinking_budget(enabled, 1024).unwrap(), Some(128));
        let disabled = Some(ThinkingRequest::Messages(json!({"type": "disabled"})));
        assert_eq!(bound_thinking_budget(disabled, 1024).unwrap(), Some(0));
    }

    #[test]
    fn a_bad_exact_budget_is_refused_naming_its_field() {
        for value in [json!(-1), json!(2.5), json!("64"), json!(null), json!(513)] {
            let request = from_chat_fields(Some(value.clone()), None).unwrap();
            assert_eq!(
                refused_field(bound_thinking_budget(request, 512)),
                "thinking_budget_tokens",
                "{value}"
            );
        }
    }

    #[test]
    fn a_bad_effort_is_refused_naming_its_field() {
        for value in [json!("fast"), json!(3), json!(""), json!(null)] {
            let request = from_chat_fields(None, Some(value.clone())).unwrap();
            assert_eq!(
                refused_field(bound_thinking_budget(request, 512)),
                "reasoning_effort",
                "{value}"
            );
        }
    }

    #[test]
    fn both_chat_fields_together_are_refused() {
        match from_chat_fields(Some(json!(64)), Some(json!("low"))) {
            Err(ServeError::Bound { field, .. }) => assert_eq!(field, "thinking_budget_tokens"),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_bad_messages_thinking_is_refused_naming_its_field() {
        let cases = [
            (json!("enabled"), "thinking"),
            (json!({}), "thinking"),
            (json!({"type": "adaptive"}), "thinking"),
            (json!({"type": "disabled", "budget_tokens": 5}), "thinking"),
            (
                json!({"type": "enabled", "budget_tokens": 5, "extra": 1}),
                "thinking",
            ),
            (json!({"type": "enabled"}), "thinking.budget_tokens"),
            (
                json!({"type": "enabled", "budget_tokens": -5}),
                "thinking.budget_tokens",
            ),
            (
                json!({"type": "enabled", "budget_tokens": 2048}),
                "thinking.budget_tokens",
            ),
        ];
        for (value, field) in cases {
            let request = Some(ThinkingRequest::Messages(value.clone()));
            assert_eq!(
                refused_field(bound_thinking_budget(request, 1024)),
                field,
                "{value}"
            );
        }
    }
}

/// The budget as a whole request carries it through each API's bounds
/// (TBG-4, TBG-5).
#[cfg(test)]
mod request_tests {
    use super::super::bounds::bound_request;
    use super::super::messages::{MessagesRequest, translate};
    use super::super::types::ChatCompletionRequest;
    use crate::errors::ServeError;
    use anet_explain::sampler_config::ReasoningEffort;
    use anet_trust::ServeSettings;
    use serde_json::{Value, json};

    fn chat_budget(extra: Value) -> Result<Option<u32>, ServeError> {
        let mut body = json!({
            "model": "assistant",
            "max_tokens": 512,
            "messages": [{ "role": "user", "content": "Name a pump." }]
        });
        for (key, value) in extra.as_object().expect("extra fields are an object") {
            body[key] = value.clone();
        }
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        bound_request(request, &ServeSettings::default())
            .map(|bounded| bounded.options.sampler.thinking_budget())
    }

    fn messages_budget(thinking: Value) -> Result<Option<u32>, ServeError> {
        let request: MessagesRequest = serde_json::from_value(json!({
            "model": "assistant",
            "max_tokens": 512,
            "messages": [{ "role": "user", "content": "Name a pump." }],
            "thinking": thinking
        }))
        .unwrap();
        translate(request)
            .and_then(|chat| bound_request(chat, &ServeSettings::default()))
            .map(|bounded| bounded.options.sampler.thinking_budget())
    }

    fn refused(result: Result<Option<u32>, ServeError>) -> &'static str {
        match result {
            Err(ServeError::Bound { field, .. }) => field,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    fn chat_effort(extra: Value) -> Option<ReasoningEffort> {
        let mut body = json!({
            "model": "assistant",
            "max_tokens": 512,
            "messages": [{ "role": "user", "content": "Name a pump." }]
        });
        for (key, value) in extra.as_object().expect("extra fields are an object") {
            body[key] = value.clone();
        }
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        bound_request(request, &ServeSettings::default())
            .unwrap()
            .options
            .sampler
            .reasoning_effort()
    }

    /// specs/0139 RSN-9.
    #[test]
    fn each_effort_name_gives_the_template_its_effort() {
        for (name, effort) in [
            ("none", ReasoningEffort::Low),
            ("minimal", ReasoningEffort::Low),
            ("low", ReasoningEffort::Low),
            ("medium", ReasoningEffort::Medium),
            ("high", ReasoningEffort::High),
            ("xhigh", ReasoningEffort::High),
            ("max", ReasoningEffort::High),
        ] {
            assert_eq!(
                chat_effort(json!({ "reasoning_effort": name })),
                Some(effort),
                "{name}"
            );
        }
        assert_eq!(chat_effort(json!({})), None);
        assert_eq!(chat_effort(json!({ "thinking_budget_tokens": 64 })), None);
        let request: MessagesRequest = serde_json::from_value(json!({
            "model": "assistant",
            "max_tokens": 512,
            "messages": [{ "role": "user", "content": "Name a pump." }],
            "thinking": { "type": "enabled", "budget_tokens": 64 }
        }))
        .unwrap();
        let bounded = translate(request)
            .and_then(|chat| bound_request(chat, &ServeSettings::default()))
            .unwrap();
        assert_eq!(bounded.options.sampler.reasoning_effort(), None);
    }

    /// specs/0139 RSN-7: an earlier answer's reasoning reaches the
    /// conversation from either API.
    #[test]
    fn history_reasoning_is_read_from_either_api() {
        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "assistant",
            "max_tokens": 512,
            "messages": [
                { "role": "user", "content": "Q" },
                { "role": "assistant", "content": "A", "reasoning_content": "R" },
                { "role": "user", "content": "Q2" }
            ]
        }))
        .unwrap();
        let bounded = bound_request(chat, &ServeSettings::default()).unwrap();
        assert_eq!(bounded.conversation.history[1].reasoning(), Some("R"));
        assert_eq!(bounded.conversation.history[1].content(), "A");

        let messages: MessagesRequest = serde_json::from_value(json!({
            "model": "assistant",
            "max_tokens": 512,
            "messages": [
                { "role": "user", "content": "Q" },
                { "role": "assistant", "content": [
                    { "type": "thinking", "thinking": "R", "signature": "s" },
                    { "type": "text", "text": "A" }
                ] },
                { "role": "user", "content": "Q2" }
            ]
        }))
        .unwrap();
        let bounded = translate(messages)
            .and_then(|chat| bound_request(chat, &ServeSettings::default()))
            .unwrap();
        assert_eq!(bounded.conversation.history[1].reasoning(), Some("R"));
        assert_eq!(bounded.conversation.history[1].content(), "A");

        let nul: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "assistant",
            "max_tokens": 512,
            "messages": [
                { "role": "user", "content": "Q" },
                { "role": "assistant", "content": "A", "reasoning_content": "R\u{0}" },
                { "role": "user", "content": "Q2" }
            ]
        }))
        .unwrap();
        assert!(matches!(
            bound_request(nul, &ServeSettings::default()),
            Err(ServeError::Bound {
                field: "messages",
                ..
            })
        ));
    }

    #[test]
    fn a_chat_request_without_a_budget_sets_none() {
        assert_eq!(chat_budget(json!({})).unwrap(), None);
    }

    #[test]
    fn chat_completions_fields_reach_the_sampler() {
        assert_eq!(
            chat_budget(json!({ "reasoning_effort": "low" })).unwrap(),
            Some(64)
        );
        assert_eq!(
            chat_budget(json!({ "thinking_budget_tokens": 32 })).unwrap(),
            Some(32)
        );
        assert_eq!(
            chat_budget(json!({ "reasoning_effort": "high" })).unwrap(),
            None
        );
    }

    #[test]
    fn chat_completions_budgets_out_of_bounds_are_refused_by_name() {
        assert_eq!(
            refused(chat_budget(json!({ "thinking_budget_tokens": 513 }))),
            "thinking_budget_tokens"
        );
        assert_eq!(
            refused(chat_budget(
                json!({ "thinking_budget_tokens": 8, "reasoning_effort": "low" })
            )),
            "thinking_budget_tokens"
        );
        assert_eq!(
            refused(chat_budget(json!({ "reasoning_effort": "turbo" }))),
            "reasoning_effort"
        );
    }

    #[test]
    fn messages_thinking_reaches_the_sampler() {
        assert_eq!(
            messages_budget(json!({ "type": "enabled", "budget_tokens": 100 })).unwrap(),
            Some(100)
        );
        assert_eq!(
            messages_budget(json!({ "type": "disabled" })).unwrap(),
            Some(0)
        );
    }

    #[test]
    fn messages_thinking_out_of_bounds_is_refused_by_name() {
        assert_eq!(
            refused(messages_budget(
                json!({ "type": "enabled", "budget_tokens": 1000 })
            )),
            "thinking.budget_tokens"
        );
        assert_eq!(
            refused(messages_budget(json!({ "type": "on" }))),
            "thinking"
        );
    }
}
