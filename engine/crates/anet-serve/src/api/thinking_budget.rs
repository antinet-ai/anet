//! The thinking budget a chat request asks for, from whichever API shape it
//! arrived in, bounded before any token is chosen (specs/0136, TBG-4 and
//! TBG-5).

use anet_explain::sampler_config::{ReasoningEffort, most_thinking_tokens};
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
    /// Messages `thinking` and `output_config.effort`.
    Messages(MessagesThinking),
}

/// What a Messages request says about thinking (specs/0171, CDA-19). The
/// effort acts as `reasoning_effort` does, except that thinking of type
/// `enabled` or `disabled` decides the budget.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MessagesThinking {
    pub thinking: Option<Value>,
    pub effort: Option<Value>,
}

const CHAT_EFFORT_FIELD: &str = "reasoning_effort";
const MESSAGES_EFFORT_FIELD: &str = "output_config.effort";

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

/// The most tokens an answer may take: what its caller asked for, and what
/// the model's limit leaves of that (specs/0180, CAR-6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnswerLimit {
    asked: u32,
    pub in_effect: u32,
}

impl AnswerLimit {
    pub fn of(asked: Option<u32>, most: u32) -> Self {
        let asked = asked.unwrap_or(most);
        Self {
            asked,
            in_effect: asked.min(most),
        }
    }

    /// A thinking budget its caller chose for the limit asked for. Where
    /// that was lowered, a quarter of what is left stays for the answer
    /// itself (CAR-7).
    fn thinking_tokens(self, budget: u32) -> u32 {
        if self.in_effect == self.asked {
            return budget;
        }
        budget.min(most_thinking_tokens(self.in_effect))
    }
}

/// The budget in tokens, within the answer's limit; `None` sets no limit.
pub fn bound_thinking_budget(
    request: Option<ThinkingRequest>,
    limit: AnswerLimit,
) -> Result<Option<u32>, ServeError> {
    let Some(request) = request else {
        return Ok(None);
    };
    match request {
        ThinkingRequest::Tokens(value) => {
            token_count("thinking_budget_tokens", &value, limit).map(Some)
        }
        ThinkingRequest::Effort(value) => effort_budget(CHAT_EFFORT_FIELD, &value, limit),
        ThinkingRequest::Messages(asked) => messages_budget(&asked, limit),
    }
}

/// Whether the caller chose the number of thinking tokens. The engine keeps
/// room for the answer of any other request (specs/0184, RTA-1 to RTA-3).
pub fn names_its_thinking_tokens(request: Option<&ThinkingRequest>) -> bool {
    match request {
        Some(ThinkingRequest::Tokens(_)) => true,
        Some(ThinkingRequest::Messages(asked)) => asked
            .thinking
            .as_ref()
            .is_some_and(|thinking| thinking["type"] == "enabled"),
        Some(ThinkingRequest::Effort(_)) | None => false,
    }
}

/// The effort a chat template that reads `reasoning_effort` is given for
/// a request's `reasoning_effort` or `output_config.effort`: `low` for `none`, `minimal` and `low`,
/// `medium`, and `high` for `high`, `xhigh` and `max` (specs/0139, RSN-9).
/// Any other request gives none; an unknown name is refused by
/// [`bound_thinking_budget`].
pub fn template_effort(request: &ThinkingRequest) -> Option<ReasoningEffort> {
    let value = match request {
        ThinkingRequest::Effort(value) => value,
        ThinkingRequest::Messages(asked) => asked.effort.as_ref()?,
        ThinkingRequest::Tokens(_) => return None,
    };
    match value.as_str()? {
        "none" | "minimal" | "low" => Some(ReasoningEffort::Low),
        "medium" => Some(ReasoningEffort::Medium),
        "high" | "xhigh" | "max" => Some(ReasoningEffort::High),
        _ => None,
    }
}

fn token_count(field: &'static str, value: &Value, limit: AnswerLimit) -> Result<u32, ServeError> {
    let tokens = value
        .as_u64()
        .ok_or_else(|| refuse(field, "must be a whole number of tokens, 0 or more"))?;
    if tokens > u64::from(limit.asked) {
        return Err(refuse(
            field,
            format!(
                "must be at most the answer's limit of {} tokens",
                limit.asked
            ),
        ));
    }
    u32::try_from(tokens)
        .map(|tokens| limit.thinking_tokens(tokens))
        .map_err(|_| refuse(field, "is too large"))
}

fn effort_budget(
    field: &'static str,
    value: &Value,
    limit: AnswerLimit,
) -> Result<Option<u32>, ServeError> {
    let name = value
        .as_str()
        .ok_or_else(|| refuse(field, "must be a string"))?;
    let budget = EFFORT_BUDGETS
        .iter()
        .find(|(effort, _)| *effort == name)
        .map(|(_, budget)| *budget)
        .ok_or_else(|| {
            refuse(
                field,
                format!(
                    "unknown effort {name:?}; none, minimal, low, medium, high, xhigh and max are allowed"
                ),
            )
        })?;
    Ok(budget.map(|tokens| tokens.min(limit.in_effect)))
}

fn messages_budget(
    asked: &MessagesThinking,
    limit: AnswerLimit,
) -> Result<Option<u32>, ServeError> {
    let by_effort = match &asked.effort {
        Some(effort) => effort_budget(MESSAGES_EFFORT_FIELD, effort, limit)?,
        None => None,
    };
    let Some(thinking) = &asked.thinking else {
        return Ok(by_effort);
    };
    let fields = thinking
        .as_object()
        .ok_or_else(|| refuse("thinking", "must be an object with a type"))?;
    let kind = fields
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse("thinking", "needs a type of adaptive, enabled or disabled"))?;
    // How the caller wants the reasoning shown. It is always returned, since
    // the model needs it back in the next request.
    if fields
        .get("display")
        .is_some_and(|display| !display.is_string())
    {
        return Err(refuse("thinking.display", "must be a string"));
    }
    let only_takes_display = |kind: &str| {
        if fields.keys().any(|key| key != "type" && key != "display") {
            return Err(refuse(
                "thinking",
                format!("thinking of type {kind} takes no field but display"),
            ));
        }
        Ok(())
    };
    match kind {
        "adaptive" => {
            only_takes_display(kind)?;
            Ok(by_effort)
        }
        "disabled" => {
            only_takes_display(kind)?;
            Ok(Some(0))
        }
        "enabled" => {
            if fields
                .keys()
                .any(|key| !matches!(key.as_str(), "type" | "budget_tokens" | "display"))
            {
                return Err(refuse(
                    "thinking",
                    "an enabled thinking takes only type, budget_tokens and display",
                ));
            }
            let budget = fields.get("budget_tokens").ok_or_else(|| {
                refuse(
                    "thinking.budget_tokens",
                    "is required when thinking is enabled",
                )
            })?;
            token_count("thinking.budget_tokens", budget, limit).map(Some)
        }
        other => Err(refuse(
            "thinking",
            format!("unknown type {other:?}; adaptive, enabled and disabled are allowed"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn up_to(most: u32) -> AnswerLimit {
        AnswerLimit::of(None, most)
    }

    /// specs/0180 CAR-7.
    #[test]
    fn a_lowered_limit_leaves_room_for_the_answer() {
        let budget = |asked: u32, most: u32, tokens: u32| {
            let request = from_chat_fields(Some(json!(tokens)), None).unwrap();
            bound_thinking_budget(request, AnswerLimit::of(Some(asked), most))
        };
        for (asked, most, tokens, wanted) in [
            (32_000, 2048, 31_999, 1536),
            (32_000, 2048, 32_000, 1536),
            (32_000, 2048, 1536, 1536),
            (32_000, 2048, 100, 100),
            (32_000, 2048, 1, 1),
            (32_000, 2048, 0, 0),
            (3, 2, 3, 1),
            (2, 1, 1, 1),
            (2048, 2048, 2047, 2047),
            (100, 2048, 100, 100),
        ] {
            assert_eq!(
                budget(asked, most, tokens).unwrap(),
                Some(wanted),
                "{tokens} of {asked}, {most} at most"
            );
        }
        assert_eq!(
            refused_field(budget(32_000, 2048, 32_001)),
            "thinking_budget_tokens"
        );
        let thinking = messages(
            Some(json!({"type": "enabled", "budget_tokens": 31_999})),
            None,
        );
        let limit = AnswerLimit::of(Some(32_000), 2048);
        assert_eq!(
            bound_thinking_budget(Some(thinking), limit).unwrap(),
            Some(1536)
        );
        let medium = from_chat_fields(None, Some(json!("medium"))).unwrap();
        let limit = AnswerLimit::of(Some(1000), 200);
        assert_eq!(bound_thinking_budget(medium, limit).unwrap(), Some(200));
    }

    fn refused_field(result: Result<Option<u32>, ServeError>) -> &'static str {
        match result {
            Err(ServeError::Bound { field, .. }) => field,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    fn messages(thinking: Option<Value>, effort: Option<Value>) -> ThinkingRequest {
        ThinkingRequest::Messages(MessagesThinking { thinking, effort })
    }

    /// specs/0171 CDA-19.
    #[test]
    fn a_messages_effort_acts_as_reasoning_effort_unless_thinking_decides_the_budget() {
        for (name, by_name) in EFFORT_BUDGETS {
            for (thinking, budget) in [
                (None, by_name),
                (Some(json!({"type": "adaptive"})), by_name),
                (
                    Some(json!({"type": "adaptive", "display": "omitted"})),
                    by_name,
                ),
                (
                    Some(json!({"type": "enabled", "budget_tokens": 9})),
                    Some(9),
                ),
                (Some(json!({"type": "disabled"})), Some(0)),
            ] {
                let request = messages(thinking.clone(), Some(json!(name)));
                assert_eq!(
                    template_effort(&request),
                    template_effort(&ThinkingRequest::Effort(json!(name)))
                );
                assert_eq!(
                    bound_thinking_budget(Some(request), up_to(4096)).unwrap(),
                    budget,
                    "{name} {thinking:?}"
                );
            }
        }
        let adaptive = messages(Some(json!({"type": "adaptive"})), None);
        assert_eq!(template_effort(&adaptive), None);
        assert_eq!(
            bound_thinking_budget(Some(adaptive), up_to(4096)).unwrap(),
            None
        );
        for wrong in [json!("fast"), json!(3)] {
            let request = messages(Some(json!({"type": "disabled"})), Some(wrong));
            assert_eq!(
                refused_field(bound_thinking_budget(Some(request), up_to(4096))),
                "output_config.effort"
            );
        }
    }

    #[test]
    fn no_thinking_field_sets_no_budget() {
        assert_eq!(bound_thinking_budget(None, up_to(512)).unwrap(), None);
        assert_eq!(from_chat_fields(None, None).unwrap(), None);
    }

    #[test]
    fn an_exact_budget_is_read_from_thinking_budget_tokens() {
        let request = from_chat_fields(Some(json!(64)), None).unwrap();
        assert_eq!(
            bound_thinking_budget(request, up_to(512)).unwrap(),
            Some(64)
        );
        let request = from_chat_fields(Some(json!(0)), None).unwrap();
        assert_eq!(bound_thinking_budget(request, up_to(512)).unwrap(), Some(0));
        let request = from_chat_fields(Some(json!(512)), None).unwrap();
        assert_eq!(
            bound_thinking_budget(request, up_to(512)).unwrap(),
            Some(512)
        );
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
                bound_thinking_budget(request, up_to(4096)).unwrap(),
                budget,
                "{name}"
            );
        }
    }

    #[test]
    fn an_effort_budget_never_passes_the_answer_limit() {
        let request = from_chat_fields(None, Some(json!("medium"))).unwrap();
        assert_eq!(
            bound_thinking_budget(request, up_to(100)).unwrap(),
            Some(100)
        );
    }

    #[test]
    fn the_two_messages_forms_are_read() {
        let enabled = Some(messages(
            Some(json!({"type": "enabled", "budget_tokens": 128})),
            None,
        ));
        assert_eq!(
            bound_thinking_budget(enabled, up_to(1024)).unwrap(),
            Some(128)
        );
        let disabled = Some(messages(Some(json!({"type": "disabled"})), None));
        assert_eq!(
            bound_thinking_budget(disabled, up_to(1024)).unwrap(),
            Some(0)
        );
    }

    #[test]
    fn a_bad_exact_budget_is_refused_naming_its_field() {
        for value in [json!(-1), json!(2.5), json!("64"), json!(null), json!(513)] {
            let request = from_chat_fields(Some(value.clone()), None).unwrap();
            assert_eq!(
                refused_field(bound_thinking_budget(request, up_to(512))),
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
                refused_field(bound_thinking_budget(request, up_to(512))),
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
            (json!({"type": "adaptive", "budget_tokens": 5}), "thinking"),
            (
                json!({"type": "adaptive", "display": 1}),
                "thinking.display",
            ),
            (json!({"type": "dynamic"}), "thinking"),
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
            let request = Some(messages(Some(value.clone()), None));
            assert_eq!(
                refused_field(bound_thinking_budget(request, up_to(1024))),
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
            .map(|bounded| bounded.options.sampler.thinking_budget)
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
            .map(|bounded| bounded.options.sampler.thinking_budget)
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
            .reasoning_effort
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
        assert_eq!(bounded.options.sampler.reasoning_effort, None);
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

    fn keeps_room(request: ChatCompletionRequest) -> bool {
        bound_request(request, &ServeSettings::default())
            .unwrap()
            .options
            .sampler
            .keeps_room_to_answer
    }

    /// specs/0184, RTA-1 to RTA-3: only a number of tokens the caller names
    /// stands as it is.
    #[test]
    fn every_request_that_names_no_number_keeps_room_to_answer() {
        let with = |field: &str, value: Value| {
            let mut body = json!({
                "model": "assistant",
                "max_tokens": 512,
                "messages": [{ "role": "user", "content": "Name a pump." }]
            });
            body[field] = value;
            body
        };
        let chat = |body: Value| keeps_room(serde_json::from_value(body).unwrap());
        assert!(chat(with("temperature", json!(0.5))));
        for effort in ["none", "low", "medium", "high", "max"] {
            assert!(chat(with("reasoning_effort", json!(effort))), "{effort}");
        }
        assert!(!chat(with("thinking_budget_tokens", json!(512))));

        let messages = |body: Value| {
            let request: MessagesRequest = serde_json::from_value(body).unwrap();
            keeps_room(translate(request).unwrap())
        };
        assert!(messages(with("temperature", json!(0.5))));
        assert!(messages(with("thinking", json!({ "type": "adaptive" }))));
        assert!(messages(with("thinking", json!({ "type": "disabled" }))));
        assert!(messages(with("output_config", json!({ "effort": "high" }))));
        assert!(!messages(with(
            "thinking",
            json!({ "type": "enabled", "budget_tokens": 100 })
        )));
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

#[cfg(test)]
#[path = "thinking_off_tests.rs"]
mod thinking_off_tests;
