//! The translation, the refusals and the error shape (specs/0050, RSP-2,
//! RSP-3, RSP-7). The routes' answers are tested in `tests/service.rs` and
//! `tests/model.rs`.

use super::request::Echo;
use super::*;
use crate::api::bounds::bound_request;
use crate::api::types::ChatCompletionRequest;
use anet_trust::ServeSettings;
use serde_json::Map;

fn request(body: Value) -> ResponsesRequest {
    serde_json::from_value(body).unwrap()
}

fn translated(body: Value) -> (ChatCompletionRequest, Echo) {
    translate(request(body)).unwrap()
}

/// The field a request is refused for, by the translation or by the
/// chat path's bounds, in the Responses vocabulary.
fn refused_param(body: Value) -> Value {
    let refused = translate(request(body))
        .and_then(|(chat, _)| bound_request(chat, &ServeSettings::default()).map(|_| ()));
    match refused {
        Err(error @ ServeError::Bound { .. }) => responses_param(&error),
        other => panic!("expected a bound, got {other:?}"),
    }
}

#[test]
fn instructions_and_leading_system_messages_become_one_system_message() {
    let (chat, echo) = translated(json!({
        "model": "assistant",
        "instructions": "Be brief.",
        "input": [
            { "type": "message", "role": "system", "content": "Use metric units." },
            { "role": "developer", "content": [{ "type": "input_text", "text": "No lists." }] },
            { "role": "user", "content": "Name a pump." }
        ]
    }));
    assert_eq!(chat.messages.len(), 2);
    assert_eq!(chat.messages[0].role, "system");
    assert_eq!(
        chat.messages[0].content,
        "Be brief.\n\nUse metric units.\n\nNo lists."
    );
    assert_eq!(chat.messages[1].role, "user");
    assert_eq!(chat.messages[1].content, "Name a pump.");
    assert_eq!(echo.instructions, "Be brief.");

    let (chat, echo) = translated(json!({ "model": "assistant", "input": "Hello" }));
    assert_eq!(chat.messages.len(), 1);
    assert_eq!(chat.messages[0].role, "user");
    assert_eq!(chat.messages[0].content, "Hello");
    assert_eq!(echo.instructions, Value::Null);
    bound_request(chat, &ServeSettings::default()).unwrap();
}

#[test]
fn calls_and_their_outputs_become_the_chat_requests_tool_turns() {
    let (chat, _) = translated(json!({
        "model": "assistant",
        "input": [
            { "role": "user", "content": "Weather in Oslo and Bergen?" },
            { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "Checking.", "annotations": [] }] },
            { "type": "function_call", "id": "fc_1", "call_id": "call_a", "name": "weather", "arguments": "{\"city\":\"Oslo\"}" },
            { "type": "function_call", "call_id": "call_b", "name": "weather", "arguments": "{\"city\":\"Bergen\"}" },
            { "type": "function_call_output", "call_id": "call_a", "output": "4 C" },
            { "type": "function_call_output", "call_id": "call_b", "output": [{ "type": "input_text", "text": "7 " }, { "type": "input_text", "text": "C" }] },
            { "type": "function_call", "call_id": "call_c", "name": "weather", "arguments": "{\"city\":\"Rome\"}" }
        ],
        "tools": [{ "type": "function", "name": "weather", "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }, "strict": true }],
        "parallel_tool_calls": true
    }));
    let roles: Vec<&str> = chat
        .messages
        .iter()
        .map(|message| message.role.as_str())
        .collect();
    assert_eq!(roles, ["user", "assistant", "tool", "tool", "assistant"]);
    let assistant = &chat.messages[1];
    assert_eq!(assistant.content, "Checking.");
    let calls = assistant.tool_calls.as_ref().unwrap().as_array().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["id"], "call_a");
    assert_eq!(calls[0]["function"]["name"], "weather");
    assert_eq!(calls[1]["function"]["arguments"], "{\"city\":\"Bergen\"}");
    assert_eq!(chat.messages[2].tool_call_id.as_deref(), Some("call_a"));
    assert_eq!(chat.messages[3].content, "7 C");
    assert_eq!(chat.messages[4].content, Value::Null);
    assert_eq!(
        chat.messages[4].tool_calls.as_ref().unwrap()[0]["id"],
        "call_c"
    );
    let tools = chat.tools.as_ref().unwrap();
    assert_eq!(tools[0]["type"], "function");
    assert_eq!(tools[0]["function"]["name"], "weather");
    assert_eq!(tools[0]["function"]["parameters"]["type"], "object");
    assert_eq!(chat.parallel_tool_calls, Some(true));
}

#[test]
fn images_formats_tool_choices_and_settings_translate() {
    let png = "data:image/png;base64,iVBORw0KGgo=";
    let (chat, echo) = translated(json!({
        "model": "assistant",
        "input": [{ "role": "user", "content": [
            { "type": "input_text", "text": "What is this?" },
            { "type": "input_image", "image_url": png, "detail": "auto" }
        ] }],
        "text": { "format": { "type": "json_schema", "name": "answer", "schema": { "type": "object" }, "strict": true } },
        "max_output_tokens": 32,
        "top_p": 0.9,
        "chat_template_kwargs": { "enable_thinking": false },
        "keep_alive": 0,
        "metadata": { "a": "b" }
    }));
    let parts = chat.messages[0].content.as_array().unwrap();
    assert_eq!(parts[0], json!({ "type": "text", "text": "What is this?" }));
    assert_eq!(
        parts[1],
        json!({ "type": "image_url", "image_url": { "url": png } })
    );
    let format = chat.response_format.as_ref().unwrap();
    assert_eq!(format.kind, "json_schema");
    let schema = format.json_schema.as_ref().unwrap();
    assert_eq!(schema.name.as_deref(), Some("answer"));
    assert_eq!(schema.schema, Some(json!({ "type": "object" })));
    assert_eq!(chat.max_tokens, Some(32));
    assert_eq!(chat.top_p, Some(0.9));
    assert_eq!(chat.keep_alive, Some(0));
    assert!(chat.chat_template_kwargs.is_some());
    assert_eq!(echo.text["format"]["type"], "json_schema");
    assert_eq!(echo.metadata, json!({ "a": "b" }));
    assert!(!echo.parallel_tool_calls);

    let (chat, _) = translated(
        json!({ "model": "m", "input": "x", "text": { "format": { "type": "json_object" } } }),
    );
    assert_eq!(chat.response_format.unwrap().kind, "json_object");
    let (chat, _) =
        translated(json!({ "model": "m", "input": "x", "text": { "format": { "type": "text" } } }));
    assert!(chat.response_format.is_none());

    for (choice, expected) in [
        (json!("auto"), json!("auto")),
        (json!("none"), json!("none")),
        (json!("required"), json!("required")),
        (
            json!({ "type": "function", "name": "weather" }),
            json!({ "type": "function", "function": { "name": "weather" } }),
        ),
    ] {
        let (chat, echo) =
            translated(json!({ "model": "m", "input": "x", "tool_choice": choice.clone() }));
        assert_eq!(chat.tool_choice, Some(expected));
        assert_eq!(echo.tool_choice, choice);
    }
}

#[test]
fn what_the_service_cannot_honour_is_refused_naming_the_field() {
    let base = |extra: Value| {
        let mut body = json!({ "model": "assistant", "input": "hi" });
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        body
    };
    for (extra, param) in [
        (
            json!({ "previous_response_id": "resp_1" }),
            "previous_response_id",
        ),
        (json!({ "conversation": "conv_1" }), "conversation"),
        (json!({ "store": true }), "store"),
        (json!({ "background": true }), "background"),
        (json!({ "prompt": { "id": "pmpt_1" } }), "prompt"),
        (json!({ "reasoning": { "effort": "low" } }), "reasoning"),
        (
            json!({ "include": ["message.output_text.logprobs"] }),
            "include",
        ),
        (json!({ "truncation": "auto" }), "truncation"),
        (json!({ "max_tool_calls": 2 }), "max_tool_calls"),
        (
            json!({ "stream": true, "stream_options": { "include_obfuscation": true } }),
            "stream_options",
        ),
        (json!({ "text": { "verbosity": "low" } }), "text"),
        (
            json!({ "text": { "format": { "type": "grammar" } } }),
            "text",
        ),
        (json!({ "tools": [{ "type": "web_search" }] }), "tools"),
        (
            json!({ "tool_choice": { "type": "allowed_tools", "mode": "auto", "tools": [] } }),
            "tool_choice",
        ),
        (json!({ "metadata": { "a": 1 } }), "metadata"),
        (
            json!({ "instructions": ["not", "a", "string"] }),
            "instructions",
        ),
        (json!({ "max_output_tokens": 0 }), "max_output_tokens"),
        (json!({ "input": null }), "input"),
        (
            json!({ "input": [{ "role": "user", "content": [{ "type": "input_audio", "input_audio": { "data": "", "format": "wav" } }] }] }),
            "input",
        ),
        (
            json!({ "input": [{ "role": "user", "content": [{ "type": "input_file", "file_id": "file_1" }] }] }),
            "input",
        ),
        (
            json!({ "input": [{ "role": "user", "content": [{ "type": "input_image", "file_id": "file_1", "detail": "auto" }] }] }),
            "input",
        ),
        (
            json!({ "input": [{ "role": "user", "content": [{ "type": "input_image", "image_url": "https://example.com/a.png", "detail": "auto" }] }] }),
            "input",
        ),
        (
            json!({ "input": [{ "role": "user", "content": [{ "type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "high" }] }] }),
            "input",
        ),
        (
            json!({ "input": [{ "type": "item_reference", "id": "msg_1" }] }),
            "input",
        ),
        (
            json!({ "input": [{ "type": "reasoning", "summary": [] }] }),
            "input",
        ),
        (
            json!({ "input": [{ "role": "user", "content": "a" }, { "role": "system", "content": "late" }] }),
            "input",
        ),
        (
            json!({ "input": [{ "role": "tool", "content": "a" }] }),
            "input",
        ),
        (
            json!({ "input": [{ "type": "function_call_output", "output": "x" }] }),
            "input",
        ),
    ] {
        assert_eq!(refused_param(base(extra.clone())), json!(param), "{extra}");
    }
    let too_many: Map<String, Value> = (0..17)
        .map(|index| (format!("k{index}"), json!("v")))
        .collect();
    assert_eq!(
        refused_param(base(json!({ "metadata": too_many }))),
        json!("metadata")
    );
    // A null field is absent, and store false is what the service does.
    translated(base(
        json!({ "previous_response_id": null, "store": false, "truncation": "disabled", "include": [] }),
    ));
}

#[test]
fn error_types_follow_the_status() {
    assert_eq!(error_type(StatusCode::BAD_REQUEST), "invalid_request_error");
    assert_eq!(error_type(StatusCode::UNAUTHORIZED), "authentication_error");
    assert_eq!(error_type(StatusCode::FORBIDDEN), "permission_error");
    assert_eq!(error_type(StatusCode::NOT_FOUND), "not_found_error");
    assert_eq!(
        error_type(StatusCode::TOO_MANY_REQUESTS),
        "rate_limit_error"
    );
    assert_eq!(error_type(StatusCode::SERVICE_UNAVAILABLE), "server_error");
    assert_eq!(
        responses_param(&ServeError::Bound {
            field: "messages",
            reason: String::new()
        }),
        json!("input")
    );
    assert_eq!(
        responses_param(&ServeError::Bound {
            field: "response_format",
            reason: String::new()
        }),
        json!("text")
    );
    assert_eq!(
        responses_param(&ServeError::Malformed("x".to_string())),
        Value::Null
    );
}
