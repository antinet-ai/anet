//! Requests of the shape Codex sends (specs/0171, CDA-28 to CDA-31).

use super::translate::translate;
use super::*;
use crate::api::bounds::bound_request;
use crate::api::types::{ApiMessage, ChatCompletionRequest};
use anet_trust::ServeSettings;

fn chat(body: Value) -> Result<ChatCompletionRequest, ServeError> {
    translate(serde_json::from_value(body).unwrap()).map(|translated| translated.0)
}

fn messages(input: Value) -> Vec<ApiMessage> {
    chat(json!({ "model": "m", "input": input }))
        .unwrap()
        .messages
}

fn user(text: &str) -> Value {
    json!({ "type": "message", "role": "user", "content": [{ "type": "input_text", "text": text }] })
}

fn developer(text: &str) -> Value {
    json!({ "type": "message", "role": "developer", "content": [{ "type": "input_text", "text": text }] })
}

fn assistant(text: &str) -> Value {
    json!({ "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": text }] })
}

fn reasoning(text: &str) -> Value {
    json!({
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "content": [{ "type": "reasoning_text", "text": text }],
        "encrypted_content": null,
    })
}

fn call(id: &str) -> Value {
    json!({ "type": "function_call", "call_id": id, "name": "look", "arguments": "{}" })
}

fn result(id: &str, output: Value) -> Value {
    json!({ "type": "function_call_output", "call_id": id, "output": output })
}

fn roles(messages: &[ApiMessage]) -> Vec<&str> {
    messages
        .iter()
        .map(|message| message.role.as_str())
        .collect()
}

#[test]
fn instructions_that_come_late_join_the_turn_before_them() {
    let messages = messages(json!([
        developer("Be brief."),
        user("Fix it."),
        call("a"),
        developer("Mind the tests."),
        call("b"),
        result("a", json!("one")),
        result("b", json!("two")),
        developer("And the notes."),
    ]));
    assert_eq!(
        roles(&messages),
        ["system", "user", "assistant", "tool", "tool"]
    );
    assert_eq!(messages[0].content, "Be brief.");
    let calls = messages[2].tool_calls.as_ref().unwrap();
    assert_eq!(calls.as_array().unwrap().len(), 2);
    assert_eq!(messages[3].content, "one\n\nMind the tests.");
    assert_eq!(messages[4].content, "two\n\nAnd the notes.");
}

#[test]
fn reasoning_goes_back_with_what_it_led_to() {
    let messages = messages(json!([
        user("Fix it."),
        reasoning("First "),
        assistant("Looking."),
        reasoning("then."),
        call("a"),
        result("a", json!("one")),
        reasoning("Again."),
        call("b"),
        result("b", json!("two")),
        { "type": "reasoning", "summary": [{ "type": "summary_text", "text": "short" }], "encrypted_content": "x" },
        assistant("Done."),
        reasoning("Led to nothing."),
        user("Thanks."),
    ]));
    let kept: Vec<Option<&str>> = messages
        .iter()
        .filter(|message| message.role == "assistant")
        .map(|message| message.reasoning_content.as_deref())
        .collect();
    assert_eq!(kept, [Some("First then."), Some("Again."), None]);
    assert_eq!(messages[1].content, "Looking.");
    assert!(messages[1].tool_calls.is_some());
    assert_eq!(
        roles(&messages),
        [
            "user",
            "assistant",
            "tool",
            "assistant",
            "tool",
            "assistant",
            "user"
        ]
    );
}

#[test]
fn images_and_files_that_cannot_be_shown_are_said_to_be_left_out() {
    let picture = "data:image/png;base64,iVBORw0KGgo=";
    let left_out = "[An image was left out here, and you cannot see it.]\n";
    let messages = messages(json!([
        { "role": "user", "content": [
            { "type": "input_text", "text": "Look: " },
            { "type": "input_image", "image_url": picture, "detail": "high" },
            { "type": "input_image", "image_url": "https://example.com/a.png" },
            { "type": "input_image", "image_url": "data:image/webp;base64,AA==" },
            { "type": "input_image", "file_id": "file_1" },
            { "type": "input_file", "file_id": "file_2" },
        ] },
        call("a"),
        result("a", json!([
            { "type": "input_text", "text": "seen" },
            { "type": "input_image", "image_url": picture, "detail": "high" },
            { "type": "input_file", "file_data": "x" },
        ])),
    ]));
    let parts = messages[0].content.as_array().unwrap();
    assert_eq!(
        parts[1],
        json!({ "type": "image_url", "image_url": { "url": picture } })
    );
    for part in &parts[2..5] {
        assert_eq!(part["text"], left_out);
    }
    assert!(parts[5]["text"].as_str().unwrap().contains("A document"));
    assert_eq!(
        messages[2].content,
        format!("seen\n{left_out}[A document was left out here, and you cannot see it.]\n")
    );
    let odd = json!({ "model": "m", "input": [{ "role": "user", "content": [
        { "type": "input_image", "image_url": picture, "detail": "original" },
    ] }] });
    assert!(matches!(
        chat(odd),
        Err(ServeError::Bound { field: "input", .. })
    ));
}

fn namespaced(names: &[(&str, &str)]) -> Value {
    names
        .iter()
        .map(|(namespace, name)| {
            json!({
                "type": "namespace",
                "name": namespace,
                "description": "A group.",
                "tools": [{ "type": "function", "name": name, "strict": false, "parameters": { "type": "object", "properties": {} } }],
            })
        })
        .collect()
}

fn given_names(tools: Value) -> Result<Vec<String>, ServeError> {
    let request = chat(json!({ "model": "m", "input": "x", "tools": tools }))?;
    let names = request
        .tools
        .iter()
        .flat_map(|tools| tools.as_array().unwrap())
        .map(|tool| tool["function"]["name"].as_str().unwrap().to_string())
        .collect();
    bound_request(request, &ServeSettings::default())?;
    Ok(names)
}

#[test]
fn a_namespaces_functions_are_tools_of_their_own() {
    let mut tools = namespaced(&[("goals", "get"), ("agents", "get")]);
    let plain = json!({ "type": "function", "name": "get", "parameters": { "type": "object" } });
    tools.as_array_mut().unwrap().push(plain);
    assert_eq!(
        given_names(tools.clone()).unwrap(),
        ["goals__get", "agents__get", "get"]
    );
    let body = json!({ "model": "m", "input": [
        user("Go."),
        { "type": "function_call", "call_id": "a", "namespace": "goals", "name": "get", "arguments": "{}" },
    ], "tools": tools });
    let (chat, echo) = translate(serde_json::from_value(body).unwrap()).unwrap();
    assert_eq!(
        chat.messages[1].tool_calls.as_ref().unwrap()[0]["function"]["name"],
        "goals__get"
    );
    assert_eq!(echo.tools[0], tools[0]);
    assert_eq!(echo.tool_names.of("agents__get"), (Some("agents"), "get"));
    assert_eq!(echo.tool_names.of("get"), (None, "get"));
}

#[test]
fn a_joined_name_that_is_too_long_is_shortened_the_same_way_each_time() {
    let long = "n".repeat(40);
    let at_the_bound = given_names(namespaced(&[(&long, &"f".repeat(22))])).unwrap();
    assert_eq!(at_the_bound[0], format!("{long}__{}", "f".repeat(22)));

    let over = "f".repeat(23);
    let other = format!("{}g", "f".repeat(22));
    let names = given_names(namespaced(&[(&long, &over), (&long, &other)])).unwrap();
    assert_ne!(names[0], names[1]);
    for name in &names {
        assert_eq!(name.len(), 64);
        assert!(name.starts_with(&long), "{name}");
    }
    let tools = namespaced(&[(&long, &over)]);
    let body = json!({ "model": "m", "input": [
        user("Go."),
        { "type": "function_call", "call_id": "a", "namespace": long, "name": over, "arguments": "{}" },
    ], "tools": tools });
    let (chat, echo) = translate(serde_json::from_value(body).unwrap()).unwrap();
    let called = &chat.messages[1].tool_calls.as_ref().unwrap()[0]["function"]["name"];
    assert_eq!(called, &json!(names[0]));
    assert_eq!(
        echo.tool_names.of(&names[0]),
        (Some(long.as_str()), over.as_str())
    );
}

#[test]
fn names_that_cannot_be_told_apart_or_written_are_refused() {
    let mut same = namespaced(&[("goals", "get")]);
    same.as_array_mut()
        .unwrap()
        .push(json!({ "type": "function", "name": "goals__get" }));
    let accented = format!("{}é", "f".repeat(70));
    for (tools, named) in [
        (same, "goals__get"),
        (namespaced(&[("goals", "g e t")]), "g e t"),
        (namespaced(&[("goals", &accented)]), "é"),
        (
            json!([{ "type": "namespace", "name": "goals", "tools": [{ "type": "custom", "name": "x" }] }]),
            "custom",
        ),
    ] {
        let refused = given_names(tools).unwrap_err();
        assert!(
            matches!(refused, ServeError::Bound { field: "tools", .. }),
            "{refused}"
        );
        assert!(refused.to_string().contains(named), "{refused}");
    }
}

#[test]
fn reasoning_settings_reach_the_chat_request_and_are_repeated() {
    let body = json!({
        "model": "m",
        "input": "x",
        "reasoning": { "effort": "high", "summary": "auto" },
        "include": ["reasoning.encrypted_content"],
    });
    let (chat, echo) = translate(serde_json::from_value(body.clone()).unwrap()).unwrap();
    assert_eq!(chat.reasoning_effort, Some(json!("high")));
    assert_eq!(echo.reasoning, Some(body["reasoning"].clone()));

    let without_effort = json!({ "model": "m", "input": "x", "reasoning": { "summary": "auto" } });
    let (chat, echo) = translate(serde_json::from_value(without_effort).unwrap()).unwrap();
    assert_eq!(chat.reasoning_effort, None);
    assert!(echo.reasoning.is_some());

    let switched_off = json!({ "model": "m", "input": "x", "reasoning": { "effort": "none" } });
    let (chat, _) = translate(serde_json::from_value(switched_off).unwrap()).unwrap();
    let bounded = bound_request(chat, &ServeSettings::default()).unwrap();
    assert!(!bounded.options.template_variables.unwrap()["enable_thinking"]);

    for (odd, param) in [
        (json!({ "effort": "persistent" }), "reasoning.effort"),
        (json!("high"), "reasoning"),
    ] {
        let refused = chat_refusal(json!({ "model": "m", "input": "x", "reasoning": odd }));
        assert_eq!(responses_param(&refused), param);
    }
}

fn chat_refusal(body: Value) -> ServeError {
    chat(body)
        .and_then(|chat| bound_request(chat, &ServeSettings::default()).map(|_| ()))
        .unwrap_err()
}

#[test]
fn a_namespace_too_long_to_repeat_is_refused() {
    let long = "n".repeat(257);
    let refused = chat_refusal(json!({ "tools": namespaced(&[(&long, "a")]) }));
    assert!(
        refused.to_string().contains("at most 256 bytes"),
        "{refused}"
    );
    let earlier = json!([
        user("a"),
        { "type": "function_call", "call_id": "1", "namespace": long, "name": "a", "arguments": "{}" },
    ]);
    let refused = chat(json!({ "model": "m", "input": earlier })).unwrap_err();
    assert_eq!(responses_param(&refused), "input");
}

#[test]
fn text_after_a_call_does_not_part_it_from_its_result() {
    let messages = messages(json!([
        user("a"),
        call("1"),
        assistant("I look."),
        result("1", json!("4")),
    ]));
    assert_eq!(roles(&messages), ["user", "assistant", "tool"]);
    assert_eq!(messages[1].tool_calls.as_ref().unwrap()[0]["id"], "1");
    assert!(messages[1].content.to_string().contains("I look."));
}
