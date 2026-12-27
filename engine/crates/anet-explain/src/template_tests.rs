use super::*;

const ASSISTANT_TURN_MARKERS_TEMPLATE: &str =
    include_str!("../tests/fixtures/chat_templates/assistant_turn_markers.jinja");

fn user(text: &str) -> Message {
    Message::new_user(text.to_string())
}

fn assistant(text: &str) -> Message {
    Message::new_assistant(text.to_string())
}

fn system(text: &str) -> Message {
    Message::new_system(text.to_string())
}

fn rendered(template: &str, messages: &[Message]) -> String {
    ChatTemplate::new(template, "<s>", "</s>")
        .expect("the template is read")
        .render(messages, &TemplateSettings::none())
        .expect("the conversation is rendered")
}

/// Each tag stands on a line of its own, as templates are written now.
const TAGS_ON_THEIR_OWN_LINES: &str = "{{ bos_token }}
{% for message in messages %}
    {% if message.role == 'system' %}
<<{{ message.content | trim }}>>
        {% continue %}
    {% endif %}
[{{ message.role }}] {{ message.content.split('</think>')[-1] }}{{ eos_token }}
{% endfor %}
{% if add_generation_prompt %}
[assistant]
{%- endif %}";

#[test]
fn a_conversation_is_written_without_the_lines_of_the_tags() {
    let messages = [
        system(" Be brief. "),
        user("Hello"),
        assistant("<think>greet</think>Hi"),
        user("Bye"),
    ];
    assert_eq!(
        rendered(TAGS_ON_THEIR_OWN_LINES, &messages),
        "<s>\n<<Be brief.>>\n[user] Hello</s>\n[assistant] Hi</s>\n[user] Bye</s>\n[assistant]"
    );
}

#[test]
fn the_answer_is_opened_only_after_a_users_message() {
    let messages = [user("Hello"), assistant("Hi")];
    assert_eq!(
        rendered(TAGS_ON_THEIR_OWN_LINES, &messages),
        "<s>\n[user] Hello</s>\n[assistant] Hi</s>\n"
    );
    let template = ChatTemplate::new(TAGS_ON_THEIR_OWN_LINES, "<s>", "</s>").unwrap();
    assert_eq!(
        template
            .render_without_opening(&messages[..1], &TemplateSettings::none())
            .unwrap(),
        "<s>\n[user] Hello</s>\n"
    );
}

#[test]
fn a_requests_variable_reaches_the_template() {
    let template = ChatTemplate::new(
        "{{ messages[0].content }}{% if enable_thinking is defined and not enable_thinking %} (no thinking){% endif %}",
        "",
        "",
    )
    .unwrap();
    let render = |variables: Option<&HashMap<String, bool>>| {
        let settings = TemplateSettings {
            variables,
            ..TemplateSettings::none()
        };
        template.render(&[user("Hi")], &settings).unwrap()
    };
    let off = HashMap::from([("enable_thinking".to_string(), false)]);
    assert_eq!(render(None), "Hi");
    assert_eq!(render(Some(&off)), "Hi (no thinking)");
}

/// specs/0026 VIS-3: a template that reads content as typed parts gets each
/// content as one text part, so the text and its media markers reach the
/// render.
#[test]
fn typed_content_templates_get_each_content_as_one_text_part() {
    let in_parts = "{% for message in messages %}{{ message.role }}:{% for part in message.content %}{% if part.type == 'text' %} {{ part.text }}{% endif %}{% endfor %}{{ '\n' }}{% endfor %}";
    let template = ChatTemplate::new(in_parts, "", "").unwrap();
    assert!(template.typed_content());
    assert_eq!(
        rendered(in_parts, &[user("<__media__>What is this?")]),
        "user: <__media__>What is this?\n"
    );
    let as_text = ChatTemplate::new("{{ messages[0].content }}", "", "").unwrap();
    assert!(!as_text.typed_content());
}

#[test]
fn a_template_that_never_writes_the_message_is_refused_at_load() {
    let error = ChatTemplate::new("{{ messages | length }}", "", "")
        .err()
        .expect("the template was taken");
    assert!(error.to_string().contains("neither"), "{error}");
}

fn two_turn_chat() -> [Message; 4] {
    [
        system("You are terse."),
        user("What is 2+2?"),
        assistant("<think>Adding two and two.</think>4"),
        user("And 3+3?"),
    ]
}

fn render_two_turn_chat(template: &str) -> String {
    ChatTemplate::new(template, "<|startoftext|>", "<|im_end|>")
        .unwrap()
        .render(&two_turn_chat(), &TemplateSettings::none())
        .unwrap()
}

#[test]
fn assistant_turn_markers_render_as_if_absent() {
    let without_markers = ASSISTANT_TURN_MARKERS_TEMPLATE
        .replace("{%- generation -%}", "")
        .replace("{%- endgeneration -%}", "");
    let plain_markers = ASSISTANT_TURN_MARKERS_TEMPLATE
        .replace("{%- generation -%}", "{% generation %}")
        .replace("{%- endgeneration -%}", "{% endgeneration %}");
    assert_ne!(without_markers, ASSISTANT_TURN_MARKERS_TEMPLATE);
    assert_ne!(plain_markers, ASSISTANT_TURN_MARKERS_TEMPLATE);

    let expected = "<|startoftext|><|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n4<|im_end|>\n<|im_start|>user\nAnd 3+3?<|im_end|>\n<|im_start|>assistant\n";
    assert_eq!(render_two_turn_chat(&without_markers), expected);
    assert_eq!(
        render_two_turn_chat(ASSISTANT_TURN_MARKERS_TEMPLATE),
        expected
    );
    assert_eq!(render_two_turn_chat(&plain_markers), expected);
}

#[test]
fn a_template_without_markers_is_compiled_as_written() {
    let template = "{%- for message in messages -%}{{ message.content }}{%- endfor -%}";
    let chat_template = ChatTemplate::new(template, "", "").unwrap();
    assert_eq!(chat_template.source(), template);
}

#[test]
fn an_unpaired_marker_is_refused_at_load() {
    for template in [
        "{% generation %}{{ messages[0].content }}",
        "{{ messages[0].content }}{% endgeneration %}",
    ] {
        let error = ChatTemplate::new(template, "", "").err().unwrap();
        assert_eq!(error.kind(), ErrorKind::SyntaxError, "{template:?}");
    }
}

#[test]
fn marker_words_outside_a_marker_tag_render_unchanged() {
    let cases = [
        (
            "{{ \"{% generation %}\" }}{{ messages[0].content }}",
            "{% generation %}hi",
        ),
        (
            "{% set generation = 1 %}{{ generation }}{{ messages[0].content }}",
            "1hi",
        ),
    ];
    for (template, expected) in cases {
        assert_eq!(rendered(template, &[user("hi")]), expected, "{template:?}");
    }
}
