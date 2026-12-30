//! The effort words templates are given (specs/0190, THK-21 and THK-22).

use super::ReasoningEffort::{High, Low, Max, Medium, Minimal, Xhigh};
use super::*;
use crate::framed_thinking::tests::marks_in;
use crate::small_models::{vocabulary_with, USER_DEFINED_TOKEN};

fn words_of(template: &str) -> (ChatTemplate, EffortWords) {
    let marks = marks_in(template);
    let tokens: Vec<(&str, i32)> = marks
        .iter()
        .map(|mark| (mark.as_str(), USER_DEFINED_TOKEN))
        .collect();
    let model = vocabulary_with(&tokens);
    let template = ChatTemplate::new(template, "<s>", "</s>").expect("the template is read");
    let words = EffortWords::of(&model, &template).expect("it reads an effort");
    (template, words)
}

/// The words given for `minimal` to `max`.
fn given(template: &str) -> Vec<Option<ReasoningEffort>> {
    let (template, words) = words_of(template);
    ReasoningEffort::ALL[1..]
        .iter()
        .map(|asked| words.given_for(&template, None, *asked, || false).word)
        .collect()
}

fn all(words: [ReasoningEffort; 6]) -> Vec<Option<ReasoningEffort>> {
    words.map(Some).to_vec()
}

const QUESTION: &str = "{% for message in messages %}{{ message.content }}{% endfor %}";

#[test]
fn a_refused_word_gives_way_to_the_next_higher_one() {
    let refuses = |words: &str| {
        format!(
            "{QUESTION}{{% if reasoning_effort in [{words}] %}}{{{{ raise_exception('unknown') }}}}{{% endif %}}[{{{{ reasoning_effort }}}}]"
        )
    };
    let of = |words: &str| given(&refuses(words));
    assert_eq!(
        of("'minimal', 'medium'"),
        all([Low, Low, High, High, Xhigh, Max])
    );
    assert_eq!(
        of("'minimal', 'xhigh', 'max'"),
        all([Low, Low, Medium, High, High, High])
    );
    let every = "'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'";
    assert_eq!(of(every), vec![None; 6]);
}

#[test]
fn the_highest_words_give_way_to_a_lower_one_the_template_knows() {
    let knows = |words: &str| {
        format!("{QUESTION}{{% if reasoning_effort in [{words}] %}}hard{{{{ reasoning_effort }}}}{{% endif %}}")
    };
    let of = |words: &str| given(&knows(words));
    assert_eq!(
        of("'low', 'high'"),
        all([Minimal, Low, Medium, High, High, High])
    );
    assert_eq!(
        of("'high', 'xhigh'"),
        all([Minimal, Low, Medium, High, Xhigh, Xhigh])
    );
    // One it knows below that is another matter.
    assert_eq!(of("'low'"), all([Minimal, Low, Medium, High, Xhigh, Max]));
}

/// A model follows a word its template tells it, and its number of thinking
/// tokens then sets no limit (THK-10).
#[test]
fn a_word_is_known_where_the_template_tells_it_apart() {
    let is_known = |body: &str, asked| {
        let (template, words) = words_of(&format!("{QUESTION}{body}"));
        words.given_for(&template, None, asked, || false).is_known
    };
    let maps = "{{ {'low': 'a little', 'high': 'a lot'}.get(reasoning_effort, 'some') }}";
    assert!(is_known(maps, Low) && is_known(maps, High));
    assert!(!is_known(maps, Medium));
    let has_a_usual_one = "{% set effort = reasoning_effort | default('medium') %}{{ effort if effort in ['low', 'medium'] else 'other' }}";
    assert!(is_known(has_a_usual_one, Medium));
    assert!(!is_known(has_a_usual_one, High));
}

#[test]
fn both_names_of_the_effort_are_given() {
    let template = format!("{QUESTION}{{{{ reasoning_strength }}}}/{{{{ reasoning_effort }}}}");
    let template = ChatTemplate::new(&template, "", "").expect("a template");
    let settings = TemplateSettings {
        reasoning_effort: Some("low"),
        ..TemplateSettings::none()
    };
    let prompt = template.render(&[Message::new_user("Q".to_string())], &settings);
    assert_eq!(prompt.expect("a prompt"), "Qlow/low");
}

/// THK-22.
#[test]
fn no_effort_is_given_as_the_template_has_it() {
    let given_none = |body: &str, needs_no_word: bool| {
        let (template, words) = words_of(&format!("{QUESTION}{body}"));
        words
            .given_for(&template, None, ReasoningEffort::None, || needs_no_word)
            .word
    };
    let knows_none = "{% if reasoning_effort == 'none' %}no{% endif %}";
    assert_eq!(given_none(knows_none, true), Some(ReasoningEffort::None));
    let knows_others =
        "{% if reasoning_effort in ['low', 'high'] %}{{ reasoning_effort }}{% endif %}";
    assert_eq!(given_none(knows_others, true), None);
    assert_eq!(given_none(knows_others, false), Some(Minimal));
    let refuses_the_least =
        "{% if reasoning_effort in ['none', 'minimal'] %}{{ raise_exception('no') }}{% endif %}{{ reasoning_effort == 'low' }}";
    assert_eq!(given_none(refuses_the_least, false), Some(Low));
}

/// Written by hand from the templates: the words for `minimal` to `max`.
/// Those of published files that the runtime's folder has not are checked
/// where the folder holds them.
fn expected_words() -> Vec<(&'static str, [ReasoningEffort; 6])> {
    let as_they_are = [Minimal, Low, Medium, High, Xhigh, Max];
    let up_to_high = [Low, Low, Medium, High, High, High];
    vec![
        ("Cohere2MoE", as_they_are),
        ("IFM-K2-Horizon", up_to_high),
        ("deepseek-ai-DeepSeek-V4", as_they_are),
        (
            "deepseek-ai-DeepSeek-V4-Flash-0731",
            [Minimal, Low, Medium, High, High, Max],
        ),
        ("llm-jp-llm-jp-4.1-8b-thinking", up_to_high),
        ("muse-glimmer", [Low, Low, Medium, High, Xhigh, Xhigh]),
        ("muse-spark", [Minimal, Low, Medium, High, High, High]),
        ("openai-gpt-oss-120b", up_to_high),
        ("tencent-Hy3", [Low, Low, High, High, High, High]),
        ("upstage-Solar-Open-100B", as_they_are),
        (
            "GLM-5.2-UD-Q4_K_M",
            [Minimal, Low, Medium, High, High, High],
        ),
        ("MiniMax-M3.1-Flash-UD-Q4_K_XL", as_they_are),
        (
            "Qwen3.8-27B-UD-Q4_K_M",
            [Low, Low, Medium, High, Xhigh, Xhigh],
        ),
        ("granite-4.2-30b-Q4_K_M", as_they_are),
    ]
}

#[test]
#[ignore = "needs a folder of chat templates"]
fn published_templates_are_given_words_they_take() {
    let folder = std::env::var_os("ANET_TEST_TOOL_TEMPLATES")
        .expect("Set ANET_TEST_TOOL_TEMPLATES to a folder of .jinja files");
    let expected: BTreeMap<&str, [ReasoningEffort; 6]> = expected_words().into_iter().collect();
    let (mut read, mut compared) = (0, 0);
    for entry in std::fs::read_dir(folder).expect("the folder") {
        let path = entry.expect("a file").path();
        let name = path.file_stem().expect("a name").to_string_lossy();
        if path.extension().is_none_or(|end| end != "jinja") || name.starts_with('.') {
            continue;
        }
        let source = std::fs::read_to_string(&path).expect("the template");
        let is_read = ChatTemplate::new(&source, "<s>", "</s>")
            .is_ok_and(|template| template.reads_an_effort());
        if !is_read {
            assert!(!expected.contains_key(name.as_ref()), "{name}");
            continue;
        }
        let given = given(&source);
        if let Some(expected) = expected.get(name.as_ref()) {
            assert_eq!(given, all(*expected), "{name}");
            compared += 1;
        }
        let (template, _) = words_of(&source);
        for word in given {
            let settings = TemplateSettings {
                reasoning_effort: Some(word.expect("a word").word()),
                ..TemplateSettings::none()
            };
            template
                .render(&[Message::new_user("Q".to_string())], &settings)
                .unwrap_or_else(|error| panic!("{name}, {word:?}: {error:#}"));
        }
        read += 1;
    }
    assert!(compared >= 10 && read >= compared, "{compared} of {read}");
}
