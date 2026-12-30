//! Marks around thinking, as texts (specs/0190, THK-4 and THK-5).

use super::*;

fn asked(prompt: &str, opening: &str, start: &str, ends: &[&str]) -> RenderedConversation {
    serde_json::from_value(serde_json::json!({
        "prompt": prompt,
        "time_formats": [],
        "grammar": "",
        "grammar_lazy": false,
        "grammar_scans": false,
        "triggers": [],
        "call_name_first": false,
        "generation_prompt": opening,
        "thinks": true,
        "thinking_start": start,
        "thinking_ends": ends,
    }))
    .expect("a rendered conversation")
}

/// One mark on each side; the prompt opens the thinking where `by_the_prompt`.
pub(crate) fn side_marks(by_the_prompt: bool) -> ThinkingMarks {
    let opening = if by_the_prompt { "<a><in>" } else { "<a>" };
    let answered = format!("<a><in>{TRIAL_THOUGHT}</in>{TRIAL_ANSWER}");
    ThinkingMarks::of(
        &asked(
            &format!("<u>trial{opening}"),
            opening,
            "<in>",
            &["</in>", "<call>"],
        ),
        &answered,
        vec!["<call>".to_string()],
    )
    .expect("marks")
}

fn split(marks: &ThinkingMarks, content: &str) -> Option<(String, String)> {
    marks.split(content)
}

fn apart(thought: &str, answer: &str) -> Option<(String, String)> {
    Some((thought.to_string(), answer.to_string()))
}

#[test]
fn an_earlier_answer_is_split_at_its_marks_and_nowhere_else() {
    let marks = side_marks(false);
    assert_eq!(split(&marks, "<in>two</in>\n4"), apart("two", "4"));
    assert_eq!(split(&marks, "\n<in>two</in>4"), apart("two", "4"));
    for left_alone in [
        "4",
        "",
        "It writes <in>two</in> around it.",
        "two</in>4",
        "<in>never closed",
    ] {
        assert_eq!(split(&marks, left_alone), None, "{left_alone:?}");
    }
}

#[test]
fn a_prompt_that_opens_the_thinking_leaves_only_the_closing_to_split_at() {
    let marks = side_marks(true);
    assert_eq!(split(&marks, "two</in>4"), apart("two", "4"));
    assert_eq!(split(&marks, "<in>two</in>4"), apart("two", "4"));
    assert_eq!(split(&marks, "4"), None);
    assert_eq!(split(&marks, "It writes <in>two</in> around it."), None);
}

/// A call ends the thinking of some models, and is no part of it.
#[test]
fn thinking_ends_at_a_closing_a_call_or_the_answers_end() {
    let marks = side_marks(false);
    let letters = |text: &str| (1..=text.len()).collect::<Vec<usize>>();
    let thinking_in =
        |answer: &str| marks.thinking_tokens(&Written::of(answer, &[]), &letters(answer));
    assert_eq!(thinking_in("<in>two</in>4"), 12);
    assert_eq!(thinking_in("<in>two<call>x"), 7);
    assert_eq!(thinking_in("<in>tw"), 6);
    assert_eq!(thinking_in("4"), 0);
    assert_eq!(thinking_in("<in>a</in>b<in>c</in>d"), 20);
}
