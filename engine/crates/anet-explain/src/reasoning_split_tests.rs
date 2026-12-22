use super::*;

use TokenKind::{ChannelEnd, ChannelMessage, ChannelStart, Other, ThinkClose, ThinkOpen};
use TokenPlace::{Answer, Call, Hidden, Reasoning};

fn channel_reader() -> ReasoningReader {
    ReasoningReader::starting_in(
        None,
        ReaderState::ChannelHeader {
            text: String::new(),
            tokens: 0,
        },
    )
}

fn think_reader(prompt_opened_the_block: bool) -> ReasoningReader {
    let state = if prompt_opened_the_block {
        ReaderState::ThinkBlock
    } else {
        ReaderState::ThinkAnswer
    };
    ReasoningReader::starting_in(None, state)
}

/// Reads `tokens` and gives the reasoning text, the answer text and the
/// place of every token.
fn read_all(
    reader: &mut ReasoningReader,
    tokens: &[(TokenKind, &str)],
) -> Result<(String, String, Vec<TokenPlace>), GenerationFailure> {
    let mut reasoning = String::new();
    let mut answer = String::new();
    let mut places = Vec::new();
    for (kind, text) in tokens {
        let place = reader.read(*kind, text)?;
        match place {
            Reasoning => reasoning.push_str(text),
            Answer => answer.push_str(text),
            Hidden | Call => {}
        }
        places.push(place);
    }
    Ok((reasoning, answer, places))
}

/// The answer GPT-OSS 20B gave on the GTX laptop, 2026-12-06, token by
/// token after the prompt's `<|start|>assistant`.
const MEASURED_ANSWER: &[(TokenKind, &str)] = &[
    (Other, "<|channel|>"),
    (Other, "analysis"),
    (ChannelMessage, "<|message|>"),
    (Other, "Compute"),
    (Other, " 17*23"),
    (Other, "=391."),
    (ChannelEnd, "<|end|>"),
    (ChannelStart, "<|start|>"),
    (Other, "assistant"),
    (Other, "<|channel|>"),
    (Other, "final"),
    (ChannelMessage, "<|message|>"),
    (Other, "17 × 23"),
    (Other, " = **391**"),
];

#[test]
fn analysis_is_reasoning_and_final_is_the_answer_without_any_header() {
    let mut reader = channel_reader();
    let (reasoning, answer, places) = read_all(&mut reader, MEASURED_ANSWER).unwrap();
    assert_eq!(reasoning, "Compute 17*23=391.");
    assert_eq!(answer, "17 × 23 = **391**");
    assert_eq!(places.len(), MEASURED_ANSWER.len());
    assert!(!answer.contains("<|") && !reasoning.contains("<|"));
    // Two header tokens and `<|message|>`, three body tokens and `<|end|>`.
    assert_eq!(reader.reasoning_tokens(), 7);
}

#[test]
fn a_stray_commentary_before_the_channel_is_read_past() {
    for stray in ["commentary", "commentary to=assistant"] {
        let mut reader = channel_reader();
        let tokens = [
            (Other, "<|channel|>"),
            (Other, stray),
            (Other, "<|channel|>"),
            (Other, "final"),
            (ChannelMessage, "<|message|>"),
            (Other, "Hi"),
        ];
        let (reasoning, answer, _) = read_all(&mut reader, &tokens).unwrap();
        assert_eq!((reasoning.as_str(), answer.as_str()), ("", "Hi"));
        assert_eq!(reader.reasoning_tokens(), 0);
    }
}

#[test]
fn a_commentary_without_a_recipient_is_answer_text() {
    let mut reader = channel_reader();
    let tokens = [
        (Other, "<|channel|>"),
        (Other, "commentary"),
        (ChannelMessage, "<|message|>"),
        (Other, "Looking it up."),
        (ChannelEnd, "<|end|>"),
        (ChannelStart, "<|start|>"),
        (Other, "assistant"),
        (Other, "<|channel|>"),
        (Other, "final"),
        (ChannelMessage, "<|message|>"),
        (Other, " Done."),
    ];
    let (_, answer, _) = read_all(&mut reader, &tokens).unwrap();
    assert_eq!(answer, "Looking it up. Done.");
}

#[test]
fn a_constrained_final_channel_is_answer_text() {
    for constraint in [" <|constrain|>json", "<|constrain|>json", " json"] {
        let mut reader = channel_reader();
        let tokens = [
            (Other, "<|channel|>"),
            (Other, "final"),
            (Other, constraint),
            (ChannelMessage, "<|message|>"),
            (Other, "{}"),
        ];
        let (_, answer, _) = read_all(&mut reader, &tokens).unwrap();
        assert_eq!(answer, "{}", "constraint {constraint:?}");
    }
}

#[test]
fn an_answer_cut_off_inside_its_analysis_has_reasoning_and_no_answer_text() {
    let mut reader = channel_reader();
    let (reasoning, answer, _) = read_all(&mut reader, &MEASURED_ANSWER[..5]).unwrap();
    assert_eq!(reasoning, "Compute 17*23");
    assert_eq!(answer, "");
}

#[test]
fn an_unknown_channel_a_recipient_or_a_long_header_ends_the_answer_naming_it() {
    let unknown = [
        (Other, "<|channel|>"),
        (Other, "notes"),
        (ChannelMessage, "<|message|>"),
    ];
    let recipient_on_channel = [
        (Other, "<|channel|>"),
        (Other, "commentary to=functions.lookup"),
        (ChannelMessage, "<|message|>"),
    ];
    let recipient_on_role = [
        (Other, " to=functions.lookup"),
        (Other, "<|channel|>"),
        (Other, "commentary"),
        (ChannelMessage, "<|message|>"),
    ];
    let end_inside_header = [(Other, "<|channel|>"), (ChannelEnd, "<|end|>")];
    for tokens in [
        &unknown[..],
        &recipient_on_channel[..],
        &recipient_on_role[..],
        &end_inside_header[..],
    ] {
        let mut reader = channel_reader();
        let failure = read_all(&mut reader, tokens).unwrap_err();
        let GenerationFailure::UnreadableChannelHeader { header } = &failure else {
            panic!("expected an unreadable header, got {failure:?}");
        };
        assert!(header.contains("<|channel|>"), "{header:?}");
        assert!(failure.to_string().contains("channel header"));
    }

    let mut reader = channel_reader();
    let long = "x".repeat(MAX_CHANNEL_HEADER_BYTES + 1);
    let failure = read_all(&mut reader, &[(Other, long.as_str())]).unwrap_err();
    assert!(matches!(
        failure,
        GenerationFailure::UnreadableChannelHeader { .. }
    ));

    let mut reader = channel_reader();
    let exactly = "<|channel|>final".to_string() + &" ".repeat(MAX_CHANNEL_HEADER_BYTES - 16);
    assert_eq!(exactly.len(), MAX_CHANNEL_HEADER_BYTES);
    assert_eq!(reader.read(Other, &exactly).unwrap(), Hidden);
}

#[test]
fn a_think_block_the_model_opens_is_reasoning_without_its_markers() {
    let mut reader = think_reader(false);
    let tokens = [
        (ThinkOpen, "<think>"),
        (Other, "Two and two."),
        (ThinkClose, "</think>"),
        (Other, "4"),
    ];
    let (reasoning, answer, places) = read_all(&mut reader, &tokens).unwrap();
    assert_eq!((reasoning.as_str(), answer.as_str()), ("Two and two.", "4"));
    assert_eq!(places, [Hidden, Reasoning, Hidden, Answer]);
    assert_eq!(reader.reasoning_tokens(), 3);
}

#[test]
fn a_think_block_the_prompt_opened_is_reasoning_from_the_first_token() {
    let mut reader = think_reader(true);
    let tokens = [(Other, "Hm."), (ThinkClose, "</think>"), (Other, "Yes")];
    let (reasoning, answer, _) = read_all(&mut reader, &tokens).unwrap();
    assert_eq!((reasoning.as_str(), answer.as_str()), ("Hm.", "Yes"));
    assert_eq!(reader.reasoning_tokens(), 2);
}

#[test]
fn an_answer_without_a_think_block_is_all_answer_text() {
    let mut reader = think_reader(false);
    let (reasoning, answer, _) = read_all(&mut reader, &[(Other, "Plain.")]).unwrap();
    assert_eq!((reasoning.as_str(), answer.as_str()), ("", "Plain."));
    assert_eq!(reader.reasoning_tokens(), 0);
}

#[test]
fn a_reader_without_a_format_passes_marker_text_through_as_answer() {
    let mut reader = ReasoningReader::starting_in(None, ReaderState::Plain);
    let (_, answer, _) = read_all(&mut reader, MEASURED_ANSWER).unwrap();
    assert!(answer.starts_with("<|channel|>analysis<|message|>"));
}

/// A model that reads tools sends a call as a message to the tool, with its name on either side of
/// the channel, constrained or not (specs/0170, TCL-9).
#[test]
fn a_message_to_a_tool_is_a_call_when_tools_are_in_effect() {
    let on_channel = [
        (Other, "<|channel|>"),
        (Other, "commentary to=functions.lookup"),
        (Other, " <|constrain|>json"),
        (ChannelMessage, "<|message|>"),
        (Other, "{\"item\":\"bike\"}"),
    ];
    let on_role = [
        (Other, " to=functions.lookup"),
        (Other, "<|channel|>"),
        (Other, "commentary json"),
        (ChannelMessage, "<|message|>"),
        (Other, "{\"item\":\"bike\"}"),
    ];
    for tokens in [&on_channel[..], &on_role[..]] {
        let mut reader = channel_reader();
        reader.reads_calls = true;
        let thinking = [
            (Other, "<|channel|>"),
            (Other, "analysis"),
            (ChannelMessage, "<|message|>"),
            (Other, "Look it up."),
            (ChannelEnd, "<|end|>"),
            (ChannelStart, "<|start|>"),
            (Other, "assistant"),
        ];
        let (reasoning, _, _) = read_all(&mut reader, &thinking).unwrap();
        assert_eq!(reasoning, "Look it up.");
        let (reasoning, answer, places) = read_all(&mut reader, tokens).unwrap();
        assert_eq!((reasoning.as_str(), answer.as_str()), ("", ""));
        assert_eq!(places[places.len() - 2..], [Call, Call]);
    }

    // A message to no one, or to the assistant itself, is what it is without tools.
    let mut reader = channel_reader();
    reader.reads_calls = true;
    let to_the_user = [
        (Other, "<|channel|>"),
        (Other, "commentary"),
        (ChannelMessage, "<|message|>"),
        (Other, "Looking it up."),
    ];
    let (_, answer, _) = read_all(&mut reader, &to_the_user).unwrap();
    assert_eq!(answer, "Looking it up.");
}
