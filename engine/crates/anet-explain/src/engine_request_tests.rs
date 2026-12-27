//! A request's end on the test model (specs/0144, LCF-27).

use super::*;
use crate::call_reader::tests::marked_reader_after;
use crate::prompt_tokens::PromptTokens;
use crate::reasoning_split::AnswerContent;
use crate::test_utils;
use anet_lm::sampling::LmSampler;
use anet_lm::token::LmToken;

const UNFINISHED_CHARACTER_START: u8 = 0xE2;

/// A token whose text is the first byte of a three-byte character alone.
fn token_of_an_unfinished_character(model: &LmModel) -> LmToken {
    (0..model.n_vocab())
        .map(LmToken)
        .find(|token| {
            generated_token_bytes(model, *token)
                .is_ok_and(|bytes| bytes == [UNFINISHED_CHARACTER_START])
        })
        .expect("the test model has a token for the byte 0xE2 alone")
}

pub(crate) fn request_on(
    language_model: &LmModel,
    output_tx: tokio::sync::mpsc::UnboundedSender<WriteOutput>,
) -> ActiveRequest {
    let (started_tx, _started_rx) = tokio::sync::oneshot::channel();
    ActiveRequest::new(
        CacheUse {
            owner: "owner".to_string(),
            reads_from_cache: false,
            shared_head_end: None,
            save_point_at: None,
            conversation: None,
            earlier_day: None,
        },
        PromptTokens::default(),
        8,
        TokenSelector::unconstrained(LmSampler::greedy(), None),
        AnswerReaders {
            reasoning: ReasoningReader::for_prompt(language_model, None, AnswerContent::Text, &[]),
            calls: None,
        },
        started_tx,
        output_tx,
    )
}

/// specs/0144, LCF-27: a request with no chosen token refuses to be
/// decoded, so the engine loop fails it instead of planning it again.
#[test]
fn a_request_without_a_chosen_token_refuses_a_decode() {
    let model = test_utils::load_test_model();
    let (output_tx, _output_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut request = request_on(&model.language_model, output_tx);
    assert!(request.take_chosen_token().is_err());
    let chosen = SelectedToken {
        token: LmToken(0),
        withheld: false,
        closes_a_refused_call: false,
    };
    request.chosen_token = Some(chosen);
    assert_eq!(request.take_chosen_token().unwrap(), chosen);
    assert!(request.take_chosen_token().is_err());
}

/// specs/0144, LCF-27: an answer whose last token leaves a character
/// unfinished ends with that character's bytes flushed as a replacement
/// character, sent and kept in the answer, not dropped.
#[test]
fn an_unfinished_character_is_flushed_when_the_answer_ends() {
    let model = test_utils::load_test_model();
    let language_model = &model.language_model;
    let (output_tx, mut output_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut request = request_on(language_model, output_tx);
    let token = token_of_an_unfinished_character(language_model);
    assert!(request
        .emit(
            language_model,
            SelectedToken {
                token,
                withheld: false,
                closes_a_refused_call: false,
            },
        )
        .unwrap());
    request.finish(AnswerClose::AtItsEnd);

    let mut outputs = Vec::new();
    while let Ok(output) = output_rx.try_recv() {
        outputs.push(output);
    }
    let sent_text: String = outputs
        .iter()
        .filter_map(|output| match output {
            WriteOutput::Token(text) => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(sent_text, "\u{FFFD}");
    assert!(
        matches!(outputs.last(), Some(WriteOutput::Done(answer)) if answer == "\u{FFFD}"),
        "{outputs:?}"
    );
}

/// specs/0180, CAR-9: a caller that has all the calls it allows ends the
/// answer while the model writes a further one. That one is left out and is
/// no error, and the answer's counts still arrive.
#[test]
fn a_call_begun_when_the_caller_closes_the_answer_is_no_error() {
    let model = test_utils::load_test_model();
    let half_a_call = |close: AnswerClose| {
        let (output_tx, mut output_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut request = request_on(&model.language_model, output_tx);
        request.started_tx = None;
        request.calls = Some(marked_reader_after(
            "<tool_call>\n{\"name\": \"find_invoice\", \"arguments\": {\"item\": \"bi",
        ));
        request.finish(close);
        std::iter::from_fn(move || output_rx.try_recv().ok()).collect::<Vec<_>>()
    };

    let closed_by_the_model = half_a_call(AnswerClose::AtItsEnd);
    assert!(
        matches!(
            closed_by_the_model[..],
            [WriteOutput::Failed(GenerationFailure::UnreadableToolCall)]
        ),
        "{closed_by_the_model:?}"
    );
    let closed_by_its_caller = half_a_call(AnswerClose::ByItsCaller);
    assert!(
        matches!(
            closed_by_its_caller[..],
            [WriteOutput::ReasoningTokens(_), WriteOutput::Done(_)]
        ),
        "{closed_by_its_caller:?}"
    );
}
