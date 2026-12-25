//! Text completions through the engine (specs/0172, FIM-11 to FIM-18,
//! FIM-23, FIM-29 to FIM-33 and FIM-35).

use std::time::Instant;

use super::*;
use crate::chat::{AnswerPiece, CompletionStart, Message};
use crate::errors::Refusal;
use crate::infill::InfillFormat;
use crate::memory::CacheChoice;
use crate::sampler_config::SamplerPresets;
use crate::small_models::{
    model_with_tokens, model_without_template, CONTROL_TOKEN, USER_DEFINED_TOKEN,
};
use crate::test_utils;
use crate::text_prompt::TextPrompt;

const OWNER: &str = "an-editor";
const MARKS: [&str; 3] = ["<fim_prefix>", "<fim_suffix>", "<fim_middle>"];
const FUNCTION: &str = "/* Adds two numbers and returns their sum to the caller. */\n\
    int add(int first, int second) {\n    int sum = first + second;\n    ";

fn settings(context_cells: u32, sequence_count: u32) -> EngineSettings {
    EngineSettings {
        context_cells,
        sequence_count: NonZeroU32::new(sequence_count).expect("non-zero"),
        stored_prefixes: 8,
        prefix_store_bytes: 512 << 20,
        max_waiting: 8,
        waiting_limit: Duration::from_secs(30),
        output_reserve_cells: 64,
        prompt_chunk_beside_answers: 256,
        max_draft_tokens: 0,
        cache: CacheChoice::FULL,
        completion_only: false,
    }
}

fn raw(text: &str) -> TextPrompt {
    TextPrompt::Raw {
        text: text.to_string(),
    }
}

fn around(before: &str, after: &str) -> TextPrompt {
    TextPrompt::Around {
        before: before.to_string(),
        after: after.to_string(),
        format: InfillFormat::named("qwen-coder").expect("a format of the table"),
    }
}

fn completion(prompt: TextPrompt, max_response_tokens: u32) -> TextCompletionRequest {
    TextCompletionRequest {
        owner: OWNER.to_string(),
        prompt,
        sampler_config: SamplerPresets::greedy(),
        max_response_tokens,
        fresh_context: false,
    }
}

fn chat(user_message: &str, max_tokens: u32) -> CompletionRequest {
    CompletionRequest {
        system_prompt: None,
        history: Vec::new(),
        user_message: user_message.to_string(),
        tools: None,
        media: Vec::new(),
        sampler_config: SamplerPresets::greedy(),
        max_response_tokens: NonZeroU32::new(max_tokens),
        template_variables: None,
        fresh_context: false,
        refuse_without_room_for: None,
        owner: "a-person".to_string(),
    }
}

struct Answer {
    start: CompletionStart,
    text: String,
    pieces: Vec<AnswerPiece>,
    tokens: usize,
    ended_at_context_limit: bool,
}

async fn read(running: EngineCompletion) -> Result<Answer, RequestError> {
    let mut completion = running.completion;
    let start = completion.started.await.expect("the engine is up")?;
    let mut pieces = Vec::new();
    while let Some(piece) = completion.stream.next_token().await {
        pieces.push(piece);
    }
    Ok(Answer {
        start,
        text: completion.stream.completed().await.expect("an answer"),
        tokens: pieces.len(),
        pieces,
        ended_at_context_limit: completion.stream.ended_at_context_limit(),
    })
}

/// What a chat and a completion sent after the chat's third piece were
/// answered, and whether the chat was still answering when the completion
/// had ended.
async fn completed_beside_a_chat(
    engine: &ModelEngine,
    chat: CompletionRequest,
    asked: TextCompletionRequest,
) -> (Vec<AnswerPiece>, Answer, bool) {
    let mut chatting = engine.complete(chat, RequestClass::Standard);
    let mut pieces = Vec::new();
    for _ in 0..3 {
        pieces.extend(chatting.completion.stream.next_token().await);
    }
    let running = engine.complete_text(asked);
    let chat_ends = async {
        while let Some(piece) = chatting.completion.stream.next_token().await {
            pieces.push(piece);
        }
        Instant::now()
    };
    let completion_ends = async {
        let answer = read(running).await.expect("the completion is answered");
        (answer, Instant::now())
    };
    let (chat_ended, (answer, completion_ended)) = tokio::join!(chat_ends, completion_ends);
    (pieces, answer, completion_ended < chat_ended)
}

fn engine_of(model: Arc<Model>, settings: EngineSettings) -> ModelEngine {
    ModelEngine::start(model, settings).expect("the engine starts")
}

#[tokio::test]
async fn a_raw_prompt_is_continued_without_a_chat_template() {
    let model = test_utils::load_test_model();
    let written = "The capital of France is";
    let expected = model
        .language_model
        .tokenize(written, false, false)
        .expect("tokens");
    let engine = engine_of(model, settings(1024, 1));
    let answer = read(engine.complete_text(completion(raw(written), 8)))
        .await
        .expect("an answer");
    assert_eq!(answer.start.prompt_tokens as usize, expected.len());
    assert!(answer.text.contains("Paris"), "{:?}", answer.text);
    assert_eq!(answer.tokens, 8);
}

#[tokio::test]
async fn a_limit_of_zero_reads_and_keeps_the_prompt() {
    let engine = engine_of(test_utils::load_test_model(), settings(1024, 1));
    let warm = read(engine.complete_text(completion(raw(FUNCTION), 0)))
        .await
        .expect("an answer");
    assert_eq!((warm.text.as_str(), warm.tokens), ("", 0));
    assert_eq!(warm.start.cached_tokens, 0);
    let answer = read(engine.complete_text(completion(raw(FUNCTION), 4)))
        .await
        .expect("an answer");
    assert_eq!(answer.start.cached_tokens, answer.start.prompt_tokens - 1);
    assert_eq!(answer.tokens, 4);
}

/// FIM-35, for each of the ways the completion before it may have ended.
#[tokio::test]
async fn a_warm_completion_reads_little_more_than_was_typed() {
    let engine = engine_of(test_utils::load_test_model(), settings(2048, 1));
    let after = "\n}\n\nint main(void) {\n    return add(1, 2);\n}\n";
    let long_function = FUNCTION.repeat(8);
    let mut before = long_function.clone();
    read(engine.complete_text(completion(around(&before, after), 8)))
        .await
        .expect("an answer");
    let suffix_tokens = test_utils::load_test_model()
        .language_model
        .tokenize(after, false, false)
        .expect("tokens")
        .len() as u32;
    for typed in ["re", "tu", "rn ", "sum"] {
        before.push_str(typed);
        let running = engine.complete_text(completion(around(&before, after), 8));
        let answer = if typed == "tu" {
            let request = running.request;
            let start = running
                .completion
                .started
                .await
                .expect("the engine is up")
                .expect("the prompt is read");
            engine.cancel(request);
            start
        } else {
            read(running).await.expect("an answer").start
        };
        let tokens_read = answer.prompt_tokens - answer.cached_tokens;
        assert!(
            tokens_read <= typed.len() as u32 + suffix_tokens + 16,
            "{tokens_read} tokens were read after {typed:?} was typed"
        );
    }
}

/// FIM-54, at the default context and with the longest prompt `anet editor`
/// lets an editor send.
#[tokio::test]
async fn a_prompt_of_1024_tokens_is_read_again_only_from_the_cursor() {
    let model = test_utils::load_test_model();
    let bytes_of_one_context = 4096 * 28 * 2 * 1024 * 2;
    let engine = engine_of(
        Arc::clone(&model),
        EngineSettings {
            prefix_store_bytes: bytes_of_one_context,
            ..settings(4096, 1)
        },
    );
    let tokens_of = |text: &str| {
        model
            .language_model
            .tokenize(text, false, false)
            .expect("tokens")
            .len() as u32
    };
    let line = |number: u32| format!("int value_{number} = read_value({number});\n");
    let up_to = |limit: u32| {
        (0..)
            .map(line)
            .scan(0, |tokens, line| {
                *tokens += tokens_of(&line);
                (*tokens <= limit).then_some(line)
            })
            .collect::<String>()
    };
    let (before, after) = (up_to(816), up_to(205));
    let first = read(engine.complete_text(completion(around(&before, &after), 24)))
        .await
        .expect("an answer");
    assert!(
        (1000..=1024).contains(&first.start.prompt_tokens),
        "{} tokens",
        first.start.prompt_tokens
    );
    let next = read(engine.complete_text(completion(around(&format!("{before}int"), &after), 4)))
        .await
        .expect("an answer");
    let tokens_before = tokens_of(&before);
    assert!(
        next.start.cached_tokens + 16 >= tokens_before,
        "started at {} with {tokens_before} tokens before the cursor",
        next.start.cached_tokens
    );
}

/// FIM-29 and FIM-35: an editor's completions leave a person's chat stored.
#[tokio::test]
async fn a_chat_continued_after_a_hundred_completions_reads_only_what_is_new() {
    let engine = engine_of(test_utils::load_test_model(), settings(2048, 1));
    let question = format!(
        "{}Which tray holds the letters?",
        "Tray one holds the letters and tray two holds the parcels. ".repeat(20)
    );
    let first = read(engine.complete(chat(&question, 8), RequestClass::Standard))
        .await
        .expect("an answer");
    for number in 0..100 {
        let before = format!("// Function {number}\n{FUNCTION}");
        read(engine.complete_text(completion(around(&before, "\n}"), 1)))
            .await
            .expect("an answer");
    }
    let continued = CompletionRequest {
        history: vec![
            Message::new_user(question),
            Message::new_assistant(first.text),
        ],
        ..chat("And which one holds the parcels?", 8)
    };
    let second = read(engine.complete(continued, RequestClass::Standard))
        .await
        .expect("an answer");
    assert!(
        second.start.cached_tokens + 16 > first.start.prompt_tokens,
        "{} of {} tokens were kept from a first prompt of {}",
        second.start.cached_tokens,
        second.start.prompt_tokens,
        first.start.prompt_tokens
    );
}

#[tokio::test]
async fn a_prompt_without_room_for_one_token_is_refused_with_the_figures() {
    let model = model_with_tokens(&[]);
    let engine = engine_of(model, settings(256, 1));
    let letters = |count: usize| raw(&"a".repeat(count));
    // The vocabulary puts its opening token and a space before the letters.
    let refused = read(engine.complete_text(completion(letters(254), 4))).await;
    assert_eq!(
        refused.err(),
        Some(RequestError::Refused(Refusal::NoRoomForTheAnswer {
            tokens: 257,
            context: 256,
        }))
    );
    let answer = read(engine.complete_text(completion(letters(248), 64)))
        .await
        .expect("an answer");
    assert_eq!(answer.start.prompt_tokens, 250);
    assert!(answer.ended_at_context_limit);
    assert!((6..=7).contains(&answer.tokens), "{}", answer.tokens);
}

#[tokio::test]
async fn a_model_without_a_chat_template_completes_and_refuses_a_chat() {
    let marks = MARKS.map(|mark| (mark, CONTROL_TOKEN));
    let engine = engine_of(model_without_template(&marks), settings(512, 1));
    let answer = read(engine.complete_text(completion(raw("abc"), 4)))
        .await
        .expect("an answer");
    assert_eq!(answer.start.prompt_tokens, 5);
    let refused = read(engine.complete(chat("hello", 4), RequestClass::Standard)).await;
    assert_eq!(
        refused.err(),
        Some(RequestError::Refused(Refusal::NoChatTemplate))
    );
    let counted = engine.count(chat("hello", 4)).await.expect("a reply");
    assert_eq!(counted, Err(RequestError::Refused(Refusal::NoChatTemplate)));
}

/// FIM-17: the token the model chooses is given the text of a mark in a
/// second model with the same weights.
#[tokio::test]
async fn a_completion_ends_at_a_mark_and_never_shows_it() {
    const FURTHER: usize = 1500;
    let names: Vec<String> = (0..FURTHER).map(|index| format!("[w{index}]")).collect();
    let plain: Vec<(&str, i32)> = names
        .iter()
        .map(|name| (name.as_str(), USER_DEFINED_TOKEN))
        .collect();
    let prompts = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"];
    let engine = engine_of(model_with_tokens(&plain), settings(512, 1));
    let mut found = None;
    for prompt in prompts {
        let answer = read(engine.complete_text(completion(raw(prompt), 8)))
            .await
            .expect("an answer");
        if let Some(name) = names
            .iter()
            .find(|name| answer.text.contains(name.as_str()))
        {
            found = Some((prompt, name.clone(), answer.text));
            break;
        }
    }
    drop(engine);
    let (prompt, name, whole) = found.expect("one of the prompts is answered with a further token");
    let marked: Vec<(&str, i32)> = plain
        .iter()
        .map(|(text, token_type)| {
            let text = if *text == name { MARKS[2] } else { *text };
            (text, *token_type)
        })
        .collect();
    let engine = engine_of(model_with_tokens(&marked), settings(512, 1));
    let answer = read(engine.complete_text(completion(raw(prompt), 8)))
        .await
        .expect("an answer");
    let before_the_mark = whole.split(&name).next().expect("a first part");
    assert_eq!(answer.text, before_the_mark);
    assert!(answer.tokens < 8);
}

/// FIM-30 and FIM-32: with one ordinary sequence taken by a chat that
/// fills most of the context, a completion is answered in the middle of it,
/// and the chat's answer is the one it gives undisturbed.
#[tokio::test]
async fn a_chat_makes_room_for_a_completion_and_ends_complete() {
    let model = test_utils::load_test_model();
    let long_chat = format!(
        "{}Count from 1 to 90, one number per line, without stopping.",
        "Tray one holds the letters and tray two holds the parcels. ".repeat(42)
    );
    let engine = engine_of(Arc::clone(&model), settings(1024, 1));
    let undisturbed = read(engine.complete(chat(&long_chat, 200), RequestClass::Standard))
        .await
        .expect("an answer");
    drop(engine);

    let engine = engine_of(model, settings(1024, 1));
    let long_function = FUNCTION.repeat(14);
    let (pieces, completed, chat_goes_on) = completed_beside_a_chat(
        &engine,
        chat(&long_chat, 200),
        completion(around(&long_function, "\n}"), 8),
    )
    .await;
    assert!(
        undisturbed.start.prompt_tokens + 64 + completed.start.prompt_tokens + 8 > 1024,
        "both fit, so nothing was suspended: {} and {} tokens",
        undisturbed.start.prompt_tokens,
        completed.start.prompt_tokens
    );
    assert!(chat_goes_on, "the chat ended before the completion");
    assert_eq!(pieces, undisturbed.pieces);
}

/// FIM-32: both answers begin beside each other and outgrow the cells kept
/// for them. The chat then waits, and neither answer is cut short. Its words
/// are not compared, since steps shared with another request may change
/// them (specs/0063, MEA-2).
#[tokio::test]
async fn a_chat_makes_room_in_the_middle_of_a_completion_and_ends_complete() {
    const ANSWER_TOKENS: u32 = 160;
    const CONTEXT: u32 = 1024;
    let counting = "Count from 1 to 90, one number per line, without stopping.";
    let model = test_utils::load_test_model();
    let engine = engine_of(Arc::clone(&model), settings(CONTEXT, 1));
    let undisturbed = read(engine.complete(chat(counting, ANSWER_TOKENS), RequestClass::Standard))
        .await
        .expect("an answer");
    drop(engine);
    assert_eq!(undisturbed.tokens, ANSWER_TOKENS as usize);

    let most_prompt_tokens = CONTEXT - undisturbed.start.prompt_tokens - 2 * 64 - 8;
    let mut list = String::new();
    for number in 100.. {
        let longer = format!("{list}{number}, ");
        let tokens = model
            .language_model
            .tokenize(longer.trim_end(), false, false)
            .expect("tokens");
        if tokens.len() as u32 > most_prompt_tokens {
            break;
        }
        list = longer;
    }
    let engine = engine_of(model, settings(CONTEXT, 1));
    let chatting = engine.complete(chat(counting, ANSWER_TOKENS), RequestClass::Standard);
    let counting_on = engine.complete_text(completion(raw(list.trim_end()), ANSWER_TOKENS));
    let (chatted, completed) = tokio::join!(read(chatting), read(counting_on));
    let (chatted, completed) = (chatted.expect("a chat"), completed.expect("a completion"));
    assert!(
        chatted.start.prompt_tokens + completed.start.prompt_tokens + 2 * ANSWER_TOKENS > CONTEXT
    );
    assert_eq!(completed.tokens, ANSWER_TOKENS as usize);
    assert_eq!(chatted.tokens, undisturbed.tokens);
    assert!(!chatted.ended_at_context_limit && !completed.ended_at_context_limit);
}

/// FIM-32: an answer that has begun on such a model cannot go on from a kept
/// state, so the completion waits until the chat has ended.
async fn assert_a_completion_waits_for_the_answer_of(model: Arc<Model>) {
    const CONTEXT: u32 = 1024;
    let long_chat = format!(
        "{}Count from 1 to 90, one number per line, without stopping.",
        "Tray one holds the letters and tray two holds the parcels. ".repeat(42)
    );
    let engine = engine_of(Arc::clone(&model), settings(CONTEXT, 1));
    let undisturbed = read(engine.complete(chat(&long_chat, 40), RequestClass::Standard))
        .await
        .expect("an answer");
    drop(engine);

    let engine = engine_of(model, settings(CONTEXT, 1));
    let asked = completion(raw(&FUNCTION.repeat(14)), 4);
    let (pieces, completed, chat_goes_on) =
        completed_beside_a_chat(&engine, chat(&long_chat, 40), asked).await;
    assert!(undisturbed.start.prompt_tokens + 40 + completed.start.prompt_tokens + 4 > CONTEXT);
    assert!(!chat_goes_on, "the chat was paused in its answer");
    assert_eq!(pieces, undisturbed.pieces);
}

#[tokio::test]
async fn a_completion_waits_for_an_answer_on_a_recurrent_model() {
    assert_a_completion_waits_for_the_answer_of(test_utils::load_test_recurrent_model()).await;
}

#[tokio::test]
async fn a_completion_waits_for_an_answer_on_a_sliding_window_model() {
    assert_a_completion_waits_for_the_answer_of(test_utils::load_test_sliding_window_model()).await;
}

#[tokio::test]
async fn another_callers_completion_starts_from_nothing_of_this_one() {
    let engine = engine_of(test_utils::load_test_model(), settings(1024, 1));
    read(engine.complete_text(completion(raw(FUNCTION), 2)))
        .await
        .expect("an answer");
    let other = TextCompletionRequest {
        owner: "another-editor".to_string(),
        ..completion(raw(FUNCTION), 2)
    };
    let answer = read(engine.complete_text(other)).await.expect("an answer");
    assert_eq!(answer.start.cached_tokens, 0);
}
