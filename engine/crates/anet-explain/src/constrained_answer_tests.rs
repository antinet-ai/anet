//! Answers under a grammar on the test model (specs/0063, GRD-1 to GRD-6
//! and GRD-11 to GRD-13).

use super::*;
use crate::grammar_engine::{GrammarSource, TokenConstraint};
use crate::sampler_config::{SampleStep, SamplerPresets, ShiftStep};
use crate::test_utils;
use crate::token_selection::GrammarOrder;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::data_array::LlamaTokenDataArray;
use llama_cpp_2::token::logit_bias::LlamaLogitBias;
use std::sync::mpsc;

const SENTENCES_GRAMMAR: &str = r##"start: SENTENCE (" " SENTENCE){0,2}
SENTENCE: /[^\x00-\x20\x7F.!?*#`<>|][^\x00-\x1F\x7F*#`<>|]{0,239}[.!?]/"##;

const GRAMMAR_THAT_REFUSES_THE_LIKELY_START: &str = r#"start: "Zebra" /[a-z ]{0,12}/"#;

const PROMPTS: [&str; 3] = [
    "Describe a cat with the fields name and age.",
    "Give the capital of France and its country.",
    "List two colours of the sky.",
];

struct Answer {
    text: String,
    token_outputs: usize,
    failure: Option<GenerationFailure>,
    result: Result<SelectionCounts, GenerateResponseError>,
}

fn worker_for<'model>(
    model: &'model llm::Model,
    thinking: Option<bool>,
    max_response_tokens: u32,
) -> Worker<'model, ChatWorker> {
    let mut template_variables = std::collections::HashMap::new();
    if let Some(thinking) = thinking {
        template_variables.insert(THINKING_TEMPLATE_VARIABLE.to_string(), thinking);
    }
    Worker::new_chat_worker(
        model,
        ChatConfig {
            n_ctx: 4096,
            template_variables,
            max_response_tokens: std::num::NonZeroU32::new(max_response_tokens),
            ..ChatConfig::default()
        },
        Arc::new(AtomicBool::new(false)),
    )
    .expect("the chat worker starts")
}

fn answer(
    worker: &mut Worker<'_, ChatWorker>,
    prompt: &str,
    sampler: &SamplerConfig,
    forced_order: Option<GrammarOrder>,
) -> Answer {
    read_prompt(worker, prompt);
    let thinking_gate = worker
        .thinking_gate_of_next_answer()
        .expect("the thinking gate is known");
    let token_selector = match forced_order {
        Some(order) => sampler.to_token_selector_in_order(worker.model, thinking_gate, order),
        None => sampler.to_token_selector(worker.model, thinking_gate),
    }
    .expect("the sampler is valid");
    generate(worker, token_selector)
}

/// The dead end is built from a constraint that refuses every token,
/// which the selector treats exactly as it treats a grammar.
fn answer_under_a_constraint_that_accepts_no_token(
    worker: &mut Worker<'_, ChatWorker>,
    prompt: &str,
) -> Answer {
    read_prompt(worker, prompt);
    let token_selector = TokenSelector::constrained(
        LlamaSampler::greedy(),
        Box::new(RefusesEveryToken),
        GrammarOrder::CheckFirst,
        ThinkingGate::Closed,
    );
    generate(worker, token_selector)
}

struct RefusesEveryToken;

impl TokenConstraint for RefusesEveryToken {
    fn accepts(&mut self, _token: LlamaToken) -> Result<bool, TokenSelectionError> {
        Ok(false)
    }

    fn mask(&mut self, candidates: &mut LlamaTokenDataArray) -> Result<(), TokenSelectionError> {
        for candidate in &mut candidates.data {
            candidate.set_logit(f32::NEG_INFINITY);
        }
        Ok(())
    }

    fn advance(&mut self, _token: LlamaToken) -> Result<(), TokenSelectionError> {
        Ok(())
    }
}

fn read_prompt(worker: &mut Worker<'_, ChatWorker>, prompt: &str) {
    worker.extra.messages.clear();
    worker.add_user_message(prompt.to_string());
    let lock_guard = GLOBAL_INFERENCE_LOCK
        .lock()
        .expect("the lock is not poisoned");
    worker
        .sync_context_with_render(&lock_guard)
        .expect("the prompt is read");
}

fn generate(worker: &mut Worker<'_, ChatWorker>, token_selector: TokenSelector) -> Answer {
    let lock_guard = GLOBAL_INFERENCE_LOCK
        .lock()
        .expect("the lock is not poisoned");
    let (output_tx, output_rx) = mpsc::channel();
    let result = worker.generate_with_token_selector(
        token_selector,
        move |output| output_tx.send(output).expect("the test reads every output"),
        &lock_guard,
    );
    let mut text = String::new();
    let mut token_outputs = 0;
    let mut failure = None;
    for output in output_rx.try_iter() {
        match output {
            WriteOutput::Token(_) => token_outputs += 1,
            WriteOutput::Done(full_response) | WriteOutput::DoneAtContextLimit(full_response) => {
                text = full_response;
            }
            WriteOutput::Failed(generation_failure) => failure = Some(generation_failure),
            WriteOutput::Refused(refusal) => panic!("{refusal}"),
            WriteOutput::ReasoningTokens(_) => {}
        }
    }
    Answer {
        text,
        token_outputs,
        failure,
        result,
    }
}

#[test]
fn json_answer_parses_and_advances_the_grammar_once_per_token() {
    let model = test_utils::load_test_model();
    let mut worker = worker_for(&model, Some(false), 256);
    let sampler = SamplerPresets::json().sample(SampleStep::Greedy);

    let answer = answer(&mut worker, PROMPTS[0], &sampler, None);
    let counts = answer.result.expect("the answer finishes");

    let parsed: serde_json::Value = serde_json::from_str(&answer.text).expect("the answer is JSON");
    assert!(parsed.is_object(), "{parsed}");
    assert!(counts.kept_tokens > 0);
    assert_eq!(counts.grammar_advances, counts.kept_tokens);
    assert!(
        counts.full_vocabulary_masks < counts.kept_tokens,
        "check-first masks only on a refusal: {counts:?}"
    );
}

#[test]
fn refused_first_choice_is_replaced_from_the_masked_vocabulary() {
    let model = test_utils::load_test_model();
    let mut worker = worker_for(&model, Some(false), 16);
    let sampler = SamplerPresets::grammar(GRAMMAR_THAT_REFUSES_THE_LIKELY_START.to_string())
        .sample(SampleStep::Greedy);

    let answer = answer(&mut worker, "Say exactly: Hello", &sampler, None);
    let counts = answer.result.expect("the answer finishes");

    assert!(answer.text.starts_with("Zebra"), "{:?}", answer.text);
    assert!(counts.full_vocabulary_masks >= 1, "{counts:?}");
    assert_eq!(counts.grammar_advances, counts.kept_tokens);
}

#[test]
fn greedy_check_first_answers_equal_mask_first_answers() {
    let model = test_utils::load_test_model();
    let grammars = [
        SamplerPresets::json().sample(SampleStep::Greedy),
        SamplerPresets::grammar(SENTENCES_GRAMMAR.to_string()).sample(SampleStep::Greedy),
    ];
    for sampler in &grammars {
        assert_eq!(sampler.grammar_order(), GrammarOrder::CheckFirst);
        for prompt in PROMPTS {
            let mut worker = worker_for(&model, Some(false), 96);
            let check_first = answer(&mut worker, prompt, sampler, Some(GrammarOrder::CheckFirst));
            let mut worker = worker_for(&model, Some(false), 96);
            let mask_first = answer(&mut worker, prompt, sampler, Some(GrammarOrder::MaskFirst));

            check_first.result.expect("the check-first answer finishes");
            mask_first.result.expect("the mask-first answer finishes");
            assert!(!check_first.text.is_empty());
            assert_eq!(check_first.text, mask_first.text, "prompt {prompt:?}");
        }
    }
}

#[test]
fn dead_grammar_ends_the_answer_with_a_typed_failure_and_the_worker_stays_up() {
    let model = test_utils::load_test_model();
    let mut worker = worker_for(&model, Some(false), 16);
    let failed = answer_under_a_constraint_that_accepts_no_token(&mut worker, "Say exactly: Hello");

    assert_eq!(
        failed.failure,
        Some(GenerationFailure::GrammarAcceptsNothing),
        "text {:?}, result {:?}",
        failed.text,
        failed.result
    );
    assert!(matches!(
        failed.result,
        Err(GenerateResponseError::TokenSelection(
            TokenSelectionError::Failure(GenerationFailure::GrammarAcceptsNothing)
        ))
    ));

    let next = answer(
        &mut worker,
        "Say exactly: Hello",
        &SamplerPresets::greedy(),
        None,
    );
    next.result.expect("the next answer finishes");
    assert!(!next.text.is_empty());
}

#[test]
fn grammar_order_is_check_first_only_where_it_is_exact() {
    let grammar = ShiftStep::Grammar {
        source: GrammarSource::Lark(SENTENCES_GRAMMAR.to_string()),
    };
    let greedy_after_top_k = SamplerConfig::new()
        .shift(ShiftStep::TopK { top_k: 20 })
        .shift(grammar.clone())
        .sample(SampleStep::Greedy);
    let sampled_with_temperature_only = SamplerConfig::new()
        .shift(grammar.clone())
        .shift(ShiftStep::Temperature { temperature: 0.7 })
        .sample(SampleStep::Dist);
    let sampled_after_top_k = SamplerConfig::new()
        .shift(grammar.clone())
        .shift(ShiftStep::TopK { top_k: 20 })
        .shift(ShiftStep::Temperature { temperature: 0.7 })
        .sample(SampleStep::Dist);
    let sampled_after_top_p = SamplerConfig::new()
        .shift(grammar.clone())
        .shift(ShiftStep::TopP {
            top_p: 0.9,
            min_keep: 1,
        })
        .sample(SampleStep::Dist);
    let greedy_after_typical = SamplerConfig::new()
        .shift(grammar)
        .shift(ShiftStep::TypicalP {
            typ_p: 0.9,
            min_keep: 1,
        })
        .sample(SampleStep::Greedy);

    assert_eq!(greedy_after_top_k.grammar_order(), GrammarOrder::CheckFirst);
    assert_eq!(
        sampled_with_temperature_only.grammar_order(),
        GrammarOrder::CheckFirst
    );
    assert_eq!(sampled_after_top_k.grammar_order(), GrammarOrder::MaskFirst);
    assert_eq!(sampled_after_top_p.grammar_order(), GrammarOrder::MaskFirst);
    assert_eq!(
        greedy_after_typical.grammar_order(),
        GrammarOrder::MaskFirst
    );
}

#[test]
fn sampled_chain_with_a_truncating_step_masks_before_every_token() {
    let model = test_utils::load_test_model();
    let mut worker = worker_for(&model, Some(false), 256);
    let sampler = SamplerPresets::json();
    assert_eq!(sampler.grammar_order(), GrammarOrder::MaskFirst);

    let answer = answer(&mut worker, PROMPTS[0], &sampler, None);
    let counts = answer.result.expect("the answer finishes");

    assert!(counts.kept_tokens > 0);
    assert_eq!(counts.full_vocabulary_masks, counts.kept_tokens);
    assert_eq!(counts.grammar_advances, counts.kept_tokens);
    serde_json::from_str::<serde_json::Value>(&answer.text).expect("the answer is JSON");
}

#[test]
fn two_grammar_steps_are_refused() {
    let model = test_utils::load_test_model();
    let sampler = SamplerPresets::json()
        .shift(ShiftStep::Grammar {
            source: GrammarSource::Lark(SENTENCES_GRAMMAR.to_string()),
        })
        .sample(SampleStep::Greedy);

    let refused = sampler.to_token_selector(&model, ThinkingGate::Closed);

    assert!(matches!(
        refused,
        Err(crate::errors::SamplerError::SeveralGrammars { count: 2 })
    ));
}

#[test]
fn thinking_model_answers_json_after_its_thinking_block() {
    let model = test_utils::load_test_model();
    let mut worker = worker_for(&model, None, 1536);
    let sampler = SamplerPresets::json().sample(SampleStep::Greedy);

    let answer = answer(&mut worker, PROMPTS[0], &sampler, None);
    let counts = answer.result.expect("the answer finishes");

    assert!(
        counts.kept_tokens > counts.grammar_advances,
        "the model thought before it answered: {counts:?}"
    );
    assert!(!answer.text.contains("<think>"), "{:?}", answer.text);
    assert!(!answer.text.contains("</think>"), "{:?}", answer.text);
    let parsed: serde_json::Value =
        serde_json::from_str(&answer.text).expect("the content is JSON");
    assert!(
        parsed.as_object().is_some_and(|object| !object.is_empty()),
        "{parsed}"
    );
    assert_eq!(answer.token_outputs as u64 + 1, counts.kept_tokens);
}

#[test]
fn token_limit_inside_the_thinking_block_gives_empty_content() {
    let model = test_utils::load_test_model();
    let token_limit = 8;
    let mut worker = worker_for(&model, None, token_limit);
    let sampler = SamplerPresets::json().sample(SampleStep::Greedy);

    let answer = answer(&mut worker, PROMPTS[0], &sampler, None);
    let counts = answer.result.expect("the answer stops at its limit");

    assert_eq!(answer.text, "");
    assert_eq!(answer.failure, None);
    assert_eq!(counts.grammar_advances, 0);
    assert_eq!(answer.token_outputs, token_limit as usize);
}

#[test]
fn thinking_gate_follows_the_generation_prompt() {
    let model = test_utils::load_test_model();
    let language_model = &model.language_model;
    let markers = ThinkingMarkers::of(language_model)
        .expect("the vocabulary is read")
        .expect("the test model has thinking markers");
    let tokens = |text: &str| {
        language_model
            .str_to_token(text, llama_cpp_2::model::AddBos::Never)
            .expect("the text tokenizes")
    };
    let gate = |thinking_disabled: bool, prompt_tail: &str| {
        ThinkingGate::for_prompt(
            language_model,
            Some(markers),
            thinking_disabled,
            &tokens(prompt_tail),
        )
    };

    assert_eq!(
        gate(false, "<|im_start|>assistant\n"),
        ThinkingGate::MayOpen(markers)
    );
    assert_eq!(
        gate(false, "<|im_start|>assistant\n<think>\n"),
        ThinkingGate::Open(markers)
    );
    assert_eq!(
        gate(false, "<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        ThinkingGate::Closed
    );
    assert_eq!(
        gate(
            false,
            "<think> in a message<|im_end|>\n<|im_start|>assistant\n"
        ),
        ThinkingGate::MayOpen(markers)
    );
    assert_eq!(
        gate(true, "<|im_start|>assistant\n<think>\n"),
        ThinkingGate::Closed
    );
    assert_eq!(
        ThinkingGate::for_prompt(language_model, None, false, &tokens("<think>")),
        ThinkingGate::Closed
    );
}

struct FailsWhenAsked;

impl TokenConstraint for FailsWhenAsked {
    fn accepts(&mut self, _token: LlamaToken) -> Result<bool, TokenSelectionError> {
        Err(TokenSelectionError::Grammar(
            "the grammar engine failed".to_string(),
        ))
    }

    fn mask(&mut self, _candidates: &mut LlamaTokenDataArray) -> Result<(), TokenSelectionError> {
        Err(TokenSelectionError::Grammar(
            "the grammar engine failed".to_string(),
        ))
    }

    fn advance(&mut self, _token: LlamaToken) -> Result<(), TokenSelectionError> {
        Ok(())
    }
}

/// GRD-7: an error of the grammar engine ends the answer with that error;
/// no token is kept that the grammar did not judge.
#[test]
fn an_error_of_the_grammar_engine_reaches_the_caller() {
    let model = test_utils::load_test_model();
    let mut worker = worker_for(&model, Some(false), 16);
    read_prompt(&mut worker, "Say exactly: Hello");
    let token_selector = TokenSelector::constrained(
        LlamaSampler::greedy(),
        Box::new(FailsWhenAsked),
        GrammarOrder::CheckFirst,
        ThinkingGate::Closed,
    );

    let failed = generate(&mut worker, token_selector);

    assert_eq!(failed.token_outputs, 0);
    assert!(
        matches!(
            failed.result,
            Err(GenerateResponseError::TokenSelection(
                TokenSelectionError::Grammar(_)
            ))
        ),
        "{:?}",
        failed.result
    );
}

/// specs/0063, GRD-13. No test model ends its answer inside its thinking
/// block by itself, so the chain is biased to choose the end token while
/// the gate is open.
#[test]
fn an_answer_that_ends_inside_the_thinking_block_is_a_typed_failure() {
    let model = test_utils::load_test_model();
    let language_model = &model.language_model;
    let markers = ThinkingMarkers::of(language_model)
        .expect("the markers are read")
        .expect("the test model has thinking markers");
    let mut worker = worker_for(&model, Some(true), 16);
    read_prompt(&mut worker, "Say exactly: Hello");
    let always_the_end_token = LlamaSampler::chain_simple([
        LlamaSampler::logit_bias(
            language_model.n_vocab(),
            &[LlamaLogitBias::new(language_model.token_eos(), 1.0e9)],
        ),
        LlamaSampler::greedy(),
    ]);
    let token_selector = TokenSelector::constrained(
        always_the_end_token,
        Box::new(RefusesEveryToken),
        GrammarOrder::CheckFirst,
        ThinkingGate::Open(markers),
    );

    let failed = generate(&mut worker, token_selector);

    assert!(
        matches!(
            failed.failure,
            Some(GenerationFailure::AnswerEndedInsideThinking)
        ),
        "{:?}",
        failed.failure
    );
    assert_eq!(failed.token_outputs, 0);
    assert!(failed.text.is_empty(), "{}", failed.text);
    assert!(
        matches!(
            failed.result,
            Err(GenerateResponseError::TokenSelection(
                TokenSelectionError::Failure(GenerationFailure::AnswerEndedInsideThinking)
            ))
        ),
        "{:?}",
        failed.result
    );
}
