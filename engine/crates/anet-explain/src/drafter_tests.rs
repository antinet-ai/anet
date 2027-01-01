//! Block-drafter speculation on LFM3-1.7B (specs/0146). Runs only where
//! `ANET_TEST_LFM3_MODEL` names the model and `ANET_TEST_LFM3_DRAFTER` its
//! DSpark drafter; each test loads its own copy, so run them in a pass of
//! their own: `cargo test -p anet-explain --lib drafter_tests`.

use super::*;
use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
use anet_lm::model::AddBos;

const PROMPT: &str = "The three primary colors of light are";
const ROLLBACK_TOKENS: u32 = 8;
const LARGEST_LOGIT_DIFFERENCE: f32 = 1e-2;
const DRAFTER_PROMPTS: [&str; 5] = [
    "Explain in three sentences why a pump cavitates.",
    "List four causes of bearing overheating, one per line.",
    "Write a short paragraph about how a heat exchanger works.",
    "What does a pressure relief valve do? Answer in two sentences.",
    "Describe the steps to replace a worn conveyor belt.",
];

fn models_are_named() -> bool {
    std::env::var_os("ANET_TEST_LFM3_MODEL").is_some()
        && std::env::var_os("ANET_TEST_LFM3_DRAFTER").is_some()
}

fn most_likely(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (index, logit)| {
            if *logit > best.1 {
                (index, *logit)
            } else {
                best
            }
        })
        .0
}

fn tokens_of(model: &crate::llm::Model, text: &str) -> Vec<i32> {
    model
        .language_model
        .str_to_token(text, AddBos::Never)
        .expect("the text is tokenized")
        .into_iter()
        .map(|token| token.0)
        .collect()
}

/// Reads `prompt`, then `next` at the position after it, and returns the
/// logits after `next`.
fn logits_after(context: &mut SharedStepContext<'_>, prompt: &[i32], next: i32) -> Vec<f32> {
    context
        .run_step(&[StepEntry {
            sequence: 0,
            first_position: 0,
            tokens: prompt,
            logits: LogitsWanted::None,
        }])
        .expect("the prompt is read");
    let rows = context
        .run_step(&[StepEntry {
            sequence: 0,
            first_position: u32::try_from(prompt.len()).expect("a position"),
            tokens: &[next],
            logits: LogitsWanted::AfterLastToken,
        }])
        .expect("the next token is read");
    context.logits(rows[0][0]).to_vec()
}

/// BDS-1: a sequence of a model with convolution layers, read 6 tokens past
/// a prompt and cut back by 4, continues as if only 2 had been
/// read.
#[test]
fn an_lfm3_sequence_cut_back_reads_as_if_the_cut_tokens_were_never_read() {
    if std::env::var_os("ANET_TEST_LFM3_MODEL").is_none() {
        return;
    }
    cut_back_reads_as_if_the_cut_tokens_were_never_read(&test_utils::load_test_lfm3_model());
}

fn cut_back_reads_as_if_the_cut_tokens_were_never_read(model: &crate::llm::Model) {
    let prompt = tokens_of(model, PROMPT);
    let extra = tokens_of(model, " red, green, and blue, which mix to white");
    assert!(extra.len() >= 7, "{extra:?}");
    let next = extra[6];
    let kept = prompt.len() + 2;

    let mut cut = SharedStepContext::with_rollback(model, 512, NonZeroU32::MIN, ROLLBACK_TOKENS)
        .expect("the context is made");
    assert_eq!(cut.rollback_tokens(), ROLLBACK_TOKENS);
    // As an answer drafts: a step holds its next token and the drafts, no
    // more than the context keeps earlier states for.
    for (first_position, tokens) in [(0, &prompt[..]), (prompt.len(), &extra[..6])] {
        cut.run_step(&[StepEntry {
            sequence: 0,
            first_position: u32::try_from(first_position).expect("a position"),
            tokens,
            logits: LogitsWanted::None,
        }])
        .expect("the tokens are read");
    }
    cut.remove_from(0, u32::try_from(kept).expect("a position"))
        .expect("the sequence is cut back by four tokens");
    let rows = cut
        .run_step(&[StepEntry {
            sequence: 0,
            first_position: u32::try_from(kept).expect("a position"),
            tokens: &[next],
            logits: LogitsWanted::AfterLastToken,
        }])
        .expect("the next token is read after the cut");
    let after_cut = cut.logits(rows[0][0]).to_vec();
    drop(cut);

    let mut fresh = SharedStepContext::with_rollback(model, 512, NonZeroU32::MIN, ROLLBACK_TOKENS)
        .expect("the context is made");
    let read_short: Vec<i32> = prompt.iter().chain(&extra[..2]).copied().collect();
    let without_cut = logits_after(&mut fresh, &read_short, next);

    let largest_difference = after_cut
        .iter()
        .zip(&without_cut)
        .map(|(one, other)| (one - other).abs())
        .fold(0.0f32, f32::max);
    println!("largest logit difference after the cut: {largest_difference}");
    assert_eq!(most_likely(&after_cut), most_likely(&without_cut));
    assert!(
        largest_difference <= LARGEST_LOGIT_DIFFERENCE,
        "{largest_difference}"
    );
}

/// BDS-4 and DRM-12: a drafter with recurrent layers cannot take back
/// refused drafts and is refused by name.
#[test]
fn a_drafter_with_recurrent_layers_is_refused_by_name() {
    let Some(model_path) = std::env::var_os("ANET_TEST_LFM3_MODEL") else {
        return;
    };
    let model_path = std::path::Path::new(&model_path);
    let test_store =
        test_utils::signed_store_with(model_path, &[(model_path, anet_trust::DRAFTER_FILE_NAME)]);
    let bundle = test_store
        .store
        .verified_bundle(test_store.digest)
        .expect("the bundle verifies");
    let refused = crate::llm::get_model(
        &test_store.access.product,
        bundle,
        crate::llm::ComputeDevice::Cpu { repack: true },
        test_utils::test_thread_count(),
        &test_utils::test_budget(),
    )
    .expect_err("a model file is no drafter");
    println!("refused with: {refused}");
    assert!(
        refused.to_string().contains("its architecture, lfm3"),
        "{refused}"
    );
}

/// BDS-5 to BDS-8: greedy answers drafted by the drafter equal the
/// undrafted answers token for token, drafts are accepted, and fewer
/// decode turns than tokens are needed.
#[test]
fn lfm3_answers_drafted_by_its_drafter_equal_the_undrafted_answers() {
    if !models_are_named() {
        return;
    }
    let undrafted = ModelEngine::start(
        test_utils::load_test_lfm3_model(),
        EngineSettings {
            max_draft_tokens: 0,
            ..settings(4096, 1)
        },
    )
    .expect("the undrafted engine starts");
    let beside_drafter = test_utils::load_test_lfm3_model_with_drafter();
    let drafted = ModelEngine::start(
        Arc::clone(&beside_drafter),
        EngineSettings {
            max_draft_tokens: ROLLBACK_TOKENS,
            ..settings(4096, 1)
        },
    )
    .expect("the drafted engine starts");

    let mut seconds_without = 0.0;
    let mut seconds_with = 0.0;
    for prompt in DRAFTER_PROMPTS {
        let started = std::time::Instant::now();
        let without = answered(&undrafted, request(prompt, 128), OWNER);
        seconds_without += started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        let with = answered(&drafted, request(prompt, 128), OWNER);
        seconds_with += started.elapsed().as_secs_f64();
        assert_eq!(with.text, without.text, "answers differ for {prompt:?}");
    }

    let stats = drafted.stats().blocking_recv().expect("the engine is up");
    println!(
        "drafted {} accepted {} decoded {} in {} turns; {seconds_without:.1} s without, {seconds_with:.1} s with",
        stats.drafted_tokens, stats.accepted_draft_tokens, stats.decoded_tokens, stats.decode_turns
    );
    assert!(stats.accepted_draft_tokens > 0, "{stats:?}");
    assert!(stats.decode_turns < stats.decoded_tokens, "{stats:?}");
    assert_eq!(
        stats.decoded_tokens,
        stats.decode_turns + stats.accepted_draft_tokens,
        "{stats:?}"
    );
}

/// The recurrent model on the plain kernels, or `None` where it is not
/// named. The rearranged kernels round a step of four tokens or more
/// otherwise than shorter ones, drafts or none (specs/0192), so that there
/// a cut cannot be told from the rounding.
fn recurrent_model_on_plain_kernels() -> Option<Arc<crate::llm::Model>> {
    let path = std::env::var_os("ANET_TEST_RECURRENT_MODEL")?;
    Some(test_utils::load_model_on(
        crate::llm::ComputeDevice::Cpu { repack: false },
        std::path::Path::new(&path),
        "the recurrent model",
    ))
}

/// specs/0192 FAM-9: a model whose tokens the runtime cannot cut out, and
/// whose state it restores by reading the tokens that stay again.
#[test]
fn a_recurrent_sequence_cut_back_reads_as_if_the_cut_tokens_were_never_read() {
    let Some(model) = recurrent_model_on_plain_kernels() else {
        return;
    };
    assert!(!model.shape().cuts_tokens());
    cut_back_reads_as_if_the_cut_tokens_were_never_read(&model);
}

/// specs/0192 FAM-9: such a model drafts from its prompt, and its answers
/// equal the undrafted ones word for word. An earlier runtime restored the
/// state by another way, and a drafted answer was wrong (specs/0146).
#[test]
fn a_recurrent_models_drafted_answers_equal_its_undrafted_ones() {
    let Some(model) = recurrent_model_on_plain_kernels() else {
        return;
    };
    let engine_drafting = |max_draft_tokens| {
        ModelEngine::start(
            Arc::clone(&model),
            EngineSettings {
                max_draft_tokens,
                ..settings(4096, 1)
            },
        )
        .expect("the engine starts")
    };
    let text = "Pump P-12 on line 3 was inspected on Tuesday and found in good order; valve V-7 beside it was replaced.";
    let copied_twice =
        format!("Repeat this sentence exactly, twice, and write nothing else: {text}");
    let prompts = std::iter::once(copied_twice.as_str()).chain(DRAFTER_PROMPTS);
    let (undrafted, drafted) = (engine_drafting(0), engine_drafting(ROLLBACK_TOKENS));
    for prompt in prompts {
        let without = answered(&undrafted, request(prompt, 96), OWNER);
        let with = answered(&drafted, request(prompt, 96), OWNER);
        assert_eq!(with.text, without.text, "answers differ for {prompt:?}");
    }
    let stats = drafted.stats().blocking_recv().expect("the engine is up");
    println!("{stats:?}");
    assert!(stats.accepted_draft_tokens > 0, "{stats:?}");
    assert!(
        stats.drafted_tokens > stats.accepted_draft_tokens,
        "{stats:?}"
    );
}
