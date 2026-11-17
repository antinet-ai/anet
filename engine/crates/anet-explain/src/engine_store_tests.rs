//! Stored prefixes outside the context, on the test model (specs/0065,
//! HPS-1 to HPS-4, HPS-7 and HPS-10).

use super::*;

const STORED_PREFIXES: u32 = 16;
const STORE_BYTES: u64 = 256 << 20;
const SHORT_REQUESTS_AFTER_THE_LONG_PROMPT: usize = 8;

fn long_system_prompt() -> String {
    let rules = "Pump one feeds the north line and pump two feeds the south line. \
        Pump three is the spare and pump four runs only at night. ";
    format!(
        "You are the assistant of the pump house. {}",
        rules.repeat(58)
    )
}

fn store_settings(context_cells: u32, prefix_store_bytes: u64) -> EngineSettings {
    EngineSettings {
        stored_prefixes: STORED_PREFIXES,
        prefix_store_bytes,
        ..settings(context_cells, 1)
    }
}

fn store_engine(context_cells: u32) -> ModelEngine {
    ModelEngine::start(
        test_utils::load_test_model(),
        store_settings(context_cells, STORE_BYTES),
    )
    .expect("the engine starts")
}

fn stats_of(engine: &ModelEngine) -> EngineStats {
    engine.stats().blocking_recv().expect("the engine is up")
}

/// HPS-10: the store is bounded by bytes, so short requests do not push a
/// long prompt out as a count of four did.
#[test]
fn a_long_prompt_is_still_found_after_eight_short_requests() {
    let engine = store_engine(4096);
    let system_prompt = long_system_prompt();

    let first = answered(
        &engine,
        request_with_system(&system_prompt, "Which pump is the spare?"),
        OWNER,
    );
    assert!(
        first.start.prompt_tokens >= 1500,
        "the long prompt has only {} tokens",
        first.start.prompt_tokens
    );
    for request_index in 0..SHORT_REQUESTS_AFTER_THE_LONG_PROMPT {
        let question = format!("{request_index} is a number. Is it even? Answer yes or no.");
        answered(&engine, request(&question, 4), OWNER);
    }
    let stats = stats_of(&engine);
    assert_eq!(
        stats.stored_prefixes,
        1 + SHORT_REQUESTS_AFTER_THE_LONG_PROMPT as u64
    );
    assert!(stats.stored_prefix_bytes <= STORE_BYTES);

    let second = answered(
        &engine,
        request_with_system(&system_prompt, "Which pump runs only at night?"),
        OWNER,
    );
    assert!(
        second.start.cached_tokens >= 1500,
        "only {} of the long prompt's tokens were found",
        second.start.cached_tokens
    );
}

/// HPS-4: restoring copies a whole state, so the few template tokens two
/// unrelated prompts share are not worth it.
#[test]
fn an_equal_run_of_a_few_positions_is_not_restored() {
    let engine = store_engine(2048);

    answered(&engine, request(PROMPTS[0], 8), OWNER);
    let unrelated = answered(&engine, request(PROMPTS[1], 8), OWNER);

    assert_eq!(unrelated.start.cached_tokens, 0);
    assert_eq!(stats_of(&engine).stored_prefixes, 2);
}

/// HPS-7 at the engine: a forgotten principal's states leave the store.
#[test]
fn a_forgotten_principal_leaves_nothing_in_the_store() {
    let engine = store_engine(2048);
    answered(&engine, request_with_system(SYSTEM_ONE, PROMPTS[0]), OWNER);
    answered(
        &engine,
        request_with_system(SYSTEM_TWO, PROMPTS[1]),
        OTHER_OWNER,
    );
    let before = stats_of(&engine);
    assert_eq!(before.stored_prefixes, 2);
    assert!(before.stored_prefix_bytes > 0);

    engine.forget_owner(OWNER);

    let after = stats_of(&engine);
    assert_eq!(after.stored_prefixes, 1);
    assert!(after.stored_prefix_bytes < before.stored_prefix_bytes);
}

/// HPS-2: a store that keeps nothing stores nothing, and a later request
/// reads its whole prompt.
#[test]
fn a_store_of_no_bytes_keeps_nothing() {
    let engine = ModelEngine::start(test_utils::load_test_model(), store_settings(2048, 0))
        .expect("the engine starts");

    answered(&engine, request_with_system(SYSTEM_ONE, PROMPTS[0]), OWNER);
    let again = answered(&engine, request_with_system(SYSTEM_ONE, PROMPTS[1]), OWNER);

    assert_eq!(again.start.cached_tokens, 0);
    assert_eq!(stats_of(&engine).stored_prefixes, 0);
}

/// HPS-7: a state holds what its prompts said, and wiping it leaves zeros.
#[test]
fn a_stored_state_is_wiped_to_zeros() {
    use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
    const SEQUENCE: u32 = 0;
    let model = test_utils::load_test_model();
    let mut context = SharedStepContext::new(&model, 512, NonZeroU32::MIN).expect("a context");
    let tokens = context
        .tokens_of_text(SYSTEM_ONE)
        .expect("the text is tokenized");
    context
        .run_step(&[StepEntry {
            sequence: SEQUENCE,
            first_position: 0,
            tokens: &tokens,
            logits: LogitsWanted::None,
        }])
        .expect("the tokens are read");

    let mut state = context
        .save_sequence(SEQUENCE)
        .expect("the state is copied");
    assert_eq!(
        state.byte_len() as u64,
        context.sequence_state_bytes(SEQUENCE).expect("a size")
    );
    assert!(!state.is_wiped());
    state.wipe();
    assert!(state.is_wiped());
}
