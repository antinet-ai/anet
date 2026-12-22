//! Stored prefixes outside the context, on the test model (specs/0065,
//! HPS-1 to HPS-4, HPS-7 and HPS-10).

use super::*;
use crate::prefix_park::{ParkPlace, ParkTag, PrefixPark};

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

/// specs/0077 EFM-13: states that leave the store leave their buffers,
/// wiped, for later stores, and what the store holds and keeps spare stays
/// within its byte limit.
#[test]
fn buffers_of_evicted_states_are_reused_within_the_limit() {
    const SMALL_STORE_BYTES: u64 = 24 << 20;
    let engine = ModelEngine::start(
        test_utils::load_test_model(),
        store_settings(2048, SMALL_STORE_BYTES),
    )
    .expect("the engine starts");
    let system_prompt = long_system_prompt();
    let mut most_held_and_spare = 0;
    for request_index in 0..12 {
        let question = format!("Request {request_index}: which pump is the spare?");
        answered(
            &engine,
            CompletionRequest {
                max_response_tokens: NonZeroU32::new(4),
                ..request_with_system(&system_prompt[..400 + request_index * 40], &question)
            },
            OWNER,
        );
        let stats = stats_of(&engine);
        let held_and_spare = stats.stored_prefix_bytes + stats.spare_prefix_bytes;
        assert!(
            held_and_spare <= SMALL_STORE_BYTES,
            "the store holds {} and keeps {} spare against a limit of {SMALL_STORE_BYTES}",
            stats.stored_prefix_bytes,
            stats.spare_prefix_bytes
        );
        most_held_and_spare = most_held_and_spare.max(held_and_spare);
    }
    let stats = stats_of(&engine);
    assert!(stats.stored_prefixes < 12, "nothing was evicted: {stats:?}");
    assert!(most_held_and_spare > 0);

    engine.forget_owner(OWNER);
    let forgotten = stats_of(&engine);
    assert_eq!(forgotten.stored_prefix_bytes, 0);
    assert!(
        forgotten.spare_prefix_bytes > 0 && forgotten.spare_prefix_bytes <= SMALL_STORE_BYTES,
        "{forgotten:?}"
    );
}

fn parked_engine(park: &Arc<PrefixPark>, tag: &ParkTag) -> ModelEngine {
    ModelEngine::start_with_park(
        test_utils::load_test_model(),
        tag.settings.clone(),
        Some((Arc::clone(park), Some(tag.clone()))),
    )
    .expect("the engine starts")
}

fn park_tag(context_cells: u32) -> ParkTag {
    ParkTag {
        model: "the test model".to_string(),
        settings: store_settings(context_cells, STORE_BYTES),
    }
}

/// specs/0143 PRK-1 and PRK-2: an engine that ends parks its stored
/// prefixes, and the next engine of the same tag starts from them, so the
/// same prompt is read again only at its end.
#[test]
fn stored_prefixes_outlive_their_engine_in_the_park() {
    let park = Arc::new(PrefixPark::new());
    let tag = park_tag(2048);

    let first_engine = parked_engine(&park, &tag);
    let first = answered(
        &first_engine,
        request_with_system(SYSTEM_ONE, PROMPTS[0]),
        OWNER,
    );
    let stored = stats_of(&first_engine).stored_prefixes;
    assert!(stored > 0);
    drop(first_engine);
    let (parked, parked_bytes) = park.parked();
    assert_eq!(parked as u64, stored);
    assert!(parked_bytes > 0);

    let second_engine = parked_engine(&park, &tag);
    assert_eq!(park.parked(), (0, 0), "the store left the park");
    assert_eq!(stats_of(&second_engine).stored_prefixes, stored);
    let again = answered(
        &second_engine,
        request_with_system(SYSTEM_ONE, PROMPTS[0]),
        OWNER,
    );
    assert!(
        again.start.cached_tokens + 1 >= first.start.prompt_tokens,
        "{} of {} prompt tokens were found",
        again.start.cached_tokens,
        first.start.prompt_tokens
    );
}

/// specs/0143 PRK-3 to PRK-5: a store parked for another configuration is
/// never handed out and is dropped before such a load; a gone principal's
/// prefixes and a store that waited too long leave the park.
#[test]
fn a_parked_store_goes_to_its_own_tag_only_and_leaves_when_told() {
    let park = Arc::new(PrefixPark::new());
    let tag = park_tag(2048);
    let first_engine = parked_engine(&park, &tag);
    answered(
        &first_engine,
        request_with_system(SYSTEM_ONE, PROMPTS[0]),
        OWNER,
    );
    answered(
        &first_engine,
        request_with_system(SYSTEM_TWO, PROMPTS[1]),
        OTHER_OWNER,
    );
    drop(first_engine);
    assert_eq!(park.parked().0, 2);

    park.forget_owner(OWNER);
    assert_eq!(park.parked().0, 1);

    let wider = park_tag(4096);
    let other_engine = parked_engine(&park, &wider);
    assert_eq!(stats_of(&other_engine).stored_prefixes, 0);
    assert_eq!(
        park.parked().0,
        1,
        "a store of another tag stays where it is"
    );
    park.release_unless(&wider);
    assert_eq!(park.parked(), (0, 0));
    assert!(!park.release(), "nothing was left to free");
    drop(other_engine);

    assert_eq!(park.parked().0, 0, "the wider engine parked an empty store");
    assert!(park.release(), "an empty store keeps its reservation");
    let third_engine = parked_engine(&park, &tag);
    answered(
        &third_engine,
        request_with_system(SYSTEM_ONE, PROMPTS[0]),
        OWNER,
    );
    drop(third_engine);
    assert_eq!(park.parked().0, 1);
    assert!(!park.expire(Duration::from_secs(3600)));
    assert!(park.expire(Duration::ZERO));
    assert_eq!(park.parked(), (0, 0));
}

/// PCH-8 and PRK-4: a principal that goes is forgotten by every engine
/// that will park its store, also by one that is unloaded and still held by
/// a request, and by one that has taken the parked store and is not serving
/// yet. The service reaches neither through its loaded models.
#[test]
fn a_gone_principal_is_forgotten_by_engines_that_are_leaving_or_starting() {
    let park = Arc::new(PrefixPark::new());
    let tag = park_tag(2048);
    let leaving = parked_engine(&park, &tag);
    for (owner, system, prompt) in [
        (OWNER, SYSTEM_ONE, PROMPTS[0]),
        (OTHER_OWNER, SYSTEM_TWO, PROMPTS[1]),
    ] {
        answered(&leaving, request_with_system(system, prompt), owner);
    }
    leaving.begin_unload();

    park.forget_owner(OWNER);
    drop(leaving);
    assert_eq!(park.parked().0, 1, "the engine parked what it had to drop");

    let starting = parked_engine(&park, &tag);
    park.forget_owner(OTHER_OWNER);
    assert_eq!(stats_of(&starting).stored_prefixes, 0);
}

/// PCH-8: an engine that has read its last command and has not parked yet
/// still drops a principal that goes at that moment.
#[test]
fn a_principal_that_goes_while_its_store_is_being_parked_is_dropped() {
    let park = Arc::new(PrefixPark::new());
    let tag = park_tag(2048);
    let engine = parked_engine(&park, &tag);
    for (owner, system, prompt) in [
        (OWNER, SYSTEM_ONE, PROMPTS[0]),
        (OTHER_OWNER, SYSTEM_TWO, PROMPTS[1]),
    ] {
        answered(&engine, request_with_system(system, prompt), owner);
    }
    drop(engine);
    let (commands, unread_commands) = std::sync::mpsc::channel();
    let (place, store) = ParkPlace::take(Arc::clone(&park), Some(tag), commands);
    let store = store.expect("the engine parked its store");

    park.forget_owner(OWNER);
    place.park(store, &unread_commands);

    assert_eq!(park.parked().0, 1);
}

/// PCH-8: where the site parks nothing, a principal that goes is still
/// forgotten by an engine that only a request holds.
#[test]
fn a_gone_principal_is_forgotten_by_an_engine_that_parks_nothing() {
    let park = Arc::new(PrefixPark::new());
    let engine = ModelEngine::start_with_park(
        test_utils::load_test_model(),
        store_settings(2048, STORE_BYTES),
        Some((Arc::clone(&park), None)),
    )
    .expect("the engine starts");
    answered(&engine, request_with_system(SYSTEM_ONE, PROMPTS[0]), OWNER);
    assert_eq!(stats_of(&engine).stored_prefixes, 1);

    park.forget_owner(OWNER);

    assert_eq!(stats_of(&engine).stored_prefixes, 0);
    drop(engine);
    assert!(!park.release(), "the engine parked its store");
}

/// An engine that never started, or ended without parking, is no longer
/// told who went.
#[test]
fn a_place_given_up_hears_nothing_more() {
    let park = Arc::new(PrefixPark::new());
    let (commands, unread_commands) = std::sync::mpsc::channel();
    let (place, store) = ParkPlace::take(Arc::clone(&park), Some(park_tag(2048)), commands);
    assert!(store.is_none());

    park.forget_owner(OWNER);
    drop(place);
    park.forget_owner(OWNER);

    assert_eq!(unread_commands.try_iter().count(), 1);
}
