//! Save points and the states stored on the way, on small models that
//! continue a stored state at its end only (specs/0176, RDO-2 to RDO-5,
//! RDO-11 and RDO-12).

use super::start_log_tests::log_with;
use super::*;
use crate::small_models::{model_with_template, SmallKind};

/// An open answer and an answered turn are written differently, so nothing
/// past the newest message comes back. Each letter is a token.
const OPENING: &str = "answer=";
const TEMPLATE: &str = "{% for message in messages %}[{{ message.role }}]{{ message.content }}\n{% endfor %}{% if add_generation_prompt %}answer={% endif %}";

const RULES: &str = "dock.one.takes.the.morning.freight.and.dock.two.the.evening.freight.";
const QUESTION: &str = "which.dock.is.open?";
const NEXT_QUESTION: &str = "and.on.sunday?";

fn rules() -> String {
    RULES.repeat(8)
}

fn engine_of(kind: SmallKind) -> ModelEngine {
    engine_with_store(kind, 256 << 20)
}

fn engine_with_store(kind: SmallKind, prefix_store_bytes: u64) -> ModelEngine {
    ModelEngine::start(
        model_with_template(kind, TEMPLATE),
        EngineSettings {
            stored_prefixes: 16,
            prefix_store_bytes,
            ..settings(8192, 1)
        },
    )
    .expect("the engine starts")
}

fn asked(system: &str, turns: &[(&str, &str)], question: &str) -> CompletionRequest {
    let history = turns
        .iter()
        .flat_map(|(question, answer)| {
            [
                Message::new_user((*question).to_string()),
                Message::new_assistant((*answer).to_string()),
            ]
        })
        .collect();
    CompletionRequest {
        history,
        ..request_with_system(system, question)
    }
}

fn message_end(answer: &Answer) -> u32 {
    answer.start.prompt_tokens - OPENING.len() as u32
}

#[test]
fn the_next_turn_starts_where_the_newest_message_ended() {
    for kind in SmallKind::AT_ITS_END_ONLY {
        let engine = engine_of(kind);
        let first = answered(&engine, asked(&rules(), &[], QUESTION), OWNER);
        assert_eq!(first.start.cached_tokens, 0);

        let turns = [(QUESTION, "dock.one")];
        let second = answered(&engine, asked(&rules(), &turns, NEXT_QUESTION), OWNER);
        assert_eq!(second.start.cached_tokens, message_end(&first), "{kind:?}");

        let turns = [(QUESTION, "dock.one"), (NEXT_QUESTION, "none")];
        let third = answered(&engine, asked(&rules(), &turns, QUESTION), OWNER);
        assert_eq!(third.start.cached_tokens, message_end(&second), "{kind:?}");
    }
}

/// RDO-2: what its caller left of an answer serves nobody, and the save
/// point does.
#[test]
fn the_turn_after_an_answer_its_caller_left_starts_at_the_save_point() {
    for kind in SmallKind::AT_ITS_END_ONLY {
        let engine = engine_of(kind);
        let mut running = engine.complete(
            CompletionRequest {
                max_response_tokens: NonZeroU32::new(2048),
                ..asked(&rules(), &[], QUESTION)
            },
            RequestClass::Standard,
        );
        let start = running
            .completion
            .started
            .blocking_recv()
            .expect("the engine is up")
            .expect("the request starts");
        running.completion.stream.blocking_next_token();
        engine.cancel(running.request);

        let turns = [(QUESTION, "dock.one")];
        let next = answered(&engine, asked(&rules(), &turns, NEXT_QUESTION), OWNER);
        assert_eq!(
            next.start.cached_tokens,
            start.prompt_tokens - OPENING.len() as u32,
            "{kind:?}"
        );
    }
}

/// RDO-12: a request that starts at or past its own save point hands it on.
#[test]
fn the_save_point_outlives_the_same_prompt_sent_three_times() {
    for kind in SmallKind::AT_ITS_END_ONLY {
        let engine = engine_of(kind);
        let first = answered(&engine, asked(&rules(), &[], QUESTION), OWNER);
        for _ in 0..2 {
            let again = answered(&engine, asked(&rules(), &[], QUESTION), OWNER);
            assert_eq!(again.start.cached_tokens, message_end(&first), "{kind:?}");
        }
        let turns = [(QUESTION, "dock.one")];
        let next = answered(&engine, asked(&rules(), &turns, NEXT_QUESTION), OWNER);
        assert_eq!(next.start.cached_tokens, message_end(&first), "{kind:?}");
    }
}

/// RDO-5: a second system prompt that parts from the first near its end
/// leaves a state there, and a third starts at it.
#[test]
fn a_system_prompt_that_differs_near_its_end_is_read_once() {
    for kind in SmallKind::AT_ITS_END_ONLY {
        let engine = engine_of(kind);
        let system = |end: &str| format!("{}{end}", rules());
        answered(&engine, asked(&system("a"), &[], QUESTION), OWNER);
        let second = answered(&engine, asked(&system("b"), &[], QUESTION), OWNER);
        assert_eq!(second.start.cached_tokens, 0, "{kind:?}");

        let third = answered(&engine, asked(&system("c"), &[], QUESTION), OWNER);
        assert!(
            third.start.cached_tokens as usize >= rules().len(),
            "{kind:?} started from {} tokens",
            third.start.cached_tokens
        );
        let of_the_second = answered(&engine, asked(&system("b"), &[], NEXT_QUESTION), OWNER);
        assert!(
            of_the_second.start.cached_tokens > third.start.cached_tokens,
            "{kind:?}: the state at the second head is kept too"
        );
    }
}

/// RDO-11: a request that fails leaves no save point held.
#[test]
fn a_request_that_fails_leaves_no_save_point_held() {
    const FAULTY_TOKEN_TEXT: &str = "~";
    let healthy = model_with_template(SmallKind::Window, TEMPLATE);
    let faulty = *healthy
        .language_model
        .str_to_token(FAULTY_TOKEN_TEXT, anet_lm::model::AddBos::Never)
        .expect("tokenized")
        .last()
        .expect("a token");
    let device = crate::llm::ComputeDevice::Cpu { repack: true };
    for model in crate::small_models::all_with_faulty_token(device, faulty.0) {
        let engine = ModelEngine::start(model, settings(8192, 1)).expect("the engine starts");
        let request = asked(&rules(), &[], FAULTY_TOKEN_TEXT);
        assert!(read(engine.complete(request, RequestClass::Standard).completion).is_err());

        engine.forget_owner(OWNER);
        let stats = engine.stats().blocking_recv().expect("the engine is up");
        assert_eq!(stats.stored_prefix_bytes, 0);
    }
}

/// RDO-3: from a save point the answer is the one a straight read gives.
#[test]
fn an_answer_from_a_save_point_is_the_answer_of_a_straight_read() {
    let turns = [(QUESTION, "dock.one")];
    let next = || asked(&rules(), &turns, NEXT_QUESTION);
    for kind in SmallKind::AT_ITS_END_ONLY {
        let engine = engine_of(kind);
        let straight = answered(
            &engine,
            CompletionRequest {
                fresh_context: true,
                ..next()
            },
            OTHER_OWNER,
        );
        answered(&engine, asked(&rules(), &[], QUESTION), OWNER);
        let from_the_save_point = answered(&engine, next(), OWNER);

        assert!(from_the_save_point.start.cached_tokens > 0);
        assert_eq!(from_the_save_point.text, straight.text, "{kind:?}");
    }
}

/// RDO-5: a system prompt that parts from another at its beginning leaves
/// a state at its head and none where they part, which would save next to
/// nothing.
#[test]
fn a_prompt_that_parts_early_leaves_no_state_there() {
    const PARTS_AT: usize = 35;
    for kind in SmallKind::AT_ITS_END_ONLY {
        let engine = engine_of(kind);
        let stored = |system: &str| {
            answered(&engine, asked(system, &[], QUESTION), OWNER);
            let stats = engine.stats().blocking_recv().expect("the engine is up");
            stats.stored_prefixes
        };
        let system = RULES.repeat(40);
        let alone = stored(&system);
        assert_eq!(alone, 2, "{kind:?}: the head and the end");
        let mut parting = system.clone();
        let at = PARTS_AT - "[system]".len();
        parting.replace_range(at..=at, "~");
        assert_eq!(stored(&parting), 2 * alone, "{kind:?}");
        parting.push('~');
        assert_eq!(
            stored(&parting),
            3 * alone + 1,
            "{kind:?}: also where they part"
        );
    }
}

/// RDO-11 and PCH-8: a save point that waits for its request leaves with
/// it where nothing of the request may be kept, and no state is added to
/// what was stored on the way through its prompt.
#[test]
fn nothing_is_kept_of_a_gone_principal_or_an_unloaded_model() {
    type Ending = fn(RequestId) -> Command;
    let endings: [&[Ending]; 3] = [
        &[|_| Command::ForgetOwner(OWNER.to_string()), Command::Finish],
        &[|_| Command::CancelEvery],
        &[|_| Command::BeginUnload, Command::Cancel],
    ];
    let settings = EngineSettings {
        stored_prefixes: 16,
        prefix_store_bytes: 256 << 20,
        ..settings(2048, 1)
    };
    for kind in SmallKind::AT_ITS_END_ONLY {
        let model = model_with_template(kind, TEMPLATE);
        for ending in endings {
            log_with(&model, &settings, |asking| {
                let mut leaving = asking.submit(CompletionRequest {
                    max_response_tokens: NonZeroU32::new(64),
                    ..request(&rules(), 64)
                });
                asking.start_of(&mut leaving);
                let before = asking.stats();
                for command in ending {
                    asking.thread.handle(command(leaving.id));
                }
                while asking.thread.step() {}
                let after = asking.stats();
                if let Command::ForgetOwner(_) = ending[0](leaving.id) {
                    assert_eq!(after.stored_prefix_bytes, 0, "{kind:?}");
                }
                assert!(after.stored_prefixes <= before.stored_prefixes, "{kind:?}");
                assert!(
                    after.stored_prefix_bytes < before.stored_prefix_bytes,
                    "{kind:?}: the save point is still held"
                );
            });
        }
    }
}
