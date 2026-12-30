//! Answers beside a drafter that fails or proposes nonsense (specs/0174,
//! DRM-1, DRM-5, DRM-38 and DRM-52), on small models.

use std::cell::RefCell;
use std::num::NonZeroU32;
use std::rc::Rc;

use super::drafter_harness::*;
use super::*;
use crate::chat::CompletionRequest;
use crate::engine_loop::{Command, EngineSettings};
use crate::small_models::{model_with_tokens, recurrent_model};

fn answers_equal_the_undrafted_ones(break_it: impl Fn(&mut Script)) -> Rc<RefCell<Script>> {
    let model = model_with_tokens(&[]);
    let mut undrafted = Stepped::new(&model, 1);
    let script = Rc::new(RefCell::new(Script::default()));
    break_it(&mut script.borrow_mut());
    let mut beside_it = Stepped::new(&model, 1).with_drafter(&script);
    for question in ["first question", "second", "a third one", "the last"] {
        assert_eq!(
            beside_it.answer(question),
            undrafted.answer(question),
            "{question}"
        );
    }
    script
}

/// DRM-5: the drafter is not asked again for an answer it failed for.
#[test]
fn answers_go_on_when_the_drafting_pass_fails() {
    let script = answers_equal_the_undrafted_ones(|script| script.fails_to_draft = true);
    let passes = script.borrow().drafted_for.len();
    assert!((1..=3).contains(&passes), "{passes} passes");
}

/// DRM-5: after three answers in a row the drafter is freed.
#[test]
fn answers_go_on_when_the_drafter_cannot_read_and_it_is_freed_after_three() {
    let script = answers_equal_the_undrafted_ones(|script| script.fails_to_read = true);
    assert_eq!(script.borrow().read_for.len(), 3);
    assert!(script.borrow().drafted_for.is_empty());
}

/// DRM-1: nothing the drafter proposes reaches the answer by itself.
#[test]
fn answers_beside_a_drafter_that_proposes_nonsense_are_the_undrafted_ones() {
    let script = answers_equal_the_undrafted_ones(|script| {
        script.proposals = vec![vec![300, 301, 302, 303]];
    });
    assert!(!script.borrow().drafted_for.is_empty());
}

/// DRM-5: an answer the drafter failed for is read in no later step, so it
/// costs the answers beside it nothing.
#[test]
fn an_answer_the_drafter_failed_for_costs_later_answers_no_drafts() {
    let model = model_with_tokens(&[]);
    let script = Rc::new(RefCell::new(Script {
        fails_to_draft: true,
        ..Script::default()
    }));
    let mut engine = Stepped::new(&model, 2).with_drafter(&script);
    let _long = engine.submit_request(FIRST, answer_of("a long answer", 200));
    while script.borrow().drafted_for.is_empty() {
        assert!(engine.thread.step(), "the answer ended before a pass");
    }
    script.borrow_mut().fails_to_draft = false;
    let failed_sequence = script.borrow().drafted_for[0][0];

    for later in [SECOND, RequestId(3)] {
        let mut output = engine.submit(later, "a short answer beside it");
        while engine.thread.active.contains_key(&later) {
            assert!(
                !engine
                    .thread
                    .context
                    .drafter_failed_for(1 - failed_sequence),
                "the short answer lost its drafts"
            );
            assert!(engine.thread.step(), "the short answer never ended");
        }
        whole_answer(&mut output).expect("the short answer");
        // The long one goes on alone, unread.
        for _ in 0..3 {
            assert!(engine.thread.step());
        }
        assert!(engine.thread.active.contains_key(&FIRST));
    }
    let script = script.borrow();
    assert_eq!(script.gaps, 0);
    let later_passes = script.drafted_for[1..].iter();
    let read_after_it_failed = script.read_for.iter().rev().take(20);
    assert!(later_passes
        .chain(read_after_it_failed)
        .all(|pass| !pass.contains(&failed_sequence)));
}

fn answer_of(user_message: &str, answer_tokens: u32) -> CompletionRequest {
    CompletionRequest {
        max_response_tokens: NonZeroU32::new(answer_tokens),
        ..request(user_message)
    }
}

/// Two answers that need more cells together than the context has. Runs
/// them to their end and gives the passes made while one was suspended.
fn passes_beside_a_suspended_answer(script: &Rc<RefCell<Script>>) -> Vec<Vec<u32>> {
    let model = model_with_tokens(&[]);
    let settings = EngineSettings {
        context_cells: 256,
        ..settings(2)
    };
    let mut engine = Stepped::with_settings(&model, &settings).with_drafter(script);
    let mut outputs =
        [FIRST, SECOND].map(|id| engine.submit_request(id, answer_of("a question", 150)));
    let mut both_ran = false;
    let mut passes = Vec::new();
    let mut was_suspended = false;
    loop {
        let passes_before = script.borrow().drafted_for.len();
        if !engine.thread.step() {
            break;
        }
        both_ran |= engine.thread.scheduler.running_count() == 2;
        if both_ran && engine.thread.scheduler.waiting_count() > 0 {
            was_suspended = true;
            passes.extend_from_slice(&script.borrow().drafted_for[passes_before..]);
        }
    }
    assert!(was_suspended, "the context held both answers");
    for output in &mut outputs {
        whole_answer(output).expect("both answers end");
    }
    passes
}

/// DRM-5: the drafter is not asked again for an answer that comes back.
#[test]
fn an_answer_it_failed_for_is_not_drafted_for_after_a_suspension() {
    let script = Rc::new(RefCell::new(Script {
        fails_to_draft: true,
        ..Script::default()
    }));
    let passes = passes_beside_a_suspended_answer(&script);
    assert!(passes.is_empty(), "{passes:?}");
    let answers_asked_for: usize = script.borrow().drafted_for.iter().map(Vec::len).sum();
    assert_eq!(answers_asked_for, 2);
}

/// DRM-38: a suspended answer takes no pass, and its text is read again
/// from its beginning when it comes back.
#[test]
fn a_suspended_answer_is_not_drafted_for_until_it_comes_back() {
    let script = Rc::new(RefCell::new(Script::default()));
    let passes = passes_beside_a_suspended_answer(&script);
    assert!(!passes.is_empty());
    assert!(passes.iter().all(|pass| pass.len() == 1), "{passes:?}");
    assert_eq!(script.borrow().gaps, 0);
}

/// DRM-38: a request that waits, and one whose caller left, take no pass.
#[test]
fn only_the_answers_a_step_computes_are_drafted_for() {
    let model = model_with_tokens(&[]);
    let script = Rc::new(RefCell::new(Script::default()));
    let mut engine = Stepped::new(&model, 1).with_drafter(&script);
    let _first = engine.submit(FIRST, "the one that runs");
    let _second = engine.submit(SECOND, "the one that waits");
    while script.borrow().drafted_for.len() < 5 {
        assert!(engine.thread.step(), "the answer ended before five passes");
        // One pass at most for each turn of the only answer that runs.
        let passes = script.borrow().drafted_for.len() as u64;
        assert!(passes <= engine.thread.stats.decode_turns);
    }

    engine.thread.handle(Command::Cancel(FIRST));
    engine.thread.handle(Command::Cancel(SECOND));
    let reads = script.borrow().read_for.len();
    let passes = script.borrow().drafted_for.len();
    engine.step_until_idle();
    assert_eq!(script.borrow().read_for.len(), reads);
    assert_eq!(script.borrow().drafted_for.len(), passes);
}

/// DRM-52: the context keeps no snapshots of the recurrent state, so it
/// refuses to cut the first answer back after its refused drafts.
#[test]
fn a_cut_the_model_refuses_ends_that_answer_and_no_other() {
    let model = recurrent_model();
    assert!(!model.shape().has_window_layers());
    let two_answers = |engine: &mut Stepped<'_>| {
        let kept = |user_message: &str| CompletionRequest {
            fresh_context: false,
            ..request(user_message)
        };
        let mut first = engine.submit_request(FIRST, kept("the first of two"));
        let mut second = engine.submit_request(SECOND, kept("the second of two"));
        engine.step_until_idle();
        (whole_answer(&mut first), whole_answer(&mut second))
    };
    let room_for_every_state = EngineSettings {
        stored_prefixes: 16,
        ..settings(2)
    };
    let mut plain = Stepped::with_settings(&model, &room_for_every_state);
    let (plain_first, plain_second) = two_answers(&mut plain);
    plain_first.expect("the first is answered without a drafter");
    let states_of_both = plain.thread.prefix_store.entry_count();

    let script = Rc::new(RefCell::new(Script {
        proposals: vec![vec![300, 301], Vec::new()],
        ..Script::default()
    }));
    let mut engine = Stepped::with_settings(&model, &room_for_every_state);
    engine.thread.context = SharedStepContext::with_rollback(
        &model,
        CONTEXT_CELLS,
        NonZeroU32::new(2).expect("two"),
        0,
    )
    .expect("a context without snapshots");
    // The new context measures its steps, and on a slow machine the engine
    // would find drafting not worth its time and never draft.
    engine.thread.context.take_steps_to_last(1.0);
    let mut engine = engine.with_drafter(&script);
    let (first, second) = two_answers(&mut engine);

    let error = first.expect_err("the first answer went on with its refused drafts");
    assert!(error.contains("cannot be cut"), "{error}");
    assert_eq!(second, plain_second);
    assert_eq!(
        engine.thread.prefix_store.entry_count(),
        states_of_both - 1,
        "the state of the answer that failed was stored"
    );
}
