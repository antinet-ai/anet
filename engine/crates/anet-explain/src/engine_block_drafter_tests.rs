//! Answers beside the runtime's own block drafter (specs/0174, DRM-1 and
//! DRM-5), on a small model and a small drafter with random weights.

use std::num::NonZeroU32;

use super::drafter_harness::*;
use super::*;
use crate::chat::CompletionRequest;
use crate::drafter_guard::DraftRequest;
use crate::engine_loop::{Command, EngineSettings};
use crate::small_models::{model_beside_block_drafter, model_with_tokens, SMALL_BLOCK};

fn of_length(user_message: &str, answer_tokens: Option<u32>) -> CompletionRequest {
    CompletionRequest {
        max_response_tokens: answer_tokens.and_then(NonZeroU32::new),
        ..request(user_message)
    }
}

/// Drafts for `sequence` behind a gap, which the drafter's context refuses.
fn fail_a_pass(engine: &mut Stepped<'_>, sequence: u32, next_position: u32) {
    let drafts = engine
        .thread
        .context
        .draft_blocks(&[DraftRequest {
            sequence,
            next_position,
            last_token: 300,
            text: &[],
            length: SMALL_BLOCK,
        }])
        .expect("a failed pass is no error of the step");
    assert_eq!(drafts.blocks, vec![Vec::<i32>::new()]);
}

fn three_answers(engine: &mut Stepped<'_>) -> Vec<String> {
    ["a first question", "second", "the third"]
        .map(|question| engine.answer(question))
        .to_vec()
}

#[test]
fn answers_beside_the_block_drafter_are_the_undrafted_ones() {
    let model = model_beside_block_drafter();
    let mut drafted = Stepped::new(&model, 1);
    assert_eq!(
        three_answers(&mut drafted),
        three_answers(&mut Stepped::new(&model_with_tokens(&[]), 1))
    );
    assert!(drafted.thread.stats.drafted_tokens > 0);
    assert!(!drafted.thread.context.drafter_failed_for(0));
}

/// The driver once reported a pass whose decode failed as one that
/// proposed nothing.
#[test]
fn a_pass_the_runtime_refuses_is_a_failure() {
    let model = model_beside_block_drafter();
    let mut engine = Stepped::new(&model, 1);
    let _output = engine.submit(FIRST, "a question");
    while engine.thread.stats.drafted_tokens == 0 {
        assert!(engine.thread.step(), "the answer ended without a draft");
    }
    assert!(!engine.thread.context.drafter_failed_for(0));

    fail_a_pass(&mut engine, 0, 1_000);

    assert!(engine.thread.context.drafter_failed_for(0));
}

/// The driver once read every sequence of a step, so an answer it had
/// failed for left a gap and failed the reading for its neighbours.
#[test]
fn an_answer_it_no_longer_reads_costs_its_neighbour_no_drafts() {
    let model = model_beside_block_drafter();
    let mut engine = Stepped::new(&model, 2);
    let _long = engine.submit_request(FIRST, of_length("a long answer", Some(200)));
    while engine.thread.stats.drafted_tokens == 0 {
        assert!(engine.thread.step(), "the answer ended without a draft");
    }
    let long_sequence = 0;
    assert!(engine.thread.context.drafter_drafts_for(long_sequence));
    // Its cells stay, so what comes next would stand behind a gap.
    engine.thread.context.begin_answer(long_sequence, true);
    for _ in 0..3 {
        assert!(engine.thread.step());
    }

    let beside_it = drafts_at_each_position(&mut engine, 1);
    assert!(engine.thread.active.contains_key(&FIRST));

    let alone = drafts_at_each_position(&mut Stepped::new(&model, 2), 0);
    assert_eq!(beside_it, alone, "it read another answer's rows");
    let mut different = alone;
    different.sort();
    different.dedup();
    assert!(
        different.len() > 1,
        "any rows would have given these drafts"
    );
}

/// What the drafter proposes for the same short answer at each of its
/// positions.
fn drafts_at_each_position(engine: &mut Stepped<'_>, sequence: u32) -> Vec<Vec<i32>> {
    let _output = engine.submit(SECOND, "a short answer beside it");
    let mut drafts = Vec::new();
    while engine.thread.active.contains_key(&SECOND) {
        assert!(engine.thread.step(), "the short answer never ended");
        let Some(answer) = engine.thread.active.get(&SECOND) else {
            break;
        };
        assert!(!engine.thread.context.drafter_failed_for(sequence));
        let next_position = answer.positions_to_read();
        let drafted = engine.thread.context.draft_blocks(&[DraftRequest {
            sequence,
            next_position,
            last_token: 300,
            text: &[],
            length: SMALL_BLOCK,
        }]);
        drafts.extend(drafted.expect("a pass").blocks);
    }
    drafts
}

/// A block needs cells behind the last token the target holds, so the
/// drafter's context is larger than the target's.
#[test]
fn the_drafter_has_room_for_a_block_until_the_context_is_full() {
    let settings = EngineSettings {
        context_cells: 256,
        ..settings(1)
    };
    let model = model_beside_block_drafter();
    let mut engine = Stepped::with_settings(&model, &settings);
    let _output = engine.submit_request(FIRST, of_length("fill the context", None));
    let mut last_position_drafted_at = 0;
    while engine.thread.step() {
        let decodes = engine.thread.stats.decode_turns > 0;
        let Some(answer) = engine.thread.active.get(&FIRST).filter(|_| decodes) else {
            continue;
        };
        let next_position = answer.positions_to_read();
        let drafts = engine
            .thread
            .context
            .draft_blocks(&[DraftRequest {
                sequence: 0,
                next_position,
                last_token: 300,
                text: &[],
                length: SMALL_BLOCK,
            }])
            .expect("a pass");
        assert!(!drafts.blocks[0].is_empty(), "no room at {next_position}");
        last_position_drafted_at = next_position;
    }
    assert!(
        last_position_drafted_at + SMALL_BLOCK > settings.context_cells,
        "{last_position_drafted_at}"
    );
}

/// DRM-5: the target goes on alone once the drafter is freed.
#[test]
fn answers_after_the_block_drafter_was_freed_are_the_undrafted_ones() {
    let model = model_beside_block_drafter();
    let mut engine = Stepped::new(&model, 1);
    for id in [FIRST, SECOND, RequestId(3)] {
        let _output = engine.submit(id, "a question");
        // The drafter reads each step, whether or not anything is drafted.
        let turns_before = engine.thread.stats.decode_turns;
        while engine.thread.stats.decode_turns == turns_before {
            assert!(engine.thread.step(), "the answer ended at once");
        }
        fail_a_pass(&mut engine, 0, 1_000);
        engine.thread.handle(Command::Cancel(id));
        engine.step_until_idle();
    }
    engine.thread.context.begin_answer(0, false);
    assert!(!engine.thread.context.drafter_drafts_for(0));

    assert_eq!(
        three_answers(&mut engine),
        three_answers(&mut Stepped::new(&model_with_tokens(&[]), 1))
    );
}

/// The third failure comes while the drafter reads a step whose scores
/// have not been read yet.
#[test]
fn the_answer_goes_on_when_the_drafter_is_freed_while_it_reads() {
    let model = model_beside_block_drafter();
    let mut engine = Stepped::new(&model, 1);
    let undrafted = Stepped::new(&model_with_tokens(&[]), 1).answer("a question");
    for _ in 0..3 {
        let mut output = engine.submit(FIRST, "a question");
        let turns_before = engine.thread.stats.decode_turns;
        while engine.thread.stats.decode_turns == turns_before {
            assert!(engine.thread.step(), "the answer ended at once");
        }
        // Unread steps leave a gap behind the cells it holds.
        engine.thread.context.begin_answer(0, true);
        for _ in 0..3 {
            assert!(engine.thread.step());
        }
        engine.thread.context.begin_answer(0, false);
        assert!(engine.thread.context.drafter_drafts_for(0));
        assert!(engine.thread.step());
        assert!(!engine.thread.context.drafter_drafts_for(0));
        engine.step_until_idle();
        assert_eq!(whole_answer(&mut output).as_ref(), Ok(&undrafted));
    }
    engine.thread.context.begin_answer(0, false);
    assert!(!engine.thread.context.drafter_drafts_for(0), "it was kept");
}
