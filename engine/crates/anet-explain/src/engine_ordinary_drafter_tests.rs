//! Answers beside a small language model that drafts for them (specs/0174,
//! DRM-7, DRM-9, DRM-11 and DRM-42).

use std::num::NonZeroU32;
use std::sync::Arc;

use super::drafter_harness::*;
use super::*;
use crate::chat::CompletionRequest;
use crate::drafter_guard::DraftRequest;
use crate::drafting_report::DraftedTokens;
use crate::engine_loop::Command;
use crate::llm::Model;
use crate::small_models::{
    model_an_ordinary_drafter_fits, model_beside_drafter_trained_on, model_beside_ordinary_drafter,
    Agreement,
};

const LONG_ANSWER: u32 = 200;
/// The longest draft of the harness's settings.
const LONGEST_DRAFT: u32 = 4;

fn long_answer_to(user_message: &str) -> CompletionRequest {
    CompletionRequest {
        max_response_tokens: NonZeroU32::new(LONG_ANSWER),
        ..request(user_message)
    }
}

fn answers_together(engine: &mut Stepped<'_>, count: u32) -> Vec<Result<String, String>> {
    let mut outputs: Vec<Output> = (0..count)
        .map(|index| {
            let question = format!("question number {index} of several");
            engine.submit_request(RequestId(u64::from(index)), long_answer_to(&question))
        })
        .collect();
    engine.step_until_idle();
    outputs.iter_mut().map(whole_answer).collect()
}

/// What the drafter has not read of the text of `id`.
fn unread(engine: &mut Stepped<'_>, id: RequestId, sequence: u32) -> Option<u32> {
    let request = engine.thread.active.get(&id)?;
    engine
        .thread
        .context
        .unread_by_the_drafter(sequence, request.tokens_so_far())
}

#[test]
fn answers_beside_an_ordinary_drafter_are_the_undrafted_ones() {
    for agreement in [Agreement::Always, Agreement::Seldom] {
        let model = model_beside_ordinary_drafter(agreement);
        let alone = model_an_ordinary_drafter_fits(agreement);
        for count in [1, 4] {
            let mut drafted = Stepped::new(&model, count);
            let answers = answers_together(&mut drafted, count);
            let undrafted = answers_together(&mut Stepped::new(&alone, count), count);
            assert_eq!(answers, undrafted, "{agreement:?}, {count} answers");
            assert!(answers.iter().all(Result::is_ok), "{answers:?}");
            let stats = &drafted.thread.stats;
            assert!(stats.drafted_tokens > 0, "{agreement:?}, {count} answers");
        }
    }
}

#[test]
fn a_drafter_that_agrees_saves_most_steps() {
    let model = model_beside_ordinary_drafter(Agreement::Always);
    let mut engine = Stepped::new(&model, 1);
    answers_together(&mut engine, 1);
    let stats = &engine.thread.stats;
    assert!(
        2 * stats.decode_turns < stats.decoded_tokens,
        "{} turns for {} tokens",
        stats.decode_turns,
        stats.decoded_tokens
    );
}

/// Where every draft was accepted only the last one is left to read, since
/// nothing was drafted after it. Of a copied draft it would have read none.
#[test]
fn what_it_computed_for_accepted_drafts_is_kept() {
    let model = model_beside_ordinary_drafter(Agreement::Always);
    let mut engine = Stepped::new(&model, 1);
    let _output = engine.submit_request(FIRST, long_answer_to("a question"));
    let mut turns_it_drafted = 0;
    loop {
        let accepted_before = engine.thread.stats.accepted_draft_tokens;
        assert!(engine.thread.step());
        if !engine.thread.active.contains_key(&FIRST) {
            break;
        }
        let accepted = engine.thread.stats.accepted_draft_tokens - accepted_before;
        turns_it_drafted += u32::from(accepted > 1 && unread(&mut engine, FIRST, 0) == Some(1));
    }
    assert!(turns_it_drafted > 10, "{turns_it_drafted}");
}

/// DRM-42: a long text is read over several steps, none of which reads
/// more than its limit.
#[test]
fn a_long_text_is_read_in_parts() {
    const LIMIT: u32 = 32;
    let model = model_beside_ordinary_drafter(Agreement::Always);
    let settings = crate::engine_loop::EngineSettings {
        prompt_chunk_beside_answers: LIMIT,
        ..settings(1)
    };
    let mut engine = Stepped::with_settings(&model, &settings);
    let question = "a long question ".repeat(16);
    let _output = engine.submit_request(
        FIRST,
        CompletionRequest {
            max_response_tokens: NonZeroU32::new(1_000),
            ..request(&question)
        },
    );
    let mut parts = 0;
    let mut unread_before = None;
    let mut answered_before = 0;
    let is_far_behind = |unread: Option<u32>| unread.is_none_or(|unread| unread > LONGEST_DRAFT);
    while is_far_behind(unread_before) {
        assert!(engine.thread.step(), "it never read the text");
        let now = unread(&mut engine, FIRST, 0);
        if let (Some(before), Some(now)) = (unread_before, now) {
            let answered = engine.thread.stats.decoded_tokens - answered_before;
            let read = before + answered as u32 - now;
            parts += u32::from(read > 0);
            assert!(read <= LIMIT, "from {before} to {now}");
        }
        unread_before = now;
        answered_before = engine.thread.stats.decoded_tokens;
    }
    assert!(parts >= 256 / LIMIT, "{parts}");
}

/// DRM-9: a step that reads a part of a long text for one answer writes on
/// for the other one too, and both end as they do undrafted.
#[test]
fn an_answer_goes_on_being_written_while_the_text_of_another_is_read() {
    const LIMIT: u32 = 32;
    const FAR_BEHIND: RequestId = RequestId(2);
    let settings = crate::engine_loop::EngineSettings {
        prompt_chunk_beside_answers: LIMIT,
        ..settings(2)
    };
    let submit = |engine: &mut Stepped<'_>| {
        [
            (FIRST, "a question".to_string()),
            (FAR_BEHIND, "a long question ".repeat(16)),
        ]
        .map(|(id, question)| engine.submit_request(id, long_answer_to(&question)))
    };
    let text_length = |engine: &Stepped<'_>, id| {
        let request = engine.thread.active.get(&id)?;
        Some(request.tokens_so_far().len())
    };
    let read_of_the_long_text = |engine: &mut Stepped<'_>| {
        let length = text_length(engine, FAR_BEHIND)?;
        let unread = (0..2)
            .filter_map(|sequence| unread(engine, FAR_BEHIND, sequence))
            .min()?;
        Some(length - unread as usize)
    };
    let model = model_beside_ordinary_drafter(Agreement::Always);
    let mut engine = Stepped::with_settings(&model, &settings);
    let mut outputs = submit(&mut engine);
    let mut parts = 0;
    loop {
        let before = (
            text_length(&engine, FIRST),
            read_of_the_long_text(&mut engine),
        );
        if !engine.thread.step() {
            break;
        }
        let after = (
            text_length(&engine, FIRST),
            read_of_the_long_text(&mut engine),
        );
        if let ((Some(length), Some(read)), (Some(length_after), Some(read_after))) =
            (before, after)
        {
            if read_after > read {
                assert!(length_after > length, "the other answer waited");
                parts += 1;
            }
        }
    }
    assert!(parts > 0, "nothing was read beside the other answer");

    let alone = model_an_ordinary_drafter_fits(Agreement::Always);
    let mut undrafted = Stepped::with_settings(&alone, &settings);
    let mut undrafted_outputs = submit(&mut undrafted);
    undrafted.step_until_idle();
    assert_eq!(
        outputs.each_mut().map(whole_answer),
        undrafted_outputs.each_mut().map(whole_answer)
    );
}

/// DRM-11: a position of an image or a sound holds no token.
#[test]
fn a_text_with_something_it_cannot_read_is_not_followed() {
    let model = model_beside_ordinary_drafter(Agreement::Always);
    let mut engine = Stepped::new(&model, 2);
    let context = &mut engine.thread.context;
    assert_eq!(context.unread_by_the_drafter(0, &[5, 6, 7]), Some(3));
    assert_eq!(context.unread_by_the_drafter(0, &[5, i32::MIN, 7]), None);
    assert!(context.drafter_failed_for(0));
    assert_eq!(context.unread_by_the_drafter(1, &[5, 6]), Some(2));
    context.begin_answer(0, false);
    assert_eq!(context.unread_by_the_drafter(0, &[5, 6, 7]), Some(3));
}

/// DRM-27: a site that drafts nothing gets no context for it.
#[test]
fn it_has_no_context_where_nothing_may_be_drafted() {
    let model = model_beside_ordinary_drafter(Agreement::Always);
    let settings = crate::engine_loop::EngineSettings {
        max_draft_tokens: 0,
        ..settings(1)
    };
    let engine = Stepped::with_settings(&model, &settings);
    assert!(!engine.thread.context.has_drafter());
}

/// DRM-5: the runtime ends the process where some architectures read past
/// the length they were trained on.
#[test]
fn a_text_is_followed_only_up_to_the_length_the_drafter_was_trained_on() {
    const TRAINED: u32 = 96;
    let model = model_beside_drafter_trained_on(TRAINED);
    let mut engine = Stepped::new(&model, 1);
    let mut output = engine.submit_request(FIRST, long_answer_to("a question"));
    let mut longest_followed = 0;
    while engine.thread.step() {
        let Some(request) = engine.thread.active.get(&FIRST) else {
            break;
        };
        let tokens = request.tokens_so_far().len() as u32;
        if engine.thread.context.drafter_drafts_for(0) {
            longest_followed = longest_followed.max(tokens);
        }
    }
    // The last turn before the end may still add a whole draft.
    let longest_drafted_from = TRAINED - LONGEST_DRAFT;
    assert!(longest_followed > longest_drafted_from - LONGEST_DRAFT);
    assert!(longest_followed <= TRAINED + 1, "{longest_followed}");
    let undrafted = model_an_ordinary_drafter_fits(Agreement::Always);
    let mut plain = Stepped::new(&undrafted, 1);
    let mut expected = plain.submit_request(FIRST, long_answer_to("a question"));
    plain.step_until_idle();
    assert_eq!(whole_answer(&mut output), whole_answer(&mut expected));
    assert!(engine.thread.context.has_drafter(), "no pass had failed");
}

/// DRM-5, for a pass that was given nothing to draft from.
#[test]
fn an_answer_goes_on_after_a_pass_of_its_drafter_failed() {
    let model = model_beside_ordinary_drafter(Agreement::Always);
    let mut engine = Stepped::new(&model, 1);
    let mut output = engine.submit_request(FIRST, long_answer_to("a question"));
    while engine.thread.stats.drafted_tokens < 20 {
        assert!(engine.thread.step(), "the answer ended without a draft");
    }
    let drafts = engine.thread.context.draft_blocks(&[DraftRequest {
        sequence: 0,
        next_position: 0,
        last_token: 0,
        text: &[],
        length: LONGEST_DRAFT,
    }]);
    let drafts = drafts.expect("a failed pass is no error of the step");
    assert_eq!(drafts.blocks, vec![Vec::<i32>::new()]);
    assert!(engine.thread.context.drafter_failed_for(0));
    engine.step_until_idle();
    let undrafted = model_an_ordinary_drafter_fits(Agreement::Always);
    let mut plain = Stepped::new(&undrafted, 1);
    let mut expected = plain.submit_request(FIRST, long_answer_to("a question"));
    plain.step_until_idle();
    assert_eq!(whole_answer(&mut output), whole_answer(&mut expected));
}

/// DRM-6: the next principal's answer is drafted as beside a drafter that
/// never read another text.
#[test]
fn nothing_of_a_cancelled_answer_is_left_for_the_next_principal() {
    let model = model_beside_ordinary_drafter(Agreement::Always);
    let mut engine = Stepped::new(&model, 1);
    let _cancelled = engine.submit_request(FIRST, long_answer_to("a question"));
    while engine.thread.stats.drafted_tokens < 20 {
        assert!(engine.thread.step(), "the answer ended without a draft");
    }
    engine.thread.handle(Command::Cancel(FIRST));
    engine.thread.step();
    assert!(!engine.thread.active.contains_key(&FIRST));
    let text = [5, 6, 7, 8, 9];
    let request = DraftRequest {
        sequence: 0,
        next_position: text.len() as u32 - 1,
        last_token: text[text.len() - 1],
        text: &text,
        length: LONGEST_DRAFT,
    };
    let context = &mut engine.thread.context;
    context.begin_answer(0, false);
    assert_eq!(
        context.unread_by_the_drafter(0, &text),
        Some(text.len() as u32)
    );
    let after_another = context.draft_blocks(&[request]).expect("a pass").blocks;
    let mut unused = Stepped::new(&model, 1);
    let first = unused
        .thread
        .context
        .draft_blocks(&[request])
        .expect("a pass");
    assert_eq!(after_another, first.blocks);
}

/// DRM-8: a short answer to a long prompt is not worth reading it for.
#[test]
fn nothing_is_read_of_a_long_prompt_for_a_short_answer() {
    let model = model_beside_ordinary_drafter(Agreement::Always);
    let mut engine = Stepped::new(&model, 1);
    let question = "a long question ".repeat(60);
    let _output = engine.submit_request(
        FIRST,
        CompletionRequest {
            max_response_tokens: NonZeroU32::new(12),
            ..request(&question)
        },
    );
    let mut steps = 0;
    while engine.thread.step() {
        let Some(request) = engine.thread.active.get(&FIRST) else {
            break;
        };
        let tokens = request.tokens_so_far().len() as u32;
        if tokens > 0 {
            assert_eq!(unread(&mut engine, FIRST, 0), Some(tokens));
            steps += 1;
        }
    }
    assert!(steps > 2, "{steps}");
}

/// DRM-6 and DRM-38: two answers that need more cells together than the
/// context has, so one is suspended and its text read again.
#[test]
fn an_answer_that_was_suspended_ends_as_it_does_undrafted() {
    let settings = crate::engine_loop::EngineSettings {
        context_cells: 512,
        ..settings(2)
    };
    let answers = |model: &Arc<Model>| {
        let mut engine = Stepped::with_settings(model, &settings);
        let mut outputs = [FIRST, SECOND].map(|id| {
            let request = CompletionRequest {
                max_response_tokens: NonZeroU32::new(300),
                ..request("a question")
            };
            engine.submit_request(id, request)
        });
        let mut both_ran = false;
        let mut was_suspended = false;
        let mut drafted_when_suspended = 0;
        while engine.thread.step() {
            both_ran |= engine.thread.scheduler.running_count() == 2;
            if both_ran && engine.thread.scheduler.waiting_count() > 0 {
                was_suspended = true;
                drafted_when_suspended = engine.thread.stats.drafted_tokens;
            }
        }
        assert!(was_suspended, "the context held both answers");
        let has_drafter = engine.thread.context.has_drafter();
        let drafted_later = engine.thread.stats.drafted_tokens - drafted_when_suspended;
        let texts = outputs.each_mut().map(whole_answer);
        (texts, has_drafter && drafted_later > 0)
    };
    let (drafted, drafts_after_the_suspension) =
        answers(&model_beside_ordinary_drafter(Agreement::Always));
    let (plain, _) = answers(&model_an_ordinary_drafter_fits(Agreement::Always));
    assert_eq!(drafted, plain);
    assert!(drafts_after_the_suspension);
}

/// DRM-57: a reading is weighed against what the drafter can still follow.
#[test]
fn the_room_after_a_text_ends_where_the_drafter_stops_following() {
    const TRAINED: u32 = 96;
    let longest_text = (TRAINED - LONGEST_DRAFT) as usize;
    let model = model_beside_drafter_trained_on(TRAINED);
    let mut engine = Stepped::new(&model, 1);
    let context = &mut engine.thread.context;
    assert_eq!(context.drafter_room_after(longest_text - 5), 5);
    assert_eq!(context.drafter_room_after(longest_text), 0);
    assert_eq!(context.drafter_room_after(longest_text + 1), 0);
    let text = vec![5; longest_text + 1];
    let whole = context.unread_by_the_drafter(0, &text[1..]);
    assert_eq!(whole, Some(longest_text as u32));
    assert_eq!(context.unread_by_the_drafter(0, &text), None);
}

/// DRM-24: what the drafter held is there for another model at once, and
/// the answer goes on.
#[test]
fn a_freed_drafter_gives_back_its_weights_and_its_context() {
    let model = model_beside_ordinary_drafter(Agreement::Always);
    let undrafted = model_an_ordinary_drafter_fits(Agreement::Always);
    let mut engine = Stepped::new(&model, 1);
    let mut plain = Stepped::new(&undrafted, 1);
    let mut output = engine.submit_request(FIRST, long_answer_to("a question"));
    while engine.thread.stats.drafted_tokens < 20 {
        assert!(engine.thread.step(), "the answer ended without a draft");
    }
    let held_for = |model: &Arc<Model>| model.budget().reserved_bytes();
    let with_the_drafter = held_for(&model);

    let (reply, freed) = std::sync::mpsc::channel();
    engine.thread.handle(Command::FreeDrafter(reply));

    assert_eq!(freed.recv(), Ok(()));
    assert!(model.drafter().is_none());
    assert!(held_for(&model) < with_the_drafter);
    assert_eq!(held_for(&model), held_for(&undrafted));
    engine.step_until_idle();
    let mut expected = plain.submit_request(FIRST, long_answer_to("a question"));
    plain.step_until_idle();
    assert_eq!(whole_answer(&mut output), whole_answer(&mut expected));
    let (reply, freed) = std::sync::mpsc::channel();
    engine.thread.handle(Command::FreeDrafter(reply));
    assert_eq!(freed.recv(), Ok(()), "nothing is left to free");
}

/// DRM-26: a principal sees the tokens of all and the states of its own
/// sources alone, and what stood of an answer only once it has ended.
#[test]
fn a_principal_is_shown_its_own_drafting() {
    let model = model_beside_ordinary_drafter(Agreement::Always);
    let mut engine = Stepped::new(&model, 1);
    let request = long_answer_to("a question");
    let (owner, other) = (request.owner.clone(), "someone else");
    let drafting = engine.thread.drafting();
    assert!(drafting.get().is_none());
    let of = |principal: &str| {
        let report = drafting.get().expect("the engine drafts");
        report.for_principal(principal)
    };

    let _output = engine.submit_request(FIRST, request);
    while engine.thread.stats.accepted_draft_tokens == 0 {
        assert!(engine.thread.step(), "the answer ended without a draft");
    }
    assert_eq!(of(other).finished, DraftedTokens::default());
    engine.step_until_idle();

    let its_own = of(&owner);
    assert_eq!(its_own.sources.len(), 1);
    assert_eq!(its_own.sources[0].caller.principal, owner);
    assert!(!its_own.sources[0].caller.completes_text);
    let counted = DraftedTokens {
        drafted: engine.thread.stats.drafted_tokens,
        accepted: engine.thread.stats.accepted_draft_tokens,
    };
    assert_eq!(its_own.finished, counted);
    assert_eq!(of(other).sources, []);
    assert_eq!(of(other).finished, counted);

    engine.thread.handle(Command::ForgetOwner(owner.clone()));
    assert_eq!(of(&owner).sources, []);
}

#[test]
fn an_engine_that_drafts_nothing_tells_of_no_drafting() {
    let model = model_beside_ordinary_drafter(Agreement::Always);
    let settings = crate::engine_loop::EngineSettings {
        max_draft_tokens: 0,
        ..settings(1)
    };
    let mut engine = Stepped::with_settings(&model, &settings);
    let _output = engine.submit_request(FIRST, long_answer_to("a question"));
    engine.step_until_idle();
    assert!(engine.thread.drafting().get().is_none());
}
