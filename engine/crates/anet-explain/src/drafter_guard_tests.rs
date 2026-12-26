//! What a failing drafter costs (specs/0174, DRM-5 and DRM-41), without a
//! model.

use std::cell::RefCell;
use std::rc::Rc;

use super::*;

#[derive(Default)]
struct Script {
    reads_the_text: bool,
    fails_to_draft: bool,
    refuses_to_clear: bool,
    passes: u32,
    read_for: Vec<u32>,
    is_freed: bool,
}

struct ScriptedDrafter(Rc<RefCell<Script>>);

impl Drop for ScriptedDrafter {
    fn drop(&mut self) {
        self.0.borrow_mut().is_freed = true;
    }
}

fn failure() -> SharedStepError {
    SharedStepError::Drafter("the test wants it to fail".to_string())
}

impl Drafter for ScriptedDrafter {
    fn read_target_step(
        &mut self,
        _batch: &LmBatch<'_>,
        sequences: &[u32],
    ) -> Result<(), SharedStepError> {
        self.0.borrow_mut().read_for = sequences.to_vec();
        Ok(())
    }

    fn reserved_bytes(&self) -> u64 {
        0
    }

    fn longest_draft(&self) -> u32 {
        4
    }

    fn reads_the_text(&self) -> bool {
        self.0.borrow().reads_the_text
    }

    fn catch_up(&mut self, _parts: &[ReadPart<'_>]) -> Result<(), SharedStepError> {
        Err(failure())
    }

    fn draft(&mut self, requests: &[DraftRequest<'_>]) -> Result<Vec<Vec<i32>>, SharedStepError> {
        let mut script = self.0.borrow_mut();
        script.passes += 1;
        if script.fails_to_draft {
            return Err(failure());
        }
        Ok(vec![vec![7]; requests.len()])
    }

    fn remove_from(&mut self, _sequence: u32, _from_position: u32) -> Result<(), SharedStepError> {
        if self.0.borrow().refuses_to_clear {
            return Err(failure());
        }
        Ok(())
    }

    fn share_prefix(
        &mut self,
        _from: u32,
        _to: u32,
        _end_position: u32,
    ) -> Result<(), SharedStepError> {
        Ok(())
    }
}

fn guarded(sequence_count: u32) -> (GuardedDrafter, Rc<RefCell<Script>>) {
    let script = Rc::new(RefCell::new(Script::default()));
    let drafter = RunningDrafter::without_weights(Box::new(ScriptedDrafter(Rc::clone(&script))));
    let guard = GuardedDrafter::new(
        drafter,
        crate::drafter_slot::DrafterSlot::default(),
        sequence_count,
    );
    (guard, script)
}

fn wanted(sequence: u32) -> DraftRequest<'static> {
    DraftRequest {
        sequence,
        next_position: 5,
        last_token: 3,
        text: &[],
        length: 4,
    }
}

/// One answer on sequence 0, from its start to its end.
fn answer(guard: &mut GuardedDrafter) {
    guard.begin_answer(0, false);
    if guard.drafts_for(0) {
        guard.draft(&[wanted(0)]);
    }
    guard.remove_from(0, 0);
    guard.end_answer(0);
}

#[test]
fn a_failed_pass_ends_the_drafting_of_its_answers_only() {
    let (mut guard, script) = guarded(3);
    script.borrow_mut().fails_to_draft = true;

    let drafts = guard.draft(&[wanted(0), wanted(2)]);

    assert_eq!(drafts, vec![Vec::<i32>::new(), Vec::new()]);
    assert!(!guard.drafts_for(0) && !guard.drafts_for(2));
    assert!(guard.drafts_for(1));
    guard.remove_from(0, 0);
    guard.begin_answer(0, false);
    assert!(guard.drafts_for(0), "the next answer was held to blame");
}

#[test]
fn an_answer_that_goes_on_after_a_suspension_is_still_not_drafted_for() {
    let (mut guard, _script) = guarded(1);
    guard.begin_answer(0, true);
    assert!(!guard.drafts_for(0));
    assert!(guard.failed_for(0));
}

#[test]
fn three_failed_answers_in_a_row_free_the_drafter() {
    let (mut guard, script) = guarded(1);
    script.borrow_mut().fails_to_draft = true;
    for failed in 1..=3 {
        assert!(!script.borrow().is_freed, "freed before answer {failed}");
        answer(&mut guard);
    }
    assert!(script.borrow().is_freed);
    guard.begin_answer(0, false);
    assert!(!guard.drafts_for(0));
    assert_eq!(guard.draft(&[wanted(0)]), vec![Vec::<i32>::new()]);
    assert_eq!(script.borrow().passes, 3);
}

#[test]
fn an_answer_whose_passes_work_starts_the_count_again() {
    let (mut guard, script) = guarded(1);
    for fails in [true, true, false, true, true] {
        script.borrow_mut().fails_to_draft = fails;
        answer(&mut guard);
    }
    assert!(!script.borrow().is_freed);
}

/// Answers of several sequences are counted in the order in which they end.
#[test]
fn an_answer_that_worked_beside_the_failed_ones_starts_the_count_again() {
    let (mut guard, script) = guarded(2);
    for round in 0..3 {
        guard.begin_answer(1, false);
        guard.draft(&[wanted(1)]);
        script.borrow_mut().fails_to_draft = true;
        answer(&mut guard);
        answer(&mut guard);
        script.borrow_mut().fails_to_draft = false;
        guard.remove_from(1, 0);
        guard.end_answer(1);
        assert!(!script.borrow().is_freed, "freed in round {round}");
    }

    guard.begin_answer(1, false);
    guard.draft(&[wanted(1)]);
    guard.remove_from(1, 0);
    guard.end_answer(1);
    script.borrow_mut().fails_to_draft = true;
    answer(&mut guard);
    answer(&mut guard);
    guard.begin_answer(1, false);
    answer(&mut guard);
    assert!(
        script.borrow().is_freed,
        "an old success hid three failures"
    );
}

#[test]
fn a_sequence_that_could_not_be_cleared_gets_no_drafts_until_it_is() {
    let (mut guard, script) = guarded(2);
    guard.draft(&[wanted(0)]);
    script.borrow_mut().refuses_to_clear = true;
    guard.remove_from(0, 0);

    guard.begin_answer(0, false);
    assert!(!guard.drafts_for(0));
    assert!(guard.drafts_for(1));
    script.borrow_mut().refuses_to_clear = false;
    guard.begin_answer(0, false);
    assert!(guard.drafts_for(0));
}

/// Each answer that meets the refusal counts once, however often the
/// clearing is tried for it.
#[test]
fn a_drafter_that_never_clears_is_freed_after_three_answers() {
    let (mut guard, script) = guarded(1);
    script.borrow_mut().refuses_to_clear = true;
    for _ in 0..2 {
        answer(&mut guard);
        assert!(!script.borrow().is_freed);
    }
    answer(&mut guard);
    assert!(script.borrow().is_freed);
}

#[test]
fn a_refused_cut_ends_the_drafting_of_that_answer() {
    let (mut guard, script) = guarded(2);
    script.borrow_mut().refuses_to_clear = true;
    guard.remove_from(0, 4);
    assert!(!guard.drafts_for(0));
    assert!(guard.drafts_for(1));
}

/// An answer that failed before its suspension is not counted again when
/// its new sequence cannot be cleared.
#[test]
fn an_answer_that_comes_back_is_not_counted_again() {
    let (mut guard, script) = guarded(1);
    script.borrow_mut().refuses_to_clear = true;
    guard.remove_from(0, 0);
    for _ in 0..5 {
        guard.begin_answer(0, true);
        guard.remove_from(0, 0);
    }
    assert!(!script.borrow().is_freed);
}

#[test]
fn only_the_answers_it_drafts_for_are_read() {
    let (mut guard, script) = guarded(3);
    guard.begin_answer(1, true);
    let batch = LmBatch::new(1, 1);
    guard.read_target_step(&batch, &[0, 1, 2]);
    assert_eq!(script.borrow().read_for, vec![0, 2]);
}

/// Nothing failed, so nothing is counted towards the freeing.
#[test]
fn an_answer_the_drafter_cannot_follow_is_not_a_failure() {
    let (mut guard, script) = guarded(1);
    for _ in 0..5 {
        guard.begin_answer(0, false);
        guard.cannot_follow(0, "it reads a medium");
        assert!(!guard.drafts_for(0));
        guard.remove_from(0, 0);
    }
    assert!(!script.borrow().is_freed);
    guard.begin_answer(0, false);
    assert!(guard.drafts_for(0));
}

/// Such a drafter does nothing with the target's steps, so they must not
/// count as passes that worked: it would never be freed.
#[test]
fn a_drafter_that_reads_the_text_and_always_fails_is_freed() {
    let (mut guard, script) = guarded(1);
    script.borrow_mut().reads_the_text = true;
    let part = ReadPart {
        sequence: 0,
        text: &[1, 2, 3],
        tokens: 2,
    };
    let batch = LmBatch::new(1, 1);
    for answer in 0..5 {
        guard.begin_answer(0, false);
        guard.read_target_step(&batch, &[0]);
        if answer % 2 == 0 {
            guard.catch_up(&[part]);
        }
        guard.end_answer(0);
        assert_eq!(script.borrow().is_freed, answer == 4, "after {answer}");
    }
    assert!(script.borrow().read_for.is_empty());
}
