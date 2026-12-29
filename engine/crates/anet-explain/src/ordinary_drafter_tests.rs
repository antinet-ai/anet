//! The ordinary drafter by itself, on a small model with random weights
//! (specs/0174, DRM-7, DRM-11 and DRM-41).

use std::num::NonZeroU32;
use std::sync::Arc;

use super::*;
use crate::llm::Model;
use crate::small_models::{headers, model_with_tokens};

const LONGEST_DRAFT: u32 = 4;
/// Two scores this close may change places with the number of tokens that
/// are computed at once.
const NEAR_TIE: f32 = 0.01;

fn drafter_for(model: &Arc<Model>, sequences: u32, target_vocabulary: i32) -> OrdinaryDrafter<'_> {
    let shape = ModelShape::of(
        &headers().dense,
        crate::measure::WeightsPlace::Cpu { repack: true },
    )
    .expect("its shape");
    let settings = OrdinaryDrafterSettings {
        layout: crate::memory::ContextLayout {
            batch: ORDINARY_BATCH,
            micro_batch: 128,
            window_cells: crate::memory::WindowCells::WholeContext,
            ..crate::memory::ContextLayout::chat(
                2_048 + 256,
                NonZeroU32::new(sequences).expect("a sequence"),
                crate::llm::FlashAttention::for_placement(model.placement),
            )
        },
        longest_draft: LONGEST_DRAFT,
        placement: model.placement,
        n_threads: 2,
        target_vocabulary,
    };
    OrdinaryDrafter::new(&model.language_model, &shape, &settings, model.budget())
        .expect("a context")
}

fn wanted(sequence: u32, text: &[i32], length: u32) -> DraftRequest<'_> {
    DraftRequest {
        sequence,
        next_position: text.len() as u32 - 1,
        last_token: text[text.len() - 1],
        text,
        length,
    }
}

/// How far the best score of the token after `text` is above the next.
fn lead_after(drafter: &mut OrdinaryDrafter<'_>, text: &[i32]) -> f32 {
    drafter.draft(&[wanted(0, text, 1)]).expect("a pass");
    let mut scores = drafter.context.get_logits_ith(0).to_vec();
    scores.sort_by(|one, other| other.total_cmp(one));
    scores[0] - scores[1]
}

/// Its refused drafts must leave nothing behind that a later one is
/// computed from.
#[test]
fn it_drafts_after_refusals_as_one_that_reads_the_text_anew() {
    let model = model_with_tokens(&[]);
    let vocabulary = model.language_model.n_vocab();
    let mut goes_on = drafter_for(&model, 1, vocabulary);
    let mut anew = drafter_for(&model, 1, vocabulary);
    let mut text: Vec<i32> = (5..35).collect();
    let mut different = 0;
    for turn in 0..120 {
        let drafts = goes_on
            .draft(&[wanted(0, &text, LONGEST_DRAFT)])
            .expect("a pass");
        anew.remove_from(0, 0).expect("it is emptied");
        let expected = anew
            .draft(&[wanted(0, &text, LONGEST_DRAFT)])
            .expect("a pass");
        let agreed = drafts[0]
            .iter()
            .zip(&expected[0])
            .take_while(|(one, other)| one == other)
            .count();
        if agreed < drafts[0].len() {
            different += 1;
            let so_far = [&text[..], &drafts[0][..agreed]].concat();
            for drafter in [&mut goes_on, &mut anew] {
                let lead = lead_after(drafter, &so_far);
                assert!(lead < NEAR_TIE, "turn {turn}, {lead} above the next");
            }
        }
        text.extend_from_slice(&drafts[0][..turn % 5]);
        text.push(3 + (turn as i32 * 37) % (vocabulary - 3));
    }
    assert!(different < 12, "{different} near ties");
}

/// DRM-7: one position for each drafted token, and one more to read where
/// every draft was accepted.
#[test]
fn it_computes_no_position_twice() {
    for sequences in [1, 4] {
        let model = model_with_tokens(&[]);
        let mut drafter = drafter_for(&model, sequences, model.language_model.n_vocab());
        let mut texts: Vec<Vec<i32>> = (0..sequences as i32)
            .map(|sequence| (5 + sequence..25 + 2 * sequence).collect())
            .collect();
        for turn in 0..12 {
            let requests: Vec<DraftRequest<'_>> = texts
                .iter()
                .zip(0..)
                .map(|(text, sequence)| wanted(sequence, text, LONGEST_DRAFT))
                .collect();
            let drafts = drafter.draft(&requests).expect("a pass");
            for (sequence, (text, draft)) in texts.iter_mut().zip(drafts).enumerate() {
                assert_eq!(draft.len(), LONGEST_DRAFT as usize);
                let positions = drafter.held[sequence].len();
                assert_eq!(positions, text.len() + draft.len() - 1);
                let accepted = (turn + sequence) % (draft.len() + 1);
                text.extend_from_slice(&draft[..accepted]);
                text.push(if accepted < draft.len() {
                    // Any other token than the refused one.
                    3 + (draft[accepted] + 1) % 200
                } else {
                    7
                });
                let unread = drafter.unread(sequence as u32, text).expect("its text");
                let was_the_last_one_accepted = accepted == draft.len();
                assert_eq!(unread, 1 + u32::from(was_the_last_one_accepted));
            }
        }
    }
}

/// DRM-11: a drafter may have more tokens than the target.
#[test]
fn a_draft_ends_before_a_token_the_target_does_not_have() {
    let model = model_with_tokens(&[]);
    let text = [5, 6, 7];
    let draft_for_a_target_of = |target_vocabulary: i32| {
        let mut drafter = drafter_for(&model, 1, target_vocabulary);
        let request = wanted(0, &text, LONGEST_DRAFT);
        drafter.draft(&[request]).expect("a pass").remove(0)
    };
    let whole = draft_for_a_target_of(model.language_model.n_vocab());
    assert_eq!(whole.len(), LONGEST_DRAFT as usize);
    let highest = *whole.iter().max().expect("drafted tokens");
    let known: Vec<i32> = whole
        .iter()
        .copied()
        .take_while(|token| *token < highest)
        .collect();
    assert_eq!(draft_for_a_target_of(highest), known);
}

/// A full target still leaves room for the drafts of every sequence.
#[test]
fn its_context_has_room_for_the_drafts_behind_the_target_s_tokens() {
    let model = model_with_tokens(&[]);
    let drafter = drafter_for(&model, 4, model.language_model.n_vocab());
    assert!(drafter.context.n_ctx() >= 2_048 + 4 * LONGEST_DRAFT);
}
