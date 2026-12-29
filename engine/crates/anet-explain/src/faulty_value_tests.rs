//! A key or value that is not a number reaches the scores through both kinds
//! of cell, and scores that are not numbers end the request (specs/0173,
//! KVC-18).

use std::num::NonZeroU32;

use anet_lm::sampling::LmSampler;

use crate::errors::TokenSelectionError;
use crate::llm::{ComputeDevice, FlashAttention};
use crate::memory::precision::passes_on_faults;
use crate::memory::{self, CachePrecision, ContextLayout, ContextUse, ServingContext};
use crate::shared_steps::{LogitsRow, LogitsWanted, SharedStepContext, StepEntry};
use crate::small_models::all_with_faulty_token;
use crate::token_selection::TokenSelector;

const FAULTY_TOKEN: i32 = 270;
const SOUND_TOKEN: i32 = 271;
const CONTEXT: u32 = 1_024;

/// Reads `first_token` and then sound tokens in steps of their own, so what
/// they learn of it comes from its cell.
fn scores_after(context: &mut SharedStepContext<'_>, first_token: i32) -> LogitsRow {
    let mut last = None;
    for (position, token) in [first_token, SOUND_TOKEN, SOUND_TOKEN + 1]
        .into_iter()
        .enumerate()
    {
        let rows = context
            .run_step(&[StepEntry {
                sequence: 0,
                first_position: position as u32,
                tokens: &[token],
                logits: LogitsWanted::AfterEveryToken,
            }])
            .expect("the token is read");
        last = Some(rows[0][0]);
    }
    last.expect("a token was read")
}

fn assert_faults_reach_the_scores(device: ComputeDevice) {
    for model in all_with_faulty_token(device, FAULTY_TOKEN) {
        for precision in [CachePrecision::Full, CachePrecision::EightBit] {
            let case = format!("{} in {}", model.shape().architecture, precision.as_str());
            let flash_attention = FlashAttention::for_placement(model.placement);
            let layout = ContextLayout::chat(CONTEXT, NonZeroU32::MIN, flash_attention)
                .with_precision(precision);
            let make = || {
                SharedStepContext::with_layout(&model, &layout)
                    .expect("the context is made")
            };
            // The scores of the faulty token itself come from its embedding
            // where the output shares it, so they say nothing.
            let others = |scores: &[f32]| {
                let mut others = scores.to_vec();
                others.remove(FAULTY_TOKEN as usize);
                others
            };
            let mut sound = make();
            let row = scores_after(&mut sound, SOUND_TOKEN);
            assert!(
                others(sound.logits(row))
                    .iter()
                    .all(|score| score.is_finite()),
                "{case}"
            );
            let mut faulty = make();
            let row = scores_after(&mut faulty, FAULTY_TOKEN);
            assert!(
                others(faulty.logits(row))
                    .iter()
                    .all(|score| score.is_nan()),
                "{case}"
            );
            let mut selector = TokenSelector::unconstrained(LmSampler::greedy(), None);
            let refusal = faulty
                .select_token(&mut selector, row)
                .expect_err("no token is chosen");
            assert!(
                matches!(refusal, TokenSelectionError::ScoresAreNotNumbers),
                "{case}: {refusal}"
            );
        }
    }
}

#[test]
fn a_faulty_value_reaches_the_scores_and_ends_the_request_on_the_cpu() {
    assert_faults_reach_the_scores(ComputeDevice::Cpu { repack: true });
}

/// Runs only where `ANET_TEST_GPU` is set, on a machine whose GPU the
/// runtime's backend can see.
#[test]
fn a_faulty_value_reaches_the_scores_and_ends_the_request_on_a_gpu() {
    if std::env::var_os("ANET_TEST_GPU").is_none() {
        return;
    }
    assert_faults_reach_the_scores(ComputeDevice::Gpu {
        serving: ServingContext {
            tokens: CONTEXT,
            context_use: ContextUse::Chat {
                sequences: NonZeroU32::MIN,
                precision: CachePrecision::Full,
                draft_tokens: 0,
            },
        },
    });
    let backend = memory::gpu_card().expect("the GPU is found").backend;
    assert!(
        passes_on_faults(&backend),
        "{backend} passed and is not listed"
    );
}
