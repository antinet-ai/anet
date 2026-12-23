//! What a step holds on a model with sliding-window layers (specs/0173,
//! KVC-4).

use crate::scheduler_tests::{Simulation, settings, standard};
use crate::scheduler_types::*;

const MICRO_BATCH: u32 = 512;
const DRAFTS: u32 = 32;

fn window_settings(sequence_count: u32, beside_recurrent_layers: bool) -> SchedulerSettings {
    SchedulerSettings {
        max_waiting: 256,
        max_draft_tokens: DRAFTS,
        window_layers: Some(WindowLayers {
            micro_batch: MICRO_BATCH,
            beside_recurrent_layers,
        }),
        ..settings(sequence_count, 1 << 20)
    }
}

#[derive(Default)]
struct StepTokens {
    decoding: u32,
    drafts: u32,
    prompt: u32,
}

fn tokens_in(plan: &StepPlan) -> StepTokens {
    let mut tokens = StepTokens::default();
    for entry in &plan.entries {
        match entry.work {
            PlannedWork::ReadPrompt { tokens: read } => tokens.prompt += read,
            PlannedWork::DecodeNext { draft_budget } => {
                tokens.decoding += 1;
                tokens.drafts += draft_budget;
            }
        }
    }
    tokens
}

/// Requests of many prompt lengths, twice as many as there are sequences,
/// so prompts are read beside answers throughout.
fn run_mixed_requests(settings: SchedulerSettings) -> Vec<StepPlan> {
    let sequence_count = settings.sequence_count;
    let mut simulation = Simulation::new(settings);
    for id in 0..u64::from(sequence_count) * 2 {
        let prompt_tokens = 10 + (id as u32 * 977) % 3_000;
        simulation.submit(standard(id, prompt_tokens, 40));
    }
    simulation.run_until_idle();
    simulation.plans
}

#[test]
fn a_step_never_holds_more_than_one_micro_batch() {
    for sequence_count in [1, 2, 4, 64] {
        let plans = run_mixed_requests(window_settings(sequence_count, false));
        assert!(plans.iter().any(|plan| tokens_in(plan).drafts > 0));
        for plan in &plans {
            let tokens = tokens_in(plan);
            assert!(
                tokens.decoding + tokens.drafts + tokens.prompt <= MICRO_BATCH,
                "{sequence_count} sequences: {plan:?}"
            );
        }
    }
}

#[test]
fn a_waiting_prompt_keeps_half_the_micro_batch_beside_drafts() {
    const LONG_PROMPT: u32 = 100_000;
    for answers in [1, 3, 15, 63] {
        let mut simulation = Simulation::new(SchedulerSettings {
            prompt_chunk_beside_answers: MICRO_BATCH,
            ..window_settings(answers + 1, false)
        });
        for id in 0..answers {
            simulation.submit(standard(u64::from(id), 1, 1_000));
        }
        simulation.step().expect("the short prompts are read");
        simulation.submit(standard(1_000, LONG_PROMPT, 4));
        for _ in 0..20 {
            let tokens = tokens_in(&simulation.step().expect("a step"));
            assert_eq!(tokens.decoding, answers);
            let kept_for_the_prompt = (MICRO_BATCH / 2).min(MICRO_BATCH - answers);
            assert!(
                tokens.prompt >= kept_for_the_prompt,
                "{answers} answers left the prompt {} tokens",
                tokens.prompt
            );
        }
    }
}

/// Where the next tokens fill most of a micro-batch, the prompt gets what
/// they leave and nothing is drafted.
#[test]
fn next_tokens_come_before_the_prompt_and_the_prompt_before_drafts() {
    let mut simulation = Simulation::new(SchedulerSettings {
        window_layers: Some(WindowLayers {
            micro_batch: 8,
            beside_recurrent_layers: false,
        }),
        ..window_settings(7, false)
    });
    for id in 0..6 {
        simulation.submit(standard(id, 1, 1_000));
    }
    simulation.step().expect("the short prompts are read");
    simulation.submit(standard(6, 100, 4));
    let tokens = tokens_in(&simulation.step().expect("a step"));
    assert_eq!((tokens.decoding, tokens.drafts, tokens.prompt), (6, 0, 2));
}

#[test]
fn beside_recurrent_layers_only_a_sequence_alone_in_its_step_drafts() {
    for sequence_count in [1, 2, 4] {
        let plans = run_mixed_requests(window_settings(sequence_count, true));
        assert!(plans.iter().any(|plan| tokens_in(plan).drafts > 0));
        for plan in &plans {
            assert!(
                plan.entries.len() == 1 || tokens_in(plan).drafts == 0,
                "{plan:?}"
            );
        }
    }
}

#[test]
fn a_model_without_window_layers_drafts_past_the_micro_batch() {
    let mut simulation = Simulation::new(SchedulerSettings {
        window_layers: None,
        ..window_settings(64, false)
    });
    for id in 0..64 {
        simulation.submit(standard(id, 1, 1_000));
    }
    simulation.step().expect("the short prompts are read");
    let tokens = tokens_in(&simulation.step().expect("a step"));
    assert_eq!(tokens.drafts, 64 * DRAFTS);
}
