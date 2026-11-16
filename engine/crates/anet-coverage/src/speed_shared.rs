//! Decode speed of several sequences computed in the same steps, against
//! one sequence alone, and whether a sequence's greedy tokens are the same
//! either way (specs/0063, MEA-1 and MEA-2). This times the llama.cpp
//! context directly, before the engine loop exists to send requests
//! through.

use crate::CoverageError;
use crate::speed::{RUNS_PER_FIGURE, Summary, site_error, summary};
use anet_explain::llm::Model;
use anet_explain::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
use serde::{Deserialize, Serialize};
use std::num::NonZeroU32;
use std::time::Instant;

const SEQUENCES: u32 = 4;
const CONCURRENCY_LEVELS: [usize; 3] = [1, 2, 4];
const SHARED_CONTEXT_CELLS: u32 = 4096;
const DECODED_TOKENS_PER_SEQUENCE: usize = 128;
const PROMPTS: [&str; SEQUENCES as usize] = [
    "The keeper of the northern lighthouse wrote in his journal every evening, and tonight he began:",
    "A recipe for a slow winter soup starts with the following steps:",
    "The history of the railway through the mountain pass is long. It began when",
    "Notes for new apprentices in the clock workshop, first chapter:",
];

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct SharedStepFigure {
    pub(crate) sequences_in_a_step: usize,
    pub(crate) aggregate_tokens_per_second: Summary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SharedStepRecord {
    pub(crate) context_cells: u32,
    pub(crate) figures: Vec<SharedStepFigure>,
    /// MEA-2: whether the first sequence's greedy tokens were the same
    /// alone and in steps shared with three others.
    pub(crate) greedy_tokens_equal_alone_and_shared: bool,
}

struct SharedRun {
    first_sequence_tokens: Vec<i32>,
    aggregate_tokens_per_second: f64,
}

pub(crate) fn measure(model: &Model) -> Result<SharedStepRecord, CoverageError> {
    let step_error = |error: &dyn std::fmt::Display| site_error("shared steps", error);
    let context_cells = SHARED_CONTEXT_CELLS.min(model.max_ctx());
    let mut context = SharedStepContext::new(
        model,
        context_cells,
        NonZeroU32::new(SEQUENCES).expect("non-zero"),
    )
    .map_err(|error| step_error(&error))?;
    let mut prompts = Vec::with_capacity(PROMPTS.len());
    for prompt in PROMPTS {
        prompts.push(
            context
                .tokens_of_text(prompt)
                .map_err(|error| step_error(&error))?,
        );
    }

    let mut figures = Vec::with_capacity(CONCURRENCY_LEVELS.len());
    let mut tokens_alone = None;
    let mut tokens_shared = None;
    for sequences_in_a_step in CONCURRENCY_LEVELS {
        let mut rates = Vec::with_capacity(RUNS_PER_FIGURE);
        for _ in 0..RUNS_PER_FIGURE {
            let run = shared_run(&mut context, &prompts[..sequences_in_a_step])
                .map_err(|error| step_error(&error))?;
            rates.push(run.aggregate_tokens_per_second);
            if sequences_in_a_step == 1 {
                tokens_alone = Some(run.first_sequence_tokens);
            } else if sequences_in_a_step == SEQUENCES as usize {
                tokens_shared = Some(run.first_sequence_tokens);
            }
        }
        let aggregate_tokens_per_second =
            summary(&rates).ok_or_else(|| site_error("shared steps", "no run was timed"))?;
        figures.push(SharedStepFigure {
            sequences_in_a_step,
            aggregate_tokens_per_second,
        });
    }
    let (Some(tokens_alone), Some(tokens_shared)) = (tokens_alone, tokens_shared) else {
        return Err(site_error("shared steps", "a comparison run is missing"));
    };
    Ok(SharedStepRecord {
        context_cells: context.context_cells(),
        figures,
        greedy_tokens_equal_alone_and_shared: tokens_alone == tokens_shared,
    })
}

fn likeliest_token(logits: &[f32]) -> i32 {
    let mut likeliest_index = 0usize;
    let mut highest_logit = f32::NEG_INFINITY;
    for (index, logit) in logits.iter().enumerate() {
        if *logit > highest_logit {
            highest_logit = *logit;
            likeliest_index = index;
        }
    }
    likeliest_index as i32
}

/// Reads one prompt per sequence in one step, then decodes greedily, every
/// sequence advancing by one token in each step.
fn shared_run(
    context: &mut SharedStepContext<'_>,
    prompts: &[Vec<i32>],
) -> Result<SharedRun, anet_explain::errors::SharedStepError> {
    for sequence in 0..context.sequence_count() {
        context.remove_from(sequence, 0)?;
    }
    let prompt_entries: Vec<StepEntry<'_>> = prompts
        .iter()
        .zip(0u32..)
        .map(|(tokens, sequence)| StepEntry {
            sequence,
            first_position: 0,
            tokens,
            logits: LogitsWanted::AfterLastToken,
        })
        .collect();
    let mut rows = context.run_step(&prompt_entries)?;
    let mut positions: Vec<u32> = prompts.iter().map(|tokens| tokens.len() as u32).collect();
    let mut first_sequence_tokens = Vec::with_capacity(DECODED_TOKENS_PER_SEQUENCE);

    let decode_started_at = Instant::now();
    for _ in 0..DECODED_TOKENS_PER_SEQUENCE {
        let next_tokens: Vec<[i32; 1]> = rows
            .iter()
            .flatten()
            .map(|row| [likeliest_token(context.logits(*row))])
            .collect();
        if let Some(first) = next_tokens.first() {
            first_sequence_tokens.push(first[0]);
        }
        let entries: Vec<StepEntry<'_>> = next_tokens
            .iter()
            .zip(0u32..)
            .map(|(token, sequence)| StepEntry {
                sequence,
                first_position: positions[sequence as usize],
                tokens: token,
                logits: LogitsWanted::AfterLastToken,
            })
            .collect();
        rows = context.run_step(&entries)?;
        for position in &mut positions {
            *position += 1;
        }
    }
    let decode_seconds = decode_started_at.elapsed().as_secs_f64();
    let decoded_tokens = (prompts.len() * DECODED_TOKENS_PER_SEQUENCE) as f64;
    Ok(SharedRun {
        first_sequence_tokens,
        aggregate_tokens_per_second: decoded_tokens / decode_seconds,
    })
}
