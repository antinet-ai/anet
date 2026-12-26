//! Answers with and without drafts whose scores are equal to the last bit
//! (specs/0174, DRM-62), in the two ways of computing that leave rounding no
//! room: one token at a time, and whole steps that every row goes through by
//! the same kernels.

use super::*;

/// Below 512 cells the CPU's attention does not divide the cells of a step
/// of one token among its threads, which rounds otherwise than a wider step
/// does. Cells are used in groups of 256.
const UNDIVIDED_CELLS: usize = 256;
const SHORT_ANSWER_TOKENS: u32 = 128;
/// A prompt of this many bytes and its short answer fit in those cells.
const SHORT_PROMPT_BYTES: usize = 250;
/// Every third prompt, a text to continue among them.
const PROMPTS_APART: usize = 3;
/// Packed weights go through another kernel from the fourth row of a step.
const DRAFTS_BESIDE_PACKED_WEIGHTS: u32 = 2;
const DRAFTS_BESIDE_PLAIN_WEIGHTS: u32 = 8;

#[derive(Debug, Clone, Copy)]
pub(super) enum Computing {
    /// Drafts included, however wide the engine's steps are.
    OneTokenAtATime,
    /// Steps as the engine takes them, with at most this many drafts.
    WholeSteps(u32),
}

/// Writes every answer without drafts and with them, and returns what the
/// drafter took part in.
pub(super) fn assert_equal_to_the_last_bit(
    model: &Arc<Model>,
    prompts: &[Prompt],
    computing: Computing,
) -> DraftedTokens {
    let (mut pair, tokens) = match computing {
        Computing::OneTokenAtATime => {
            let mut pair = Pair::new(model, settings(1).max_draft_tokens);
            pair.drafted.thread.context.compute_one_token_at_a_time();
            pair.undrafted.thread.context.compute_one_token_at_a_time();
            (pair, ANSWER_TOKENS)
        }
        Computing::WholeSteps(longest_draft) => {
            (Pair::new(model, longest_draft), SHORT_ANSWER_TOKENS)
        }
    };
    let mut drafts = DraftedTokens::default();
    let mut widest = 0;
    for is_sampled in [false, true] {
        for (index, prompt) in prompts.iter().enumerate() {
            let choosing = choosing_for(index, is_sampled);
            let [plain, beside] = pair.write(prompt, tokens, choosing);
            if let Computing::WholeSteps(longest_draft) = computing {
                let cells = plain.prompt.len() + plain.chosen.len() + longest_draft as usize;
                assert!(cells <= UNDIVIDED_CELLS, "prompt {index} is too long");
            }
            assert_eq!(plain.scores.len(), beside.scores.len());
            let rows = plain.scores.iter().zip(&beside.scores);
            let equal = rows.take_while(|(one, other)| one == other).count();
            let widest_here = beside.widths().into_iter().max().unwrap_or(0);
            println!(
                "{computing:?}, prompt {index}, sampled: {is_sampled}: {equal} of {} rows of \
                 scores are equal, steps of up to {widest_here}, {} drafts refused, the \
                 drafter's {:?}",
                plain.scores.len(),
                beside.refused_drafts(),
                beside.drafts_of_the_drafter(),
            );
            assert_eq!(equal, plain.scores.len(), "a draft changed the scores");
            widest = widest.max(widest_here);
            drafts.add(beside.drafts_of_the_drafter());
        }
    }
    if let Computing::WholeSteps(longest_draft) = computing {
        assert_eq!(widest, 1 + longest_draft as usize, "no step was that wide");
    }
    drafts
}

fn every_third(prompts: impl Iterator<Item = Prompt>) -> Vec<Prompt> {
    prompts.step_by(PROMPTS_APART).collect()
}

fn is_short(prompt: &Prompt) -> bool {
    let (Prompt::Question(text) | Prompt::TextToContinue(text)) = prompt;
    text.len() <= SHORT_PROMPT_BYTES
}

#[test]
fn a_real_answer_is_the_undrafted_one_to_the_last_bit_one_token_at_a_time() {
    let Some(model) = named_pair(ComputeDevice::Cpu { repack: true }) else {
        return;
    };
    let prompts = every_third(prompts().into_iter());
    let drafts = assert_equal_to_the_last_bit(&model, &prompts, Computing::OneTokenAtATime);
    assert_the_drafter_took_part(drafts);
}

/// What a step of one token at a time cannot show: a row, a position or a
/// mask that is wrong only where a step computes several tokens.
#[test]
fn a_real_answer_is_the_undrafted_one_to_the_last_bit_in_whole_steps() {
    let prompts = every_third(prompts().into_iter().filter(is_short));
    for (repack, longest_draft) in [
        (true, DRAFTS_BESIDE_PACKED_WEIGHTS),
        (false, DRAFTS_BESIDE_PLAIN_WEIGHTS),
    ] {
        let Some(model) = named_pair(ComputeDevice::Cpu { repack }) else {
            return;
        };
        println!("weights packed for the CPU: {repack}");
        let computing = Computing::WholeSteps(longest_draft);
        let drafts = assert_equal_to_the_last_bit(&model, &prompts, computing);
        assert_the_drafter_took_part(drafts);
    }
}
