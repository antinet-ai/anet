//! The equality test of specs/0174 (DRM-62): an answer written with drafts
//! is the answer written without them, but for ties that rounding decides.
//! It runs only where `ANET_TEST_DRAFTED_MODEL` names a model and
//! `ANET_TEST_MODEL_DRAFTER` a drafter for it, takes hours on a CPU, and
//! prints what it measured: `cargo test -p anet-explain --lib
//! draft_equality -- --nocapture`.

use std::cell::RefCell;
use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::Arc;

use anet_lm::sampling::LmSampler;
use anet_lm::token::data_array::LmTokenDataArray;
use anet_lm::token::LmToken;

use super::drafter_harness::*;
use crate::chat::CompletionRequest;
use crate::drafting_report::DraftedTokens;
use crate::engine_loop::{Command, EngineSettings, TextCommand};
use crate::engine_thread::text_requests::TextCompletionRequest;
use crate::errors::TokenSelectionError;
use crate::grammar_engine::TokenConstraint;
use crate::llm::Model;
use crate::sampler_config::SamplerPresets;
use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
use crate::small_models::{model_beside_ordinary_drafter, Agreement};
use crate::test_utils::{self, ModelBesideDrafter};
use crate::text_prompt::TextPrompt;
use crate::token_selection::{GrammarOrder, GrammarScope, ThinkingGate, TokenSelector};

#[path = "engine_draft_equality_choice.rs"]
mod choice;
#[path = "engine_draft_equality_drawn.rs"]
mod drawn;
#[path = "engine_draft_equality_writing.rs"]
mod writing;

use choice::{largest_difference, Choosing};
use writing::{drafts_of, settings_of, write, Step, Written};

const ANSWER_TOKENS: u32 = 256;
/// Room for the longest question and its answer.
const CONTEXT_CELLS: u32 = 1024;
const TEMPERATURE: f64 = 0.8;
/// Above this, two readings of one text by a small model with random
/// weights differ by more than rounding. A real model has no such limit: a
/// difference in the last digit after its first layer moves the scores of
/// Qwen3-0.6B by up to 1.4 (specs/0174, D-33).
const MOST_ROUNDING_OF_A_SMALL_MODEL: f32 = 0.1;

#[derive(serde::Deserialize)]
struct Prompts {
    questions: Vec<String>,
    texts_to_continue: Vec<String>,
}

enum Prompt {
    Question(String),
    TextToContinue(String),
}

fn prompts() -> Vec<Prompt> {
    let read: Prompts = serde_json::from_str(include_str!("engine_draft_equality_prompts.json"))
        .expect("the prompts are read");
    let questions = read.questions.into_iter().map(Prompt::Question);
    let texts = read.texts_to_continue.into_iter();
    questions.chain(texts.map(Prompt::TextToContinue)).collect()
}

fn named_pair() -> Option<ModelBesideDrafter> {
    let model = std::env::var_os("ANET_TEST_DRAFTED_MODEL")?;
    let drafter = std::env::var_os("ANET_TEST_MODEL_DRAFTER")?;
    Some(test_utils::load_model_beside_drafter(
        model.as_ref(),
        drafter.as_ref(),
        test_utils::test_thread_count(),
    ))
}

/// Reads the answer `chosen` back in steps of `widths`, repeated to its end,
/// and calls `look_at` with the scores each of its tokens was chosen from. Nothing is
/// drafted and nothing is cut.
fn read_back(
    context: &mut SharedStepContext<'_>,
    prompt: &[i32],
    chosen: &[LmToken],
    widths: &[usize],
    mut look_at: impl FnMut(usize, &[f32]),
) {
    context.remove_from(0, 0).expect("the sequence is emptied");
    let rows = context
        .run_step(&[StepEntry {
            sequence: 0,
            first_position: 0,
            tokens: prompt,
            logits: LogitsWanted::AfterLastToken,
        }])
        .expect("the prompt is read");
    look_at(0, context.logits(rows[0][0]));
    // Nothing was chosen from the scores after the last token.
    let mut left: Vec<i32> = chosen.iter().map(|token| token.0).collect();
    left.pop();
    let mut answered = 0;
    let mut widths = widths.iter().cycle();
    while answered < left.len() {
        let width = *widths.next().expect("the steps have a width");
        let end = left.len().min(answered + width);
        let rows = context
            .run_step(&[StepEntry {
                sequence: 0,
                first_position: (prompt.len() + answered) as u32,
                tokens: &left[answered..end],
                logits: LogitsWanted::AfterEveryToken,
            }])
            .expect("a part of the answer is read");
        for (offset, row) in rows[0].iter().enumerate() {
            look_at(answered + offset + 1, context.logits(*row));
        }
        answered = end;
    }
}

/// A token the drafted run would have chosen otherwise.
#[derive(Debug)]
struct Departure {
    prompt: usize,
    position: usize,
    undrafted: LmToken,
    drafted: LmToken,
    /// How far rounding had to move the scores, or for a sampled answer the
    /// cumulative probability, to turn one choice into the other.
    distance: f64,
}

#[derive(Default)]
struct Compared {
    /// The largest difference between two readings without a draft, in the
    /// scores and in the cumulative probability.
    control: f32,
    control_probability: f64,
    control_departures: usize,
    /// The largest difference between the undrafted answer's own scores and
    /// those of the control.
    undrafted: f32,
    drafted: f32,
    departures: Vec<Departure>,
    tokens: usize,
    refused_drafts: u64,
    from_the_drafter: DraftedTokens,
}

impl Compared {
    fn judge(&self, choosing: &str) {
        println!(
            "{choosing}: {} tokens, {} drafts refused, the drafter's {:?}; control: scores {:.5}, \
             probability {:.6}, {} departures; undrafted: scores {:.5}; drafted: scores {:.5}, \
             {} departures",
            self.tokens,
            self.refused_drafts,
            self.from_the_drafter,
            self.control,
            self.control_probability,
            self.control_departures,
            self.undrafted,
            self.drafted,
            self.departures.len(),
        );
        for departure in &self.departures {
            println!(
                "  prompt {}, token {}: {} became {}, {:.6} away",
                departure.prompt,
                departure.position,
                departure.undrafted,
                departure.drafted,
                departure.distance,
            );
        }
    }

    fn assert_equal(&self, is_sampled: bool) {
        assert!(self.refused_drafts > 0, "no draft was ever taken back");
        assert_eq!(self.undrafted, 0.0, "the undrafted answer is wrong");
        assert!(
            self.drafted <= 2.0 * self.control,
            "a cut left the text wrong"
        );
        let nearest = if is_sampled {
            self.control_probability
        } else {
            2.0 * f64::from(self.control)
        };
        for departure in &self.departures {
            assert!(departure.distance <= nearest, "no tie: {departure:?}");
        }
        // Two standard deviations of the difference between two counts.
        let [control, drafted] = [self.control_departures, self.departures.len()]
            .map(|count| f64::from(u32::try_from(count).expect("few departures")));
        assert!(
            drafted - control <= 2.0 * (drafted + control).sqrt(),
            "too many ties went apart"
        );
    }
}

/// The differences between two readings of one answer, by position.
#[derive(Default)]
struct Differences(Vec<f32>);

impl Differences {
    fn largest(&self) -> f32 {
        self.0.iter().copied().fold(0.0, f32::max)
    }
}

impl std::fmt::Display for Differences {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let largest = self.largest();
        let position = self.0.iter().position(|one| *one == largest);
        let mut sorted = self.0.clone();
        sorted.sort_by(f32::total_cmp);
        let median = sorted.get(sorted.len() / 2);
        write!(
            formatter,
            "{largest:.5} at {position:?}, median {median:.5?}"
        )
    }
}

/// Without this an answer that only copies from its text would pass.
fn assert_the_drafter_took_part(drafts: DraftedTokens) {
    let DraftedTokens { drafted, accepted } = drafts;
    assert!(accepted > 0, "no draft of the drafter was ever right");
    assert!(drafted > accepted, "none of its drafts was taken back");
}

/// An engine that drafts and one that does not, for the same model.
struct Pair<'model> {
    drafted: Stepped<'model>,
    undrafted: Stepped<'model>,
}

impl<'model> Pair<'model> {
    fn new(model: &'model Arc<Model>) -> Self {
        let drafted = Stepped::with_settings(model, &settings_of(settings(1).max_draft_tokens));
        assert!(drafted.thread.context.has_drafter());
        // After the drafted one: the drafter goes with the first context.
        let undrafted = Stepped::with_settings(model, &settings_of(0));
        Self { drafted, undrafted }
    }

    /// The answer without drafts, and the same tokens written with them.
    fn write(&mut self, prompt: &Prompt, tokens: u32, choosing: Choosing) -> [Written; 2] {
        let plain = write(&mut self.undrafted, prompt, tokens, choosing, None);
        let beside = write(
            &mut self.drafted,
            prompt,
            tokens,
            choosing,
            Some(&plain.chosen),
        );
        assert_eq!(beside.prompt, plain.prompt);
        assert_eq!(beside.chosen, plain.chosen);
        assert_eq!(plain.refused_drafts(), 0);
        let has_drafter = self.drafted.thread.context.has_drafter();
        assert!(has_drafter, "the drafter was freed");
        assert!(!beside.drafter_failed, "the drafter failed");
        [plain, beside]
    }
}

fn choosing_for(index: usize, is_sampled: bool) -> Choosing {
    if is_sampled {
        Choosing::Drawn {
            temperature: TEMPERATURE,
            seed: index as u64,
        }
    } else {
        Choosing::MostLikely
    }
}

fn compare(model: &Arc<Model>, prompts: &[Prompt], is_sampled: bool) -> Compared {
    let mut pair = Pair::new(model);
    let mut control = SharedStepContext::new(model, CONTEXT_CELLS, NonZeroU32::MIN)
        .expect("the context of the control");
    let mut compared = Compared::default();
    for (index, prompt) in prompts.iter().enumerate() {
        let choosing = choosing_for(index, is_sampled);
        let [plain, mut beside] = pair.write(prompt, ANSWER_TOKENS, choosing);
        let mut of_the_drafted = Differences::default();
        for (position, (one, other)) in plain.scores.iter().zip(&beside.scores).enumerate() {
            of_the_drafted.0.push(largest_difference(one, other));
            let [undrafted, drafted] = [one, other].map(|row| choosing.choose(row, position));
            if undrafted != drafted {
                compared.departures.push(Departure {
                    prompt: index,
                    position,
                    distance: choosing.distance(one, position, undrafted, drafted),
                    undrafted,
                    drafted,
                });
            }
        }
        let widths = beside.widths();
        beside.scores.clear();

        let mut one_by_one = Vec::with_capacity(plain.chosen.len());
        read_back(
            &mut control,
            &plain.prompt,
            &plain.chosen,
            &[1],
            |position, row| {
                let difference = largest_difference(&plain.scores[position], row);
                compared.undrafted = compared.undrafted.max(difference);
                one_by_one.push(row.to_vec());
            },
        );
        let mut of_the_control = Differences::default();
        read_back(
            &mut control,
            &plain.prompt,
            &plain.chosen,
            &widths,
            |position, row| {
                let alone = &one_by_one[position];
                of_the_control.0.push(largest_difference(alone, row));
                compared.control_probability = compared
                    .control_probability
                    .max(choosing.probability_difference(alone, row));
                let differs = choosing.choose(alone, position) != choosing.choose(row, position);
                compared.control_departures += usize::from(differs);
            },
        );
        println!(
            "prompt {index}: {} tokens in {} steps, {} drafts refused, the drafter's {:?}; \
             control {of_the_control}; drafted {of_the_drafted}",
            plain.chosen.len(),
            beside.steps.len(),
            beside.refused_drafts(),
            beside.drafts_of_the_drafter(),
        );
        compared.control = compared.control.max(of_the_control.largest());
        compared.drafted = compared.drafted.max(of_the_drafted.largest());
        compared.tokens += plain.chosen.len();
        compared.refused_drafts += beside.refused_drafts();
        compared
            .from_the_drafter
            .add(beside.drafts_of_the_drafter());
    }
    compared
}

/// The runtime computes one token at a time here, drafts included, so no
/// score depends on how many tokens a step reads, and a cut that leaves the
/// least trace shows in the last bit.
fn assert_equal_to_the_last_bit(
    model: &Arc<Model>,
    prompts: &[Prompt],
    tokens: u32,
) -> DraftedTokens {
    let mut pair = Pair::new(model);
    pair.drafted.thread.context.compute_one_token_at_a_time();
    pair.undrafted.thread.context.compute_one_token_at_a_time();
    let mut drafts = DraftedTokens::default();
    for is_sampled in [false, true] {
        for (index, prompt) in prompts.iter().enumerate() {
            let choosing = choosing_for(index, is_sampled);
            let [plain, beside] = pair.write(prompt, tokens, choosing);
            assert_eq!(plain.scores.len(), beside.scores.len());
            let rows = plain.scores.iter().zip(&beside.scores);
            let equal = rows.clone().take_while(|(one, other)| one == other).count();
            println!(
                "one token at a time, prompt {index}, sampled: {is_sampled}: {equal} of {} rows \
                 of scores are equal, {} drafts refused, the drafter's {:?}",
                plain.scores.len(),
                beside.refused_drafts(),
                beside.drafts_of_the_drafter(),
            );
            assert_eq!(equal, plain.scores.len(), "a draft changed the scores");
            drafts.add(beside.drafts_of_the_drafter());
        }
    }
    drafts
}

/// The comparison itself, on a pair small enough for every run.
#[test]
fn an_answer_beside_a_small_drafter_equals_the_undrafted_one() {
    let prompts = [
        Prompt::Question("a question".to_string()),
        Prompt::TextToContinue("a text".to_string()),
    ];
    let mut drafts = DraftedTokens::default();
    let mut exact = DraftedTokens::default();
    for agreement in [Agreement::Always, Agreement::Seldom] {
        let model = model_beside_ordinary_drafter(agreement);
        for is_sampled in [false, true] {
            let compared = compare(&model, &prompts, is_sampled);
            compared.judge(&format!("{agreement:?}, sampled: {is_sampled}"));
            compared.assert_equal(is_sampled);
            assert!(
                compared.control <= MOST_ROUNDING_OF_A_SMALL_MODEL,
                "more than rounding differs"
            );
            drafts.add(compared.from_the_drafter);
        }
        exact.add(assert_equal_to_the_last_bit(
            &model,
            &prompts,
            ANSWER_TOKENS,
        ));
    }
    assert_the_drafter_took_part(drafts);
    assert_the_drafter_took_part(exact);
}

#[test]
fn an_answer_beside_a_real_drafter_equals_the_undrafted_one() {
    let Some(model) = named_pair() else {
        return;
    };
    let prompts = prompts();
    let compared = [("most likely", false), ("drawn", true)].map(|(name, is_sampled)| {
        let compared = compare(&model, &prompts, is_sampled);
        compared.judge(name);
        (compared, is_sampled)
    });
    for (compared, is_sampled) in &compared {
        compared.assert_equal(*is_sampled);
        assert_the_drafter_took_part(compared.from_the_drafter);
    }
}

#[test]
fn an_answer_beside_a_real_drafter_is_the_undrafted_one_to_the_last_bit() {
    let Some(model) = named_pair() else {
        return;
    };
    let drafts = assert_equal_to_the_last_bit(&model, &prompts(), ANSWER_TOKENS);
    assert_the_drafter_took_part(drafts);
}

/// DRM-5: the runtime ends the process where some drafters read past the
/// length they were trained on, so the drafter's file is made to name a
/// length the answer passes.
#[test]
fn an_answer_goes_on_past_the_length_a_real_drafter_was_trained_on() {
    const TRAINED: u32 = 256;
    const TOKENS: u32 = 400;
    let named = ["ANET_TEST_DRAFTED_MODEL", "ANET_TEST_MODEL_DRAFTER"].map(std::env::var_os);
    let [Some(model), Some(drafter)] = named else {
        return;
    };
    let drafter = std::path::PathBuf::from(drafter);
    let folder = anet_test_support::private_temp_dir_in(
        drafter.parent().expect("the drafter lies in a folder"),
    );
    let shortened = folder.path().join("draft.gguf");
    std::fs::copy(&drafter, &shortened).expect("the drafter is copied");
    choice::name_another_trained_length(&shortened, TRAINED);
    let threads = test_utils::test_thread_count();
    let model = test_utils::load_model_beside_drafter(model.as_ref(), &shortened, threads);

    let question = Prompt::Question(
        "Count from one to two hundred in words, one number on each line.".to_string(),
    );
    let mut engine = Stepped::with_settings(&model, &settings_of(settings(1).max_draft_tokens));
    let written = write(&mut engine, &question, TOKENS, Choosing::MostLikely, None);
    let length = written.prompt.len() + written.chosen.len();
    println!(
        "{length} tokens, the drafter trained on {TRAINED}; {} steps",
        written.steps.len()
    );
    assert!(length > TRAINED as usize + 64, "the answer was too short");
    let (within, past): (Vec<&Step>, Vec<&Step>) = written
        .steps
        .iter()
        .partition(|step| step.text_length < TRAINED as usize);
    let [within, past] = [within, past].map(drafts_of);
    println!("the drafter's drafts within that length: {within:?}, past it: {past:?}");
    assert!(within.accepted > 0, "it never drafted");
    assert_eq!(past, DraftedTokens::default(), "it drafted too far");
    assert!(engine.thread.context.has_drafter(), "it was freed");
}
