//! The equality test of specs/0174 (DRM-28): an answer written with drafts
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

use choice::{largest_difference, Choosing};

const ANSWER_TOKENS: u32 = 256;
/// Room for the longest question and its answer.
const CONTEXT_CELLS: u32 = 1024;
const TEMPERATURE: f64 = 0.8;
/// Above this, two readings of one text without any draft differ by more
/// than rounding.
const MOST_ROUNDING: f32 = 0.1;
const DEPARTURES_BEYOND_THE_CONTROL: usize = 2;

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

/// What an answer was chosen from, one row of scores for each of its
/// tokens, the token that ended it included.
struct Recording {
    choosing: Choosing,
    /// The answer to follow, whatever is chosen from the scores.
    followed: Option<Vec<LmToken>>,
    chosen: Vec<LmToken>,
    scores: Vec<Vec<f32>>,
}

/// Puts the test's own choice, or the followed answer's token, in the place
/// of the engine's, and keeps the scores the engine had.
struct Recorder(Rc<RefCell<Recording>>);

impl TokenConstraint for Recorder {
    fn accepts(&mut self, token: LmToken) -> Result<bool, TokenSelectionError> {
        Ok(self.accepted_run(&[token])? == 1)
    }

    fn accepted_run(&mut self, tokens: &[LmToken]) -> Result<usize, TokenSelectionError> {
        // The engine reads a draft to its end and cuts what was refused, so
        // every draft stands here.
        Ok(tokens.len())
    }

    fn mask(&mut self, candidates: &mut LmTokenDataArray) -> Result<(), TokenSelectionError> {
        let mut recording = self.0.borrow_mut();
        let position = recording.chosen.len();
        let scores: Vec<f32> = candidates.data.iter().map(|one| one.logit()).collect();
        let token = match &recording.followed {
            Some(followed) => followed[position],
            None => recording.choosing.choose(&scores, position),
        };
        recording.scores.push(scores);
        for candidate in &mut candidates.data {
            if candidate.id() != token {
                candidate.set_logit(f32::NEG_INFINITY);
            }
        }
        Ok(())
    }

    fn advance(&mut self, token: LmToken) -> Result<(), TokenSelectionError> {
        self.0.borrow_mut().chosen.push(token);
        Ok(())
    }
}

struct Written {
    /// The tokens of the prompt.
    prompt: Vec<i32>,
    chosen: Vec<LmToken>,
    scores: Vec<Vec<f32>>,
    /// How many tokens each step read for the answer, drafts included.
    widths: Vec<usize>,
    refused_drafts: u64,
}

fn settings_of(max_draft_tokens: u32) -> EngineSettings {
    EngineSettings {
        context_cells: CONTEXT_CELLS,
        max_draft_tokens,
        ..settings(1)
    }
}

fn submit(engine: &mut Stepped<'_>, prompt: &Prompt, tokens: u32) -> Output {
    let text = match prompt {
        Prompt::Question(question) => {
            let request = CompletionRequest {
                max_response_tokens: NonZeroU32::new(tokens),
                ..request(question)
            };
            return engine.submit_request(FIRST, request);
        }
        Prompt::TextToContinue(text) => text.clone(),
    };
    let (started_tx, _started) = tokio::sync::oneshot::channel();
    let (output_tx, output) = tokio::sync::mpsc::unbounded_channel();
    engine
        .thread
        .handle(Command::CompleteText(Box::new(TextCommand {
            id: FIRST,
            request: TextCompletionRequest {
                owner: OWNER.to_string(),
                prompt: TextPrompt::Raw { text },
                sampler_config: SamplerPresets::greedy(),
                max_response_tokens: tokens,
                fresh_context: true,
            },
            started_tx,
            output_tx,
        })));
    output
}

fn write(
    engine: &mut Stepped<'_>,
    prompt: &Prompt,
    tokens: u32,
    choosing: Choosing,
    followed: Option<&[LmToken]>,
) -> Written {
    let recording = Rc::new(RefCell::new(Recording {
        choosing,
        followed: followed.map(<[LmToken]>::to_vec),
        chosen: Vec::new(),
        scores: Vec::new(),
    }));
    let mut output = submit(engine, prompt, tokens);
    let active = engine.thread.active.get_mut(&FIRST).expect("it runs");
    active.token_selector = TokenSelector::constrained(
        LmSampler::greedy(),
        Box::new(Recorder(Rc::clone(&recording))),
        GrammarScope::WholeAnswer,
        GrammarOrder::MaskFirst,
        ThinkingGate::Closed,
        None,
    );
    let prompt = active.tokens_so_far().to_vec();
    let before = engine.thread.stats;
    let mut last = before;
    let mut widths = Vec::new();
    while engine.thread.step() {
        let stats = engine.thread.stats;
        if stats.decode_turns > last.decode_turns {
            let drafted = stats.drafted_tokens - last.drafted_tokens;
            widths.push(1 + usize::try_from(drafted).expect("a draft"));
        }
        last = stats;
    }
    whole_answer(&mut output).expect("the request was answered");
    let drafted = last.drafted_tokens - before.drafted_tokens;
    let accepted = last.accepted_draft_tokens - before.accepted_draft_tokens;
    let recording = recording.replace(Recording {
        choosing,
        followed: None,
        chosen: Vec::new(),
        scores: Vec::new(),
    });
    Written {
        prompt,
        chosen: recording.chosen,
        scores: recording.scores,
        widths,
        refused_drafts: drafted - accepted,
    }
}

/// Reads an answer back in steps of `widths`, repeated to its end, and calls
/// `look_at` with the scores each of its tokens was chosen from. Nothing is
/// drafted and nothing is cut.
fn read_back(
    context: &mut SharedStepContext<'_>,
    written: &Written,
    widths: &[usize],
    mut look_at: impl FnMut(usize, &[f32]),
) {
    context.remove_from(0, 0).expect("the sequence is emptied");
    let rows = context
        .run_step(&[StepEntry {
            sequence: 0,
            first_position: 0,
            tokens: &written.prompt,
            logits: LogitsWanted::AfterLastToken,
        }])
        .expect("the prompt is read");
    look_at(0, context.logits(rows[0][0]));
    // Nothing was chosen from the scores after the last token.
    let mut left: Vec<i32> = written.chosen.iter().map(|token| token.0).collect();
    left.pop();
    let mut answered = 0;
    let mut widths = widths.iter().cycle();
    while answered < left.len() {
        let width = *widths.next().expect("the steps have a width");
        let end = left.len().min(answered + width);
        let rows = context
            .run_step(&[StepEntry {
                sequence: 0,
                first_position: (written.prompt.len() + answered) as u32,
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
    drafted: f32,
    departures: Vec<Departure>,
    tokens: usize,
    refused_drafts: u64,
}

impl Compared {
    fn judge(&self, choosing: &str) {
        println!(
            "{choosing}: {} tokens, {} drafts refused; control: scores {:.5}, probability {:.6}, \
             {} departures; drafted: scores {:.5}, {} departures",
            self.tokens,
            self.refused_drafts,
            self.control,
            self.control_probability,
            self.control_departures,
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
        assert!(self.control <= MOST_ROUNDING, "more than rounding differs");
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
        let most = self.control_departures + DEPARTURES_BEYOND_THE_CONTROL;
        assert!(self.departures.len() <= most, "too many ties went apart");
    }
}

fn compare(model: &Arc<Model>, prompts: &[Prompt], is_sampled: bool) -> Compared {
    let mut drafted = Stepped::with_settings(model, &settings_of(settings(1).max_draft_tokens));
    assert!(drafted.thread.context.has_drafter());
    // After the drafted one: the drafter goes with the first context.
    let mut undrafted = Stepped::with_settings(model, &settings_of(0));
    let mut control = SharedStepContext::new(model, CONTEXT_CELLS, NonZeroU32::MIN)
        .expect("the context of the control");
    let mut compared = Compared::default();
    for (index, prompt) in prompts.iter().enumerate() {
        let choosing = if is_sampled {
            Choosing::Drawn {
                temperature: TEMPERATURE,
                seed: index as u64,
            }
        } else {
            Choosing::MostLikely
        };
        let plain = write(&mut undrafted, prompt, ANSWER_TOKENS, choosing, None);
        let beside = write(
            &mut drafted,
            prompt,
            ANSWER_TOKENS,
            choosing,
            Some(&plain.chosen),
        );
        assert_eq!(beside.prompt, plain.prompt);
        assert_eq!(beside.chosen, plain.chosen);
        let mut largest_here = 0.0f32;
        for (position, (one, other)) in plain.scores.iter().zip(&beside.scores).enumerate() {
            largest_here = largest_here.max(largest_difference(one, other));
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
        drop(beside.scores);

        let mut one_by_one = Vec::with_capacity(plain.chosen.len());
        read_back(&mut control, &plain, &[1], |_, row| {
            one_by_one.push(row.to_vec());
        });
        let mut control_here = 0.0f32;
        read_back(&mut control, &plain, &beside.widths, |position, row| {
            let alone = &one_by_one[position];
            control_here = control_here.max(largest_difference(alone, row));
            compared.control_probability = compared
                .control_probability
                .max(choosing.probability_difference(alone, row));
            let differs = choosing.choose(alone, position) != choosing.choose(row, position);
            compared.control_departures += usize::from(differs);
        });
        println!(
            "prompt {index}: {} tokens in {} steps, {} drafts refused; \
             control {control_here:.5}, drafted {largest_here:.5}",
            plain.chosen.len(),
            beside.widths.len(),
            beside.refused_drafts,
        );
        compared.control = compared.control.max(control_here);
        compared.drafted = compared.drafted.max(largest_here);
        compared.tokens += plain.chosen.len();
        compared.refused_drafts += beside.refused_drafts;
    }
    compared
}

/// The comparison itself, on a pair small enough for every run.
#[test]
fn an_answer_beside_a_small_drafter_equals_the_undrafted_one() {
    let model = model_beside_ordinary_drafter(Agreement::Seldom);
    let prompts = [
        Prompt::Question("a question".to_string()),
        Prompt::TextToContinue("a text".to_string()),
    ];
    for is_sampled in [false, true] {
        compare(&model, &prompts, is_sampled).assert_equal(is_sampled);
    }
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
    }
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
        written.widths.len()
    );
    assert!(length > TRAINED as usize + 64, "the answer was too short");
    assert!(engine.thread.stats.accepted_draft_tokens > 0);
    let last_steps = &written.widths[written.widths.len() - 32..];
    assert!(last_steps.iter().all(|width| *width == 1), "{last_steps:?}");
}
