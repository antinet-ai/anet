//! What drafts may change of an answer on a real model (specs/0192, FAM-9;
//! specs/0174, DRM-62): nothing but what rounding decides. On Apple's
//! processors a recurrent model's scores depend on how many tokens a step
//! reads, also with the plain kernels and without any draft, and a step
//! that verifies drafts reads several. So two answers can part where two
//! words are nearly as likely, and each comparison has a reading beside it
//! in steps as long, without any draft, cut or kept state.

use std::io::Write;

use super::*;
use crate::llm::{ComputeDevice, Model};

/// What a context that keeps states reads last of a prompt in one piece.
const KEPT_PIECE: usize = ROLLBACK_TOKENS as usize + 1;
const ANSWER_TOKENS: u32 = 96;
const WRONG_DRAFTS: usize = 5;
const CONTEXT_CELLS: u32 = 1024;
/// How far drafts that were taken back may move the scores beyond what steps
/// of their length do.
const MOST_BEYOND_ROUNDING: f32 = 1.5;
const COPIED: &str = "Repeat this sentence exactly, twice, and write nothing else: Pump P-12 on line 3 was inspected on Tuesday and found in good order; valve V-7 beside it was replaced.";

/// A model whose state is kept to be taken back, and one whose tokens are
/// cut out.
const MODELS: [&str; 2] = ["ANET_TEST_RECURRENT_MODEL", "TEST_MODEL"];

/// Written past the test's own output, so that the figures of a machine
/// nobody can sit at stand in its log.
fn report(line: &str) {
    writeln!(std::io::stderr(), "DRAFTS {line}").expect("the log is written");
}

/// The models that are named, on the plain kernels. The rearranged ones
/// round a step of four tokens or more otherwise than a shorter one.
fn models_on_plain_kernels() -> impl Iterator<Item = (&'static str, Arc<Model>)> {
    MODELS.into_iter().filter_map(|variable| {
        let path = std::env::var_os(variable)?;
        let device = ComputeDevice::Cpu { repack: false };
        let model = test_utils::load_model_on(device, std::path::Path::new(&path), variable);
        Some((variable, model))
    })
}

fn engine_drafting(model: &Arc<Model>, max_draft_tokens: u32) -> ModelEngine {
    let settings = EngineSettings {
        max_draft_tokens,
        ..settings(4096, 1)
    };
    ModelEngine::start(Arc::clone(model), settings).expect("the engine starts")
}

/// The tokens of a question and how an answer to it goes on.
struct Text {
    prompt: Vec<i32>,
    answer: Vec<i32>,
}

/// How a text is read.
struct Reading<'text> {
    kept_states: u32,
    /// The pieces the prompt is read in; the answer follows in steps of
    /// `step` tokens.
    prompt_pieces: &'text [usize],
    step: usize,
    /// Read after each step and taken back.
    wrong_drafts: &'text [i32],
}

/// The scores each token of the answer is chosen from, and those after it.
fn scores_of(model: &Model, text: &Text, reading: &Reading<'_>) -> Vec<Vec<f32>> {
    let mut context = SharedStepContext::with_rollback(
        model,
        CONTEXT_CELLS,
        NonZeroU32::MIN,
        reading.kept_states,
    )
    .expect("the context is made");
    let mut position = 0;
    let mut step = |tokens: &[i32], kept: usize| -> Vec<Vec<f32>> {
        let rows = context
            .run_step(&[StepEntry {
                sequence: 0,
                first_position: position,
                tokens,
                logits: LogitsWanted::AfterEveryToken,
            }])
            .expect("a step is read");
        let scores = rows[0][..kept].iter();
        let scores = scores.map(|row| context.logits(*row).to_vec()).collect();
        position += kept as u32;
        if kept < tokens.len() {
            context
                .remove_from(0, position)
                .expect("the drafts are taken back");
        }
        scores
    };
    let mut read = 0;
    let mut scores = Vec::new();
    for piece in reading.prompt_pieces {
        scores = step(&text.prompt[read..read + piece], *piece);
        read += piece;
    }
    assert_eq!(read, text.prompt.len());
    let mut scores = vec![scores.pop().expect("a prompt")];
    for kept in text.answer.chunks(reading.step) {
        let tokens = [kept, reading.wrong_drafts].concat();
        scores.extend(step(&tokens, kept.len()));
    }
    scores
}

/// For each token of the answer the largest difference between its scores.
fn apart(one: &[Vec<f32>], other: &[Vec<f32>]) -> Vec<f32> {
    assert_eq!(one.len(), other.len());
    let rows = one.iter().zip(other);
    rows.map(|(one, other)| {
        let scores = one.iter().zip(other);
        scores
            .map(|(one, other)| (one - other).abs())
            .fold(0.0, f32::max)
    })
    .collect()
}

fn percentile(differences: &[f32], share: f64) -> f32 {
    let mut sorted = differences.to_vec();
    sorted.sort_by(f32::total_cmp);
    sorted[((sorted.len() - 1) as f64 * share).round() as usize]
}

/// A text read four ways. Nothing but the last has a draft or a state that
/// was kept.
struct Readings {
    /// The prompt whole and the answer word by word: the undrafted engine.
    whole: Vec<Vec<f32>>,
    /// The prompt in the pieces of a context that keeps states.
    in_pieces: Vec<Vec<f32>>,
    /// The same, and the answer in steps as long as with the drafts.
    in_steps: Vec<Vec<f32>>,
    /// Wrong drafts read after every token of the answer and taken back.
    with_drafts: Vec<Vec<f32>>,
}

impl Readings {
    fn of(model: &Model, text: &Text) -> Self {
        let tokens = text.prompt.len();
        assert!(tokens > KEPT_PIECE, "the prompt is long enough to divide");
        let pieces = [tokens - KEPT_PIECE, KEPT_PIECE];
        let wrong_drafts = tokens_of(model, " zebra violin eleven harbour purple seven");
        let undrafted = Reading {
            kept_states: 0,
            prompt_pieces: &[tokens],
            step: 1,
            wrong_drafts: &[],
        };
        let in_pieces = Reading {
            prompt_pieces: &pieces,
            ..undrafted
        };
        let in_steps = Reading {
            step: 1 + WRONG_DRAFTS,
            ..in_pieces
        };
        let with_drafts = Reading {
            kept_states: ROLLBACK_TOKENS,
            wrong_drafts: &wrong_drafts[..WRONG_DRAFTS],
            prompt_pieces: if model.shape().cuts_tokens() {
                &pieces
            } else {
                // Divided by the runtime.
                undrafted.prompt_pieces
            },
            ..undrafted
        };
        Self {
            whole: scores_of(model, text, &undrafted),
            in_pieces: scores_of(model, text, &in_pieces),
            in_steps: scores_of(model, text, &in_steps),
            with_drafts: scores_of(model, text, &with_drafts),
        }
    }

    /// How far the pieces a text is read in alone move a score.
    fn rounding(&self) -> f32 {
        let pieces = apart(&self.whole, &self.in_pieces);
        let steps = apart(&self.in_pieces, &self.in_steps);
        percentile(&[pieces, steps].concat(), 1.0)
    }
}

/// The state after drafts were taken back is the one without them: it moves
/// the scores no further than steps as long do without any draft, and not at
/// all where those do not. A last digit can move a single score of a real
/// model far (specs/0174, D-33), so the differences of all places are
/// compared and not the largest.
#[test]
fn drafts_taken_back_leave_the_scores_as_they_were() {
    for (name, model) in models_on_plain_kernels() {
        let engine = engine_drafting(&model, 0);
        let (mut pieces, mut steps, mut drafts) = (Vec::new(), Vec::new(), Vec::new());
        for question in std::iter::once(COPIED).chain(DRAFTER_PROMPTS) {
            let answer = answered(&engine, request(question, ANSWER_TOKENS), OWNER).text;
            let text = Text {
                prompt: prompt_of(&engine, question),
                answer: tokens_of(&model, &answer),
            };
            let readings = Readings::of(&model, &text);
            pieces.extend(apart(&readings.whole, &readings.in_pieces));
            steps.extend(apart(&readings.in_pieces, &readings.in_steps));
            drafts.extend(apart(&readings.in_pieces, &readings.with_drafts));
        }
        for share in [0.5, 0.9, 1.0] {
            report(&format!(
                "{name}, {} tokens, percentile {share}: the prompt in pieces moves a score by {:e}, longer steps by {:e}, drafts taken back by {:e}",
                drafts.len(),
                percentile(&pieces, share),
                percentile(&steps, share),
                percentile(&drafts, share),
            ));
        }
        for share in [0.5, 0.9] {
            let [drafts, steps] = [&drafts, &steps].map(|one| percentile(one, share));
            assert!(
                drafts <= MOST_BEYOND_ROUNDING * steps,
                "{name}: {drafts} against {steps} at {share}"
            );
        }
    }
}

fn prompt_of(engine: &ModelEngine, question: &str) -> Vec<i32> {
    engine
        .tokens(request(question, ANSWER_TOKENS))
        .blocking_recv()
        .expect("the engine is up")
        .expect("the question is rendered")
        .into_iter()
        .map(|token| token.expect("a question without media"))
        .collect()
}

/// Where a drafted answer and an undrafted one part, rounding alone must be
/// able to turn the one word into the other.
#[test]
fn a_drafted_answer_parts_from_the_undrafted_one_only_at_a_tie() {
    for (name, model) in models_on_plain_kernels() {
        let undrafted = engine_drafting(&model, 0);
        let drafted = engine_drafting(&model, ROLLBACK_TOKENS);
        let mut equal = 0;
        for question in std::iter::once(COPIED).chain(DRAFTER_PROMPTS) {
            let without = answered(&undrafted, request(question, ANSWER_TOKENS), OWNER).text;
            let with = answered(&drafted, request(question, ANSWER_TOKENS), OWNER).text;
            if with == without {
                equal += 1;
                continue;
            }
            let [without, with] = [&without, &with].map(|text| tokens_of(&model, text));
            let parted = without
                .iter()
                .zip(&with)
                .position(|(one, other)| one != other)
                .unwrap_or_else(|| panic!("{name}: one answer ends early for {question:?}"));
            let text = Text {
                prompt: prompt_of(&undrafted, question),
                answer: without[..parted].to_vec(),
            };
            let readings = Readings::of(&model, &text);
            let lead = |scores: &[Vec<f32>]| {
                let last = scores.last().expect("scores");
                last[without[parted] as usize] - last[with[parted] as usize]
            };
            let rounding = readings.rounding();
            report(&format!(
                "{name}, {question:?}: the answers part at token {parted}; the undrafted one's word leads by {:e} with the prompt read whole, {:e} in pieces, {:e} in longer steps and {:e} after drafts; rounding moves a score by up to {rounding:e}",
                lead(&readings.whole),
                lead(&readings.in_pieces),
                lead(&readings.in_steps),
                lead(&readings.with_drafts),
            ));
            assert!(
                lead(&readings.whole).abs() <= 2.0 * rounding,
                "{name}: no tie at token {parted} for {question:?}"
            );
        }
        let stats = drafted.stats().blocking_recv().expect("the engine is up");
        report(&format!("{name}: {equal} answers equal; {stats:?}"));
        // Whether a draft is refused depends on the answer, and that on the
        // machine; the other test takes drafts back at every token.
        assert!(stats.accepted_draft_tokens > 0, "{stats:?}");
    }
}
