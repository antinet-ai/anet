//! What requests with a drafter beside them leave in the prefix store: a
//! completion longer than its share, which is cut in a sequence the drafter
//! follows (specs/0172, FIM-54), and an answer that was stopped or whose
//! caller left after drafts were judged (FIM-27 and FIM-28).

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use super::drafter_harness::*;
use super::*;
use crate::chat::{CompletionRequest, CompletionStart};
use crate::engine_loop::{Command, EngineSettings, TextCommand};
use crate::engine_thread::text_requests::TextCompletionRequest;
use crate::errors::RequestError;
use crate::llm::Model;
use crate::prefix_store::Start;
use crate::prompt_tokens::PositionKey;
use crate::sampler_config::SamplerConfig;
use crate::small_models::{
    model_an_ordinary_drafter_fits, model_beside_block_drafter, model_beside_ordinary_drafter,
    model_with_template, model_with_tokens, Agreement, SmallKind,
};
use crate::test_utils::ModelBesideDrafter;
use crate::text_prompt::TextPrompt;

const COMPLETING: RequestId = RequestId(10);
const LONG_ANSWER: u32 = 200;
/// What a quarter of the store holds.
const SHARE: u32 = 200;
/// Longer than the share.
const BEFORE_THE_CURSOR: usize = 300;
const TEMPLATE: &str = "{% for message in messages %}{{ message.content }}\n{% endfor %}";

struct BesideItsDrafter {
    name: &'static str,
    model: ModelBesideDrafter,
    /// The same model without a drafter.
    alone: Arc<Model>,
    /// Whether it drafts for as long as an answer lasts, since the model
    /// chooses what it drafts.
    keeps_drafting: bool,
}

fn models_beside_their_drafters() -> [BesideItsDrafter; 3] {
    [
        BesideItsDrafter {
            name: "a block drafter",
            model: model_beside_block_drafter(),
            alone: model_with_tokens(&[]),
            keeps_drafting: false,
        },
        BesideItsDrafter {
            name: "a drafter that agrees",
            model: model_beside_ordinary_drafter(Agreement::Always),
            alone: model_an_ordinary_drafter_fits(Agreement::Always),
            keeps_drafting: true,
        },
        BesideItsDrafter {
            name: "a drafter that seldom agrees",
            model: model_beside_ordinary_drafter(Agreement::Seldom),
            alone: model_an_ordinary_drafter_fits(Agreement::Seldom),
            keeps_drafting: false,
        },
    ]
}

struct Caller {
    started: tokio::sync::oneshot::Receiver<Result<CompletionStart, RequestError>>,
    output: Output,
}

impl Caller {
    fn start(&mut self) -> CompletionStart {
        let started = self.started.try_recv().expect("the prompt was read");
        started.expect("the request was taken")
    }
}

fn completion(prompt: &str, max_response_tokens: u32) -> TextCompletionRequest {
    TextCompletionRequest {
        owner: OWNER.to_string(),
        prompt: TextPrompt::Raw {
            text: prompt.to_string(),
        },
        sampler_config: SamplerConfig::greedy(),
        max_response_tokens,
        fresh_context: false,
    }
}

fn chat(user_message: &str, answer_tokens: u32) -> CompletionRequest {
    CompletionRequest {
        max_response_tokens: std::num::NonZeroU32::new(answer_tokens),
        fresh_context: false,
        ..request(user_message)
    }
}

fn submit_text(engine: &mut Stepped<'_>, id: RequestId, request: TextCompletionRequest) -> Caller {
    let (started_tx, started) = tokio::sync::oneshot::channel();
    let (output_tx, output) = tokio::sync::mpsc::unbounded_channel();
    engine
        .thread
        .handle(Command::CompleteText(Box::new(TextCommand {
            id,
            request,
            started_tx,
            output_tx,
        })));
    Caller { started, output }
}

/// The text up to the cursor stays the same while `typed` grows, as in an
/// editor.
fn prompt_after(typed: &str) -> String {
    let before: String = "dock.two.takes.freight."
        .chars()
        .cycle()
        .take(BEFORE_THE_CURSOR)
        .collect();
    format!("{before}{typed}")
}

fn settings_with_share(model: &Model, sequence_count: u32) -> EngineSettings {
    let mut context = SharedStepContext::new(model, CONTEXT_CELLS, std::num::NonZeroU32::MIN)
        .expect("a context is made");
    let tokens = context
        .tokens_of_text(&"a".repeat(SHARE as usize))
        .expect("the text is tokenized");
    context
        .run_step(&[StepEntry {
            sequence: 0,
            first_position: 0,
            tokens: &tokens[..SHARE as usize],
            logits: LogitsWanted::None,
        }])
        .expect("the tokens are read");
    EngineSettings {
        stored_prefixes: 16,
        prefix_store_bytes: 4 * context.sequence_state_bytes(0).expect("a size"),
        ..settings(sequence_count)
    }
}

/// What one completion after another starts from and answers, each longer
/// than its share, and the tokens the drafter drafted for each.
fn completions_one_after_another(engine: &mut Stepped<'_>) -> (Vec<(u32, String)>, Vec<u64>) {
    ["", "t", "ty", "typed"]
        .into_iter()
        .map(|typed| {
            let drafted_before = engine.thread.stats.from_the_drafter.drafted;
            let request = completion(&prompt_after(typed), LONG_ANSWER);
            let mut asked = submit_text(engine, COMPLETING, request);
            while engine.thread.step() {
                let is_running = engine.thread.active.contains_key(&COMPLETING);
                assert!(!is_running || !engine.thread.context.drafter_failed_for(0));
            }
            let answer = whole_answer(&mut asked.output).expect("the completion is answered");
            let drafted = engine.thread.stats.from_the_drafter.drafted - drafted_before;
            ((asked.start().cached_tokens, answer), drafted)
        })
        .unzip()
}

fn assert_cut_to_the_share(completions: &[(u32, String)], what: &str) {
    let cached: Vec<u32> = completions.iter().map(|(cached, _)| *cached).collect();
    assert_eq!(cached, [0, SHARE, SHARE, SHARE], "{what}");
}

/// FIM-54 beside the runtime's own drafters.
#[test]
fn completions_cut_to_their_share_are_the_undrafted_ones() {
    for beside in models_beside_their_drafters() {
        let what = beside.name;
        let settings = settings_with_share(&beside.alone, 1);
        let mut plain = Stepped::with_settings(&beside.alone, &settings);
        let mut engine = Stepped::with_settings(&beside.model, &settings);
        assert!(engine.thread.context.has_drafter(), "{what}");

        let (undrafted, _) = completions_one_after_another(&mut plain);
        let (completions, drafted) = completions_one_after_another(&mut engine);

        assert_cut_to_the_share(&undrafted, what);
        assert_eq!(completions, undrafted, "{what}");
        assert!(engine.thread.context.has_drafter(), "{what} was freed");
        let after_a_cut = &drafted[1..];
        assert!(after_a_cut.iter().any(|drafted| *drafted > 0), "{what}");
        if beside.keeps_drafting {
            assert!(drafted.iter().all(|drafted| *drafted > 0), "{drafted:?}");
        }
    }
}

/// FIM-54 beside a drafter that refuses to read behind a gap, as the
/// runtime does, and tells what it holds.
#[test]
fn a_completion_that_is_cut_leaves_its_drafter_no_gap_and_no_rest() {
    let model = model_with_tokens(&[]);
    let settings = settings_with_share(&model, 1);
    let script = Rc::new(RefCell::new(Script {
        proposals: vec![vec![300, 301]],
        ..Script::default()
    }));
    let mut plain = Stepped::with_settings(&model, &settings);
    let mut engine = Stepped::with_settings(&model, &settings).with_drafter(&script);

    let (undrafted, _) = completions_one_after_another(&mut plain);
    let (completions, _) = completions_one_after_another(&mut engine);

    assert_cut_to_the_share(&undrafted, "without a drafter");
    assert_eq!(completions, undrafted);
    let script = script.borrow();
    assert!(!script.drafted_for.is_empty());
    assert_eq!(script.gaps, 0);
    assert!(
        script.last_positions.is_empty(),
        "{:?}",
        script.last_positions
    );
}

/// FIM-54: a chat goes on beside the completions, in the same contexts.
#[test]
fn an_answer_beside_completions_that_are_cut_is_the_undrafted_one() {
    let answers = |model: &Arc<Model>, settings: &EngineSettings| {
        let mut engine = Stepped::with_settings(model, settings);
        let mut answer = engine.submit_request(FIRST, chat("a question", 2 * LONG_ANSWER));
        let mut starts = Vec::new();
        let mut completions = Vec::new();
        for typed in ["", "typed"] {
            for _ in 0..3 {
                assert!(engine.thread.step());
            }
            let request = completion(&prompt_after(typed), ANSWER_TOKENS);
            let mut asked = submit_text(&mut engine, COMPLETING, request);
            while engine.thread.active.contains_key(&COMPLETING) {
                assert!(engine.thread.step(), "the completion never ended");
            }
            assert!(
                engine.thread.active.contains_key(&FIRST),
                "the chat ended before the completion"
            );
            starts.push(asked.start().cached_tokens);
            completions.push(whole_answer(&mut asked.output));
        }
        engine.step_until_idle();
        assert_eq!(starts, [0, SHARE]);
        let drafted = engine.thread.stats.from_the_drafter.drafted;
        ((whole_answer(&mut answer), completions), drafted)
    };
    for beside in models_beside_their_drafters() {
        let settings = settings_with_share(&beside.alone, 2);
        let (undrafted, _) = answers(&beside.alone, &settings);
        let (drafted, tokens) = answers(&beside.model, &settings);
        assert_eq!(drafted, undrafted, "{}", beside.name);
        assert!(drafted.0.is_ok(), "{:?}", drafted.0);
        assert!(tokens > 0, "{}", beside.name);
    }
}

#[derive(Debug, Clone, Copy)]
enum Asking {
    Chat,
    Completion,
}

impl Asking {
    fn submit(self, engine: &mut Stepped<'_>) -> Output {
        // Along the answer to this one the likeliest token leads by far more
        // than the rounding of a step's length. For another question two
        // tokens were 0.0000007 apart, and x86 chose either.
        const QUESTION: &str = "which tray holds the keys of the second dock";
        match self {
            Self::Chat => engine.submit_request(FIRST, chat(QUESTION, LONG_ANSWER)),
            Self::Completion => {
                submit_text(engine, FIRST, completion(QUESTION, LONG_ANSWER)).output
            }
        }
    }
}

/// How a request ends before its answer does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ending {
    Stopped,
    Cancelled,
}

impl Ending {
    const EITHER: [Self; 2] = [Self::Stopped, Self::Cancelled];

    fn command(self) -> Command {
        match self {
            Self::Stopped => Command::Finish(FIRST),
            Self::Cancelled => Command::Cancel(FIRST),
        }
    }
}

/// The prompt and the answer the model gives without a drafter. `prepare` is
/// given the context of the engine first.
struct Undrafted {
    tokens: Vec<i32>,
    text: String,
}

fn undrafted(
    model: &Arc<Model>,
    settings: &EngineSettings,
    asking: Asking,
    prepare: impl FnOnce(&mut SharedStepContext<'_>),
) -> Undrafted {
    let without_drafts = EngineSettings {
        max_draft_tokens: 0,
        ..settings.clone()
    };
    let mut engine = Stepped::with_settings(model, &without_drafts);
    prepare(&mut engine.thread.context);
    let mut output = asking.submit(&mut engine);
    let mut tokens = Vec::new();
    while engine.thread.step() {
        if let Some(request) = engine.thread.active.get(&FIRST) {
            tokens = request.tokens_so_far().to_vec();
        }
    }
    Undrafted {
        tokens,
        text: whole_answer(&mut output).expect("the request is answered"),
    }
}

/// Which token the model finds likeliest after each of `tokens`, read from
/// `first_position` on.
fn choices_after(engine: &mut Stepped<'_>, first_position: u32, tokens: &[i32]) -> Vec<i32> {
    let context = &mut engine.thread.context;
    let rows = context
        .run_step(&[StepEntry {
            sequence: 0,
            first_position,
            tokens,
            logits: LogitsWanted::AfterEveryToken,
        }])
        .expect("the step runs");
    rows[0]
        .iter()
        .map(|row| {
            let scores = context.logits(*row);
            let best = (0..scores.len())
                .max_by(|one, other| scores[*one].total_cmp(&scores[*other]))
                .expect("a vocabulary");
            i32::try_from(best).expect("a token")
        })
        .collect()
}

/// Ends an answer `later_steps` after the first step whose drafts were
/// judged. All it computed is stored, the model goes on from there as it
/// does undrafted, and so does the next request.
fn assert_kept_whole(
    mut engine: Stepped<'_>,
    asking: Asking,
    ending: Ending,
    later_steps: u32,
    expected: &Undrafted,
    what: &str,
) {
    /// Read past the state that was stored.
    const READ_ON: usize = 8;
    let mut output = asking.submit(&mut engine);
    while engine.thread.stats.from_the_drafter.drafted == 0 {
        assert!(engine.thread.step(), "{what}: nothing was drafted");
    }
    for _ in 0..later_steps {
        assert!(engine.thread.step());
    }
    let request = engine.thread.active.get(&FIRST);
    let computed = request
        .unwrap_or_else(|| panic!("{what}: the answer ended by itself"))
        .tokens_so_far()
        .to_vec();
    assert!(expected.tokens.starts_with(&computed), "{what}");

    engine.thread.handle(ending.command());

    assert!(!engine.thread.step(), "{what}: it was computed further");
    let text = whole_answer(&mut output);
    assert_eq!(text.is_ok(), ending == Ending::Stopped, "{what}: {text:?}");
    // It may end inside a character, which is then written as a replacement.
    let is_a_beginning = text.is_ok_and(|text| {
        let whole_characters = text.trim_end_matches(char::REPLACEMENT_CHARACTER);
        expected.text.starts_with(whole_characters)
    });
    assert_eq!(is_a_beginning, ending == Ending::Stopped, "{what}");
    let keys: Vec<PositionKey> = expected
        .tokens
        .iter()
        .copied()
        .map(PositionKey::Token)
        .collect();
    let start = engine
        .thread
        .prefix_store
        .restore(
            Stored {
                owner: OWNER,
                kind: EntryKind::Chat,
            },
            &keys,
            keys.len() as u32,
            &mut engine.thread.context,
            0,
        )
        .expect("the state is put back");
    let from_the_end = Start {
        positions: computed.len() as u32,
        restore_failed: false,
    };
    assert_eq!(start, from_the_end, "{what}");
    let next = &expected.tokens[computed.len()..=computed.len() + READ_ON];
    let choices = choices_after(&mut engine, start.positions, &next[..READ_ON]);
    assert_eq!(choices, next[1..], "{what}: it goes on another way");
    engine
        .thread
        .context
        .remove_from(0, 0)
        .expect("the sequence is emptied");

    let mut again = asking.submit(&mut engine);
    engine.step_until_idle();
    assert_eq!(
        whole_answer(&mut again).as_ref(),
        Ok(&expected.text),
        "{what}"
    );
    assert!(engine.thread.context.has_drafter(), "{what}: it was freed");
}

#[test]
fn an_answer_stopped_beside_a_drafter_is_kept_as_far_as_it_was_computed() {
    for beside in models_beside_their_drafters() {
        for asking in [Asking::Chat, Asking::Completion] {
            let expected = undrafted(&beside.alone, &settings(1), asking, |_| {});
            for ending in Ending::EITHER {
                for later_steps in [0, 1, 5] {
                    let engine = Stepped::new(&beside.model, 1);
                    let what = format!(
                        "{}, {asking:?} {ending:?} {later_steps} steps later",
                        beside.name
                    );
                    assert_kept_whole(engine, asking, ending, later_steps, &expected, &what);
                }
            }
        }
    }
}

/// On models that continue a state at its end only, where refused drafts
/// are cut from a window or from a recurrent state. The runtime computes one
/// token at a time, or the answers of the model with experts part by rounding
/// alone. It keeps no snapshots then, which a recurrent state is cut with.
#[test]
fn an_answer_stopped_between_right_and_wrong_drafts_is_kept_on_every_model() {
    for kind in [
        SmallKind::Full,
        SmallKind::Window,
        SmallKind::WindowAndRecurrent,
        SmallKind::WindowAndExperts,
    ] {
        let model = model_with_template(kind, TEMPLATE);
        let prepare = |context: &mut SharedStepContext<'_>| {
            if kind != SmallKind::WindowAndRecurrent {
                context.compute_one_token_at_a_time();
            }
        };
        for asking in [Asking::Chat, Asking::Completion] {
            let expected = undrafted(&model, &settings(1), asking, prepare);
            let mut known_text = expected.tokens.clone();
            for token in known_text.iter_mut().step_by(7) {
                *token = if *token == 300 { 301 } else { 300 };
            }
            for ending in Ending::EITHER {
                for later_steps in [0, 1, 2, 3, 25] {
                    let script = Rc::new(RefCell::new(Script {
                        known_text: known_text.clone(),
                        ..Script::default()
                    }));
                    let mut engine = Stepped::new(&model, 1).with_drafter(&script);
                    prepare(&mut engine.thread.context);
                    let what = format!("{kind:?}, {asking:?} {ending:?} {later_steps} steps later");
                    assert_kept_whole(engine, asking, ending, later_steps, &expected, &what);
                    assert_eq!(script.borrow().gaps, 0, "{what}");
                }
            }
        }
    }
}
