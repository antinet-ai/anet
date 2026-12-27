//! Drafts cut before the target reads them (specs/0174, DRM-2, DRM-3 and
//! DRM-40), on a small model.

use std::cell::RefCell;
use std::rc::Rc;

use super::drafter_harness::*;
use crate::chat::CompletionRequest;
use crate::engine_loop::{Command, TextCommand};
use crate::engine_thread::text_requests::TextCompletionRequest;
use crate::grammar_engine::GrammarSource;
use crate::llm::Model;
use crate::sampler_config::SamplerConfig;
use crate::small_models::{model_with_tokens, CONTROL_TOKEN};
use crate::text_prompt::TextPrompt;

fn beginning_and_end_tokens(model: &Model) -> (i32, i32) {
    let language_model = &model.language_model;
    (language_model.token_bos().0, language_model.token_eos().0)
}

/// After each pass the target read the answer's next token and `drafts`.
fn assert_read_after_every_pass(script: &Rc<RefCell<Script>>, drafts: &[i32]) {
    let script = script.borrow();
    assert!(!script.read_after_a_pass.is_empty());
    for tokens in &script.read_after_a_pass {
        assert_eq!(&tokens[1..], drafts);
    }
}

/// DRM-3: what follows the token that would end the answer is not read.
#[test]
fn a_draft_is_cut_before_the_token_that_ends_the_answer() {
    let model = model_with_tokens(&[]);
    let (_, end) = beginning_and_end_tokens(&model);
    for (proposal, may_be_drafted) in [(vec![end, 300, 301], false), (vec![300, end, 301], true)] {
        let script = Rc::new(RefCell::new(Script {
            proposals: vec![proposal],
            ..Script::default()
        }));
        let mut engine = Stepped::new(&model, 1).with_drafter(&script);
        engine.answer("a question");
        assert_read_after_every_pass(&script, if may_be_drafted { &[300] } else { &[] });
    }
}

/// DRM-2: under a grammar the target reads no draft the grammar refuses.
#[test]
fn a_draft_the_grammar_refuses_is_not_read() {
    let model = model_with_tokens(&[]);
    let (beginning, _) = beginning_and_end_tokens(&model);
    let as_json = || CompletionRequest {
        sampler_config: SamplerConfig::greedy().with_grammar(GrammarSource::any_json_object()),
        ..request("a question")
    };
    let mut undrafted = Stepped::new(&model, 1);
    let mut plain = undrafted.submit_request(FIRST, as_json());
    undrafted.step_until_idle();

    let script = Rc::new(RefCell::new(Script {
        proposals: vec![vec![beginning, 300]],
        ..Script::default()
    }));
    let mut engine = Stepped::new(&model, 1).with_drafter(&script);
    let mut beside_it = engine.submit_request(FIRST, as_json());
    engine.step_until_idle();

    assert_read_after_every_pass(&script, &[]);
    assert_eq!(whole_answer(&mut beside_it), whole_answer(&mut plain));
}

/// DRM-40: an infill mark ends a completion, and nothing else.
#[test]
fn an_infill_mark_ends_a_draft_in_a_completion_only() {
    const MARK: &str = "<fim_prefix>";
    let model = model_with_tokens(&[(MARK, CONTROL_TOKEN)]);
    let mark = model.language_model.n_vocab() - 1;
    let new_engine = || {
        let script = Rc::new(RefCell::new(Script {
            proposals: vec![vec![mark, 300]; 2],
            ..Script::default()
        }));
        let engine = Stepped::new(&model, 1).with_drafter(&script);
        (engine, script)
    };

    let (mut engine, script) = new_engine();
    let (started_tx, _started) = tokio::sync::oneshot::channel();
    let (output_tx, _output) = tokio::sync::mpsc::unbounded_channel();
    engine
        .thread
        .handle(Command::CompleteText(Box::new(TextCommand {
            id: FIRST,
            request: TextCompletionRequest {
                owner: OWNER.to_string(),
                prompt: TextPrompt::Raw {
                    text: "a text".to_string(),
                },
                sampler_config: SamplerConfig::greedy(),
                max_response_tokens: ANSWER_TOKENS,
                fresh_context: true,
            },
            started_tx,
            output_tx,
        })));
    engine.step_until_idle();
    assert_read_after_every_pass(&script, &[]);

    let (mut engine, script) = new_engine();
    engine.answer("a question");
    let script = script.borrow();
    assert!(script.read_after_a_pass.iter().any(|read| read.len() > 1));
}

/// A drafter with more tokens than the target may name one the target does
/// not have (specs/0174, DRM-11).
#[test]
fn a_draft_is_cut_before_an_id_the_target_does_not_have() {
    let model = model_with_tokens(&[]);
    let vocabulary = model.language_model.n_vocab();
    let as_json = || CompletionRequest {
        sampler_config: SamplerConfig::greedy().with_grammar(GrammarSource::any_json_object()),
        ..request("a question")
    };
    for unknown in [vocabulary, i32::MAX, -1] {
        for (proposal, left) in [
            (vec![300, unknown, 301], &[300][..]),
            (vec![unknown, 300], &[]),
        ] {
            let script = Rc::new(RefCell::new(Script {
                proposals: vec![proposal.clone()],
                ..Script::default()
            }));
            let mut engine = Stepped::new(&model, 1).with_drafter(&script);
            engine.answer("a question");
            assert_read_after_every_pass(&script, left);

            let script = Rc::new(RefCell::new(Script {
                proposals: vec![proposal],
                ..Script::default()
            }));
            let mut engine = Stepped::new(&model, 1).with_drafter(&script);
            let mut output = engine.submit_request(FIRST, as_json());
            engine.step_until_idle();
            whole_answer(&mut output).expect("the grammar is not asked about it");
        }
    }
}

/// DRM-44: also a request whose grammar was still being compiled when its
/// principal was removed leaves nothing.
#[test]
fn a_request_waiting_for_its_grammar_leaves_nothing_of_a_removed_principal() {
    for is_removed in [false, true] {
        // A model keeps its compiled grammars, and one compiled already is
        // not waited for.
        let model = model_with_tokens(&[]);
        let mut engine = Stepped::new(&model, 1);
        let as_json = CompletionRequest {
            sampler_config: SamplerConfig::greedy().with_grammar(GrammarSource::any_json_object()),
            ..request("a question")
        };
        let mut output = engine.submit_request_and(FIRST, as_json, |thread| {
            if is_removed {
                thread.handle(Command::ForgetOwner(OWNER.to_string()));
            }
        });
        assert_eq!(engine.thread.active[&FIRST].may_be_kept(), !is_removed);
        assert_eq!(engine.thread.draft_tuner.knows(OWNER), !is_removed);
        engine.step_until_idle();
        whole_answer(&mut output).expect("the request goes on");
        assert_eq!(engine.thread.draft_tuner.knows(OWNER), !is_removed);
    }
}

/// The tuner follows an answer only while the engine serves it.
#[test]
fn nothing_is_kept_of_an_answer_that_ended() {
    let model = model_with_tokens(&[]);
    let mut engine = Stepped::new(&model, 2);
    let _first = engine.submit(FIRST, "a question");
    let _second = engine.submit(SECOND, "another question");
    engine.thread.step();
    assert_eq!(engine.thread.draft_tuner.answers_followed(), 2);
    engine.thread.handle(Command::Cancel(SECOND));
    engine.step_until_idle();
    assert_eq!(engine.thread.draft_tuner.answers_followed(), 0);
}
