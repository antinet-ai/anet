//! Requests that are suspended inside their answer and go on, on small
//! models of every kind (specs/0063, SCH-10; specs/0176, RDO-4 and RDO-12).

use super::start_log_tests::{lines_with, log_with, number_of, Asking};
use super::tight_store_tests::bytes_of;
use super::*;
use crate::llm::Model;
use crate::small_models::{model_with_template, SmallKind};

const TEMPLATE: &str = "{% for message in messages %}[{{ message.role }}]{{ message.content }}\n{% endfor %}{% if add_generation_prompt %}answer={% endif %}";
const OPENING: &str = "answer=";
const RULES: &str = "dock.one.takes.the.morning.freight.and.dock.two.the.evening.freight.";
/// The runtime rounds a context up to a multiple of 256 cells.
const CONTEXT: u32 = 512;
const ANSWER_TOKENS: u32 = 250;

/// Two of them need more cells than the context has.
fn long(question: &str, owner: &str) -> CompletionRequest {
    CompletionRequest {
        owner: owner.to_string(),
        user_message: format!("{RULES}{question}"),
        ..request_that_runs_to_its_limit(ANSWER_TOKENS)
    }
}

fn message_end(start: &CompletionStart) -> u32 {
    start.prompt_tokens - OPENING.len() as u32
}

/// The log of an engine with room for `stored_prefixes` states in
/// `prefix_store_bytes` while `act` uses it.
fn log_of_two_at_once(
    model: &Arc<Model>,
    stored_prefixes: u32,
    prefix_store_bytes: u64,
    act: impl FnOnce(&mut Asking<'_>),
) -> String {
    let settings = EngineSettings {
        stored_prefixes,
        prefix_store_bytes,
        ..settings(CONTEXT, 2)
    };
    log_with(model, &settings, act)
}

fn assert_only_the_token_chosen_last_was_read_again(log: &str, kind: SmallKind) {
    let resumed = lines_with(log, "The request goes on after it was suspended");
    assert!(
        !resumed.is_empty(),
        "{kind:?}: nothing was suspended: {log}"
    );
    for line in resumed {
        assert_eq!(
            number_of(line, "started_at"),
            number_of(line, "positions_to_read") - 1,
            "{kind:?}"
        );
    }
}

/// The state of the suspended request is pushed out before the next turn
/// comes, so what that turn starts from was handed on to the state its
/// answer left.
#[test]
fn a_suspended_request_goes_on_from_its_end_and_leaves_its_save_point() {
    const STORED_PREFIXES: u32 = 3;
    for kind in SmallKind::AT_ITS_END_ONLY {
        let model = model_with_template(kind, TEMPLATE);
        let log = log_of_two_at_once(&model, STORED_PREFIXES, 256 << 20, |asking| {
            let _beside = asking.submit(long("one?", OWNER));
            let mut suspended = asking.submit(long("two?", OWNER));
            let start = asking.start_of(&mut suspended);
            while asking.thread.step() {}
            let _unrelated = asking.submit(request(&"x".repeat(40), 2));
            while asking.thread.step() {}

            let mut next = asking.submit(CompletionRequest {
                history: vec![
                    Message::new_user(long("two?", OWNER).user_message),
                    Message::new_assistant("dock.one".to_string()),
                ],
                ..request("and.on.sunday?", 2)
            });
            assert_eq!(
                asking.start_of(&mut next).cached_tokens,
                message_end(&start),
                "{kind:?}"
            );
        });
        assert_only_the_token_chosen_last_was_read_again(&log, kind);
    }
}

#[test]
fn a_model_that_continues_anywhere_reads_one_token_again_as_well() {
    let kind = SmallKind::Full;
    let model = model_with_template(kind, TEMPLATE);
    let log = log_of_two_at_once(&model, 16, 256 << 20, |asking| {
        let _beside = asking.submit(long("one?", OWNER));
        let _suspended = asking.submit(long("two?", OWNER));
        while asking.thread.step() {}
    });
    assert_only_the_token_chosen_last_was_read_again(&log, kind);
}

/// RDO-4: where the state does not fit with its save point beside the one
/// of the other request, the whole state is kept and serves the request.
/// The other principal is gone, so what its request leaves takes no room.
#[test]
fn a_suspended_request_goes_on_from_its_end_in_a_tight_store() {
    const MOST_POSITIONS_WHEN_SUSPENDED: u32 = CONTEXT / 2 + 20;
    const MOST_POSITIONS_OF_THE_MESSAGE: u32 = RULES.len() as u32 + 20;
    for kind in SmallKind::AT_ITS_END_ONLY {
        let model = model_with_template(kind, TEMPLATE);
        let (state, _) = bytes_of(&model, MOST_POSITIONS_WHEN_SUSPENDED);
        let (_, save_point) = bytes_of(&model, MOST_POSITIONS_OF_THE_MESSAGE);
        let log = log_of_two_at_once(&model, 16, state + save_point, |asking| {
            let mut beside = asking.submit(long("one?", OTHER_OWNER));
            let mut suspended = asking.submit(long("two?", OWNER));
            asking.start_of(&mut beside);
            asking.start_of(&mut suspended);
            asking
                .thread
                .handle(Command::ForgetOwner(OTHER_OWNER.to_string()));
            while asking.thread.step() {}
        });
        assert!(
            log.contains("A save point was not kept"),
            "{kind:?}: both fitted"
        );
        assert_only_the_token_chosen_last_was_read_again(&log, kind);
    }
}
