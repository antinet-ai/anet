//! Two recorded runs of a coding agent, played again at half their length
//! (specs/0176, RDO-9).

use std::sync::atomic::{AtomicI64, Ordering};

use super::*;
use crate::engine_thread::WallClock;
use crate::small_models::{model_with_template, SmallKind};
use crate::template_clock::RenderingTime;

const FIRST_RUN: &[usize] = &[
    5565, 5742, 5936, 6232, 6746, 9756, 12734, 12897, 13487, 13609, 20173, 20357, 20566, 21200,
    22092, 22243,
];
const SECOND_RUN: &[usize] = &[
    5547, 5726, 5975, 6095, 6306, 6770, 10828, 14737, 23606, 24307, 24430, 24664, 24819, 24936,
];
/// The second run crossed midnight before this request.
const FIRST_REQUEST_AFTER_MIDNIGHT: usize = 6;
const HEAD_LENGTH: usize = 5414;
const SCALE: usize = 2;
const MOST_READ_TWICE: f64 = 0.02;

const LATE_IN_THE_EVENING: i64 = 1_766_577_600;
const DAY: i64 = 86_400;

/// Two tokens open an answer, as in the recorded runs, and an answered
/// turn is written otherwise.
const OPENING: &str = "=>";
const TEMPLATE: &str = "{{ strftime_now('%Y-%m-%d') }}\n{% for message in messages %}[{{ message.role }}]{{ message.content }}\n{% endfor %}{% if add_generation_prompt %}=>{% endif %}";

const ANSWER_LENGTH: usize = 10;
/// What the template writes of an answered turn and the message after it
/// beside their texts.
const TURN_LENGTH: usize = "[assistant]\n[user]\n".len();

/// Text of `length` tokens that depends on `seed`.
fn text(seed: usize, length: usize) -> String {
    (0..length)
        .map(|at| {
            let mixed = (seed * 7919 + at + 1).wrapping_mul(2_654_435_761) >> 8;
            char::from(b'a' + (mixed % 26) as u8)
        })
        .collect()
}

fn replayed(kind: SmallKind, run: &[usize], midnight_before: Option<usize>) {
    let now = Arc::new(AtomicI64::new(LATE_IN_THE_EVENING));
    let wall_clock: WallClock = {
        let now = Arc::clone(&now);
        Arc::new(move || RenderingTime::from_seconds(now.load(Ordering::SeqCst)))
    };
    let engine = ModelEngine::start_with_clock(
        model_with_template(kind, TEMPLATE),
        EngineSettings {
            stored_prefixes: 32,
            prefix_store_bytes: 1 << 30,
            ..settings(16_384, 1)
        },
        None,
        wall_clock,
    )
    .expect("the engine starts");

    let mut history = Vec::new();
    let mut message = text(1, (run[0] - HEAD_LENGTH) / SCALE);
    let mut read = 0;
    let mut previous: Option<CompletionStart> = None;
    for (index, prompt) in run.iter().enumerate() {
        if midnight_before == Some(index) {
            now.store(LATE_IN_THE_EVENING + DAY - 1, Ordering::SeqCst);
        }
        let request = CompletionRequest {
            history: history.clone(),
            ..request_with_system(&text(0, HEAD_LENGTH / SCALE), &message)
        };
        let start = answered(&engine, request, OWNER).start;
        if let Some(previous) = &previous {
            assert!(
                start.cached_tokens >= previous.prompt_tokens - OPENING.len() as u32,
                "{kind:?}: request {index} started at {} of {}, the one before it had {}",
                start.cached_tokens,
                start.prompt_tokens,
                previous.prompt_tokens
            );
        }
        read += start.prompt_tokens - start.cached_tokens;
        previous = Some(start);
        if let Some(next) = run.get(index + 1) {
            history.push(Message::new_user(message));
            history.push(Message::new_assistant(text(100 + index, ANSWER_LENGTH)));
            let grown = (next - prompt) / SCALE;
            message = text(200 + index, grown - TURN_LENGTH - ANSWER_LENGTH);
        }
    }
    let last_prompt = previous.expect("the run has requests").prompt_tokens;
    let share = f64::from(read - last_prompt) / f64::from(read);
    println!("{kind:?}: read {read} tokens for a last prompt of {last_prompt}, {share:.4} twice");
    assert!(share <= MOST_READ_TWICE, "{kind:?}: {share:.4} read twice");
}

#[test]
fn the_recorded_runs_read_their_conversation_once() {
    for kind in [SmallKind::Window, SmallKind::WindowAndRecurrent] {
        replayed(kind, FIRST_RUN, None);
        replayed(kind, SECOND_RUN, Some(FIRST_REQUEST_AFTER_MIDNIGHT));
    }
}
