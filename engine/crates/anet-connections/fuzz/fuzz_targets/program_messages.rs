//! Arbitrary bytes as the messages of a connected program (specs/0170, CNX-12). Each line answers
//! one message of the engine's, and `$ID` in it stands for that message's number. Whatever they
//! are, the conversation ends in time, with bounded tools and a bounded result, or an error.

#![no_main]

use anet_connections::{CallError, CallLimits, ProgramDeaths, StopSignal, speak_with_program};
use libfuzzer_sys::fuzz_target;
use std::time::{Duration, Instant};

const MAX_RESULT_BYTES: usize = 2048;
const MAX_TOOLS: usize = 128;
const MAX_ERROR_BYTES: usize = 1024;
const TIME_TO_ANSWER: Duration = Duration::from_millis(100);
const TIME_TO_GIVE_UP: Duration = Duration::from_secs(5);

fuzz_target!(|answers: &[u8]| {
    let limits = CallLimits {
        max_result_bytes: MAX_RESULT_BYTES,
        stop: StopSignal::after(TIME_TO_ANSWER),
        deaths: ProgramDeaths::default(),
        passages_not_shown: Vec::new(),
        passages_shown_before: Vec::new(),
    };
    let started = Instant::now();
    match speak_with_program(answers, &limits) {
        Ok((tools, result)) => {
            assert!(tools.len() <= MAX_TOOLS);
            assert!(result.text.len() <= MAX_RESULT_BYTES);
        }
        Err(CallError::ToolFailed(text)) => assert!(text.len() <= MAX_ERROR_BYTES),
        Err(_) => {}
    }
    assert!(started.elapsed() < TIME_TO_GIVE_UP);
});
