//! How long a prompt that arrives mid-answer holds up that answer, on the
//! test model (specs/0063 SCH-4 and specs/0117 PRC-4).

use super::*;
use std::sync::mpsc;
use std::time::Instant;

const TOKENS_BEFORE_THE_LONG_PROMPT: usize = 8;

fn long_prompt() -> String {
    let sentence = "The pump on line four was inspected on Tuesday and found in good order. ";
    format!("{}Answer with the one word: done.", sentence.repeat(130))
}

/// Sends the time of every token of `completion` until its stream ends.
fn report_token_times(
    mut completion: Completion,
    token_times: mpsc::Sender<Instant>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        completion
            .started
            .blocking_recv()
            .expect("the engine answers")
            .expect("the prompt is read");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime");
        runtime.block_on(async {
            while completion.stream.next_token().await.is_some() {
                if token_times.send(Instant::now()).is_err() {
                    return;
                }
            }
        });
    })
}

#[test]
fn a_long_prompt_arriving_mid_answer_is_read_in_chunks_between_the_answers_tokens() {
    let engine_settings = settings(8192, 2);
    let prompt_chunk = engine_settings.prompt_chunk_beside_answers;
    let engine = ModelEngine::start(test_utils::load_test_model(), engine_settings)
        .expect("the engine starts");
    let answering = engine.complete(request_that_runs_to_its_limit(4000), RequestClass::Standard);
    let (token_times_tx, token_times) = mpsc::channel();
    let answer_reader = report_token_times(answering.completion, token_times_tx);
    let mut answer_token_times: Vec<Instant> = (0..TOKENS_BEFORE_THE_LONG_PROMPT)
        .map(|_| token_times.recv().expect("the answer goes on"))
        .collect();

    let long_prompt_sent_at = Instant::now();
    let reading = engine.complete(request(&long_prompt(), 4), RequestClass::Standard);
    let long_prompt_start = reading
        .completion
        .started
        .blocking_recv()
        .expect("the engine answers")
        .expect("the long prompt is read");
    let long_prompt_read_at = Instant::now();
    engine.cancel(reading.request);
    engine.cancel(answering.request);
    answer_reader.join().expect("the answer's reader ends");
    answer_token_times.extend(token_times.try_iter());

    assert!(
        long_prompt_start.prompt_tokens >= 1536,
        "the prompt has only {} tokens",
        long_prompt_start.prompt_tokens
    );
    let reading_time = long_prompt_read_at.duration_since(long_prompt_sent_at);
    let gaps_while_reading: Vec<Duration> = answer_token_times
        .windows(2)
        .filter(|pair| pair[1] > long_prompt_sent_at && pair[0] < long_prompt_read_at)
        .map(|pair| pair[1].duration_since(pair[0]))
        .collect();
    let longest_gap = gaps_while_reading
        .iter()
        .max()
        .copied()
        .expect("the answer went on while the prompt was read");
    let gap_before = answer_token_times[..TOKENS_BEFORE_THE_LONG_PROMPT]
        .windows(2)
        .map(|pair| pair[1].duration_since(pair[0]))
        .max()
        .expect("the answer had tokens before the prompt");
    println!(
        "{} prompt tokens read in {reading_time:?} beside an answer: {} answer tokens came meanwhile, the longest wait for one was {longest_gap:?} (before the prompt arrived: {gap_before:?})",
        long_prompt_start.prompt_tokens,
        gaps_while_reading.len(),
    );
    // A prompt read in one piece would hold the answer for the whole
    // reading time. Read in chunks, the answer gets a token with every
    // chunk, so it waits about one chunk's share of the reading time; the
    // bound allows twice that for the spread between steps.
    let prompt_chunks = long_prompt_start.prompt_tokens.div_ceil(prompt_chunk);
    assert!(
        prompt_chunks >= 4,
        "a prompt of {prompt_chunks} chunks does not show chunked reading"
    );
    assert!(
        gaps_while_reading.len() as u32 >= prompt_chunks - 1,
        "the answer got {} tokens while a prompt of {prompt_chunks} chunks was read",
        gaps_while_reading.len()
    );
    assert!(
        longest_gap * prompt_chunks <= reading_time * 2,
        "the answer waited {longest_gap:?} for a token while a prompt of {prompt_chunks} chunks was read in {reading_time:?}"
    );
}
