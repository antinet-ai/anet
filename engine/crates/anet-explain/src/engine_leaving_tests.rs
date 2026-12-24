//! Requests whose caller leaves, or has read enough of the answer, on the
//! test model (specs/0063, SCH-11; specs/0172, FIM-25, FIM-27 and FIM-28).
//! The engine thread is driven step by step, so what a request had read
//! when it ended is known.

use std::sync::Arc;

use super::*;
use crate::llm::Model;

const LEAVING: RequestId = RequestId(1);
const ASKING_AGAIN: RequestId = RequestId(2);
const MOST_STEPS: usize = 400;

fn long_prompt() -> String {
    format!(
        "{} Which tray holds the letters? Answer in one word.",
        "Tray one holds the letters, tray two holds the parcels and tray three is empty. "
            .repeat(60)
    )
}

/// The caller's side of one request on a stepped engine.
struct Caller {
    started: tokio::sync::oneshot::Receiver<Result<CompletionStart, RequestError>>,
    output: tokio::sync::mpsc::UnboundedReceiver<WriteOutput>,
}

impl Caller {
    fn start(&mut self) -> Option<CompletionStart> {
        self.started
            .try_recv()
            .ok()
            .map(|started| started.expect("the prompt is taken"))
    }
}

struct SteppedEngine<'model> {
    thread: EngineThread<'model>,
}

impl<'model> SteppedEngine<'model> {
    fn new(model: &'model Arc<Model>) -> Self {
        let (commands, _command_queue) = std::sync::mpsc::channel();
        let settings = EngineSettings {
            prefix_store_bytes: 512 << 20,
            ..settings(4096, 1)
        };
        let thread =
            EngineThread::new(model, &settings, commands, None).expect("the engine thread");
        Self { thread }
    }

    fn submit(&mut self, id: RequestId, user_message: &str, max_tokens: u32) -> Caller {
        let (started_tx, started) = tokio::sync::oneshot::channel();
        let (output_tx, output) = tokio::sync::mpsc::unbounded_channel();
        self.thread.handle(Command::Complete {
            id,
            request: Box::new(request(user_message, max_tokens)),
            class: RequestClass::Standard,
            grammar_is_ready: false,
            started_tx,
            output_tx,
        });
        Caller { started, output }
    }

    /// Steps until the request's prompt is read, and returns what it
    /// started from.
    fn start_of(&mut self, caller: &mut Caller) -> CompletionStart {
        for _ in 0..MOST_STEPS {
            if let Some(start) = caller.start() {
                return start;
            }
            assert!(self.thread.step(), "the engine has nothing left to do");
        }
        panic!("the prompt was not read in {MOST_STEPS} steps");
    }

    /// Cancels a request, sees that nothing more is computed for it, sends
    /// the same prompt again, and forgets both once that is answered.
    fn start_after_cancelling(&mut self, leaving: RequestId, prompt: &str) -> CompletionStart {
        self.thread.handle(Command::Cancel(leaving));
        assert!(!self.thread.step(), "the cancelled request was computed");
        let mut again = self.submit(ASKING_AGAIN, prompt, 1);
        let start = self.start_of(&mut again);
        while self.thread.step() {}
        self.thread.handle(Command::ForgetOwner(OWNER.to_string()));
        assert_eq!(self.stats().stored_prefixes, 0);
        start
    }

    fn stats(&mut self) -> EngineStats {
        let (reply, stats) = tokio::sync::oneshot::channel();
        self.thread.handle(Command::Stats(reply));
        stats.blocking_recv().expect("the engine answers")
    }
}

/// FIM-25 and FIM-28: the engine stops in the middle of the prompt, and
/// the same prompt sent again goes on from there.
#[test]
fn a_request_cancelled_inside_its_prompt_stops_and_keeps_what_it_read() {
    let model = test_utils::load_test_model();
    let mut engine = SteppedEngine::new(&model);
    let mut leaving = engine.submit(LEAVING, &long_prompt(), 8);
    assert!(engine.thread.step(), "the first piece is read");
    assert!(leaving.start().is_none(), "the prompt fits in one step");

    engine.thread.handle(Command::Cancel(LEAVING));

    assert!(!engine.thread.step(), "the cancelled request was computed");
    assert_eq!(engine.stats().stored_prefixes, 1);
    let mut again = engine.submit(ASKING_AGAIN, &long_prompt(), 8);
    let start = engine.start_of(&mut again);
    assert!(start.cached_tokens > 0, "nothing was kept");
    assert!(
        start.cached_tokens < start.prompt_tokens - 1,
        "all was read"
    );
}

/// FIM-25 and FIM-28, for a request cancelled after each piece of its
/// prompt. How long a piece is depends on what else runs, so what one more
/// piece adds is not compared.
#[test]
fn a_request_cancelled_after_any_piece_of_its_prompt_keeps_what_it_read() {
    let model = test_utils::load_test_model();
    let mut engine = SteppedEngine::new(&model);
    for pieces in 1..MOST_STEPS {
        let mut leaving = engine.submit(LEAVING, &long_prompt(), 1);
        for _ in 0..pieces {
            engine.thread.step();
        }
        if leaving.start().is_some() {
            assert!(pieces > 1, "the prompt fits in one step");
            return;
        }
        let again = engine.start_after_cancelling(LEAVING, &long_prompt());
        assert!(
            again.cached_tokens > 0 && again.cached_tokens < again.prompt_tokens - 1,
            "{} tokens were kept after {pieces} pieces",
            again.cached_tokens
        );
    }
    panic!("the prompt was not read in {MOST_STEPS} pieces");
}

/// FIM-25 and FIM-28, for a request cancelled after each token of its
/// answer but the last.
#[test]
fn a_request_cancelled_after_any_token_of_its_answer_keeps_its_prompt() {
    const ANSWER_TOKENS: u32 = 5;
    let model = test_utils::load_test_model();
    let mut engine = SteppedEngine::new(&model);
    for answered in 0..ANSWER_TOKENS - 1 {
        let mut leaving = engine.submit(LEAVING, LONG_ANSWER_PROMPT, ANSWER_TOKENS);
        engine.start_of(&mut leaving);
        for _ in 0..answered {
            assert!(engine.thread.step(), "the answer ended by itself");
        }
        let again = engine.start_after_cancelling(LEAVING, LONG_ANSWER_PROMPT);
        assert_eq!(again.cached_tokens, again.prompt_tokens - 1);
    }
}

/// FIM-25: a request that waits is taken out without having been read.
#[test]
fn a_request_cancelled_while_it_waits_is_never_read() {
    let model = test_utils::load_test_model();
    let mut engine = SteppedEngine::new(&model);
    let mut running = engine.submit(ASKING_AGAIN, PROMPTS[0], 4);
    engine.start_of(&mut running);
    let mut waiting = engine.submit(LEAVING, PROMPTS[1], 4);

    engine.thread.handle(Command::Cancel(LEAVING));

    while engine.thread.step() {}
    assert!(waiting.start().is_none());
    assert_eq!(engine.stats().stored_prefixes, 1, "only the answered one");
}

/// FIM-28: a caller that stops reading leaves its prompt behind too.
#[test]
fn a_caller_that_stops_reading_leaves_its_prompt_stored() {
    let model = test_utils::load_test_model();
    let mut engine = SteppedEngine::new(&model);
    let mut leaving = engine.submit(LEAVING, LONG_ANSWER_PROMPT, 64);
    let start = engine.start_of(&mut leaving);

    drop(leaving);
    while engine.thread.step() {}

    assert!(engine.stats().decoded_tokens <= 1, "{:?}", engine.stats());
    let mut again = engine.submit(ASKING_AGAIN, LONG_ANSWER_PROMPT, 4);
    let again = engine.start_of(&mut again);
    assert_eq!(again.prompt_tokens, start.prompt_tokens);
    assert_eq!(again.cached_tokens, start.prompt_tokens - 1);
}

/// FIM-27: an answer its caller found complete ends as one the model ended.
#[test]
fn an_answer_ended_by_its_caller_is_whole_and_stored() {
    let model = test_utils::load_test_model();
    let mut engine = SteppedEngine::new(&model);
    let mut reading = engine.submit(LEAVING, LONG_ANSWER_PROMPT, 64);
    let start = engine.start_of(&mut reading);
    for _ in 0..3 {
        assert!(engine.thread.step());
    }

    engine.thread.handle(Command::Finish(LEAVING));

    assert!(!engine.thread.step(), "the ended request was computed");
    let mut last = None;
    while let Ok(output) = reading.output.try_recv() {
        last = Some(output);
    }
    assert!(matches!(last, Some(WriteOutput::Done(_))), "{last:?}");
    let mut again = engine.submit(ASKING_AGAIN, LONG_ANSWER_PROMPT, 4);
    let again = engine.start_of(&mut again);
    assert_eq!(again.cached_tokens, start.prompt_tokens - 1);
}

/// FIM-28 and PCH-8: nothing is kept of a principal that is gone, although
/// its request ends only after its prefixes were dropped.
#[test]
fn a_request_of_a_gone_principal_leaves_nothing_however_it_ends() {
    let model = test_utils::load_test_model();
    for end in [Command::Cancel as fn(RequestId) -> Command, Command::Finish] {
        let mut engine = SteppedEngine::new(&model);
        let mut leaving = engine.submit(LEAVING, LONG_ANSWER_PROMPT, 64);
        engine.start_of(&mut leaving);

        engine
            .thread
            .handle(Command::ForgetOwner(OWNER.to_string()));
        engine.thread.handle(end(LEAVING));

        assert!(!engine.thread.step());
        assert_eq!(engine.stats().stored_prefixes, 0);
    }
}

/// FIM-28 and PCH-8: a model that is being unloaded keeps nothing of the
/// requests it cuts off, or of those whose callers leave meanwhile.
#[test]
fn a_model_being_unloaded_keeps_nothing_of_the_requests_that_end() {
    let model = test_utils::load_test_model();
    let endings: [&[fn() -> Command]; 2] = [
        &[|| Command::CancelEvery],
        &[|| Command::BeginUnload, || Command::Cancel(LEAVING)],
    ];
    for ending in endings {
        let mut engine = SteppedEngine::new(&model);
        let mut leaving = engine.submit(LEAVING, LONG_ANSWER_PROMPT, 64);
        engine.start_of(&mut leaving);

        for command in ending {
            engine.thread.handle(command());
        }

        while engine.thread.step() {}
        assert_eq!(engine.stats().stored_prefixes, 0);
    }
}
