//! What the diagnostic log says of where a request started and of states
//! that were not kept (specs/0176, RDO-10).

use std::io::Write;
use std::sync::atomic::{AtomicI64, Ordering};

use super::*;
use crate::engine_thread::WallClock;
use crate::llm::Model;
use crate::small_models::{model_with_template, SmallKind};
use crate::template_clock::RenderingTime;

const TEMPLATE: &str = "{% for message in messages %}[{{ message.role }}]{{ message.content }}\n{% endfor %}{% if add_generation_prompt %}answer={% endif %}";
const SECRET: &str = "the.marked.word.of.the.prompt";
/// Noon in UTC, on 24 December 2025.
const NOON: i64 = 1_766_577_600;

#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Write for Captured {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The log of an engine thread with one sequence while `act` uses it.
pub(super) fn log_of(
    kind: SmallKind,
    template: &str,
    prefix_store_bytes: u64,
    act: impl FnOnce(&mut Asking<'_>),
) -> String {
    let settings = EngineSettings {
        stored_prefixes: 16,
        prefix_store_bytes,
        ..settings(8192, 1)
    };
    log_with(&model_with_template(kind, template), &settings, act)
}

pub(super) fn log_with(
    model: &Arc<Model>,
    settings: &EngineSettings,
    act: impl FnOnce(&mut Asking<'_>),
) -> String {
    let captured = Captured::default();
    let writer = captured.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let (commands, command_queue) = std::sync::mpsc::channel();
        let now = Arc::new(AtomicI64::new(NOON));
        let wall_clock: WallClock = {
            let now = Arc::clone(&now);
            Arc::new(move || RenderingTime::from_seconds(now.load(Ordering::SeqCst)))
        };
        let thread = EngineThread::new(model, settings, commands, None)
            .expect("the engine thread")
            .with_wall_clock(wall_clock);
        act(&mut Asking {
            thread,
            command_queue,
            now,
            requests: 0,
        });
    });
    let bytes = captured
        .0
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    String::from_utf8(bytes).expect("the log is text")
}

pub(super) struct Asking<'model> {
    pub(super) thread: EngineThread<'model>,
    command_queue: std::sync::mpsc::Receiver<Command>,
    now: Arc<AtomicI64>,
    requests: u64,
}

/// The caller's side of a request.
pub(super) struct Asked {
    pub(super) id: RequestId,
    started: tokio::sync::oneshot::Receiver<Result<CompletionStart, RequestError>>,
    output: tokio::sync::mpsc::UnboundedReceiver<WriteOutput>,
}

impl Asked {
    pub(super) fn start(&mut self) -> Option<CompletionStart> {
        self.started
            .try_recv()
            .ok()
            .map(|started| started.expect("the request started"))
    }

    /// The whole answer, where the request has ended.
    pub(super) fn text_if_ended(&mut self) -> Option<String> {
        let mut whole = None;
        while let Ok(written) = self.output.try_recv() {
            if let WriteOutput::Done(text) = written {
                whole = Some(text);
            }
        }
        whole
    }

    fn text(&mut self) -> String {
        self.text_if_ended().expect("the request was answered")
    }
}

impl Asking<'_> {
    pub(super) fn submit(&mut self, request: CompletionRequest) -> Asked {
        let id = RequestId(self.requests);
        let (started_tx, started) = tokio::sync::oneshot::channel();
        let (output_tx, output) = tokio::sync::mpsc::unbounded_channel();
        self.thread.handle(Command::Complete {
            id,
            request: Box::new(request),
            class: RequestClass::Standard,
            grammar_is_ready: false,
            started_tx,
            output_tx,
        });
        if self.thread.waits_for_its_grammar(id) {
            // The thread that compiles it sends the request back.
            let compiled = self.command_queue.recv().expect("the grammar is compiled");
            self.thread.handle(compiled);
        }
        self.requests += 1;
        Asked {
            id,
            started,
            output,
        }
    }

    pub(super) fn submit_text(&mut self, request: TextCompletionRequest) -> Asked {
        let id = RequestId(self.requests);
        let (started_tx, started) = tokio::sync::oneshot::channel();
        let (output_tx, output) = tokio::sync::mpsc::unbounded_channel();
        self.thread
            .handle(Command::CompleteText(Box::new(TextCommand {
                id,
                request,
                started_tx,
                output_tx,
            })));
        self.requests += 1;
        Asked {
            id,
            started,
            output,
        }
    }

    /// Steps until `asked` has started.
    pub(super) fn start_of(&mut self, asked: &mut Asked) -> CompletionStart {
        loop {
            if let Some(start) = asked.start() {
                return start;
            }
            assert!(self.thread.step(), "the engine has nothing left to do");
        }
    }

    /// Answers `request` and returns the answer's text.
    fn ask(&mut self, request: CompletionRequest) -> String {
        let mut asked = self.submit(request);
        while self.thread.step() {}
        asked.text()
    }

    pub(super) fn stats(&mut self) -> EngineStats {
        let (reply, stats) = tokio::sync::oneshot::channel();
        self.thread.handle(Command::Stats(reply));
        stats.blocking_recv().expect("the engine answers")
    }
}

fn starts(log: &str) -> Vec<&str> {
    lines_with(log, "The request took its sequence")
}

pub(super) fn lines_with<'log>(log: &'log str, what: &str) -> Vec<&'log str> {
    log.lines().filter(|line| line.contains(what)).collect()
}

/// The number a log line gives for `field`.
pub(super) fn number_of(line: &str, field: &str) -> u32 {
    let (_, after) = line
        .split_once(&format!(" {field}="))
        .unwrap_or_else(|| panic!("{line} has no {field}"));
    let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().expect("a number")
}

#[test]
fn each_request_logs_where_it_started_and_why() {
    let shared = SECRET.repeat(4);
    let messages = ["one", "two"].map(|end| format!("{shared}{end}"));
    let log = log_of(SmallKind::Window, TEMPLATE, 64 << 20, |asking| {
        for message in &messages {
            asking.ask(request(message, 2));
        }
    });

    let starts = starts(&log);
    assert_eq!(starts.len(), messages.len(), "{log}");
    assert!(starts[0].contains("started_at=0"), "{log}");
    assert!(starts[0].contains("longest_shared_run=0"), "{log}");
    assert!(starts[0].contains("nothing more of it is stored"), "{log}");
    assert!(
        starts[1].contains("no stored state can be continued there"),
        "{log}"
    );
    assert!(!starts[1].contains("longest_shared_run=0"), "{log}");
    assert!(!log.contains(SECRET), "the log holds a prompt's text");
}

#[test]
fn a_state_the_store_has_no_room_for_is_logged_with_the_limit() {
    const LIMIT: u64 = 4096;
    let log = log_of(SmallKind::Window, TEMPLATE, LIMIT, |asking| {
        asking.ask(request(&SECRET.repeat(4), 2));
    });

    let not_kept = lines_with(&log, "A state was not kept");
    assert!(!not_kept.is_empty(), "{log}");
    assert!(not_kept
        .iter()
        .all(|line| line.contains("limit=4096") && line.contains("positions=")));
}

#[test]
fn a_request_for_a_fresh_context_is_logged_as_one() {
    let log = log_of(SmallKind::Window, TEMPLATE, 64 << 20, |asking| {
        asking.ask(request(SECRET, 2));
        asking.ask(CompletionRequest {
            fresh_context: true,
            ..request(SECRET, 2)
        });
    });
    let starts = starts(&log);
    assert!(starts[1].contains("a fresh context was asked for"), "{log}");
    assert!(starts[1].contains("started_at=0"), "{log}");
}

/// RDO-3 and RDO-10: a state that does not come back is told of, and the
/// answer is the one of a prompt read anew.
#[test]
fn a_restore_that_fails_is_logged_and_the_prompt_is_read_anew() {
    for kind in SmallKind::AT_ITS_END_ONLY {
        let log = log_of(kind, TEMPLATE, 64 << 20, |asking| {
            let expected = asking.ask(request(&SECRET.repeat(4), 8));
            asking.thread.prefix_store().spoil_every_state();
            assert_eq!(asking.ask(request(&SECRET.repeat(4), 8)), expected);
        });
        let starts = starts(&log);
        assert!(
            starts[1].contains("a stored state could not be restored"),
            "{log}"
        );
        assert!(starts[1].contains("started_at=0"), "{log}");
        assert!(!log.contains(SECRET), "the log holds a prompt's text");
    }
}

/// RDO-10: the day of an earlier rendering is told.
#[test]
fn the_earlier_day_a_conversation_is_rendered_with_is_logged() {
    let dated = format!("{{{{ strftime_now('%Y-%m-%d') }}}}\n{TEMPLATE}");
    let log = log_of(SmallKind::Window, &dated, 64 << 20, |asking| {
        asking.ask(request(&SECRET.repeat(4), 2));
        asking.now.store(NOON + 86_400, Ordering::SeqCst);
        asking.ask(CompletionRequest {
            history: vec![
                Message::new_user(SECRET.repeat(4)),
                Message::new_assistant("yes".to_string()),
            ],
            ..request("and.on.sunday?", 2)
        });
    });
    let starts = starts(&log);
    assert!(!starts[0].contains("earlier_day"), "{log}");
    let first_day = RenderingTime::from_seconds(NOON)
        .written_as("%Y-%m-%d")
        .expect("a day");
    assert!(
        starts[1].contains(&format!("earlier_day=\"{first_day}\"")),
        "{log}"
    );
}

/// RDO-6 to RDO-8: a template without a date is rendered once more only on
/// the models that take a save point. One that refuses to be rendered
/// without the opening of an answer tells of each such rendering.
#[test]
fn an_undated_conversation_is_rendered_once_more_only_for_a_save_point() {
    const REFUSAL: &str =
        "{% if not add_generation_prompt %}{{ raise_exception('no') }}{% endif %}";
    const TOLD: &str = "cannot be rendered without the opening of the answer";
    let refusing = format!("{REFUSAL}{TEMPLATE}");
    for (kind, further_renderings) in [
        (SmallKind::Full, 0),
        (SmallKind::Window, 1),
        (SmallKind::WindowAndRecurrent, 1),
    ] {
        let log = log_of(kind, &refusing, 64 << 20, |asking| {
            asking.ask(CompletionRequest {
                history: vec![
                    Message::new_user(SECRET.to_string()),
                    Message::new_assistant("yes".to_string()),
                ],
                ..request("and.on.sunday?", 2)
            });
        });
        assert_eq!(log.matches(TOLD).count(), further_renderings, "{kind:?}");
    }
}

/// RDO-10: what was dropped for room and a save point without room are
/// told with their lengths and the limit.
#[test]
fn what_the_store_drops_or_does_not_keep_is_logged() {
    let prompts = ["dock.one.", "gate.two."].map(|text| text.repeat(20));
    let mut limit = 0;
    log_of(SmallKind::Window, TEMPLATE, 64 << 20, |asking| {
        let mut asked = asking.submit(request(&prompts[0], 2));
        let positions = asking.start_of(&mut asked).prompt_tokens + 2;
        let model = model_with_template(SmallKind::Window, TEMPLATE);
        limit = super::tight_store_tests::bytes_of(&model, positions).0;
    });
    let log = log_of(SmallKind::Window, TEMPLATE, limit, |asking| {
        for prompt in &prompts {
            asking.ask(request(prompt, 2));
        }
    });
    for what in ["A save point was not kept", "A stored state was dropped"] {
        let lines = lines_with(&log, what);
        assert!(!lines.is_empty(), "{what}: {log}");
        for line in lines {
            assert!(number_of(line, "positions") > 0);
            assert_eq!(u64::from(number_of(line, "limit")), limit);
        }
    }
}
