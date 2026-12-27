//! Conversations in a store that holds their longest state but not its
//! save point beside it (specs/0176, RDO-4).

use super::*;
use crate::llm::Model;
use crate::shared_steps::{LogitsWanted, SharedStepContext, StepEntry};
use crate::small_models::{model_with_template, SmallKind};

/// An answered turn is written as an open one, so an answer that is sent
/// back as it was written continues the state.
const TEMPLATE: &str = "{% for message in messages %}{% if message.role == 'assistant' %}answer={{ message.content }}\n{% else %}[{{ message.role }}]{{ message.content }}\n{% endif %}{% endfor %}{% if add_generation_prompt %}answer={% endif %}";
const OPENING: &str = "answer=";
/// So short that its state fits beside the first request's.
const SYSTEM: &str = "docks.open.at.six";
const FIRST_MESSAGE: &str = "dock.one.takes.the.morning.freight.dock.two.the.evening.freight.dock.three.the.returns.and.dock.four.is.closed.on.sunday.which.one.is.open?";
/// The small models can write an ASCII letter with either of two tokens, so
/// an answer sent back may be other tokens. These letters are two bytes and
/// two tokens each, which can only be written one way.
const ANSWER_GRAMMAR: &str = "start: /[à-ï]{3}/";
const ANSWER_TOKENS: u32 = 6;
const QUESTIONS: [&str; 5] = [FIRST_MESSAGE, "two?", "three?", "four?", "five?"];

/// What the agent of a conversation sends back as an earlier answer.
#[derive(Clone, Copy, PartialEq)]
enum SentBack {
    AsWritten,
    Changed,
}

struct Conversation {
    engine: ModelEngine,
    sent_back: SentBack,
    history: Vec<Message>,
    /// The start of each request.
    starts: Vec<CompletionStart>,
}

impl Conversation {
    fn new(model: &Arc<Model>, prefix_store_bytes: u64, sent_back: SentBack) -> Self {
        let engine = ModelEngine::start(
            Arc::clone(model),
            EngineSettings {
                stored_prefixes: 16,
                prefix_store_bytes,
                ..settings(8192, 1)
            },
        )
        .expect("the engine starts");
        Self {
            engine,
            sent_back,
            history: Vec::new(),
            starts: Vec::new(),
        }
    }

    fn request(&self, question: &str) -> CompletionRequest {
        CompletionRequest {
            history: self.history.clone(),
            sampler_config: SamplerConfig::greedy()
                .with_grammar(GrammarSource::Lark(ANSWER_GRAMMAR.to_string())),
            max_response_tokens: NonZeroU32::new(ANSWER_TOKENS),
            ..request_with_system(SYSTEM, question)
        }
    }

    fn note(&mut self, question: &str, answer: &str) {
        self.history.push(Message::new_user(question.to_string()));
        self.history
            .push(Message::new_assistant(answer.to_string()));
    }

    fn ask(&mut self, question: &str) {
        let answer = answered(&self.engine, self.request(question), OWNER);
        let sent_back = match self.sent_back {
            SentBack::AsWritten => answer.text,
            SentBack::Changed => "-".repeat(ANSWER_TOKENS as usize),
        };
        self.note(question, &sent_back);
        self.starts.push(answer.start);
    }

    fn message_end(&self, request: usize) -> u32 {
        self.starts[request].prompt_tokens - OPENING.len() as u32
    }
}

/// The bytes of a state of `tokens` tokens, and of its save point.
pub(super) fn bytes_of(model: &Model, tokens: u32) -> (u64, u64) {
    let mut context =
        SharedStepContext::new(model, 8192, NonZeroU32::MIN).expect("a context is made");
    let text = context
        .tokens_of_text(&"a".repeat(tokens as usize))
        .expect("the text is tokenized");
    context
        .run_step(&[StepEntry {
            sequence: 0,
            first_position: 0,
            tokens: &text[..tokens as usize],
            logits: LogitsWanted::None,
        }])
        .expect("the tokens are read");
    (
        context.sequence_state_bytes(0).expect("a size"),
        context.rewind_point_bytes(0).expect("a size"),
    )
}

/// The models with a store that holds the state of the last of
/// [`QUESTIONS`] alone, and none of them with its save point.
fn models_with_a_tight_store() -> impl Iterator<Item = (SmallKind, Arc<Model>, u64)> {
    SmallKind::AT_ITS_END_ONLY.into_iter().map(|kind| {
        let model = model_with_template(kind, TEMPLATE);
        let mut roomy = Conversation::new(&model, 256 << 20, SentBack::AsWritten);
        for question in QUESTIONS {
            roomy.ask(question);
        }
        let ends = [&roomy.starts[0], &roomy.starts[QUESTIONS.len() - 1]]
            .map(|start| start.prompt_tokens + ANSWER_TOKENS);
        let (first_state, save_point) = bytes_of(&model, ends[0]);
        let (limit, _) = bytes_of(&model, ends[1]);
        assert!(
            first_state + save_point > limit,
            "{kind:?}: {first_state} and {save_point} bytes fit {limit}"
        );
        (kind, model, limit)
    })
}

#[test]
fn a_chat_whose_answers_come_back_as_written_reads_none_again() {
    const EMPTIED_BEFORE: usize = 2;
    for (kind, model, limit) in models_with_a_tight_store() {
        let mut chat = Conversation::new(&model, limit, SentBack::AsWritten);
        for (index, question) in QUESTIONS.into_iter().enumerate() {
            if index == EMPTIED_BEFORE {
                chat.engine.forget_owner(OWNER);
            }
            chat.ask(question);
            let started_at = chat.starts[index].cached_tokens;
            if index == 0 || index == EMPTIED_BEFORE {
                assert_eq!(started_at, 0, "{kind:?}");
            } else {
                // The last token of an answer is chosen and not read.
                let read_before = chat.starts[index - 1].prompt_tokens + ANSWER_TOKENS - 1;
                assert!(
                    started_at >= read_before,
                    "{kind:?}: request {index} started at {started_at} of {read_before}"
                );
            }
        }
    }
}

#[test]
fn an_agent_that_changes_its_answers_reads_only_its_first_message_again() {
    for (kind, model, limit) in models_with_a_tight_store() {
        let mut agent = Conversation::new(&model, limit, SentBack::Changed);
        for question in QUESTIONS {
            agent.ask(question);
        }
        let head = format!("[system]{SYSTEM}\n").len() as u32;
        let (first_state, _) = bytes_of(&model, agent.starts[0].prompt_tokens + ANSWER_TOKENS);
        let (state_at_the_head, _) = bytes_of(&model, head);
        if first_state + state_at_the_head <= limit {
            assert!(
                agent.starts[1].cached_tokens >= head,
                "{kind:?}: the second request started at {}",
                agent.starts[1].cached_tokens
            );
        }
        for request in 2..QUESTIONS.len() {
            assert_eq!(
                agent.starts[request].cached_tokens,
                agent.message_end(request - 1),
                "{kind:?}: request {request}"
            );
        }
    }
}

#[test]
fn a_caller_that_leaves_a_tight_store_goes_on_from_its_save_point() {
    for (kind, model, limit) in models_with_a_tight_store() {
        let mut chat = Conversation::new(&model, limit, SentBack::AsWritten);
        let endless = CompletionRequest {
            sampler_config: request_that_runs_to_its_limit(ANSWER_TOKENS).sampler_config,
            max_response_tokens: NonZeroU32::new(2048),
            ..chat.request(QUESTIONS[0])
        };
        let mut running = chat.engine.complete(endless, RequestClass::Standard);
        let start = running
            .completion
            .started
            .blocking_recv()
            .expect("the engine is up")
            .expect("the request starts");
        running.completion.stream.blocking_next_token();
        chat.engine.cancel(running.request);
        chat.starts.push(start);
        chat.note(QUESTIONS[0], "never.mind");

        chat.ask(QUESTIONS[1]);
        assert_eq!(
            chat.starts[1].cached_tokens,
            chat.message_end(0),
            "{kind:?}"
        );
    }
}
