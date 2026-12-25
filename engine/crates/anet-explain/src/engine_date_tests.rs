//! The date a conversation is rendered with, with a clock that is set
//! (specs/0176, RDO-6 to RDO-8), without tools and with them.

use std::sync::atomic::{AtomicI64, Ordering};

use anet_lm::token::LmToken;
use serde_json::{json, Value};

use super::*;
use crate::engine_thread::WallClock;
use crate::small_models::{model_with_template, SmallKind};
use crate::template_clock::RenderingTime;
use crate::tool_conversation::{ToolChoice, ToolConversation};

const HOUR: i64 = 3_600;
const DAY: i64 = 24 * HOUR;
/// Noon in UTC, on 24 December 2025.
const FIRST_DAY: i64 = 1_766_577_600;

const TEMPLATE: &str = "{{ strftime_now('%Y-%m-%d') }}\n{% if tools %}<tools>{% for tool in tools %}{{ tool | tojson }}{% endfor %}</tools>{% endif %}{% for message in messages %}[{{ message.role }}]{{ message.content or '' }}{% for call in message.tool_calls or [] %}<tool_call>\n{\"name\": \"{{ call.function.name }}\", \"arguments\": {{ call.function.arguments | tojson }}}\n</tool_call>{% endfor %}\n{% endfor %}{% if add_generation_prompt %}answer={% endif %}";

const HEAD: &str = "dock.one.takes.the.morning.freight.and.dock.two.the.evening.freight.";
const ANSWER: &str = "it.is.dock.one";

struct Site {
    engine: ModelEngine,
    now: Arc<AtomicI64>,
    with_tools: bool,
}

impl Site {
    fn new(kind: SmallKind, with_tools: bool) -> Self {
        Self::with_template(kind, with_tools, TEMPLATE, 0)
    }

    /// Whose clock goes on by `seconds_a_reading` each time it is read.
    fn with_template(
        kind: SmallKind,
        with_tools: bool,
        template: &str,
        seconds_a_reading: i64,
    ) -> Self {
        let now = Arc::new(AtomicI64::new(FIRST_DAY));
        let wall_clock: WallClock = {
            let now = Arc::clone(&now);
            Arc::new(move || {
                RenderingTime::from_seconds(now.fetch_add(seconds_a_reading, Ordering::SeqCst))
            })
        };
        let engine = ModelEngine::start_with_clock(
            model_with_template(kind, template),
            EngineSettings {
                stored_prefixes: 32,
                prefix_store_bytes: 512 << 20,
                ..settings(8192, 1)
            },
            None,
            wall_clock,
        )
        .expect("the engine starts");
        Self {
            engine,
            now,
            with_tools,
        }
    }

    fn set_clock(&self, seconds: i64) {
        self.now.store(seconds, Ordering::SeqCst);
    }

    /// The request that asks the last of `questions`, each earlier one
    /// answered with [`ANSWER`].
    fn request(&self, questions: &[&str]) -> CompletionRequest {
        let (question, earlier) = questions.split_last().expect("a question");
        let plain = CompletionRequest {
            history: earlier
                .iter()
                .flat_map(|question| {
                    [
                        Message::new_user((*question).to_string()),
                        Message::new_assistant(ANSWER.to_string()),
                    ]
                })
                .collect(),
            ..request_with_system(&HEAD.repeat(4), question)
        };
        if !self.with_tools {
            return plain;
        }
        let mut messages = vec![json!({ "role": "system", "content": HEAD.repeat(4) })];
        for question in earlier {
            messages.push(json!({ "role": "user", "content": question }));
            messages.push(json!({ "role": "assistant", "content": ANSWER }));
        }
        messages.push(json!({ "role": "user", "content": question }));
        CompletionRequest {
            tools: Some(ToolConversation {
                messages,
                tools: vec![tool()],
                choice: ToolChoice::Auto,
                several_calls: false,
            }),
            ..plain
        }
    }

    fn ask(&self, questions: &[&str]) -> Answer {
        self.ask_as(OWNER, questions)
    }

    fn ask_as(&self, owner: &str, questions: &[&str]) -> Answer {
        answered(&self.engine, self.request(questions), owner)
    }
}

fn tool() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "find_dock",
            "description": "finds a dock",
            "parameters": { "type": "object", "properties": {} }
        }
    })
}

const OPENING_TOKENS: u32 = "answer=".len() as u32;

fn message_end(answer: &Answer) -> u32 {
    answer.start.prompt_tokens - OPENING_TOKENS
}

fn on_every_kind_and_shape(check: impl Fn(&Site)) {
    for_every_kind_and_shape(|kind, with_tools| check(&Site::new(kind, with_tools)));
}

fn for_every_kind_and_shape(check: impl Fn(SmallKind, bool)) {
    for kind in [
        SmallKind::Full,
        SmallKind::Window,
        SmallKind::WindowAndRecurrent,
    ] {
        for with_tools in [false, true] {
            println!("{kind:?}, with tools: {with_tools}");
            check(kind, with_tools);
        }
    }
}

/// RDO-6: the clock is read once for each request, so a template that
/// writes the second gives one text in all renderings of it, and the next
/// turn finds what the one before it left.
#[test]
fn a_request_is_rendered_with_one_time_to_the_second() {
    for_every_kind_and_shape(|kind, with_tools| {
        let to_the_second = TEMPLATE.replace("%Y-%m-%d", "%H:%M:%S");
        let site = Site::with_template(kind, with_tools, &to_the_second, 1);
        let turns = ["one?", "two?", "three?"];
        let mut previous: Option<Answer> = None;
        for turn in 0..turns.len() {
            let before = site.now.load(Ordering::SeqCst);
            let answer = site.ask(&turns[..=turn]);
            assert_eq!(site.now.load(Ordering::SeqCst), before + 1);
            if let Some(previous) = &previous {
                assert!(answer.start.cached_tokens >= message_end(previous));
            }
            previous = Some(answer);
        }
    });
}

#[test]
fn a_conversation_carried_over_midnight_keeps_its_date() {
    on_every_kind_and_shape(|site| {
        let first = site.ask(&["one?"]);
        site.set_clock(FIRST_DAY + DAY - HOUR);
        let second = site.ask(&["one?", "two?"]);
        assert!(second.start.cached_tokens >= message_end(&first));
        site.set_clock(FIRST_DAY + DAY);
        let third = site.ask(&["one?", "two?", "three?"]);
        assert!(third.start.cached_tokens >= message_end(&second));
        let fourth = site.ask(&["one?", "two?", "three?", "four?"]);
        assert!(fourth.start.cached_tokens >= message_end(&third));
    });
}

/// RDO-7: the times of the two conversations used last are tried, and no
/// others.
#[test]
fn a_request_is_rendered_with_at_most_two_earlier_times() {
    let to_the_second = TEMPLATE.replace("%Y-%m-%d", "%H:%M:%S");
    for (conversations, is_found) in [(2, true), (3, false)] {
        let site = Site::with_template(SmallKind::Window, false, &to_the_second, 1);
        let first = site.ask(&["a?"]);
        for question in &["b?", "c?"][..conversations - 1] {
            site.ask(&[question]);
        }
        let next = site.ask(&["a?", "two?"]);
        assert_eq!(
            next.start.cached_tokens >= message_end(&first),
            is_found,
            "after {conversations} conversations"
        );
    }
}

#[test]
fn a_new_conversation_with_the_same_head_gets_the_present_date() {
    on_every_kind_and_shape(|site| {
        site.ask(&["one?"]);
        site.set_clock(FIRST_DAY + DAY);
        let new = site.ask(&["another?"]);
        assert!(new.start.cached_tokens < 16);
        let its_second = site.ask(&["another?", "two?"]);
        assert!(its_second.start.cached_tokens >= message_end(&new));

        // The two take turns, and each keeps its own date.
        let old = site.ask(&["one?", "two?"]);
        assert!(old.start.cached_tokens > new.start.cached_tokens);
        let its_third = site.ask(&["another?", "two?", "three?"]);
        assert!(its_third.start.cached_tokens >= message_end(&its_second));
        let old_again = site.ask(&["one?", "two?", "three?"]);
        assert!(old_again.start.cached_tokens >= message_end(&old));
    });
}

#[test]
fn the_date_moves_on_after_a_day() {
    on_every_kind_and_shape(|site| {
        site.ask(&["one?"]);
        site.set_clock(FIRST_DAY + DAY + 1);
        let later = site.ask(&["one?", "two?"]);
        assert!(later.start.cached_tokens < 16);
    });
}

#[test]
fn a_clock_set_back_and_another_principal_lend_nothing() {
    on_every_kind_and_shape(|site| {
        site.ask(&["one?"]);
        site.set_clock(FIRST_DAY + DAY);
        let of_another = site.ask_as(OTHER_OWNER, &["one?", "two?"]);
        assert_eq!(of_another.start.cached_tokens, 0);

        site.set_clock(FIRST_DAY - DAY);
        let set_back = site.ask(&["one?", "two?"]);
        assert!(set_back.start.cached_tokens < 16);
    });
}

/// RDO-7: yesterday's job word for word, which has a state of today by its
/// second request, stays on the present date.
#[test]
fn the_same_job_a_day_later_keeps_the_present_date() {
    on_every_kind_and_shape(|site| {
        site.ask(&["one?"]);
        site.ask(&["one?", "two?"]);
        site.ask(&["one?", "two?", "three?"]);
        site.set_clock(FIRST_DAY + DAY);
        let first = site.ask(&["one?"]);
        assert!(first.start.cached_tokens < 16);
        let second = site.ask(&["one?", "two?"]);
        // With yesterday's date it would have started past the second
        // question.
        assert!(second.start.cached_tokens >= message_end(&first));
        assert!(second.start.cached_tokens < message_end(&second));
    });
}

/// RDO-8.
#[test]
fn a_fresh_context_is_rendered_with_the_present_time() {
    on_every_kind_and_shape(|site| {
        site.ask(&["one?"]);
        site.set_clock(FIRST_DAY + DAY);
        let fresh = CompletionRequest {
            fresh_context: true,
            ..site.request(&["one?", "two?"])
        };
        let fresh = answered(&site.engine, fresh, OWNER);
        assert_eq!(fresh.start.cached_tokens, 0);
        // It left a state of today, so the conversation goes on with it.
        let next = site.ask(&["one?", "two?", "three?"]);
        assert!(next.start.cached_tokens >= message_end(&fresh));
    });
}

/// specs/0173: a measurement's prompts tell the time it gives, whatever the
/// present one is.
#[test]
fn an_engine_started_at_a_time_writes_that_day() {
    let model = model_with_template(SmallKind::Full, TEMPLATE);
    let time = RenderingTime::from_seconds(FIRST_DAY);
    let engine = ModelEngine::start_at(Arc::clone(&model), settings(1024, 1), time)
        .expect("the engine starts");
    let tokens = engine
        .tokens(request("one?", 1))
        .blocking_recv()
        .expect("the engine is up")
        .expect("the prompt is rendered");
    let prompt: Vec<u8> = tokens
        .into_iter()
        .flat_map(|token| {
            let token = LmToken::new(token.expect("a prompt of text"));
            model
                .language_model
                .token_to_piece_bytes(token, 64, true, None)
                .expect("a token of the vocabulary")
        })
        .collect();
    let prompt = String::from_utf8(prompt).expect("a prompt of text");
    let day = time.written_as("%Y-%m-%d").expect("a day");
    assert!(prompt.contains(&format!("{day}\n[user]one?")), "{prompt}");
}
