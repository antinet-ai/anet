//! How a request's conversation is rendered so that it can go on from what
//! is stored of it: with one time throughout, with the day it began on
//! (specs/0176, RDO-6 to RDO-8), and with where its newest message ends
//! (RDO-2).

use std::sync::Arc;

use anet_engine::ConversationMark;
use tracing::warn;

use super::EngineThread;
use crate::chat::{CompletionRequest, Message, Role};
use crate::engine_request::position_keys_of;
use crate::errors::EngineRequestError;
use crate::template::{ChatTemplate, ChatTemplateContext};
use crate::template_clock::{RenderingTime, TemplateClock};
use crate::tokenizer::TokenizerChunks;
use crate::tool_conversation::{role_of, MessageRole};

/// How long after it was first rendered a conversation keeps its date.
const LONGEST_TIME_KEPT_SECONDS: i64 = 86_400;

/// How many earlier times that give another text are tried for a request.
const MOST_EARLIER_TIMES_TRIED: usize = 2;

const DAY_FORMAT: &str = "%Y-%m-%d";

/// Tells the present time, once for each request.
pub(crate) type WallClock = Arc<dyn Fn() -> RenderingTime + Send + Sync>;

pub(crate) fn system_clock() -> WallClock {
    Arc::new(RenderingTime::now)
}

/// A conversation as the model reads it.
pub(super) struct RenderedConversation {
    pub(super) prompt: TokenizerChunks,
    /// Where its newest message ends, `None` where no later request is
    /// served by it.
    pub(super) message_end: Option<u32>,
}

impl RenderedConversation {
    pub(super) fn as_sent(prompt: TokenizerChunks) -> Self {
        Self {
            prompt,
            message_end: None,
        }
    }
}

/// The rendering a request is answered from.
pub(super) struct RenderingToAnswer {
    pub(super) prompt: TokenizerChunks,
    pub(super) message_end: Option<u32>,
    pub(super) clock: TemplateClock,
    /// The day it was rendered with, where that is not the present one.
    pub(super) earlier_day: Option<String>,
}

impl RenderingToAnswer {
    pub(super) fn conversation_mark(&self) -> Option<ConversationMark> {
        self.message_end.map(|message_end| ConversationMark {
            message_end,
            rendered_at: self.clock.time().seconds(),
        })
    }
}

impl EngineThread<'_> {
    pub(super) fn present_clock(&self) -> TemplateClock {
        TemplateClock::at((self.wall_clock)())
    }

    /// Renders `request` with the present time, or with the time a stored
    /// state of the same conversation was rendered with where that lets it
    /// start later.
    pub(super) fn render_to_answer(
        &self,
        request: &CompletionRequest,
    ) -> Result<RenderingToAnswer, EngineRequestError> {
        let with_the_present = self.render_at(request, self.present_clock())?;
        if request.fresh_context
            || !with_the_present.clock.was_read()
            || !holds_an_earlier_answer(request)
        {
            return Ok(with_the_present);
        }
        let owner = &request.owner;
        let keys = position_keys_of(&with_the_present.prompt);
        if self.prefix_store.holds_the_conversation(owner, &keys) {
            return Ok(with_the_present);
        }
        let present = with_the_present.clock.time();
        let mut latest_start = self.prefix_store.longest_prefix(owner, &keys);
        let mut chosen = with_the_present;
        let mut times_tried = vec![present];
        for seconds in self.prefix_store.conversation_times(owner) {
            if times_tried.len() > MOST_EARLIER_TIMES_TRIED {
                break;
            }
            let time = RenderingTime::from_seconds(seconds);
            let gives_a_text_tried_before = times_tried
                .iter()
                .any(|tried| chosen.clock.reads_the_same(*tried, time));
            if !may_lend_its_time(time, present) || gives_a_text_tried_before {
                continue;
            }
            times_tried.push(time);
            let mut earlier = match self.render_at(request, TemplateClock::at(time)) {
                Ok(earlier) => earlier,
                // With the present time the conversation fits, so the
                // request is answered from that rendering.
                Err(EngineRequestError::Refused(_)) => continue,
                Err(error) => return Err(error),
            };
            let keys = position_keys_of(&earlier.prompt);
            let start = self.prefix_store.longest_prefix(owner, &keys);
            if start > latest_start && self.prefix_store.holds_the_conversation(owner, &keys) {
                latest_start = start;
                earlier.earlier_day = time.written_as(DAY_FORMAT);
                chosen = earlier;
            }
        }
        Ok(chosen)
    }

    fn render_at(
        &self,
        request: &CompletionRequest,
        clock: TemplateClock,
    ) -> Result<RenderingToAnswer, EngineRequestError> {
        let RenderedConversation {
            prompt,
            message_end,
        } = self.render(request, true, &clock)?;
        Ok(RenderingToAnswer {
            prompt,
            message_end,
            clock,
            earlier_day: None,
        })
    }

    /// `prompt` with where its newest message ends. `without_opening` gives
    /// the text of the conversation without the opening of the answer; it
    /// is asked only where a later request is served by the position.
    pub(super) fn with_message_end(
        &self,
        prompt: TokenizerChunks,
        request: &CompletionRequest,
        clock: &TemplateClock,
        without_opening: impl FnOnce() -> Option<String>,
    ) -> Result<RenderedConversation, EngineRequestError> {
        if !self.prefix_store.needs_the_message_end(clock.was_read()) {
            return Ok(RenderedConversation::as_sent(prompt));
        }
        let last_position = (prompt.n_tokens() as u32).saturating_sub(1);
        let text = if request.media.is_empty() {
            without_opening()
        } else {
            None
        };
        let message_end = match text {
            Some(text) => self
                .tokenizer
                .shared_tokens(&prompt, &text)?
                .min(last_position),
            None => last_position,
        };
        Ok(RenderedConversation {
            prompt,
            message_end: (message_end > 0).then_some(message_end),
        })
    }
}

/// The text of `messages` without the opening of the answer, `None` where
/// the template writes a conversation only with it.
pub(super) fn text_without_opening(
    template: &ChatTemplate,
    messages: &[Message],
    context: &ChatTemplateContext,
) -> Option<String> {
    match template.render_without_opening(messages, context) {
        Ok(text) => Some(text),
        Err(error) => {
            // The error's text may quote the conversation.
            warn!(
                kind = ?error.kind(),
                "The chat template cannot be rendered without the opening of the answer, \
                 so the save point is taken one token before the prompt's end"
            );
            None
        }
    }
}

fn may_lend_its_time(time: RenderingTime, present: RenderingTime) -> bool {
    let age = present.seconds().saturating_sub(time.seconds());
    (0..=LONGEST_TIME_KEPT_SECONDS).contains(&age)
}

fn holds_an_earlier_answer(request: &CompletionRequest) -> bool {
    request
        .history
        .iter()
        .any(|message| *message.role() == Role::Assistant)
        || request.tools.as_ref().is_some_and(|conversation| {
            conversation
                .messages
                .iter()
                .any(|message| role_of(message) == MessageRole::Assistant)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_time_is_lent_for_a_day_and_never_from_the_future() {
        let present = RenderingTime::from_seconds(1_000_000);
        let lends = |seconds_ago: i64| {
            may_lend_its_time(
                RenderingTime::from_seconds(present.seconds() - seconds_ago),
                present,
            )
        };
        assert!(lends(0));
        assert!(lends(LONGEST_TIME_KEPT_SECONDS));
        assert!(!lends(LONGEST_TIME_KEPT_SECONDS + 1));
        assert!(!lends(-1));
    }
}
