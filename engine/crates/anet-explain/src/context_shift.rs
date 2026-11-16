//! Shortening a conversation that is longer than the context (specs/0052).

use std::cmp::min;

use crate::chat::{Message, Role};
use crate::errors::{Refusal, RenderError, ShiftError};

/// Drops the oldest turns the shift may drop, measuring the shortened
/// conversation with `rendered_tokens`, until it takes at most half the
/// context (SFT-1). It keeps the system message, the first exchange and the
/// last two user messages with what follows them. A conversation still
/// longer than the context is refused (SFT-2).
pub(crate) fn shifted_messages(
    messages: &[Message],
    context_tokens: u32,
    conversation_has_media: bool,
    rendered_tokens: impl Fn(&[Message]) -> Result<usize, RenderError>,
) -> Result<Vec<Message>, ShiftError> {
    if conversation_has_media {
        return Err(ShiftError::MediaInHistory);
    }
    let target_token_size = (context_tokens / 2) as usize;
    let mut messages = messages.to_vec();
    let too_long = |tokens: usize| {
        ShiftError::Refused(Refusal::ConversationTooLong {
            tokens: tokens as u64,
            context: context_tokens,
        })
    };

    let system_end = match messages.first() {
        Some(first) if matches!(first.role(), Role::System) => 1,
        _ => 0,
    };
    let droppable = next_user_message(&messages, system_end).and_then(|first_user| {
        let first_deletable = next_user_message(&messages, first_user + 1)?;
        let last_deletable = start_of_last_user_messages(&messages, 2)?.checked_sub(1)?;
        Some((first_deletable, last_deletable))
    });
    let Some((first_deletable_index, mut last_deletable_index)) = droppable else {
        // Nothing may be dropped, so the conversation stays as long as it
        // is, which is longer than the context.
        return Err(too_long(rendered_tokens(&messages)?));
    };

    // Two is the smallest number of messages we can delete as we need to
    // preserve the message structure; the count doubles each step.
    let mut messages_to_delete = 2;
    let mut tokens = rendered_tokens(&messages)?;
    while first_deletable_index <= last_deletable_index && tokens > target_token_size {
        let target_delete_index = min(
            first_deletable_index + messages_to_delete - 1,
            last_deletable_index,
        );
        // The message before the next user message, so the history keeps
        // its user-then-assistant shape.
        // A user message always follows: the last two are never dropped.
        let next_user = next_user_message(&messages, target_delete_index + 1)
            .ok_or(ShiftError::Turns("no user message after the turns to drop"))?;
        let delete_index = min(next_user - 1, last_deletable_index);
        messages.drain(first_deletable_index..=delete_index);
        messages_to_delete *= 2;
        // The first droppable index is at least one past the first user
        // message, so this never goes below it.
        last_deletable_index -= delete_index - first_deletable_index + 1;
        tokens = rendered_tokens(&messages)?;
    }

    if tokens > context_tokens as usize {
        return Err(too_long(tokens));
    }
    Ok(messages)
}

fn next_user_message(messages: &[Message], start_index: usize) -> Option<usize> {
    messages[start_index..]
        .iter()
        .position(|message| message.role() == &Role::User)
        .map(|position| position + start_index)
}

fn start_of_last_user_messages(messages: &[Message], count: usize) -> Option<usize> {
    let user_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(_, message)| message.role() == &Role::User)
        .map(|(index, _)| index)
        .collect();
    (user_indices.len() >= count).then(|| user_indices[user_indices.len() - count])
}
