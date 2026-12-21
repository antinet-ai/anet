//! A chat's conversation (TCH-12): the system prompt and the kept turns.

use anet_client::Message;

/// One exchange the next request carries. Reasoning is never kept (TCH-8).
struct Turn {
    user: String,
    assistant: String,
}

#[derive(Default)]
pub struct Conversation {
    system: Option<String>,
    turns: Vec<Turn>,
}

impl Conversation {
    pub fn new(system: Option<String>) -> Self {
        Self {
            system: system.filter(|text| !text.is_empty()),
            turns: Vec::new(),
        }
    }

    /// The system prompt the next request starts with; an empty text
    /// removes it.
    pub fn set_system(&mut self, text: &str) {
        self.system = (!text.is_empty()).then(|| text.to_string());
    }

    /// Forgets every turn and keeps the system prompt.
    pub fn clear(&mut self) {
        self.turns.clear();
    }

    /// A finished or stopped exchange joins the conversation only when the
    /// answer holds something, so the model never sees an empty turn.
    pub fn keep(&mut self, user: &str, assistant: String) {
        if assistant.is_empty() {
            return;
        }
        self.turns.push(Turn {
            user: user.to_string(),
            assistant,
        });
    }

    /// The request's messages: the system prompt, every kept turn in order,
    /// then `user`.
    pub fn messages_with(&self, user: &str) -> Vec<Message> {
        let mut messages = Vec::with_capacity(self.turns.len() * 2 + 2);
        if let Some(system) = &self.system {
            messages.push(Message::system(system.as_str()));
        }
        for turn in &self.turns {
            messages.push(Message::user(turn.user.as_str()));
            messages.push(Message::assistant(turn.assistant.as_str()));
        }
        messages.push(Message::user(user));
        messages
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anet_client::Role;

    fn shape(messages: &[Message]) -> Vec<(Role, &str)> {
        messages
            .iter()
            .map(|message| (message.role, message.content.as_deref().unwrap()))
            .collect()
    }

    #[test]
    fn clear_keeps_the_system_prompt_and_system_replaces_or_removes_it() {
        let mut conversation = Conversation::new(Some("Be brief.".to_string()));
        conversation.keep("one", "1".to_string());
        conversation.keep("two", String::new());
        conversation.keep("three", "3".to_string());
        assert_eq!(
            shape(&conversation.messages_with("four")),
            [
                (Role::System, "Be brief."),
                (Role::User, "one"),
                (Role::Assistant, "1"),
                (Role::User, "three"),
                (Role::Assistant, "3"),
                (Role::User, "four"),
            ]
        );
        conversation.clear();
        assert_eq!(
            shape(&conversation.messages_with("again")),
            [(Role::System, "Be brief."), (Role::User, "again")]
        );
        conversation.set_system("Answer in French.");
        assert_eq!(
            shape(&conversation.messages_with("x"))[0],
            (Role::System, "Answer in French.")
        );
        conversation.set_system("");
        assert_eq!(shape(&conversation.messages_with("x")), [(Role::User, "x")]);
        assert_eq!(
            shape(&Conversation::new(Some(String::new())).messages_with("x")),
            [(Role::User, "x")]
        );
    }
}
