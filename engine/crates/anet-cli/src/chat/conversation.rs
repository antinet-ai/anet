//! A chat's conversation (TCH-12): the system prompt and the kept turns.

use super::added_connections::UsableConnection;
use antinet::Message;

/// One exchange the next request carries. Reasoning is never kept (TCH-8).
struct Turn {
    user: String,
    assistant: String,
}

#[derive(Default)]
pub struct Conversation {
    system: Option<String>,
    turns: Vec<Turn>,
    /// The connections added since the last kept answer, which the next
    /// message names once (specs/0201, WIC-8).
    connected_since_the_last_answer: Vec<UsableConnection>,
}

impl Conversation {
    pub fn new(system: Option<String>) -> Self {
        Self {
            system: system.filter(|text| !text.is_empty()),
            turns: Vec::new(),
            connected_since_the_last_answer: Vec::new(),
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
        self.connected_since_the_last_answer.clear();
    }

    pub fn holds_an_answer(&self) -> bool {
        !self.turns.is_empty()
    }

    /// What a `connect` or `disconnect` typed at the prompt changed. A model
    /// that answered before a connection was there is told of it with the
    /// next message; one that is gone again is not named.
    pub fn connections_changed(
        &mut self,
        usable_before: &[UsableConnection],
        usable_now: &[UsableConnection],
    ) {
        self.connected_since_the_last_answer
            .retain(|connection| usable_now.contains(connection));
        if !self.holds_an_answer() {
            return;
        }
        for connection in usable_now {
            if !usable_before.contains(connection)
                && !self.connected_since_the_last_answer.contains(connection)
            {
                self.connected_since_the_last_answer
                    .push(connection.clone());
            }
        }
    }

    /// `user` as the model reads it: after one line for each connection
    /// added since the last answer.
    fn as_sent(&self, user: &str) -> String {
        if self.connected_since_the_last_answer.is_empty() {
            return user.to_string();
        }
        let mut sent = String::new();
        for connection in &self.connected_since_the_last_answer {
            sent.push_str(&connection.line());
            sent.push('\n');
        }
        sent.push('\n');
        sent.push_str(user);
        sent
    }

    /// A finished or stopped exchange joins the conversation only when the
    /// answer holds something, so the model never sees an empty turn. The
    /// message is kept as it was sent, so the line about a new connection
    /// stands in the conversation once and the next request starts as this
    /// one did.
    pub fn keep(&mut self, user: &str, assistant: String) {
        if assistant.is_empty() {
            return;
        }
        let user = self.as_sent(user);
        self.connected_since_the_last_answer.clear();
        self.turns.push(Turn { user, assistant });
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
        messages.push(Message::user(self.as_sent(user)));
        messages
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::added_connections::usable;
    use antinet::Role;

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

    const LEDGERLINE_LINE: &str = "[anet: the folder \"ledgerline\" has been connected to this conversation since the last answer. Its tools can be called now.]";

    #[test]
    fn a_connection_added_after_an_answer_is_named_once_before_the_next_message() {
        let ledgerline = usable("folder", "ledgerline");
        let mut conversation = Conversation::new(None);
        conversation.keep("explain this project", "Which project?".to_string());
        conversation.connections_changed(&[], std::slice::from_ref(&ledgerline));
        let asked_again = format!("{LEDGERLINE_LINE}\n\nexplain this project");
        assert_eq!(
            shape(&conversation.messages_with("explain this project")),
            [
                (Role::User, "explain this project"),
                (Role::Assistant, "Which project?"),
                (Role::User, asked_again.as_str()),
            ]
        );
        // A request that failed or was stopped before any answer keeps
        // nothing, so the next message still says it.
        conversation.keep("explain this project", String::new());
        assert_eq!(
            shape(&conversation.messages_with("again"))[2],
            (Role::User, format!("{LEDGERLINE_LINE}\n\nagain").as_str())
        );
        conversation.keep("explain this project", "A ledger.".to_string());
        assert_eq!(
            shape(&conversation.messages_with("and its tests?")),
            [
                (Role::User, "explain this project"),
                (Role::Assistant, "Which project?"),
                (Role::User, asked_again.as_str()),
                (Role::Assistant, "A ledger."),
                (Role::User, "and its tests?"),
            ]
        );
        // The same connection set again changes nothing.
        conversation.connections_changed(
            std::slice::from_ref(&ledgerline),
            std::slice::from_ref(&ledgerline),
        );
        assert_eq!(
            shape(&conversation.messages_with("x"))[4],
            (Role::User, "x")
        );
    }

    #[test]
    fn each_connection_added_has_its_own_line_and_one_removed_again_has_none() {
        let ledgerline = usable("folder", "ledgerline");
        let orders = usable("database", "orders");
        let mut conversation = Conversation::new(None);
        conversation.keep("hello", "Hello.".to_string());
        conversation.connections_changed(&[], std::slice::from_ref(&ledgerline));
        conversation.connections_changed(
            std::slice::from_ref(&ledgerline),
            &[ledgerline.clone(), orders.clone()],
        );
        let both = format!("{LEDGERLINE_LINE}\n{}\n\nwhat is here?", orders.line());
        assert_eq!(
            shape(&conversation.messages_with("what is here?"))[2],
            (Role::User, both.as_str())
        );
        conversation.connections_changed(
            &[ledgerline.clone(), orders.clone()],
            std::slice::from_ref(&orders),
        );
        let one = format!("{}\n\nwhat is here?", orders.line());
        assert_eq!(
            shape(&conversation.messages_with("what is here?"))[2],
            (Role::User, one.as_str())
        );
    }

    #[test]
    fn a_conversation_without_an_answer_and_a_cleared_one_say_nothing_of_a_connection() {
        let ledgerline = usable("folder", "ledgerline");
        let mut conversation = Conversation::new(None);
        conversation.connections_changed(&[], std::slice::from_ref(&ledgerline));
        assert_eq!(
            shape(&conversation.messages_with("explain this project")),
            [(Role::User, "explain this project")]
        );
        conversation.keep("hello", "Hello.".to_string());
        conversation.connections_changed(&[], std::slice::from_ref(&ledgerline));
        conversation.clear();
        assert!(!conversation.holds_an_answer());
        assert_eq!(
            shape(&conversation.messages_with("explain this project")),
            [(Role::User, "explain this project")]
        );
    }
}
