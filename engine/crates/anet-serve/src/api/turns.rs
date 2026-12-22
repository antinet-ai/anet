//! The messages of a conversation in the order they came, with system text
//! that arrives after the start given to the model as what the user's side
//! said (specs/0171, CDA-18): joined to the first system message it would
//! change the start of the prompt, and it would let text that arrives later
//! act as the site's own instructions.

use super::types::ApiMessage;
use serde_json::{Value, json};

const BETWEEN: &str = "\n\n";

#[derive(Default)]
pub(super) struct Turns {
    messages: Vec<ApiMessage>,
    /// System text that came where no turn of the user's side was open, and
    /// waits for the next one.
    waiting: Option<String>,
}

impl Turns {
    /// The site's or caller's own instructions, before any turn.
    pub(super) fn starting_with(instructions: Option<String>) -> Self {
        Self {
            messages: instructions
                .map(|text| ApiMessage::text("system", text))
                .into_iter()
                .collect(),
            waiting: None,
        }
    }

    pub(super) fn assistant(&mut self, message: ApiMessage) {
        self.give_waiting_a_turn();
        self.messages.push(message);
    }

    /// The tool results and the text one turn of the user's side holds.
    pub(super) fn user(&mut self, mut turn: Vec<ApiMessage>) {
        if let Some(text) = self.waiting.take() {
            match turn.iter_mut().find(|message| message.role == "user") {
                Some(message) => put_before(message, text),
                None => match turn.last_mut() {
                    Some(result) => join_to_end(result, text),
                    None => turn.push(ApiMessage::text("user", text)),
                },
            }
        }
        self.messages.append(&mut turn);
    }

    /// System text among the turns: the end of the tool result or of the
    /// user's text before it, or else the start of the user's next turn.
    pub(super) fn late_system(&mut self, text: String) {
        if text.is_empty() {
            return;
        }
        if let Some(waiting) = &mut self.waiting {
            waiting.push_str(BETWEEN);
            waiting.push_str(&text);
            return;
        }
        match self.messages.last_mut() {
            Some(message) if matches!(message.role.as_str(), "user" | "tool") => {
                join_to_end(message, text);
            }
            _ => self.waiting = Some(text),
        }
    }

    pub(super) fn into_messages(mut self) -> Vec<ApiMessage> {
        self.give_waiting_a_turn();
        self.messages
    }

    fn give_waiting_a_turn(&mut self) {
        if let Some(text) = self.waiting.take() {
            self.messages.push(ApiMessage::text("user", text));
        }
    }
}

fn join_to_end(message: &mut ApiMessage, text: String) {
    match &mut message.content {
        Value::String(content) => {
            if !content.is_empty() {
                content.push_str(BETWEEN);
            }
            content.push_str(&text);
        }
        Value::Array(parts) => parts.push(text_part(format!("{BETWEEN}{text}"))),
        content => *content = Value::String(text),
    }
}

fn put_before(message: &mut ApiMessage, text: String) {
    match &mut message.content {
        Value::String(content) => *content = format!("{text}{BETWEEN}{content}"),
        Value::Array(parts) => parts.insert(0, text_part(format!("{text}{BETWEEN}"))),
        content => *content = Value::String(text),
    }
}

fn text_part(text: String) -> Value {
    json!({ "type": "text", "text": text })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool_result(text: &str) -> ApiMessage {
        ApiMessage {
            tool_call_id: Some("call".to_string()),
            ..ApiMessage::text("tool", text.to_string())
        }
    }

    fn user(text: &str) -> ApiMessage {
        ApiMessage::text("user", text.to_string())
    }

    fn read(turns: Turns) -> Vec<(String, String)> {
        turns
            .into_messages()
            .into_iter()
            .map(|message| {
                let content = match message.content {
                    Value::String(text) => text,
                    other => other.to_string(),
                };
                (message.role, content)
            })
            .collect()
    }

    fn expected(messages: &[(&str, &str)]) -> Vec<(String, String)> {
        messages
            .iter()
            .map(|(role, text)| (role.to_string(), text.to_string()))
            .collect()
    }

    #[test]
    fn system_text_after_a_tool_result_ends_that_result() {
        let mut turns = Turns::starting_with(Some("Be brief.".to_string()));
        turns.user(vec![user("Fix it.")]);
        turns.assistant(ApiMessage::text("assistant", "Reading.".to_string()));
        turns.user(vec![tool_result("first"), tool_result("second")]);
        turns.late_system("Remember the tests.".to_string());
        turns.late_system("And the notes.".to_string());
        assert_eq!(
            read(turns),
            expected(&[
                ("system", "Be brief."),
                ("user", "Fix it."),
                ("assistant", "Reading."),
                ("tool", "first"),
                ("tool", "second\n\nRemember the tests.\n\nAnd the notes."),
            ])
        );
    }

    #[test]
    fn system_text_beside_the_users_text_joins_it_at_its_place() {
        let mut turns = Turns::default();
        turns.late_system("Before.".to_string());
        turns.late_system("Still before.".to_string());
        turns.user(vec![user("Hello.")]);
        turns.late_system("After.".to_string());
        assert_eq!(
            read(turns),
            expected(&[("user", "Before.\n\nStill before.\n\nHello.\n\nAfter.")])
        );
    }

    #[test]
    fn system_text_after_an_answer_starts_the_next_turn() {
        let mut turns = Turns::default();
        turns.user(vec![user("Hello.")]);
        turns.assistant(ApiMessage::text("assistant", "Hi.".to_string()));
        turns.late_system("Note.".to_string());
        turns.user(vec![user("Go on.")]);
        assert_eq!(
            read(turns),
            expected(&[
                ("user", "Hello."),
                ("assistant", "Hi."),
                ("user", "Note.\n\nGo on."),
            ])
        );
    }

    /// A result has to follow its call, so nothing may come between them.
    #[test]
    fn system_text_between_a_call_and_its_result_ends_the_result() {
        let mut turns = Turns::default();
        turns.user(vec![user("Fix it.")]);
        turns.assistant(ApiMessage::text("assistant", String::new()));
        turns.late_system("Note.".to_string());
        turns.user(vec![tool_result("done")]);
        assert_eq!(read(turns)[2..], expected(&[("tool", "done\n\nNote.")]));
    }

    #[test]
    fn system_text_with_no_users_turn_to_join_is_one_of_its_own() {
        let mut turns = Turns::default();
        turns.user(vec![user("Hello.")]);
        turns.assistant(ApiMessage::text("assistant", "Hi.".to_string()));
        turns.late_system("Note.".to_string());
        turns.assistant(ApiMessage::text("assistant", "Yes?".to_string()));
        turns.late_system("Last.".to_string());
        turns.late_system(String::new());
        assert_eq!(
            read(turns)[2..],
            expected(&[("user", "Note."), ("assistant", "Yes?"), ("user", "Last.")])
        );
    }

    #[test]
    fn system_text_joins_a_turn_that_holds_an_image() {
        let image = json!({ "type": "image_url", "image_url": { "url": "data:" } });
        let with_image = ApiMessage {
            content: json!([image]),
            ..user("")
        };
        let mut turns = Turns::default();
        turns.late_system("Before.".to_string());
        turns.user(vec![with_image]);
        turns.late_system("After.".to_string());
        let messages = turns.into_messages();
        assert_eq!(
            messages[0].content,
            json!([
                { "type": "text", "text": "Before.\n\n" },
                image,
                { "type": "text", "text": "\n\nAfter." },
            ])
        );
    }
}
