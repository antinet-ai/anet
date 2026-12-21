//! A chat's conversation and what a typed line asks for (TCH-11, TCH-12):
//! the system prompt, the kept turns, and the commands.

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

#[derive(Debug, PartialEq, Eq)]
pub enum Command<'line> {
    /// A message to send, without the line's surrounding blanks.
    Say(&'line str),
    /// A blank line: the prompt again.
    Empty,
    Bye,
    Clear,
    Help,
    /// `/system`'s text; empty removes the prompt.
    System(&'line str),
    /// A `/word` that names no command; nothing is sent.
    Unknown(&'line str),
}

/// A line is a command only when its very first character is `/`, so a
/// message about a path can be sent by starting it with a space.
pub fn parse_line(line: &str) -> Command<'_> {
    let line = line.trim_end_matches(['\r', '\n']);
    let Some(after_slash) = line.strip_prefix('/') else {
        let text = line.trim();
        return if text.is_empty() {
            Command::Empty
        } else {
            Command::Say(text)
        };
    };
    let word_end = after_slash
        .find(char::is_whitespace)
        .unwrap_or(after_slash.len());
    let word = &line[..word_end + 1];
    let rest = after_slash[word_end..].trim();
    match word {
        "/bye" => Command::Bye,
        "/clear" => Command::Clear,
        "/help" => Command::Help,
        "/system" => Command::System(rest),
        _ => Command::Unknown(word),
    }
}

#[cfg(not(windows))]
const END_OF_INPUT: &str = "Ctrl-D";
#[cfg(windows)]
const END_OF_INPUT: &str = "Ctrl-Z then Enter";

/// `/help`'s list.
pub fn help_text() -> String {
    format!(
        "/bye            end the chat ({END_OF_INPUT} does too)\n\
         /clear          forget the conversation; the system prompt stays\n\
         /system <text>  set the system prompt; /system alone removes it\n\
         /help           show this list\n\
         Ctrl-C stops a reply. A line that starts with a space is sent as it is, even when a / follows.\n"
    )
}

/// What Ctrl-C at the prompt says (TCH-10).
pub fn how_to_end() -> String {
    format!("(Type /bye or press {END_OF_INPUT} to end the chat.)")
}

#[cfg(test)]
mod tests {
    use super::*;
    use anet_client::Role;

    #[test]
    fn a_line_is_a_command_only_when_it_starts_with_a_slash() {
        assert_eq!(
            parse_line("  hello there \r\n"),
            Command::Say("hello there")
        );
        assert_eq!(parse_line(" \t\n"), Command::Empty);
        assert_eq!(parse_line(""), Command::Empty);
        assert_eq!(parse_line("/bye\n"), Command::Bye);
        assert_eq!(parse_line("/clear"), Command::Clear);
        assert_eq!(parse_line("/help me"), Command::Help);
        assert_eq!(
            parse_line("/system   Answer in French.  \n"),
            Command::System("Answer in French.")
        );
        assert_eq!(parse_line("/system\n"), Command::System(""));
        assert_eq!(parse_line("/exit now"), Command::Unknown("/exit"));
        assert_eq!(parse_line("/systemd"), Command::Unknown("/systemd"));
        assert_eq!(parse_line("/"), Command::Unknown("/"));
        assert_eq!(
            parse_line(" /etc/hosts holds what?"),
            Command::Say("/etc/hosts holds what?")
        );
        assert_eq!(parse_line("/système"), Command::Unknown("/système"));
    }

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
