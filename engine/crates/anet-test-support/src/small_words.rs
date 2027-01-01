//! The vocabulary, the chat template and the context length of the small
//! models with random weights that the engine's tests write, so that every
//! such file can hold a conversation with the engine (specs/0173;
//! specs/0192, FAM-7).

/// The longest context a small model says it was trained for.
pub const CONTEXT_LENGTH: u32 = 16_384;

pub const CHAT_TEMPLATE: &str = "{% for message in messages %}{{ message['role'] }}: \
{{ message['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}";

pub const NORMAL_TOKEN: i32 = 1;
pub const UNKNOWN_TOKEN: i32 = 2;
pub const CONTROL_TOKEN: i32 = 3;
pub const USER_DEFINED_TOKEN: i32 = 4;
pub const BYTE_TOKEN: i32 = 6;

/// The token a text begins with and the one it ends with.
pub const BEGINNING_TOKEN: u32 = 1;
pub const END_TOKEN: u32 = 2;

/// The tokens of a sentence-piece vocabulary, each with its type.
pub struct SmallVocabulary {
    pub tokens: Vec<String>,
    pub token_types: Vec<i32>,
}

/// The marks of a text's beginning and end, every byte, the word mark and
/// the printable ASCII letters, then `further` tokens, each with its type.
pub fn small_vocabulary(further: &[(&str, i32)]) -> SmallVocabulary {
    let mut tokens = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
    let mut token_types = vec![UNKNOWN_TOKEN, CONTROL_TOKEN, CONTROL_TOKEN];
    for byte in 0..=255u8 {
        tokens.push(format!("<0x{byte:02X}>"));
        token_types.push(BYTE_TOKEN);
    }
    tokens.push("\u{2581}".to_string());
    token_types.push(NORMAL_TOKEN);
    for letter in b'!'..=b'~' {
        tokens.push(char::from(letter).to_string());
        token_types.push(NORMAL_TOKEN);
    }
    for (text, token_type) in further {
        tokens.push((*text).to_string());
        token_types.push(*token_type);
    }
    SmallVocabulary {
        tokens,
        token_types,
    }
}
