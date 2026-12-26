//! Whatever a format's grammar lets a model write, its reader reads (specs/0170, TCL-3 and TCL-4):
//! texts are made at random by walking through the grammar, with a taste for quotes, escapes and
//! control characters.

use std::collections::HashSet;

use anet_lm::tool_format::{ToolAnswerReader, ToolFormat};
use serde_json::{json, Value};

use super::*;
use crate::call_reader::{CallReader, CallStart};
use crate::tool_templates::{
    MARKED_TEMPLATE, PYTHON_STYLE_TEMPLATE, TAGGED_TEMPLATE, UNMARKED_TEMPLATE,
};

const HURRY_AFTER_BYTES: usize = 120;
const MOST_STEPS: usize = 1500;
const WIDE: [&str; 6] = ["é", "ı", "中", "🙂", "\u{85}", "\u{2028}"];

/// xorshift64*, so a failure comes back with its seed.
struct Random(u64);

impl Random {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % limit
    }

    fn one_in(&mut self, count: usize) -> bool {
        self.below(count) == 0
    }
}

/// The token of each byte.
pub(super) fn byte_tokens(model: &LmModel) -> Vec<LmToken> {
    let mut tokens: Vec<Option<LmToken>> = vec![None; 256];
    for token in (0..model.n_vocab()).map(LmToken) {
        if let Ok([byte]) = model.token_to_piece_bytes(token, 64, true, None).as_deref() {
            tokens[usize::from(*byte)].get_or_insert(token);
        }
    }
    tokens
        .into_iter()
        .map(|token| token.expect("a token for every byte"))
        .collect()
}

/// The fixed words of a grammar, which a walk would seldom hit letter by letter.
fn words_of(grammar: &str) -> Vec<String> {
    let mut words = HashSet::new();
    let mut characters = grammar.chars();
    while let Some(character) = characters.next() {
        let end = match character {
            '"' => '"',
            '[' => ']',
            _ => continue,
        };
        let mut word = String::new();
        while let Some(next) = characters.next().filter(|next| *next != end) {
            word.push(match next {
                '\\' => match characters.next().expect("an escaped character") {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    other => other,
                },
                other => other,
            });
        }
        if end == '"' && word.len() > 1 {
            // A walk goes on in a marker it has begun only at its next wide character.
            let wide = word.char_indices().filter(|(_, c)| !c.is_ascii());
            words.extend(wide.map(|(start, _)| word[start..].to_string()));
            words.insert(word);
        }
    }
    let mut words: Vec<String> = words.into_iter().collect();
    words.sort();
    words
}

enum WalkEnd {
    TooLong,
    /// The grammar takes nothing after this text and does not let it end.
    NoWayOn(String),
}

struct Walk<'model> {
    model: &'model LmModel,
    bytes: &'model [LmToken],
    words: &'model [String],
    constraint: CallConstraint,
    random: Random,
    written: String,
}

impl Walk<'_> {
    fn write_if_accepted(&mut self, text: &str) -> bool {
        let tokens: Vec<LmToken> = text
            .bytes()
            .map(|byte| self.bytes[usize::from(byte)])
            .collect();
        let accepted = self.constraint.accepted_run(&tokens).expect("an answer");
        if accepted < tokens.len() {
            return false;
        }
        for token in tokens {
            self.constraint.advance(token).expect("an accepted token");
        }
        self.written.push_str(text);
        true
    }

    fn write_a_word(&mut self) -> bool {
        let first = self.random.below(self.words.len().max(1));
        let words = self.words;
        words
            .iter()
            .cycle()
            .skip(first)
            .take(words.len())
            .any(|word| self.write_if_accepted(word))
    }

    fn one_of(&mut self, characters: &[char]) -> Option<char> {
        (!characters.is_empty()).then(|| characters[self.random.below(characters.len())])
    }

    /// A text the grammar accepts from its start to its end.
    fn whole(mut self) -> Result<String, WalkEnd> {
        for _ in 0..MOST_STEPS {
            let mut candidates: Vec<LmToken> = self.bytes[1..128].to_vec();
            candidates.push(self.model.token_eos());
            let mut candidates = LmTokenDataArray::new(
                candidates
                    .into_iter()
                    .map(|token| LmTokenData::new(token, 0.0, 0.0))
                    .collect(),
                false,
            );
            self.constraint.mask(&mut candidates).expect("an answer");
            let mut may_end = false;
            let mut allowed = Vec::new();
            for candidate in &candidates.data {
                if candidate.logit() == f32::NEG_INFINITY {
                    continue;
                }
                match self.bytes.iter().position(|token| *token == candidate.id()) {
                    Some(byte) => allowed.push(char::from(byte as u8)),
                    None => may_end = true,
                }
            }
            let hurries = self.written.len() > HURRY_AFTER_BYTES;
            if may_end && (hurries || allowed.is_empty() || self.random.one_in(3)) {
                return Ok(self.written);
            }
            if allowed.is_empty() {
                if self.write_a_word() {
                    continue;
                }
                return Err(WalkEnd::NoWayOn(self.written));
            }

            let of_those = |wanted: &dyn Fn(char) -> bool| -> Vec<char> {
                allowed.iter().copied().filter(|c| wanted(*c)).collect()
            };
            let closing = of_those(&|character| "\"')]}".contains(character));
            if ((hurries && self.random.one_in(2)) || self.random.one_in(10)) && self.write_a_word()
            {
                continue;
            }
            if self.random.one_in(12) {
                let wide = WIDE[self.random.below(WIDE.len())];
                if self.write_if_accepted(wide) {
                    continue;
                }
            }
            let next = if hurries || self.random.one_in(6) {
                self.one_of(&closing)
            } else if self.random.one_in(5) {
                self.one_of(&of_those(&|character| character == '\\'))
            } else if self.random.one_in(8) {
                self.one_of(&of_those(&|character| character.is_ascii_control()))
            } else {
                None
            };
            let next = match next {
                Some(next) => next,
                None => self.one_of(&allowed).expect("one is allowed"),
            };
            assert!(self.write_if_accepted(next.encode_utf8(&mut [0; 4])));
        }
        Err(WalkEnd::TooLong)
    }
}

pub(super) fn tool(name: &str, properties: Value) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": "Works with notes",
            "parameters": { "type": "object", "properties": properties }
        }
    })
}

fn tools() -> Value {
    json!([
        tool(
            "note",
            json!({
                "text": { "type": "string" },
                "text_after": { "type": "string" },
                "line": { "type": "integer" },
                "share": { "type": "number" },
                "done": { "type": "boolean" }
            })
        ),
        tool(
            "note_tags",
            json!({
                "tags": { "type": "array", "items": { "type": "string" } },
                "more": { "type": "object" },
                "any": {}
            })
        ),
        tool("notes", json!({})),
    ])
}

/// The library's rendering of a conversation, or `None` where the template does not take it.
fn rendered(template: &str, choice: &str, several_calls: bool) -> Option<Value> {
    rendered_with(&tools(), template, choice, several_calls)
}

pub(super) fn rendered_with(
    tools: &Value,
    template: &str,
    choice: &str,
    several_calls: bool,
) -> Option<Value> {
    let format = ToolFormat::new(template, "<s>", "</s>").expect("the template is read");
    let request = json!({
        "messages": [{ "role": "user", "content": "Tidy my notes." }],
        "tools": tools,
        "tool_choice": choice,
        "parallel_tool_calls": several_calls,
        "enable_thinking": true,
        "template_variables": {},
        "time": 1_766_577_600
    });
    let rendered = format.render(&request.to_string()).ok()?;
    Some(serde_json::from_str(&rendered).expect("the library returns JSON"))
}

pub(super) fn is_read(rendered: &Value, answer: &str) -> bool {
    let reader = ToolAnswerReader::new(
        rendered["format_id"].as_i64().expect("a number") as i32,
        rendered["generation_prompt"].as_str().expect("a text"),
        rendered["parser"].as_str().expect("a text"),
    )
    .expect("the reader is built");
    let mut reader = CallReader::new(reader, CallStart::Message);
    reader.push_written(answer);
    reader.note_call_message();
    reader.finish(false).is_ok()
}

/// What the reader refused among `walks` texts of each kind of answer.
fn refused_texts(model: &LmModel, template: &str, walks: u64) -> Vec<String> {
    let bytes = byte_tokens(model);
    let mut refused = Vec::new();
    let mut kinds_walked = 0;
    for (choice, several) in [("auto", true), ("auto", false), ("required", true)] {
        let Some(rendered) = rendered(template, choice, several) else {
            continue;
        };
        let text = |key: &str| rendered[key].as_str().expect("a text").to_string();
        let calls = RenderedCalls {
            grammar: text("grammar"),
            triggers: Vec::new(),
            generation_prompt: text("generation_prompt"),
        };
        if calls.grammar.is_empty() {
            continue;
        }
        kinds_walked += 1;
        let words = words_of(&calls.grammar);
        let mut finished = 0;
        for seed in 1..=walks {
            let constraint = if rendered["grammar_lazy"] == true {
                CallConstraint::from_grammar_text(model, &calls.grammar)
            } else {
                CallConstraint::from_the_first_token(model, &calls, &[])
            };
            let constraint = match constraint {
                Ok(constraint) => constraint,
                Err(error) => {
                    refused.push(format!("{choice}: the grammar is not taken: {error}"));
                    break;
                }
            };
            let walk = Walk {
                model,
                bytes: &bytes,
                words: &words,
                constraint,
                random: Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                written: String::new(),
            };
            let written = match walk.whole() {
                Ok(written) => written,
                Err(WalkEnd::TooLong) => continue,
                Err(WalkEnd::NoWayOn(written)) => {
                    refused.push(format!("{choice}, seed {seed}: no way on from {written:?}"));
                    continue;
                }
            };
            finished += 1;
            if !is_read(&rendered, &written) {
                refused.push(format!(
                    "{choice}, several {several}, seed {seed}: {written:?}"
                ));
            }
        }
        // Where a call is a must, a format may let the model think before it,
        // and most walks never get out of that.
        if finished * 10 <= walks {
            refused.push(format!(
                "{choice}: only {finished} of {walks} walks came to an end"
            ));
        }
    }
    if kinds_walked == 0 {
        refused.push("no grammar to walk through".to_string());
    }
    refused
}

#[test]
fn whatever_the_grammar_of_a_format_accepts_its_reader_reads() {
    let model = crate::small_models::model_with_tokens(&[]);
    for template in [
        MARKED_TEMPLATE,
        UNMARKED_TEMPLATE,
        PYTHON_STYLE_TEMPLATE,
        TAGGED_TEMPLATE,
    ] {
        let refused = refused_texts(&model.language_model, template, 200);
        assert!(refused.is_empty(), "{}", refused.join("\n"));
    }
}

/// The same for every `.jinja` file of the folder `ANET_TEST_TOOL_TEMPLATES` names.
#[test]
#[ignore = "needs a folder of chat templates"]
fn whatever_the_grammars_of_a_folder_accept_their_readers_read() {
    let folder = std::env::var_os("ANET_TEST_TOOL_TEMPLATES")
        .expect("Set ANET_TEST_TOOL_TEMPLATES to a folder of .jinja files");
    let model = crate::small_models::model_with_tokens(&[]);
    let mut paths: Vec<_> = std::fs::read_dir(folder)
        .expect("the folder is read")
        .map(|entry| entry.expect("an entry").path())
        .filter(|path| path.extension().is_some_and(|kind| kind == "jinja"))
        .collect();
    paths.sort();
    let mut formats_with_refused_texts = 0;
    for path in &paths {
        let template = std::fs::read_to_string(path).expect("a template");
        if crate::own_tool_format::OwnToolFormat::of(&template, "<s>", "</s>").is_none() {
            continue;
        }
        let refused = refused_texts(&model.language_model, &template, 60);
        println!("{}: {} refused", path.display(), refused.len());
        for text in refused.iter().take(3) {
            println!("  {text}");
        }
        formats_with_refused_texts += usize::from(!refused.is_empty());
    }
    assert_eq!(
        formats_with_refused_texts,
        0,
        "of {} templates",
        paths.len()
    );
}

/// What binding a call costs: once when the answer begins, and at every token of a call.
#[test]
#[ignore = "prints times"]
fn how_long_binding_a_call_takes() {
    let path = std::env::var_os("TEST_MODEL").expect("Set TEST_MODEL to a GGUF file");
    let parameters = anet_lm::model::params::LmModelParams::default().with_vocab_only(true);
    let backend = &crate::llm::LM_BACKEND;
    let model = LmModel::load_from_file(backend, path, &parameters).expect("a vocabulary");
    let text = "Buy rye bread, 2 litres of milk and \\\"the good\\\" coffee.\\n".repeat(20);
    for (template, answer) in [
        (
            PYTHON_STYLE_TEMPLATE,
            format!("<|tool_call_start|>[note(text=\"{text}\", share=1.25)]<|tool_call_end|>"),
        ),
        (
            MARKED_TEMPLATE,
            format!(
                "<tool_call>\n{{\"name\": \"note\", \"arguments\": {{\"text\": \"{text}\", \"share\": 1.25}}}}\n</tool_call>"
            ),
        ),
    ] {
        let rendered = rendered(template, "auto", false).expect("a rendering");
        let grammar = rendered["grammar"].as_str().expect("a text");
        for _ in 0..5 {
            let started = std::time::Instant::now();
            let mut constraint =
                CallConstraint::from_grammar_text(&model, grammar).expect("a constraint");
            let built = started.elapsed();
            let tokens = model.str_to_token(&answer, AddBos::Never).expect("tokens");
            let started = std::time::Instant::now();
            for token in &tokens {
                let mut candidates = LmTokenDataArray::new(
                    (0..model.n_vocab())
                        .map(|id| LmTokenData::new(LmToken(id), 0.0, 0.0))
                        .collect(),
                    false,
                );
                constraint.mask(&mut candidates).expect("an answer");
                constraint.advance(*token).expect("an accepted token");
            }
            println!(
                "grammar of {} bytes: built in {built:?}, {:?} for each of {} tokens",
                grammar.len(),
                started.elapsed() / tokens.len() as u32,
                tokens.len()
            );
        }
    }
}
