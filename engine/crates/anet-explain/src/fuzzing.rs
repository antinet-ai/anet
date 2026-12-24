//! What the fuzz targets reach: the reader of raw prompts and of the text
//! around a cursor, over vocabularies written for it (specs/0172, FIM-49).

use anet_lm::model::params::LmModelParams;
use anet_lm::model::LmModel;
use anet_lm::token::LmToken;

use crate::infill::InfillFormat;
use crate::llm::LM_BACKEND;
use crate::small_model_file::{self, Value};
use crate::text_prompt::{TextPrompt, TextPromptReader, VocabularyMarks};
use crate::tokenizer::is_control_token;

const NORMAL: i32 = 1;
const UNKNOWN: i32 = 2;
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;
const BYTE: i32 = 6;
const SPACE: char = '\u{2581}';

/// A vocabulary of single characters, the marks of one family and two
/// ordinary words that spell parts of marks.
pub struct FuzzedVocabulary {
    model: LmModel,
    marks: VocabularyMarks,
    format: InfillFormat,
}

impl FuzzedVocabulary {
    /// One for every infill format, its marks once as control tokens and
    /// once as ordinary ones.
    pub fn every() -> Vec<Self> {
        InfillFormat::names()
            .into_iter()
            .filter_map(InfillFormat::named)
            .flat_map(|format| [CONTROL, USER_DEFINED, NORMAL].map(|kind| Self::new(format, kind)))
            .collect()
    }

    fn new(format: InfillFormat, mark_type: i32) -> Self {
        let mut tokens = vec![
            ("<unk>".to_string(), UNKNOWN),
            ("<s>".to_string(), CONTROL),
            ("</s>".to_string(), CONTROL),
        ];
        tokens.extend((0..=255u8).map(|byte| (format!("<0x{byte:02X}>"), BYTE)));
        tokens.push((SPACE.to_string(), NORMAL));
        tokens.extend((b'!'..=b'~').map(|letter| (char::from(letter).to_string(), NORMAL)));
        tokens.extend(["<|", "fim"].map(|word| (word.to_string(), NORMAL)));
        let marks = [
            Some(format.prefix()),
            Some(format.suffix()),
            format.middle(),
        ];
        tokens.extend(
            marks
                .into_iter()
                .flatten()
                .map(|mark| (mark.text.to_string(), mark_type)),
        );
        let (texts, types): (Vec<String>, Vec<i32>) = tokens.into_iter().unzip();
        let named = |name: &str, value: Value| (name.to_string(), value);
        let scores = vec![0.0; texts.len()];
        let values = [
            named("general.architecture", Value::Text("llama".to_string())),
            named("tokenizer.ggml.model", Value::Text("llama".to_string())),
            named("tokenizer.ggml.tokens", Value::Texts(texts)),
            named("tokenizer.ggml.scores", Value::Floats(scores)),
            named("tokenizer.ggml.token_type", Value::Integers(types)),
            named("tokenizer.ggml.bos_token_id", Value::Unsigned(1)),
            named("tokenizer.ggml.eos_token_id", Value::Unsigned(2)),
        ];
        let path = std::env::temp_dir().join(format!(
            "anet-fuzzed-vocabulary-{}-{mark_type}-{}.gguf",
            format.name(),
            std::process::id()
        ));
        small_model_file::write(&path, &values, &[]);
        let parameters = LmModelParams::default().with_vocab_only(true);
        let model = LmModel::load_from_file(&LM_BACKEND, &path, &parameters);
        std::fs::remove_file(&path).expect("the vocabulary's file is removed");
        let model = model.expect("the vocabulary loads");
        let marks = VocabularyMarks::of(&model).expect("the marks are found");
        Self {
            model,
            marks,
            format,
        }
    }

    fn tokens(&self, prompt: &TextPrompt) -> Option<Vec<LmToken>> {
        let reader = TextPromptReader {
            model: &self.model,
            marks: &self.marks,
        };
        reader.tokens(prompt).ok()
    }

    fn text(&self, tokens: &[LmToken]) -> String {
        let bytes: Vec<u8> = tokens
            .iter()
            .flat_map(|token| {
                self.model
                    .token_to_piece_bytes(*token, 64, true, None)
                    .expect("a token's text is short")
            })
            .collect();
        with_plain_spaces(&String::from_utf8(bytes).expect("the tokens of a text spell a text"))
    }

    fn is_mark_or_control(&self, token: LmToken) -> bool {
        self.marks.tokens().contains(&token) || is_control_token(&self.model, token)
    }

    /// A prompt its sender wrote whole says the same as tokens, and no
    /// token but the first and the marks steers the model.
    pub fn read_raw(&self, text: &str) {
        let prompt = TextPrompt::Raw {
            text: text.to_string(),
        };
        let Some(tokens) = self.tokens(&prompt) else {
            return;
        };
        let (first, rest) = tokens.split_first().expect("the first token");
        assert_eq!(*first, self.model.token_bos());
        assert!(rest.iter().all(|token| {
            !is_control_token(&self.model, *token) || self.marks.tokens().contains(token)
        }));
        let (read, written) = (self.text(rest), with_plain_spaces(text));
        let is_the_same = read == written || read.strip_prefix(' ') == Some(written.as_str());
        let has_two_spellings = self.format.prefix().editors_text.is_some();
        assert!(is_the_same || has_two_spellings, "{written:?} {read:?}");
    }

    /// The text around a cursor stays text, and each mark stands once.
    pub fn read_around(&self, before: &str, after: &str) {
        let prompt = TextPrompt::Around {
            before: before.to_string(),
            after: after.to_string(),
            format: self.format,
        };
        let Some(tokens) = self.tokens(&prompt) else {
            return;
        };
        let marks: Vec<usize> = (1..tokens.len())
            .filter(|index| self.is_mark_or_control(tokens[*index]))
            .collect();
        let [prefix, suffix, middle] = marks[..] else {
            panic!("{} marks in {before:?} {after:?}", marks.len());
        };
        assert_eq!((prefix, middle), (1, tokens.len() - 1));
        assert_eq!(self.text(&tokens[2..suffix]), with_plain_spaces(before));
        assert_eq!(
            self.text(&tokens[suffix + 1..middle]),
            with_plain_spaces(after)
        );
    }
}

fn with_plain_spaces(text: &str) -> String {
    text.replace(SPACE, " ")
}
