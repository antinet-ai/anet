//! Grammars as the engine runs them (specs/0063, GRD-7 to GRD-9): a JSON
//! schema or a grammar text is compiled by llguidance against the model's
//! vocabulary into a matcher, which says whether a token may come next
//! and masks the tokens that may not. Compiled
//! grammars are kept per model, so a grammar is compiled once.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, PoisonError};

use anet_lm::model::LmModel;
use anet_lm::token::data_array::LmTokenDataArray;
use anet_lm::token::LmToken;
use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory};
use serde::{Deserialize, Serialize};
use toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie};

use crate::errors::{GrammarEngineError, TokenSelectionError};

/// What a request's answer must follow.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "source", rename_all = "snake_case")]
pub enum GrammarSource {
    /// A grammar in llguidance's grammar format, with the rule `start`.
    Lark(String),
    /// A JSON schema the answer must validate against.
    JsonSchema(serde_json::Value),
}

impl GrammarSource {
    /// Any JSON object.
    pub fn any_json_object() -> Self {
        Self::JsonSchema(serde_json::json!({ "type": "object" }))
    }

    fn top_level_grammar(&self) -> Result<TopLevelGrammar, GrammarEngineError> {
        match self {
            Self::Lark(grammar) => Ok(TopLevelGrammar::from_lark(grammar.clone())),
            Self::JsonSchema(schema) => Ok(TopLevelGrammar::from_json_schema(schema_as_enforced(
                schema,
            )?)),
        }
    }

    fn cache_key(&self) -> Result<u64, GrammarEngineError> {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        match self {
            Self::Lark(grammar) => {
                0u8.hash(&mut hasher);
                grammar.hash(&mut hasher);
            }
            Self::JsonSchema(schema) => {
                1u8.hash(&mut hasher);
                serde_json::to_string(schema)
                    .map_err(|error| GrammarEngineError::Compile(error.to_string()))?
                    .hash(&mut hasher);
            }
        }
        Ok(hasher.finish())
    }
}

/// The key under which a schema can carry llguidance's own options. One
/// of them makes unsupported keywords pass silently, so a schema may not
/// bring the key; the engine sets it.
const ENGINE_OPTIONS_KEY: &str = "x-guidance";

/// Between the parts of a JSON answer: nothing, one space, or a newline
/// with up to twenty spaces or tabs of indentation. Without a bound a
/// model can fill its whole answer with whitespace.
const JSON_WHITESPACE_PATTERN: &str = r"( |\n[ \t]{0,20})?";

/// `schema` with the engine's options: bounded whitespace, and nothing
/// that weakens enforcement.
fn schema_as_enforced(schema: &serde_json::Value) -> Result<serde_json::Value, GrammarEngineError> {
    let serde_json::Value::Object(fields) = schema else {
        return Err(GrammarEngineError::Compile(
            "the schema must be a JSON object".to_string(),
        ));
    };
    if fields.contains_key(ENGINE_OPTIONS_KEY) {
        return Err(GrammarEngineError::Compile(format!(
            "the schema has the key {ENGINE_OPTIONS_KEY:?}, which would change how it is enforced"
        )));
    }
    let mut enforced = fields.clone();
    enforced.insert(
        ENGINE_OPTIONS_KEY.to_string(),
        serde_json::json!({ "whitespace_pattern": JSON_WHITESPACE_PATTERN }),
    );
    Ok(serde_json::Value::Object(enforced))
}

/// Whether llguidance can enforce `schema`, without a model: the schema is
/// compiled against a vocabulary of single bytes. An unsupported keyword
/// or format is an error that names it (GRD-9).
pub fn check_json_schema(schema: &serde_json::Value) -> Result<(), GrammarEngineError> {
    let single_bytes = ApproximateTokEnv::single_byte_env();
    let factory = ParserFactory::new_simple(&single_bytes)
        .map_err(|error| GrammarEngineError::Factory(error.to_string()))?;
    compiled_matcher(&factory, &GrammarSource::JsonSchema(schema.clone())).map(|_| ())
}

fn compiled_matcher(
    factory: &ParserFactory,
    source: &GrammarSource,
) -> Result<Matcher, GrammarEngineError> {
    let matcher = Matcher::new(factory.create_parser(source.top_level_grammar()?));
    match matcher.get_error() {
        Some(error) => Err(GrammarEngineError::Compile(error)),
        None => Ok(matcher),
    }
}

/// The compiled form of one grammar text or schema, with the source it
/// came from, so two sources with one hash are told apart.
struct CompiledGrammar {
    source: GrammarSource,
    unused_matcher: Matcher,
}

/// The grammars of one model: its vocabulary as llguidance reads it, and
/// every grammar compiled against it so far.
pub struct GrammarEngine {
    factory: ParserFactory,
    /// The tokens that end an answer.
    end_tokens: Arc<[u32]>,
    compiled: Mutex<HashMap<u64, Arc<CompiledGrammar>>>,
}

impl std::fmt::Debug for GrammarEngine {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GrammarEngine")
            .field("end_tokens", &self.end_tokens.len())
            .finish_non_exhaustive()
    }
}

impl GrammarEngine {
    /// Reads the whole vocabulary once; every grammar of the model shares
    /// the result.
    pub(crate) fn for_model(model: &LmModel) -> Result<Self, GrammarEngineError> {
        let (token_environment, end_tokens) = token_environment(model)?;
        let mut factory = ParserFactory::new_simple(&token_environment)
            .map_err(|error| GrammarEngineError::Factory(error.to_string()))?;
        factory.quiet();
        Ok(Self {
            factory,
            end_tokens: end_tokens.into(),
            compiled: Mutex::new(HashMap::new()),
        })
    }

    /// Whether `source` is compiled already, so a matcher for it costs no
    /// compile.
    pub(crate) fn is_compiled(&self, source: &GrammarSource) -> Result<bool, GrammarEngineError> {
        let key = source.cache_key()?;
        let compiled = self.compiled.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(compiled
            .get(&key)
            .is_some_and(|grammar| grammar.source == *source))
    }

    /// A fresh constraint for `source`, compiling it when it is new
    /// (GRD-8). The lock is not held while compiling, so two requests with
    /// different grammars compile at the same time.
    pub(crate) fn constraint(
        &self,
        source: &GrammarSource,
    ) -> Result<GrammarConstraint, GrammarEngineError> {
        Ok(GrammarConstraint {
            matcher: self.matcher(source)?,
            end_tokens: Arc::clone(&self.end_tokens),
        })
    }

    fn matcher(&self, source: &GrammarSource) -> Result<Matcher, GrammarEngineError> {
        let key = source.cache_key()?;
        let cached = self
            .compiled
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .filter(|grammar| grammar.source == *source)
            .cloned();
        if let Some(grammar) = cached {
            return Ok(grammar.unused_matcher.deep_clone());
        }
        let unused_matcher = compiled_matcher(&self.factory, source)?;
        let for_the_request = unused_matcher.deep_clone();
        self.compiled
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(
                key,
                Arc::new(CompiledGrammar {
                    source: source.clone(),
                    unused_matcher,
                }),
            );
        Ok(for_the_request)
    }
}

/// The bytes of a token, empty where it has none in this mode.
fn piece_bytes(
    model: &LmModel,
    token: LmToken,
    special: bool,
) -> Result<Vec<u8>, anet_lm::TokenToStringError> {
    let read = |buffer_bytes: usize| model.token_to_piece_bytes(token, buffer_bytes, special, None);
    let first_try = match read(32) {
        Err(anet_lm::TokenToStringError::InsufficientBufferSpace(needed)) => {
            read(needed.unsigned_abs() as usize)
        }
        other => other,
    };
    match first_try {
        // The runtime wrote no byte for the token, which the binding reports
        // under this name: a control token read without its special text,
        // or a token the vocabulary leaves empty.
        Err(anet_lm::TokenToStringError::UnknownTokenType) => Ok(Vec::new()),
        other => other,
    }
}

/// The model's vocabulary as llguidance reads it: every token's bytes, a
/// token that only exists as a special token marked with a leading 0xFF,
/// and every end-of-generation token registered as one.
fn token_environment(model: &LmModel) -> Result<(TokEnv, Vec<u32>), GrammarEngineError> {
    let vocabulary_size = model.n_vocab();
    let end_of_sequence = model.token_eos();
    let mut end_tokens = vec![end_of_sequence.0.unsigned_abs()];
    let mut token_bytes = Vec::with_capacity(vocabulary_size.unsigned_abs() as usize);
    for id in 0..vocabulary_size {
        let token = LmToken::new(id);
        if model.is_eog_token(token) && token != end_of_sequence {
            end_tokens.push(id.unsigned_abs());
        }
        let plain = piece_bytes(model, token, false)?;
        if !plain.is_empty() {
            token_bytes.push(plain);
            continue;
        }
        let special = piece_bytes(model, token, true)?;
        if special.is_empty() {
            token_bytes.push(Vec::new());
        } else {
            let mut marked = Vec::with_capacity(special.len() + 1);
            marked.push(0xFF);
            marked.extend(special);
            token_bytes.push(marked);
        }
    }
    let info = TokRxInfo::new(vocabulary_size.unsigned_abs(), end_tokens[0]);
    let trie = TokTrie::from(&info, &token_bytes).with_eos_tokens(&end_tokens);
    Ok((Arc::new(ApproximateTokEnv::new(trie)), end_tokens))
}

/// What limits the tokens of an answer, as the token selector uses it.
pub(crate) trait TokenConstraint {
    /// Whether `token` may come next.
    fn accepts(&mut self, token: LmToken) -> Result<bool, TokenSelectionError>;
    /// How many of `tokens` may come next, one after the other. The
    /// constraint does not move.
    fn accepted_run(&mut self, tokens: &[LmToken]) -> Result<usize, TokenSelectionError>;
    /// Sets the logit of every candidate that may not come next to
    /// negative infinity.
    fn mask(&mut self, candidates: &mut LmTokenDataArray) -> Result<(), TokenSelectionError>;
    /// Moves past `token`, which the constraint accepted.
    fn advance(&mut self, token: LmToken) -> Result<(), TokenSelectionError>;
    /// The tokens that start what the answer must hold; empty where it must
    /// hold nothing in particular, or there is no one way to start it.
    /// Takes `tokens` one after the other where all of them fit, and stays
    /// where it was otherwise.
    fn takes_all(&mut self, tokens: &[LmToken]) -> Result<bool, TokenSelectionError> {
        if self.accepted_run(tokens)? < tokens.len() {
            return Ok(false);
        }
        for token in tokens {
            self.advance(*token)?;
        }
        Ok(true)
    }

    fn required_start(&self) -> &[LmToken] {
        &[]
    }
}

/// A grammar compiled by llguidance.
pub(crate) struct GrammarConstraint {
    matcher: Matcher,
    end_tokens: Arc<[u32]>,
}

fn grammar_failed(error: impl std::fmt::Display) -> TokenSelectionError {
    TokenSelectionError::Grammar(error.to_string())
}

impl GrammarConstraint {
    fn ends_answer(&self, token_id: u32) -> bool {
        self.end_tokens.contains(&token_id)
    }
}

impl TokenConstraint for GrammarConstraint {
    fn accepts(&mut self, token: LmToken) -> Result<bool, TokenSelectionError> {
        let token_id = token.0.unsigned_abs();
        // Whether the answer may end here is a question about the whole
        // grammar, which the mask answers; any other token is checked on
        // its own, without a mask.
        if self.ends_answer(token_id) || self.matcher.is_stopped() {
            let allowed = self.matcher.compute_mask_or_eos().map_err(grammar_failed)?;
            return Ok(allowed.is_allowed(token_id));
        }
        let accepted = self
            .matcher
            .validate_tokens(&[token_id])
            .map_err(grammar_failed)?;
        Ok(accepted == 1)
    }

    fn accepted_run(&mut self, tokens: &[LmToken]) -> Result<usize, TokenSelectionError> {
        let token_ids: Vec<u32> = tokens
            .iter()
            .map(|token| token.0.unsigned_abs())
            .take_while(|token_id| !self.ends_answer(*token_id))
            .collect();
        self.matcher
            .validate_tokens(&token_ids)
            .map_err(grammar_failed)
    }

    fn mask(&mut self, candidates: &mut LmTokenDataArray) -> Result<(), TokenSelectionError> {
        let allowed = self.matcher.compute_mask_or_eos().map_err(grammar_failed)?;
        for candidate in &mut candidates.data {
            if !allowed.is_allowed(candidate.id().0.unsigned_abs()) {
                candidate.set_logit(f32::NEG_INFINITY);
            }
        }
        Ok(())
    }

    fn advance(&mut self, token: LmToken) -> Result<(), TokenSelectionError> {
        let token_id = token.0.unsigned_abs();
        // The token that ends the answer is not part of what the grammar
        // describes, and a matcher that has stopped takes no more tokens.
        if self.ends_answer(token_id) || self.matcher.is_stopped() {
            return Ok(());
        }
        self.matcher.consume_token(token_id).map_err(grammar_failed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn refusal_of(schema: serde_json::Value) -> String {
        check_json_schema(&schema)
            .expect_err("the schema is refused")
            .to_string()
    }

    /// specs/0063, GRD-9: the keywords the old converter ignored are
    /// enforced now, so a schema that uses them is accepted.
    #[test]
    fn keywords_the_old_converter_ignored_are_accepted_for_enforcement() {
        check_json_schema(&json!({
            "type": "object",
            "properties": {
                "name": { "type": "string", "minLength": 2, "maxLength": 12 },
                "count": { "type": "integer", "minimum": 1, "maximum": 9, "multipleOf": 2 },
                "id": { "type": "string", "format": "uuid" },
                "mail": { "type": "string", "format": "email" },
                "link": { "type": "string", "format": "uri" }
            },
            "required": ["name", "count", "id", "mail", "link"],
            "additionalProperties": false
        }))
        .expect("the schema is enforceable");
    }

    #[test]
    fn a_keyword_or_format_that_cannot_be_enforced_is_refused_by_name() {
        let unique = refusal_of(json!({
            "type": "array",
            "items": { "type": "string" },
            "uniqueItems": true
        }));
        assert!(unique.contains("uniqueItems"), "{unique}");

        let format = refusal_of(json!({ "type": "string", "format": "no-such-format" }));
        assert!(format.contains("no-such-format"), "{format}");
    }

    #[test]
    fn a_schema_may_not_bring_the_engines_options() {
        let refused = refusal_of(json!({
            "type": "object",
            "x-guidance": { "lenient": true },
            "uniqueItems": true
        }));
        assert!(refused.contains("x-guidance"), "{refused}");
        assert!(refusal_of(json!(true)).contains("JSON object"));
    }

    /// GRD-8: a grammar is compiled once per model; the second request
    /// with the same schema finds it compiled.
    #[test]
    fn a_schema_is_compiled_once_per_model() {
        let model = crate::test_utils::load_test_model();
        let grammars = model.grammar_engine().expect("the vocabulary is read");
        let schema = GrammarSource::JsonSchema(json!({
            "type": "object",
            "properties": { "compiled_once": { "type": "boolean" } },
            "required": ["compiled_once"]
        }));

        assert!(!grammars.is_compiled(&schema).expect("the schema hashes"));
        grammars.constraint(&schema).expect("the schema compiles");
        assert!(grammars.is_compiled(&schema).expect("the schema hashes"));
        grammars
            .constraint(&schema)
            .expect("the compiled schema gives another constraint");
    }

    /// specs/0174, DRM-2: a draft is judged without moving the grammar.
    #[test]
    fn a_run_of_tokens_is_judged_and_the_grammar_stays_where_it_was() {
        let model = crate::small_models::model_with_tokens(&[]);
        let language_model = &model.language_model;
        let token = |letter: char| {
            (0..language_model.n_vocab())
                .map(LmToken)
                .find(|token| {
                    piece_bytes(language_model, *token, false)
                        .is_ok_and(|bytes| bytes == letter.to_string().as_bytes())
                })
                .expect("a token of one letter")
        };
        let tokens = |text: &str| text.chars().map(token).collect::<Vec<LmToken>>();
        let schema = GrammarSource::JsonSchema(json!({
            "type": "object",
            "properties": { "a": { "type": "integer" } },
            "required": ["a"],
            "additionalProperties": false
        }));
        let mut constraint = model
            .grammar_engine()
            .expect("the vocabulary is read")
            .constraint(&schema)
            .expect("the schema compiles");
        let mut accepted = |draft: &[LmToken]| constraint.accepted_run(draft).expect("a run");
        for _ in 0..2 {
            assert_eq!(accepted(&tokens(r#"{"a":12}"#)), 8);
            assert_eq!(accepted(&tokens(r#"{"b":1}"#)), 2);
            assert_eq!(accepted(&tokens("a")), 0);
            assert_eq!(accepted(&[]), 0);
        }
        let mut ended = tokens(r#"{"a":1}"#);
        ended.push(language_model.token_eos());
        assert_eq!(accepted(&ended), 7);

        for token in tokens(r#"{"a":"#) {
            constraint.advance(token).expect("an accepted token");
        }
        assert_eq!(constraint.accepted_run(&tokens("7x")).expect("a run"), 1);
    }
}
