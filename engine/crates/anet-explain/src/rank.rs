//! Reranking on a language model (specs/0149): the scoring head a reranker
//! file must carry (RRK-2), the query and document pairs it reads in its
//! own format (RRK-6), how a pair too long for the context is cut or
//! refused (RRK-7), and the score each pair gets (RRK-5). The worker that
//! decodes the pairs is the embedding worker run with rank pooling
//! (`embed.rs`, RRK-10).

use crate::errors::{EmbedError, InitWorkerError};
use anet_gguf::{GgufError, GgufHeader};
use anet_lm::model::LmModel;
use anet_lm::token::LmToken;

/// `LM_POOLING_TYPE_RANK`, as a GGUF header stores it in `<arch>.pooling_type`.
const RANK_POOLING: u32 = 4;
const SCORING_TENSOR: &str = "cls.output.weight";
const ONE_LAYER_SCORING_TENSOR: &str = "cls.weight";
const QUERY_PLACE: &str = "{query}";
const DOCUMENT_PLACE: &str = "{document}";
/// `LM_TOKEN_NULL`: the vocabulary has no such token.
const NO_TOKEN: i32 = -1;
/// The architectures whose rank head the runtime ends with a softmax over
/// its rows (the runtime's `build_pooling`).
const SOFTMAX_HEAD_ARCHITECTURES: [&str; 2] = ["qwen3", "qwen3vl"];

/// The scoring head a GGUF file carries, read from its header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankHead {
    declares_rank_pooling: bool,
    has_scoring_tensor: bool,
    /// The tensor whose rows give the scores, and how many outputs it has.
    output: Option<(&'static str, u64)>,
    /// The runtime turns a Qwen3 head's rows into probabilities itself.
    softmax_head: bool,
    labels: Vec<String>,
}

/// How the head's outputs become a score between 0 and 1 (RRK-5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreForm {
    /// One output, a logit: the score is its logistic function.
    Logit,
    /// Two outputs, the runtime's probabilities of "yes" and "no": the
    /// score is the first, which is the logistic function of the
    /// difference of the two logits.
    YesProbability,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RankHeadError {
    #[error(
        "the file carries no scoring head ({SCORING_TENSOR} or {ONE_LAYER_SCORING_TENSOR}), so it is not a reranker; some published reranker conversions leave it out"
    )]
    Missing,
    #[error(
        "the file's scoring head {tensor} has {outputs} outputs labelled {labels:?}; a reranker has one output, or the yes and no rows of a Qwen3 reranker"
    )]
    Outputs {
        tensor: &'static str,
        outputs: u64,
        labels: Vec<String>,
    },
}

impl RankHead {
    pub fn of(header: &GgufHeader) -> Result<Self, GgufError> {
        let architecture = header.string("general.architecture")?.unwrap_or_default();
        let pooling = header.u32(&format!("{architecture}.pooling_type"))?;
        let scoring = header.tensor(SCORING_TENSOR);
        let output = scoring
            .map(|tensor| (SCORING_TENSOR, tensor.ne(1)))
            .or_else(|| {
                header
                    .tensor(ONE_LAYER_SCORING_TENSOR)
                    .map(|tensor| (ONE_LAYER_SCORING_TENSOR, tensor.ne(1)))
            });
        let labels = match header.get(&format!("{architecture}.classifier.output_labels")) {
            Some(anet_gguf::MetadataValue::Array(anet_gguf::MetadataArray::String(labels))) => {
                labels.clone()
            }
            _ => Vec::new(),
        };
        Ok(Self {
            declares_rank_pooling: pooling == Some(RANK_POOLING),
            has_scoring_tensor: scoring.is_some(),
            output,
            softmax_head: SOFTMAX_HEAD_ARCHITECTURES.contains(&architecture),
            labels,
        })
    }

    /// Whether the header says the file scores pairs: it declares rank
    /// pooling or carries `cls.output` (RRK-1). A classifier with several
    /// labels says so too, and `check` refuses it.
    pub fn is_reranker(&self) -> bool {
        self.declares_rank_pooling || self.has_scoring_tensor
    }

    /// RRK-2: a head with one output, or a Qwen3 head with its yes and no
    /// rows, which the runtime turns into probabilities.
    pub fn check(&self) -> Result<ScoreForm, RankHeadError> {
        match self.output {
            None => Err(RankHeadError::Missing),
            Some((_, 1)) => Ok(ScoreForm::Logit),
            Some((_, 2)) if self.softmax_head && self.labels == ["yes", "no"] => {
                Ok(ScoreForm::YesProbability)
            }
            Some((tensor, outputs)) => Err(RankHeadError::Outputs {
                tensor,
                outputs,
                labels: self.labels.clone(),
            }),
        }
    }
}

/// One rerank call: the documents are scored against the query in their
/// order. A document longer than its room is cut from its end when
/// `truncate` holds, and refused otherwise (RRK-7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankRequest {
    pub query: String,
    pub documents: Vec<String>,
    pub max_tokens_per_doc: Option<u32>,
    pub truncate: bool,
}

/// One document's score, the tokens its pair took and whether the
/// document was cut to fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RankedDocument {
    pub score: f32,
    pub tokens: u32,
    pub truncated: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum RankError {
    #[error(
        "The query leaves no room for a document: with an empty document the pair holds {tokens} tokens, and the model's context holds at most {limit}"
    )]
    QueryTooLong { tokens: usize, limit: u32 },
    #[error("The document has {tokens} tokens and room for {room}; send truncate: true to cut it")]
    DocumentTooLong { tokens: usize, room: usize },
    #[error(
        "The text spells one of the model's control tokens, which a document or query may not hold"
    )]
    ControlToken,
    #[error("The text could not be tokenized: {0}")]
    Tokenize(String),
    #[error("The model failed scoring: {0}")]
    Decode(#[from] EmbedError),
    #[error("The model gave {0} outputs for a pair, not one score")]
    Outputs(usize),
    #[error("The model gave a score that is not a number")]
    NotFinite,
    #[error("The model gave {0} as a probability")]
    NotAProbability(f32),
    #[error("This model is not loaded as a reranker")]
    NotAReranker,
    #[error("The reranking worker is gone")]
    WorkerGone,
}

impl RankError {
    /// Whether the caller's text, not the engine, is at fault.
    pub fn is_input_fault(&self) -> bool {
        matches!(
            self,
            Self::QueryTooLong { .. }
                | Self::DocumentTooLong { .. }
                | Self::ControlToken
                | Self::Tokenize(_)
        )
    }
}

/// The document a failure belongs to, when one does; none for the query
/// and the engine.
#[derive(Debug, thiserror::Error)]
#[error("{}{error}", document.map(|index| format!("document {index}: ")).unwrap_or_default())]
pub struct RankManyError {
    pub document: Option<usize>,
    #[source]
    pub error: RankError,
}

impl RankManyError {
    pub(crate) fn of_query(error: RankError) -> Self {
        Self {
            document: None,
            error,
        }
    }

    pub(crate) fn of_document(index: usize, error: RankError) -> Self {
        Self {
            document: Some(index),
            error,
        }
    }
}

/// A pair's tokens and whether its document was cut.
pub(crate) struct Pair {
    pub(crate) tokens: Vec<LmToken>,
    pub(crate) truncated: bool,
}

/// How the model wants a pair written (RRK-6).
pub(crate) enum PairFormat {
    /// The file's `rerank` template, with the query and the document put
    /// in their places, tokenized whole as the reference does, so the
    /// tokens at the joins match it. `control_tokens` is how many control
    /// tokens the template itself spells; a pair with more holds one its
    /// text made, which is refused.
    Template {
        template: String,
        control_tokens: usize,
    },
    /// The vocabulary's own pair: start, query, end, separator, document,
    /// end, each special token where the vocabulary adds it.
    Vocabulary {
        start: Option<LmToken>,
        end: Option<LmToken>,
        separator: Option<LmToken>,
    },
}

impl PairFormat {
    pub(crate) fn of(model: &LmModel) -> Result<Self, InitWorkerError> {
        let named_template = match model.chat_template(Some("rerank")) {
            Ok(template) => Some(template),
            Err(anet_lm::ChatTemplateError::MissingTemplate) => None,
            Err(error) => return Err(InitWorkerError::RerankFormat(error.to_string())),
        };
        if let Some(template) = named_template {
            let template = template
                .to_string()
                .map_err(|error| InitWorkerError::RerankFormat(error.to_string()))?;
            let query_place = template.find(QUERY_PLACE);
            let document_place = template.find(DOCUMENT_PLACE);
            let places_once = template.matches(QUERY_PLACE).count() == 1
                && template.matches(DOCUMENT_PLACE).count() == 1;
            match (query_place, document_place) {
                (Some(query), Some(document)) if places_once && query < document => {}
                _ => {
                    return Err(InitWorkerError::RerankFormat(format!(
                        "the rerank template must hold {QUERY_PLACE} once and then {DOCUMENT_PLACE} once"
                    )));
                }
            }
            let empty = fill(&template, "", "");
            let empty_tokens = tokenize(model, &empty, true)
                .map_err(|error| InitWorkerError::RerankFormat(error.to_string()))?;
            let control_tokens = count_control_tokens(model, &empty_tokens);
            return Ok(Self::Template {
                template,
                control_tokens,
            });
        }
        let present = |token: LmToken| (token.0 != NO_TOKEN).then_some(token);
        let separator = present(model.token_sep());
        let end = if model.adds_eos() {
            let end = present(model.token_eos()).or(separator);
            if end.is_none() {
                return Err(InitWorkerError::RerankFormat(
                    "the vocabulary ends texts but has neither an end nor a separator token"
                        .to_string(),
                ));
            }
            end
        } else {
            None
        };
        Ok(Self::Vocabulary {
            start: if model.adds_bos() {
                present(model.token_bos())
            } else {
                None
            },
            end,
            separator: if model.adds_sep() { separator } else { None },
        })
    }

    /// The pair of `query` and each document of `request`, each within
    /// `limit` tokens, in order.
    pub(crate) fn pairs(
        &self,
        model: &LmModel,
        request: &RankRequest,
        limit: u32,
    ) -> Result<Vec<Pair>, RankManyError> {
        let query = request.query.as_str();
        self.refuse_control_tokens(model, query)
            .map_err(RankManyError::of_query)?;
        let fixed = self
            .pair_tokens(model, query, "")
            .map_err(RankManyError::of_query)?
            .len();
        if fixed >= limit as usize {
            return Err(RankManyError::of_query(RankError::QueryTooLong {
                tokens: fixed,
                limit,
            }));
        }
        let room = limit as usize - fixed;
        let wanted_room = request
            .max_tokens_per_doc
            .map_or(room, |most| room.min(most as usize));
        let mut pairs = Vec::with_capacity(request.documents.len());
        for (index, document) in request.documents.iter().enumerate() {
            let pair = self
                .document_pair(model, query, document, wanted_room, limit, request.truncate)
                .map_err(|error| RankManyError::of_document(index, error))?;
            pairs.push(pair);
        }
        Ok(pairs)
    }

    fn document_pair(
        &self,
        model: &LmModel,
        query: &str,
        document: &str,
        room: usize,
        limit: u32,
        truncate: bool,
    ) -> Result<Pair, RankError> {
        self.refuse_control_tokens(model, document)?;
        let document_tokens = tokenize(model, document, false)?;
        if document_tokens.len() > room && !truncate {
            return Err(RankError::DocumentTooLong {
                tokens: document_tokens.len(),
                room,
            });
        }
        let mut kept = document_tokens.len().min(room);
        loop {
            let truncated = kept < document_tokens.len();
            let text = if truncated {
                text_of(model, &document_tokens[..kept])?
            } else {
                document.to_string()
            };
            let tokens = self.pair_tokens(model, query, &text)?;
            if let Self::Template { control_tokens, .. } = self {
                if count_control_tokens(model, &tokens) != *control_tokens {
                    return Err(RankError::ControlToken);
                }
            }
            // The cut text, tokenized again, can come out a token or two
            // longer than the tokens it was cut to, and a template
            // tokenized whole can merge a token across the join; the cut
            // shrinks by the excess until both the document's room and the
            // context hold it.
            let kept_document_tokens = if truncated {
                tokenize(model, &text, false)?.len()
            } else {
                document_tokens.len()
            };
            let excess = tokens
                .len()
                .saturating_sub(limit as usize)
                .max(kept_document_tokens.saturating_sub(room));
            if excess == 0 {
                return Ok(Pair { tokens, truncated });
            }
            if !truncate || kept == 0 {
                return Err(RankError::DocumentTooLong {
                    tokens: document_tokens.len(),
                    room,
                });
            }
            kept = kept.saturating_sub(excess);
        }
    }

    /// RRK-6: in a template, whose pair is tokenized with control tokens
    /// parsed, a text whose tokens differ when they are parsed spells one,
    /// and could steer the pair. A vocabulary pair never parses them in
    /// the texts, so any text is safe there.
    fn refuse_control_tokens(&self, model: &LmModel, text: &str) -> Result<(), RankError> {
        if text.is_empty() {
            return Err(RankError::Tokenize("the text is empty".to_string()));
        }
        if matches!(self, Self::Template { .. })
            && tokenize(model, text, true)? != tokenize(model, text, false)?
        {
            return Err(RankError::ControlToken);
        }
        Ok(())
    }

    fn pair_tokens(
        &self,
        model: &LmModel,
        query: &str,
        document: &str,
    ) -> Result<Vec<LmToken>, RankError> {
        match self {
            Self::Template { template, .. } => {
                tokenize(model, &fill(template, query, document), true)
            }
            Self::Vocabulary {
                start,
                end,
                separator,
            } => {
                let mut tokens = Vec::new();
                tokens.extend(*start);
                tokens.extend(tokenize(model, query, false)?);
                tokens.extend(*end);
                tokens.extend(*separator);
                tokens.extend(tokenize(model, document, false)?);
                tokens.extend(*end);
                Ok(tokens)
            }
        }
    }
}

/// RRK-5: the head's outputs as a probability between 0 and 1.
pub(crate) fn score_of(outputs: &[f32], form: ScoreForm) -> Result<f32, RankError> {
    let value = match (form, outputs) {
        (ScoreForm::Logit, [logit]) => *logit,
        (ScoreForm::YesProbability, [yes, _no]) => *yes,
        _ => return Err(RankError::Outputs(outputs.len())),
    };
    if !value.is_finite() {
        return Err(RankError::NotFinite);
    }
    match form {
        ScoreForm::Logit => Ok((1.0 / (1.0 + (-f64::from(value)).exp())) as f32),
        ScoreForm::YesProbability if (0.0..=1.0).contains(&value) => Ok(value),
        ScoreForm::YesProbability => Err(RankError::NotAProbability(value)),
    }
}

fn fill(template: &str, query: &str, document: &str) -> String {
    // The document goes in first, so a query that itself holds
    // "{document}" is never filled.
    let query_at = template.find(QUERY_PLACE).unwrap_or(0);
    let (before_query, rest) = template.split_at(query_at);
    let rest = &rest[QUERY_PLACE.len()..];
    format!(
        "{before_query}{query}{}",
        rest.replacen(DOCUMENT_PLACE, document, 1)
    )
}

/// Tokens of `text` with no start or end token added; `parse_special`
/// only for a template, whose control tokens are its own.
fn tokenize(model: &LmModel, text: &str, parse_special: bool) -> Result<Vec<LmToken>, RankError> {
    model
        .tokenize(text, false, parse_special)
        .map_err(|error| RankError::Tokenize(error.to_string()))
}

fn count_control_tokens(model: &LmModel, tokens: &[LmToken]) -> usize {
    tokens
        .iter()
        .filter(|token| crate::tokenizer::is_control_token(model, **token))
        .count()
}

/// The text of the first tokens of a document, cut back to whole
/// characters where the last token ends inside one.
fn text_of(model: &LmModel, tokens: &[LmToken]) -> Result<String, RankError> {
    let mut bytes = Vec::with_capacity(tokens.len() * 4);
    for token in tokens {
        let piece = crate::chat::generated_token_bytes(model, *token)
            .map_err(|error| RankError::Tokenize(error.to_string()))?;
        bytes.extend_from_slice(&piece);
    }
    match String::from_utf8(bytes) {
        Ok(text) => Ok(text),
        Err(error) => {
            let whole = error.utf8_error().valid_up_to();
            let mut bytes = error.into_bytes();
            bytes.truncate(whole);
            String::from_utf8(bytes).map_err(|error| RankError::Tokenize(error.to_string()))
        }
    }
}

#[cfg(test)]
#[path = "rank_tests.rs"]
mod tests;
