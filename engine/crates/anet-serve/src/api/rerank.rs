//! `POST /v1/rerank` and `POST /rerank` (specs/0149, RRK-3 to RRK-9,
//! RRK-19): each document scored against the query by a signed reranker,
//! answered best first in the shape retrieval tools already send and read.
//! The body is bounded before any engine work, the caller is authorised for
//! `Embed` on the model, and the pairs run under the model's FIFO turn.

use super::bounds::bound_model_name;
use super::{ApiError, AppState, load_blocking, parse_body};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_explain::rank::{RankRequest, RankedDocument};
use anet_trust::{Action, Resource, ServeSettings, Session};
use axum::Json;
use axum::body::Bytes;
use axum::extract::{ConnectInfo, State};
use axum::http::HeaderMap;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// RRK-9: the most documents one request may rank.
pub const MAX_RERANK_DOCUMENTS: usize = 1_000;

/// Fields are read as JSON so a wrong type is refused naming the field.
/// Unknown fields are ignored, as on the embeddings route, so clients that
/// send their own extras still work.
#[derive(Debug, Deserialize)]
pub struct RerankBody {
    pub model: Option<String>,
    pub query: Option<serde_json::Value>,
    pub documents: Option<serde_json::Value>,
    pub top_n: Option<serde_json::Value>,
    pub return_documents: Option<bool>,
    pub max_tokens_per_doc: Option<serde_json::Value>,
    pub truncate: Option<bool>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct RerankDocumentText {
    pub text: String,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct RerankResult {
    pub index: u32,
    pub relevance_score: f32,
    /// The document was cut from its end to fit the model (RRK-7).
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub document: Option<RerankDocumentText>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct RerankUsage {
    pub prompt_tokens: u32,
    pub total_tokens: u32,
    pub truncated_documents: u32,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct RerankResponse {
    pub object: &'static str,
    pub model: String,
    pub results: Vec<RerankResult>,
    pub usage: RerankUsage,
}

#[derive(Debug, PartialEq)]
struct BoundedRerank {
    model: Option<String>,
    request: RankRequest,
    top_n: Option<usize>,
    return_documents: bool,
}

fn bound(field: &'static str, reason: impl Into<String>) -> ServeError {
    ServeError::Bound {
        field,
        reason: reason.into(),
    }
}

/// The route's parse and bound, for the request-body fuzz target (RRK-17).
#[cfg(fuzzing)]
pub(super) fn fuzz_body(body: &[u8], settings: &ServeSettings) {
    if let Ok(request) = super::parse_body::<RerankBody>(body, settings) {
        let _ = bound_rerank(request);
    }
}

fn text_field(field: &'static str, text: &str) -> Result<(), ServeError> {
    if text.is_empty() {
        return Err(bound(field, "is empty"));
    }
    if text.contains('\0') {
        return Err(bound(field, "holds a NUL character"));
    }
    Ok(())
}

fn positive_count(
    field: &'static str,
    value: Option<serde_json::Value>,
) -> Result<Option<u32>, ServeError> {
    match value {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(value) => match value.as_u64() {
            Some(count) if count >= 1 => u32::try_from(count)
                .map(Some)
                .map_err(|_| bound(field, format!("{count} is too large"))),
            _ => Err(bound(field, "is a whole number of at least 1")),
        },
    }
}

/// A document is a string, or an object with a `text` string as some
/// clients send it.
fn document_text(index: usize, value: serde_json::Value) -> Result<String, ServeError> {
    let text = match value {
        serde_json::Value::String(text) => text,
        serde_json::Value::Object(mut object) => match object.remove("text") {
            Some(serde_json::Value::String(text)) => text,
            _ => {
                return Err(bound(
                    "documents",
                    format!("document {index} is an object without a text string"),
                ));
            }
        },
        _ => {
            return Err(bound(
                "documents",
                format!("document {index} is not a string"),
            ));
        }
    };
    if text.is_empty() {
        return Err(bound("documents", format!("document {index} is empty")));
    }
    if text.contains('\0') {
        return Err(bound(
            "documents",
            format!("document {index} holds a NUL character"),
        ));
    }
    Ok(text)
}

fn bound_rerank(body: RerankBody) -> Result<BoundedRerank, ServeError> {
    let model = match body.model {
        Some(model) => Some(bound_model_name(Some(model))?),
        None => None,
    };
    let query = match body.query {
        Some(serde_json::Value::String(query)) => query,
        None => return Err(bound("query", "is required")),
        Some(_) => return Err(bound("query", "is a string")),
    };
    text_field("query", &query)?;
    let documents = match body.documents {
        Some(serde_json::Value::Array(items)) => items,
        None => return Err(bound("documents", "is required")),
        Some(_) => return Err(bound("documents", "is an array of strings")),
    };
    if documents.is_empty() {
        return Err(bound("documents", "holds no document"));
    }
    if documents.len() > MAX_RERANK_DOCUMENTS {
        return Err(bound(
            "documents",
            format!("at most {MAX_RERANK_DOCUMENTS} documents are allowed"),
        ));
    }
    let documents = documents
        .into_iter()
        .enumerate()
        .map(|(index, value)| document_text(index, value))
        .collect::<Result<Vec<_>, _>>()?;
    let top_n = positive_count("top_n", body.top_n)?.map(|count| count as usize);
    let max_tokens_per_doc = positive_count("max_tokens_per_doc", body.max_tokens_per_doc)?;
    Ok(BoundedRerank {
        model,
        request: RankRequest {
            query,
            documents,
            max_tokens_per_doc,
            truncate: body.truncate.unwrap_or(true),
        },
        top_n,
        return_documents: body.return_documents.unwrap_or(false),
    })
}

/// RRK-19: the named model, or the site's one reranker when none is named.
async fn resolve_model(
    state: &AppState,
    session: &Session,
    named: Option<String>,
) -> Result<String, ServeError> {
    if let Some(model) = named {
        return Ok(model);
    }
    let mut rerankers: Vec<String> = state
        .list_models(session)
        .await?
        .into_iter()
        .filter(|model| model.role.is_reranking())
        .map(|model| model.name)
        .collect();
    rerankers.sort();
    rerankers.dedup();
    match rerankers.as_slice() {
        [only] => Ok(only.clone()),
        [] => Err(bound(
            "model",
            format!(
                "is required: the site holds no reranker; `anet pull {}` gets one",
                super::model_kind::CATALOG_RERANKER
            ),
        )),
        several => Err(bound(
            "model",
            format!(
                "is required: the site holds several rerankers ({})",
                several.join(", ")
            ),
        )),
    }
}

/// RRK-4: best first, ties in request order, cut to `top_n`.
fn ranked_results(
    documents: Vec<String>,
    ranked: &[RankedDocument],
    top_n: Option<usize>,
    return_documents: bool,
) -> Result<Vec<RerankResult>, ServeError> {
    if ranked.len() != documents.len() {
        return Err(ServeError::Engine(format!(
            "the reranker scored {} documents of {}",
            ranked.len(),
            documents.len()
        )));
    }
    let mut order: Vec<usize> = (0..ranked.len()).collect();
    // A stable sort keeps equal scores in the order they were sent.
    order.sort_by(|left, right| ranked[*right].score.total_cmp(&ranked[*left].score));
    order.truncate(top_n.unwrap_or(order.len()));
    let mut texts: Vec<Option<String>> = documents.into_iter().map(Some).collect();
    order
        .into_iter()
        .map(|index| {
            Ok(RerankResult {
                index: u32::try_from(index)
                    .map_err(|_| ServeError::Engine("too many documents".to_string()))?,
                relevance_score: ranked[index].score,
                truncated: ranked[index].truncated,
                document: if return_documents {
                    texts[index].take().map(|text| RerankDocumentText { text })
                } else {
                    None
                },
            })
        })
        .collect()
}

pub async fn rerank(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<RerankResponse>, ApiError> {
    let settings: ServeSettings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let body: RerankBody = state.refuse_recorded(&session, parse_body(&body, &settings))?;
    let bounded = state.refuse_recorded(&session, bound_rerank(body))?;
    let _slot = state.take_slot(&connection, &session, settings.max_requests_per_session)?;
    let model = state.refuse_recorded(
        &session,
        resolve_model(&state, &session, bounded.model).await,
    )?;
    state
        .access
        .authorize(&session, Action::Embed, Resource::Model(&model))
        .map_err(|error| state.settle(&connection, error.into()))?;
    load_blocking(&state, &session, &model)
        .await
        .map_err(|error| state.settle(&connection, error))?;
    let _turn = state.queues.turn(&model, settings.max_queue).await?;
    let engine = Arc::clone(&state.engine);
    let session_for_task = session.clone();
    let model_for_task = model.clone();
    let request = bounded.request;
    let documents = request.documents.clone();
    let ranked = tokio::task::spawn_blocking(move || {
        engine.rerank(&session_for_task, &model_for_task, request)
    })
    .await
    .map_err(|error| ServeError::Engine(format!("the rerank task failed: {error}")))?;
    let ranked = state.refuse_recorded(&session, ranked)?;
    let prompt_tokens = ranked
        .iter()
        .fold(0u32, |sum, document| sum.saturating_add(document.tokens));
    state
        .engine
        .metrics()
        .add_prompt_tokens(&model, prompt_tokens);
    let truncated_documents = ranked.iter().filter(|document| document.truncated).count();
    let results = ranked_results(documents, &ranked, bounded.top_n, bounded.return_documents)?;
    Ok(Json(RerankResponse {
        object: "list",
        model,
        results,
        usage: RerankUsage {
            prompt_tokens,
            total_tokens: prompt_tokens,
            truncated_documents: u32::try_from(truncated_documents)
                .map_err(|_| ServeError::Engine("too many documents".to_string()))?,
        },
    }))
}

#[cfg(test)]
#[path = "rerank_tests.rs"]
mod tests;
