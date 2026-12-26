//! `POST /v1/embeddings` (specs/0023, VEN-22, VEN-23): bounded, authorised
//! for `Embed` on the model before any engine work, run under the model's
//! FIFO turn, and answered in the OpenAI shape as floats or base64.

use super::bounds::bound_model_name;
use super::types::{
    EmbeddingObject, EmbeddingValue, EmbeddingsRequest, EmbeddingsResponse, EmbeddingsUsage,
};
use super::{ApiError, AppState, load_blocking, parse_body};
use crate::engine::EmbeddingPart;
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::{Action, Resource, ServeSettings, Session};
use axum::Json;
use axum::body::Bytes;
use axum::extract::{ConnectInfo, State};
use axum::http::HeaderMap;
use base64::Engine as _;
use std::sync::Arc;

/// The inputs computed under one turn of the model, and in one message to
/// its worker, whose answer has a limit (specs/0180, CAR-11).
const INPUTS_IN_A_PART: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EncodingFormat {
    Float,
    Base64,
}

#[derive(Debug)]
struct BoundedEmbeddings {
    model: String,
    inputs: Vec<String>,
    format: EncodingFormat,
}

fn bound(field: &'static str, reason: impl Into<String>) -> ServeError {
    ServeError::Bound {
        field,
        reason: reason.into(),
    }
}

/// The route's parse and bound, for the request-body fuzz target
/// (specs/0067, TMF-13).
#[cfg(fuzzing)]
pub(super) fn fuzz_body(body: &[u8], settings: &ServeSettings) {
    if let Ok(request) = super::parse_body::<EmbeddingsRequest>(body, settings) {
        let _ = bound_embeddings(request, settings);
    }
}

fn bound_embeddings(
    request: EmbeddingsRequest,
    settings: &ServeSettings,
) -> Result<BoundedEmbeddings, ServeError> {
    let model = bound_model_name(request.model)?;
    if request.dimensions.is_some() {
        return Err(bound(
            "dimensions",
            "is not supported; the model's own width is answered",
        ));
    }
    let format = match request.encoding_format.as_deref() {
        None | Some("float") => EncodingFormat::Float,
        Some("base64") => EncodingFormat::Base64,
        Some(other) => {
            return Err(bound(
                "encoding_format",
                format!("unknown format {other:?}; float and base64 are allowed"),
            ));
        }
    };
    let inputs = match request.input {
        None => return Err(bound("input", "is required")),
        Some(serde_json::Value::String(text)) => vec![text],
        Some(serde_json::Value::Array(items)) => {
            let mut inputs = Vec::with_capacity(items.len());
            for (index, item) in items.into_iter().enumerate() {
                match item {
                    serde_json::Value::String(text) => inputs.push(text),
                    _ => {
                        return Err(bound(
                            "input",
                            format!("input {index} is not a string; token ids are not supported"),
                        ));
                    }
                }
            }
            inputs
        }
        Some(_) => return Err(bound("input", "is a string or an array of strings")),
    };
    if inputs.is_empty() {
        return Err(bound("input", "holds no input"));
    }
    if inputs.len() > settings.max_embedding_inputs as usize {
        return Err(bound(
            "input",
            format!(
                "at most {} inputs are allowed",
                settings.max_embedding_inputs
            ),
        ));
    }
    for (index, input) in inputs.iter().enumerate() {
        if input.is_empty() {
            return Err(bound("input", format!("input {index} is empty")));
        }
        if input.contains('\0') {
            return Err(bound(
                "input",
                format!("input {index} holds a NUL character"),
            ));
        }
    }
    Ok(BoundedEmbeddings {
        model,
        inputs,
        format,
    })
}

/// The little-endian IEEE 754 single-precision bytes in base64, as
/// OpenAI's clients decode them.
fn base64_of(vector: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(vector.len() * 4);
    for value in vector {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

pub async fn embeddings(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<EmbeddingsResponse>, ApiError> {
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let request: EmbeddingsRequest =
        state.refuse_recorded(&session, parse_body(&body, &settings))?;
    let embedded = embed(&state, &connection, &session, request).await?;
    let data = embedded
        .vectors
        .into_iter()
        .enumerate()
        .map(|(index, vector)| EmbeddingObject {
            object: "embedding",
            index: index as u32,
            embedding: match embedded.format {
                EncodingFormat::Float => EmbeddingValue::Numbers(vector),
                EncodingFormat::Base64 => EmbeddingValue::Base64(base64_of(&vector)),
            },
        })
        .collect();
    Ok(Json(EmbeddingsResponse {
        object: "list",
        data,
        model: embedded.model,
        usage: EmbeddingsUsage {
            prompt_tokens: embedded.prompt_tokens,
            total_tokens: embedded.prompt_tokens,
        },
    }))
}

/// The vectors of a request, in the order of its inputs.
pub(super) struct Embedded {
    pub(super) model: String,
    pub(super) vectors: Vec<Vec<f32>>,
    pub(super) prompt_tokens: u32,
    format: EncodingFormat,
}

/// Computes a request's inputs part by part. Other callers get their turn
/// of the model between two parts, and a caller that leaves drops this
/// future, so that no further part starts (specs/0180, CAR-11).
pub(super) async fn embed(
    state: &AppState,
    connection: &ConnectionInfo,
    session: &Session,
    request: EmbeddingsRequest,
) -> Result<Embedded, ServeError> {
    let settings = state.settings();
    let bounded = state.refuse_recorded(session, bound_embeddings(request, &settings))?;
    let mut slot = state.take_slot(connection, session, settings.max_requests_per_session)?;
    state
        .access
        .authorize(session, Action::Embed, Resource::Model(&bounded.model))
        .map_err(|error| state.settle(connection, error.into()))?;

    let inputs = Arc::new(bounded.inputs);
    let mut vectors = Vec::with_capacity(inputs.len());
    let mut prompt_tokens: u32 = 0;
    let mut first_bundle = None;
    while vectors.len() < inputs.len() {
        let further_turn = if vectors.is_empty() {
            None
        } else {
            Some(state.queues.further_turn(&bounded.model).await?)
        };
        // Asked for before every part, since the model may have been unloaded
        // while others had their turn.
        load_blocking(state, session, &bounded.model)
            .await
            .map_err(|error| state.settle(connection, error))?;
        let turn = match further_turn {
            Some(turn) => turn,
            None => {
                state
                    .queues
                    .turn(&bounded.model, settings.max_queue)
                    .await?
            }
        };
        let part = vectors.len()..inputs.len().min(vectors.len() + INPUTS_IN_A_PART);
        let engine = Arc::clone(&state.engine);
        let session_for_task = session.clone();
        let model = bounded.model.clone();
        let inputs_for_task = Arc::clone(&inputs);
        // The turn and the request's place are held by the computing itself,
        // which goes on to the part's end when the caller leaves.
        let (batch, returned_slot) = tokio::task::spawn_blocking(move || {
            let _turn = turn;
            let batch = engine.embed(
                &session_for_task,
                &model,
                EmbeddingPart {
                    inputs: &inputs_for_task[part.clone()],
                    inputs_before: part.start,
                },
            );
            (batch, slot)
        })
        .await
        .map_err(|error| ServeError::Engine(format!("the embedding task failed: {error}")))?;
        slot = returned_slot;
        let batch = state.refuse_recorded(session, batch)?;
        if *first_bundle.get_or_insert(batch.bundle) != batch.bundle {
            return Err(ServeError::Engine(
                "the model was replaced by another version while the request was computed"
                    .to_string(),
            ));
        }
        state
            .engine
            .metrics()
            .add_prompt_tokens(&bounded.model, batch.prompt_tokens);
        prompt_tokens = prompt_tokens.saturating_add(batch.prompt_tokens);
        vectors.extend(batch.vectors);
    }
    drop(slot);
    Ok(Embedded {
        model: bounded.model,
        vectors,
        prompt_tokens,
        format: bounded.format,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(body: serde_json::Value) -> EmbeddingsRequest {
        serde_json::from_value(body).unwrap()
    }

    fn refused(body: serde_json::Value) -> String {
        match bound_embeddings(request(body), &ServeSettings::default()) {
            Err(ServeError::Bound { field, reason }) => format!("{field}: {reason}"),
            other => panic!("expected a bound, got {other:?}"),
        }
    }

    /// VEN-23: every bound names the field and the index.
    #[test]
    fn embedding_bounds_name_the_field_and_the_index() {
        let bounded = bound_embeddings(
            request(serde_json::json!({ "model": "bge", "input": ["a", "b"], "encoding_format": "base64" })),
            &ServeSettings::default(),
        )
        .unwrap();
        assert_eq!(bounded.inputs, ["a", "b"]);
        assert_eq!(bounded.format, EncodingFormat::Base64);
        assert!(refused(serde_json::json!({ "model": "bge" })).starts_with("input:"));
        assert!(
            refused(serde_json::json!({ "model": "bge", "input": ["ok", ""] }))
                .contains("input 1 is empty")
        );
        assert!(
            refused(serde_json::json!({ "model": "bge", "input": [[1, 2]] }))
                .contains("input 0 is not a string")
        );
        assert!(
            refused(serde_json::json!({ "model": "bge", "input": "x", "dimensions": 8 }))
                .starts_with("dimensions:")
        );
        assert!(
            refused(serde_json::json!({ "model": "bge", "input": "x", "encoding_format": "hex" }))
                .starts_with("encoding_format:")
        );
        let many: Vec<&str> = vec!["x"; 2049];
        assert!(
            refused(serde_json::json!({ "model": "bge", "input": many })).contains("at most 2048")
        );
        assert!(refused(serde_json::json!({ "input": "x" })).starts_with("model:"));
    }

    #[test]
    fn base64_is_little_endian_floats() {
        let encoded = base64_of(&[1.0, -2.5]);
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .unwrap();
        assert_eq!(bytes.len(), 8);
        assert_eq!(f32::from_le_bytes(bytes[0..4].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(bytes[4..8].try_into().unwrap()), -2.5);
    }
}
