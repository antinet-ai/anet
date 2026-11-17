//! The OpenAI Responses API (specs/0050): a request is translated into a
//! chat-completions request and runs through the same path, and the answer,
//! its stream of events and its errors take the shapes of OpenAI's OpenAPI
//! description (`Response`, `ResponseUsage`, the `Response*Event` events
//! and `Error`). The service keeps no responses, so everything that needs a
//! stored response, conversation or file is refused.

mod answer;
mod events;
mod input;
mod request;
#[cfg(test)]
mod tests;
mod translate;

pub use request::ResponsesRequest;

use super::{AppState, count_chat, failed_status, parse_body, start_chat};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use answer::{Answer, collected, tool_collected};
use axum::Json;
use axum::body::Bytes;
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use events::{streamed, tool_streamed};
use serde_json::{Value, json};
use translate::translate;

/// Every refusal on the Responses routes in OpenAI's `Error` shape, with
/// the status the chat route gives (RSP-7).
pub struct ResponsesError(pub ServeError);

impl From<ServeError> for ResponsesError {
    fn from(error: ServeError) -> Self {
        Self(error)
    }
}

fn error_type(status: StatusCode) -> &'static str {
    match status.as_u16() {
        400 | 413 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        429 => "rate_limit_error",
        _ => "server_error",
    }
}

/// The request field a bound names, in the Responses vocabulary: the chat
/// path bounds its own translation of the request.
fn responses_param(error: &ServeError) -> Value {
    match error {
        ServeError::Bound { field, .. } => Value::String(
            match *field {
                "messages" => "input",
                "max_tokens" => "max_output_tokens",
                "response_format" => "text",
                other => other,
            }
            .to_string(),
        ),
        _ => Value::Null,
    }
}

impl IntoResponse for ResponsesError {
    fn into_response(self) -> Response {
        let status = failed_status(&self.0);
        let body = json!({
            "error": {
                "message": self.0.to_string(),
                "type": error_type(status),
                "param": responses_param(&self.0),
                "code": self.0.code(),
            }
        });
        (status, Json(body)).into_response()
    }
}

/// `POST /v1/responses` (RSP-1).
pub async fn create(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ResponsesError> {
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let request: ResponsesRequest =
        state.refuse_recorded(&session, parse_body(&body, &settings))?;
    let (request, echo) = state.refuse_recorded(&session, translate(request))?;
    let started = start_chat(&state, &connection, &session, request).await?;
    let answer = Answer::new(started.model.clone(), echo)?;
    match (started.tool_plan, started.stream) {
        (Some(plan), true) => Ok(tool_streamed(started.generation, answer, plan)),
        (Some(plan), false) => Ok(tool_collected(started.generation, answer, plan).await?),
        (None, true) => Ok(streamed(started.generation, answer)),
        (None, false) => Ok(collected(started.generation, answer).await?),
    }
}

/// `POST /v1/responses/input_tokens`: the tokens the model would read for
/// a Responses request, exactly as a run of it reports them (RSP-8, RSP-12).
pub async fn input_tokens(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ResponsesError> {
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let request: ResponsesRequest =
        state.refuse_recorded(&session, parse_body(&body, &settings))?;
    let (request, _echo) = state.refuse_recorded(&session, translate(request))?;
    let input_tokens = count_chat(&state, &connection, &session, request).await?;
    Ok(
        Json(json!({ "object": "response.input_tokens", "input_tokens": input_tokens }))
            .into_response(),
    )
}

/// The route's translation to a chat request, for the request-body fuzz
/// target (specs/0067, TMF-13).
#[cfg(fuzzing)]
pub(super) fn fuzz_translate(
    request: ResponsesRequest,
) -> Result<super::ChatCompletionRequest, crate::errors::ServeError> {
    translate(request).map(|(chat, _echo)| chat)
}
