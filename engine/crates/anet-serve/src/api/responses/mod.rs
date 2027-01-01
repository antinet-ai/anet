//! The OpenAI Responses API (specs/0050): a request is translated into a
//! chat-completions request and runs through the same path, and the answer,
//! its stream of events and its errors take the shapes of OpenAI's OpenAPI
//! description (`Response`, `ResponseUsage`, the `Response*Event` events
//! and `Error`). The service keeps no responses, so everything that needs a
//! stored response, conversation or file is refused.

#[cfg(test)]
mod agent_tests;
mod answer;
mod events;
mod input;
mod pieces;
mod request;
#[cfg(test)]
mod tests;
mod tool_names;
mod translate;

pub use request::ResponsesRequest;

use super::long_conversation::{AnswerRoom, keeps_its_turns};
use super::{AppState, count_chat, failed_status, parse_body, start_chat, without_unread_images};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_explain::errors::Refusal;
use anet_trust::SamplingValue;
use answer::{Answer, collected};
use axum::Json;
use axum::body::Bytes;
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use events::streamed;
use pieces::Pieces;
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
                "reasoning_effort" => "reasoning.effort",
                other => other,
            }
            .to_string(),
        ),
        _ => Value::Null,
    }
}

/// The code by which a caller of this API knows that it has to shorten the
/// conversation (specs/0171, CDA-31).
const TOO_LONG: &str = "context_length_exceeded";

fn responses_code(error: &ServeError) -> &'static str {
    match error {
        ServeError::Refused(Refusal::NoRoomForTheAnswer { .. }) => TOO_LONG,
        error => error.code(),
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
                "code": responses_code(&self.0),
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
    let (mut request, mut echo) = state.refuse_recorded(&session, translate(request))?;
    if state.refuse_recorded(&session, keeps_its_turns(&headers))? {
        request.refuse_without_room_for = Some(AnswerRoom::WholeAnswer);
    }
    let request = without_unread_images(&state, &connection, &session, request).await?;
    let started = start_chat(&state, &connection, &session, request).await?;
    echo.max_output_tokens = echo
        .max_output_tokens
        .map(|asked| asked.min(started.max_tokens.get()));
    echo.temperature = Some(started.drawn_with.value(SamplingValue::Temperature));
    echo.top_p = Some(started.drawn_with.value(SamplingValue::TopP));
    let answer = Answer::new(started.model.clone(), echo)?;
    let pieces = Pieces::of(started.generation, started.tool_plan);
    if started.stream {
        Ok(streamed(pieces, answer))
    } else {
        Ok(collected(pieces, answer).await?)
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
    let request = without_unread_images(&state, &connection, &session, request).await?;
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
