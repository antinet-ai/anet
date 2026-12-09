//! The machine-readable mark on every answer that carries text a model
//! wrote (EU AI Act Article 50(2); specs/0141, AIM-1).

use axum::http::{HeaderName, HeaderValue};
use axum::response::Response;

/// The header that marks an answer's model-written text as generated.
pub const CONTENT_ORIGIN_HEADER: HeaderName = HeaderName::from_static("anet-content-origin");

/// The header's one value.
pub const GENERATED: HeaderValue = HeaderValue::from_static("ai-generated");

/// Marks a response as carrying model-written text, refused answers
/// included, so a caller never has to tell from the status whether to look.
pub(super) async fn mark_generated(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(CONTENT_ORIGIN_HEADER, GENERATED);
    response
}
