//! What the address for local apps, `127.0.0.1:11434`, may be asked
//! (specs/0196, LAM-9). The kernel names the owner's account there for a
//! program in a sandbox or a container too, which the system keeps from the
//! owner's files. So the address holds the models and nothing else of the
//! owner's, and a route that is not on this list is refused on it.

use super::ApiError;
use super::local::LocalError;
use crate::errors::ServeError;
use crate::peer::{ConnectionInfo, Entry};
use axum::extract::ConnectInfo;
use axum::http::Method;
use axum::response::{IntoResponse, Response};

const READ: &[&str] = &[
    "/",
    "/health",
    "/api/version",
    "/api/tags",
    "/api/ps",
    "/v1/models",
];
const ASK: &[&str] = &[
    "/api/chat",
    "/api/generate",
    "/api/embed",
    "/api/embeddings",
    "/api/show",
    // Answers only which command pulls a model.
    "/api/pull",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/responses",
    "/v1/responses/input_tokens",
    "/v1/embeddings",
    "/v1/rerank",
    "/rerank",
    "/v1/audio/transcriptions",
    "/v1/audio/translations",
];

fn is_for_apps(method: &Method, path: &str) -> bool {
    match *method {
        Method::GET | Method::HEAD => READ.contains(&path),
        Method::POST => ASK.contains(&path),
        _ => false,
    }
}

pub async fn refuse_beyond_the_models(
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let path = request.uri().path();
    if connection.entry == Entry::LocalPort && !is_for_apps(request.method(), path) {
        let refusal = ServeError::OnlyModelsOnLocalAddress;
        return if path.starts_with("/api/") {
            LocalError(refusal).into_response()
        } else {
            ApiError::from(refusal).into_response()
        };
    }
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_are_for_apps_and_what_is_the_owners_is_not() {
        for (method, path) in [
            (Method::GET, "/v1/models"),
            (Method::HEAD, "/api/tags"),
            (Method::POST, "/v1/chat/completions"),
            (Method::POST, "/api/chat"),
        ] {
            assert!(is_for_apps(&method, path), "{method} {path}");
        }
        for (method, path) in [
            (Method::GET, "/v1/settings"),
            (Method::PUT, "/v1/settings"),
            (Method::GET, "/v1/records"),
            (Method::GET, "/v1/connections"),
            (Method::GET, "/metrics"),
            (Method::GET, "/console/"),
            (Method::DELETE, "/api/delete"),
            (Method::DELETE, "/v1/models/qwen3-4b"),
            (Method::POST, "/v1/models/import"),
            (Method::POST, "/v1/models/unload"),
            (Method::POST, "/v1/tasks/any/decisions"),
            (Method::PUT, "/v1/chat/completions"),
            (Method::GET, "/v1/%73ettings"),
            (Method::GET, "/v1/models/"),
            (Method::GET, "/a/route/of/tomorrow"),
        ] {
            assert!(!is_for_apps(&method, path), "{method} {path}");
        }
    }
}
