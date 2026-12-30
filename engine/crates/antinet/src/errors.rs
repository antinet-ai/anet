//! The one error type of the SDK (specs/0059, RS-8).

use std::time::Duration;

#[derive(Debug, thiserror::Error)]
pub enum AntinetError {
    #[error("could not reach the service at {path}: {source}")]
    Connect {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("the service at {path} did not answer within {bound:?}")]
    Timeout { path: String, bound: Duration },
    #[error("the connection to the service at {path} failed: {reason}")]
    Connection { path: String, reason: String },
    #[error("{status} {}: {message}", code.as_deref().unwrap_or("refused"))]
    Refused {
        status: u16,
        /// The service's own code for the refusal, such as `unbound_peer`
        /// or `MODEL_NOT_LOADED`.
        code: Option<String>,
        message: String,
    },
    #[error("the service's answer is not the documented shape: {0}")]
    Answer(String),
    #[error("the request could not be built: {0}")]
    Request(String),
    #[error("the stream ended before the service finished it")]
    StreamCut,
    #[error("could not {action} {path}: {source}")]
    File {
        action: &'static str,
        path: std::path::PathBuf,
        #[source]
        source: std::io::Error,
    },
}

impl AntinetError {
    /// The HTTP status of a refusal; `None` when no answer came.
    pub fn status(&self) -> Option<u16> {
        match self {
            AntinetError::Refused { status, .. } => Some(*status),
            _ => None,
        }
    }

    /// The service's code of a refusal.
    pub fn code(&self) -> Option<&str> {
        match self {
            AntinetError::Refused { code, .. } => code.as_deref(),
            _ => None,
        }
    }
}

/// Reads whichever of the service's error shapes the route answered with:
/// the OpenAI family's `{"error": {"message", "type": <code>, "code": <status>}}`,
/// the Responses shape `{"error": {"message", "type", "param", "code": <code>}}`,
/// the Messages shape `{"type": "error", "error": {"type", "message", "code": <code>}}`
/// and the typed routes' `{"error": <message>, "code": <CODE>}`. A body that
/// is not JSON is the message itself.
pub(crate) fn refusal(status: u16, body: &[u8]) -> AntinetError {
    let text = String::from_utf8_lossy(body).into_owned();
    let refused = |code: Option<&str>, message: String| AntinetError::Refused {
        status,
        code: code.map(str::to_string),
        message,
    };
    let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(body) else {
        return refused(None, text);
    };
    match &parsed["error"] {
        serde_json::Value::String(message) => refused(parsed["code"].as_str(), message.clone()),
        serde_json::Value::Object(error) => {
            let message = error
                .get("message")
                .and_then(serde_json::Value::as_str)
                .map_or_else(|| text.clone(), str::to_string);
            let code = error
                .get("code")
                .and_then(serde_json::Value::as_str)
                .or_else(|| error.get("type").and_then(serde_json::Value::as_str));
            refused(code, message)
        }
        _ => refused(None, text),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(status: u16, body: &str) -> (Option<u16>, Option<String>, String) {
        match refusal(status, body.as_bytes()) {
            AntinetError::Refused {
                status,
                code,
                message,
            } => (Some(status), code, message),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn every_error_shape_gives_the_service_code_and_message() {
        assert_eq!(
            read(
                401,
                r#"{"error": {"message": "no binding", "type": "unbound_peer", "code": 401}}"#
            ),
            (Some(401), Some("unbound_peer".into()), "no binding".into())
        );
        assert_eq!(
            read(
                400,
                r#"{"error": {"message": "too long", "type": "invalid_request_error", "param": "input", "code": "bound"}}"#
            ),
            (Some(400), Some("bound".into()), "too long".into())
        );
        assert_eq!(
            read(
                403,
                r#"{"type": "error", "error": {"type": "permission_error", "message": "refused", "code": "refused"}}"#
            ),
            (Some(403), Some("refused".into()), "refused".into())
        );
        assert_eq!(
            read(
                409,
                r#"{"error": "largha:v1 is not loaded", "code": "MODEL_NOT_LOADED"}"#
            ),
            (
                Some(409),
                Some("MODEL_NOT_LOADED".into()),
                "largha:v1 is not loaded".into()
            )
        );
        assert_eq!(
            read(502, "bad gateway"),
            (Some(502), None, "bad gateway".into())
        );
        let error = refusal(403, br#"{"error": "no", "code": "FORBIDDEN"}"#);
        assert_eq!(
            (error.status(), error.code()),
            (Some(403), Some("FORBIDDEN"))
        );
        assert_eq!(error.to_string(), "403 FORBIDDEN: no");
    }
}
