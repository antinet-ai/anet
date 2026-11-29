//! Requests on connections whose client certificate identifies a bound
//! program (specs/0118): one identity per connection (PCC-5, PCC-6) and the
//! platform's request ID recorded beside the request (PCC-10).

use super::{ApiError, AppState, SOURCE};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::{SecurityEvent, SecurityEventKind};
use axum::extract::{ConnectInfo, Request, State};
use axum::http::header;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

pub(crate) const REQUEST_ID_HEADER: &str = "x-request-id";
const MOST_REQUEST_ID_BYTES: usize = 128;

/// The platform's request ID of a bound program's request, handed to the
/// handlers that record decisions.
#[derive(Clone, Debug)]
pub struct RequestId(pub String);

pub(super) async fn certificate_requests(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    mut request: Request,
    next: Next,
) -> Response {
    if !crate::sessions::certificate_bound(&connection) {
        return next.run(request).await;
    }
    match admit(&state, &connection, &request) {
        Ok(Some(request_id)) => {
            request.extensions_mut().insert(request_id);
        }
        Ok(None) => {}
        Err(error) => return ApiError::from(error).into_response(),
    }
    next.run(request).await
}

/// The connection's program session must stand, the request must carry no
/// token of its own, and a request ID must be well formed before it is
/// recorded.
fn admit(
    state: &AppState,
    connection: &ConnectionInfo,
    request: &Request,
) -> Result<Option<RequestId>, ServeError> {
    let headers = request.headers();
    let carries_token = headers.contains_key(header::AUTHORIZATION)
        || headers
            .get("x-api-key")
            .is_some_and(|value| !value.is_empty());
    if carries_token {
        state.log.record(
            SecurityEvent::new(SecurityEventKind::RequestRefused, SOURCE)
                .field("reason", "ambiguous_identity")
                .display_field("authority", &connection.peer.account)
                .display_field("path", request.uri().path()),
        )?;
        return Err(ServeError::AmbiguousIdentity);
    }
    let session = state.sessions.authenticate(connection, None)?;
    let Some(value) = headers.get(REQUEST_ID_HEADER) else {
        return Ok(None);
    };
    let request_id = well_formed_request_id(value.as_bytes())?;
    state.log.record(
        SecurityEvent::new(SecurityEventKind::ProgramRequest, SOURCE)
            .field("principal", state.access.pseudonym(session.principal())?)
            .field("session", session.id().to_string())
            .field("request_id", request_id.clone())
            .display_field("method", request.method())
            .display_field("path", request.uri().path()),
    )?;
    Ok(Some(RequestId(request_id)))
}

/// 1 to 128 visible ASCII characters (PCC-10), so the ID cannot carry
/// control characters or spaces into a record.
pub fn well_formed_request_id(bytes: &[u8]) -> Result<String, ServeError> {
    if bytes.is_empty() || bytes.len() > MOST_REQUEST_ID_BYTES {
        return Err(ServeError::Malformed(format!(
            "{REQUEST_ID_HEADER} must be 1 to {MOST_REQUEST_ID_BYTES} characters"
        )));
    }
    if !bytes.iter().all(|byte| (0x21..=0x7e).contains(byte)) {
        return Err(ServeError::Malformed(format!(
            "{REQUEST_ID_HEADER} may hold visible ASCII characters only"
        )));
    }
    Ok(String::from_utf8_lossy(bytes).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_ids_are_bounded_visible_ascii() {
        assert_eq!(
            well_formed_request_id(b"req-0123_ABC.z").unwrap(),
            "req-0123_ABC.z"
        );
        assert!(well_formed_request_id(&[b'a'; 128]).is_ok());
        assert!(well_formed_request_id(&[b'a'; 129]).is_err());
        assert!(well_formed_request_id(b"").is_err());
        assert!(well_formed_request_id(b"has space").is_err());
        assert!(well_formed_request_id(b"tab\there").is_err());
        assert!(well_formed_request_id("é".as_bytes()).is_err());
    }
}
