//! The browser console (specs/0042): its built files, the check against
//! cross-site requests on the network listener, and the person's own
//! password change.

use super::presented_token::session_cookie;
use super::{ApiError, AppState, parse_body};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use anet_trust::{SecurityEvent, SecurityEventKind};
use axum::body::Bytes;
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use std::path::PathBuf;
use zeroize::Zeroizing;

const SOURCE: &str = env!("CARGO_PKG_NAME");
const MAX_CONSOLE_FILE_BYTES: u64 = 16 << 20;
const REQUEST_HEADER: &str = "x-anet-request";
const CONTENT_SECURITY_POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'";

fn content_type(name: &str) -> Option<&'static str> {
    let extension = name.rsplit_once('.')?.1.to_ascii_lowercase();
    Some(match extension.as_str() {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff" => "font/woff",
        "woff2" => "font/woff2",
        "ttf" => "font/ttf",
        "txt" => "text/plain; charset=utf-8",
        _ => return None,
    })
}

/// A file below the console directory, reached through plain components
/// only, none of them a link, and a regular file (CON-1).
fn console_file(root: &std::path::Path, path: &str) -> Option<(Vec<u8>, &'static str)> {
    let mut current = root.to_path_buf();
    for component in path.split('/') {
        if component.is_empty() || component.starts_with('.') || component.contains('\\') {
            return None;
        }
        current.push(component);
        if std::fs::symlink_metadata(&current)
            .ok()?
            .file_type()
            .is_symlink()
        {
            return None;
        }
    }
    let metadata = std::fs::symlink_metadata(&current).ok()?;
    if !metadata.is_file() || metadata.len() > MAX_CONSOLE_FILE_BYTES {
        return None;
    }
    let kind = content_type(path)?;
    Some((std::fs::read(&current).ok()?, kind))
}

fn served(bytes: Vec<u8>, kind: &'static str) -> Response {
    let mut response = (StatusCode::OK, bytes).into_response();
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(kind));
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(CONTENT_SECURITY_POLICY),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    response
}

fn find(state: &AppState, path: &str) -> Result<Response, ApiError> {
    let root: &PathBuf = state.console.as_ref().ok_or(ServeError::ConsoleUnknown)?;
    let (bytes, kind) = console_file(root, path).ok_or(ServeError::ConsoleUnknown)?;
    Ok(served(bytes, kind))
}

pub(super) async fn index(State(state): State<AppState>) -> Result<Response, ApiError> {
    find(&state, "index.html")
}

pub(super) async fn file(
    State(state): State<AppState>,
    Path(path): Path<String>,
) -> Result<Response, ApiError> {
    find(&state, &path)
}

/// On the network listener a request that authenticates by the cookie and
/// changes something must carry `x-anet-request: 1`, which a cross-site form
/// cannot set (CON-3).
pub(super) async fn refuse_cross_site(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    request: Request,
    next: Next,
) -> Response {
    let headers = request.headers();
    let changes = !matches!(*request.method(), Method::GET | Method::HEAD);
    let by_cookie = !headers.contains_key(header::AUTHORIZATION)
        && !headers.contains_key("x-api-key")
        && session_cookie(headers).is_some();
    let marked = headers
        .get(REQUEST_HEADER)
        .is_some_and(|value| value.as_bytes() == b"1");
    if crate::sessions::network_address(&connection).is_some() && changes && by_cookie && !marked {
        let event = SecurityEvent::new(SecurityEventKind::RequestRefused, SOURCE)
            .field("reason", "cross_site_request")
            .display_field("path", request.uri().path());
        if let Err(error) = state.log.record(event) {
            tracing::error!(%error, "a refused cross-site request could not be recorded");
        }
        return ApiError::from(ServeError::CrossSiteRequest).into_response();
    }
    next.run(request).await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PasswordChange {
    current_password: String,
    new_password: String,
}

/// A person's change of their own password (CON-5).
pub(super) async fn change_password(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<StatusCode, ApiError> {
    let session = state.authenticate(&connection, &headers)?;
    if session.kind() != anet_trust::PrincipalKind::Person {
        return Err(
            ServeError::Access(anet_trust::errors::AccessError::NotAPerson(
                session.principal().to_string(),
            ))
            .into(),
        );
    }
    let change: PasswordChange = parse_body(&body, &state.settings())?;
    let current = Zeroizing::new(change.current_password);
    let new = Zeroizing::new(change.new_password);
    let access = std::sync::Arc::clone(&state.access);
    tokio::task::spawn_blocking(move || {
        access.change_own_password(
            &session,
            &anet_trust::Password::new(current.as_str()),
            &anet_trust::Password::new(new.as_str()),
        )
    })
    .await
    .map_err(|error| ServeError::Engine(format!("the password task failed: {error}")))?
    .map_err(|error| state.settle(&connection, error.into()))?;
    Ok(StatusCode::NO_CONTENT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn console_files_are_plain_regular_files_of_allowed_kinds() {
        let root = anet_test_support::private_temp_dir();
        std::fs::create_dir(root.path().join("assets")).unwrap();
        std::fs::write(root.path().join("index.html"), b"<html>").unwrap();
        std::fs::write(root.path().join("assets/app.js"), b"js").unwrap();
        std::fs::write(root.path().join("notes.exe"), b"x").unwrap();
        std::fs::write(root.path().join(".env"), b"x").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink("/etc/passwd", root.path().join("assets/link.js")).unwrap();
        assert_eq!(
            console_file(root.path(), "index.html").unwrap().1,
            "text/html; charset=utf-8"
        );
        assert_eq!(console_file(root.path(), "assets/app.js").unwrap().0, b"js");
        for refused in [
            "../etc/passwd",
            "assets/../index.html",
            "assets",
            "notes.exe",
            ".env",
            "assets//app.js",
            "assets/link.js",
            "missing.js",
        ] {
            assert!(console_file(root.path(), refused).is_none(), "{refused}");
        }
        let response = served(b"x".to_vec(), "text/html; charset=utf-8");
        assert!(
            response.headers()[header::CONTENT_SECURITY_POLICY]
                .to_str()
                .unwrap()
                .contains("frame-ancestors 'none'")
        );
        assert_eq!(
            response.headers()[header::X_CONTENT_TYPE_OPTIONS],
            "nosniff"
        );
    }
}
