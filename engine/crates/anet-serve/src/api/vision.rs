use super::{ApiError, AppState};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use crate::vision::protocol::{
    VisionServiceMessage, WireBodyType, WireCaller, WireCallerKind, WireMethod, WireUpload,
};
use crate::vision::routes::{self, CHUNK_UPLOAD_ROUTE, VisionRoute};
use crate::vision::supervisor::{Answer, VisionWorker};
use anet_trust::{Action, PrincipalKind, Resource, ServeSettings, Session};
use axum::body::Body;
use axum::extract::{ConnectInfo, Path, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;
use tokio_stream::wrappers::ReceiverStream;

const UPLOAD_ID_HEADER: &str = "x-upload-id";
const UPLOAD_OFFSET_HEADER: &str = "x-upload-offset";
const MAX_UPLOAD_ID_BYTES: usize = 128;
const MAX_UPLOAD_OFFSET_DIGITS: usize = 12;
const MAX_CONTENT_TYPE_BYTES: usize = 256;
const NO_SNIFF: HeaderValue = HeaderValue::from_static("nosniff");

impl AppState {
    pub(super) fn vision(&self) -> Result<&Arc<VisionWorker>, ServeError> {
        self.vision.as_ref().ok_or(ServeError::VisionNotConfigured)
    }

    pub(super) fn vision_session(
        &self,
        connection: &ConnectionInfo,
        headers: &HeaderMap,
        action: Action,
    ) -> Result<Session, ServeError> {
        let session = self.authenticate(connection, headers)?;
        self.access
            .authorize(&session, action, Resource::Engine)
            .map_err(|error| self.settle(connection, error.into()))?;
        Ok(session)
    }

    fn vision_caller(&self, session: &Session) -> Result<WireCaller, ServeError> {
        Ok(WireCaller {
            id: self.access.pseudonym(session.principal())?,
            kind: match session.kind() {
                PrincipalKind::Person => WireCallerKind::Person,
                PrincipalKind::Program => WireCallerKind::Program,
            },
        })
    }
}

fn request_wait(settings: &ServeSettings) -> Duration {
    Duration::from_secs(u64::from(settings.vision_request_seconds))
}

struct BodyKind {
    body_type: WireBodyType,
    content_type: String,
    limit: u64,
}

fn body_kind(
    route: &VisionRoute,
    headers: &HeaderMap,
    settings: &ServeSettings,
) -> Result<BodyKind, ServeError> {
    let content_type = match headers.get(header::CONTENT_TYPE) {
        None => String::new(),
        Some(value) => value
            .to_str()
            .ok()
            .filter(|text| text.len() <= MAX_CONTENT_TYPE_BYTES)
            .ok_or_else(|| {
                ServeError::VisionContentType("the Content-Type header is not short text".into())
            })?
            .to_string(),
    };
    let media_type = content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let is_chunk = route.public_name == CHUNK_UPLOAD_ROUTE;
    let (body_type, limit) = match media_type.as_str() {
        "application/octet-stream" if is_chunk => {
            (WireBodyType::OctetStream, settings.vision_max_upload_bytes)
        }
        "application/json" | "" if !is_chunk => {
            (WireBodyType::Json, settings.vision_max_body_bytes)
        }
        "multipart/form-data" if !is_chunk && content_type.contains("boundary=") => {
            (WireBodyType::Multipart, settings.vision_max_upload_bytes)
        }
        _ => {
            let accepted = if is_chunk {
                "application/octet-stream"
            } else {
                "application/json or multipart/form-data with a boundary"
            };
            return Err(ServeError::VisionContentType(format!(
                "{} takes {accepted}",
                route.public_name
            )));
        }
    };
    Ok(BodyKind {
        body_type,
        content_type,
        limit,
    })
}

fn chunk_upload(headers: &HeaderMap) -> Result<WireUpload, ServeError> {
    let text = |name: &str| -> Result<String, ServeError> {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string)
            .ok_or_else(|| ServeError::Bound {
                field: "upload",
                reason: format!("a chunk upload needs the {name} header"),
            })
    };
    let id = text(UPLOAD_ID_HEADER)?;
    let offset = text(UPLOAD_OFFSET_HEADER)?;
    let id_valid = !id.is_empty()
        && id.len() <= MAX_UPLOAD_ID_BYTES
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_');
    let offset_valid = !offset.is_empty()
        && offset.len() <= MAX_UPLOAD_OFFSET_DIGITS
        && offset.bytes().all(|byte| byte.is_ascii_digit());
    if !id_valid || !offset_valid {
        return Err(ServeError::Bound {
            field: "upload",
            reason: format!(
                "{UPLOAD_ID_HEADER} must be letters, digits, '-' or '_' and {UPLOAD_OFFSET_HEADER} at most {MAX_UPLOAD_OFFSET_DIGITS} digits"
            ),
        });
    }
    Ok(WireUpload { id, offset })
}

async fn read_body(body: Body, limit: u64) -> Result<Vec<u8>, ServeError> {
    let limit_bytes = usize::try_from(limit).unwrap_or(usize::MAX);
    axum::body::to_bytes(body, limit_bytes)
        .await
        .map(|bytes| bytes.to_vec())
        .map_err(|_| ServeError::VisionBodyTooLarge { limit })
}

fn check_answer_size(answer: &Answer, settings: &ServeSettings) -> Result<(), ServeError> {
    if answer.body.len() as u64 > settings.vision_max_answer_bytes {
        return Err(ServeError::VisionAnswerTooLarge {
            limit: settings.vision_max_answer_bytes,
        });
    }
    Ok(())
}

fn attachment_name(name: &str) -> String {
    let safe: String = name
        .chars()
        .filter(|character| {
            character.is_ascii_graphic() && !matches!(character, '"' | '\\' | '/' | ';')
        })
        .collect();
    if safe.is_empty() || safe.starts_with('.') {
        "download".to_string()
    } else {
        safe
    }
}

fn status_of(answer: &Answer) -> StatusCode {
    StatusCode::from_u16(answer.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
}

pub(super) async fn api_request(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    method: Method,
    Path(name): Path<String>,
    headers: HeaderMap,
    body: Body,
) -> Result<Response, ApiError> {
    let vision = Arc::clone(state.vision()?);
    state.authenticate(&connection, &headers)?;
    let route = routes::find(&name).ok_or(ServeError::VisionRouteUnknown(name))?;
    let wire_method = match method {
        Method::POST => Some(WireMethod::Post),
        Method::PUT => Some(WireMethod::Put),
        _ => None,
    };
    if wire_method != Some(route.method()) {
        return Err(ServeError::VisionMethod {
            route: route.public_name.to_string(),
            method: method.to_string(),
            allowed: match route.method() {
                WireMethod::Post => "POST",
                WireMethod::Put => "PUT",
            },
        }
        .into());
    }
    let session = state.vision_session(&connection, &headers, route.action)?;
    let settings = state.settings();
    let _slot = state.take_slot(&session, settings.max_requests_per_session)?;
    let kind = body_kind(&route, &headers, &settings)?;
    let upload = match kind.body_type {
        WireBodyType::OctetStream => Some(chunk_upload(&headers)?),
        WireBodyType::Json | WireBodyType::Multipart => None,
    };
    let body = match read_body(body, kind.limit).await {
        Ok(body) => body,
        Err(error) => {
            state.record_refused(&session, "vision_body")?;
            return Err(error.into());
        }
    };
    let message = VisionServiceMessage::Request {
        route: route.router_path(),
        method: route.method(),
        caller: state.vision_caller(&session)?,
        body_type: kind.body_type,
        content_type: kind.content_type,
        upload,
    };
    let answer = vision
        .request(message, Some(body), request_wait(&settings))
        .await
        .map_err(|error| state.settle(&connection, error))?;
    check_answer_size(&answer, &settings)?;
    let status = status_of(&answer);
    let mut response = match &answer.file_name {
        Some(name) => {
            let disposition = format!("attachment; filename=\"{}\"", attachment_name(name));
            let mut response = (status, answer.body).into_response();
            let headers = response.headers_mut();
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
            headers.insert(
                header::CONTENT_DISPOSITION,
                HeaderValue::from_str(&disposition)
                    .unwrap_or(HeaderValue::from_static("attachment")),
            );
            response
        }
        None => {
            let mut response = (status, answer.body).into_response();
            response.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
            response
        }
    };
    response
        .headers_mut()
        .insert(header::X_CONTENT_TYPE_OPTIONS, NO_SNIFF);
    Ok(response)
}

pub(super) async fn media(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(path): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let vision = Arc::clone(state.vision()?);
    state.authenticate(&connection, &headers)?;
    let (directory, below) =
        routes::media_path(&path).ok_or_else(|| ServeError::VisionMediaUnknown(path.clone()))?;
    let session = state.vision_session(&connection, &headers, routes::media_action(directory))?;
    let settings = state.settings();
    let _slot = state.take_slot(&session, settings.max_requests_per_session)?;
    let answer = vision
        .request(
            VisionServiceMessage::Media {
                directory,
                path: below,
            },
            None,
            request_wait(&settings),
        )
        .await
        .map_err(|error| state.settle(&connection, error))?;
    if answer.status == StatusCode::NOT_FOUND.as_u16() {
        return Err(ServeError::VisionMediaUnknown(path).into());
    }
    if answer.status != StatusCode::OK.as_u16() || answer.file_name.is_none() {
        return Err(ServeError::Engine(format!(
            "the vision worker answered a media request with status {}",
            answer.status
        ))
        .into());
    }
    check_answer_size(&answer, &settings)?;
    let content_type = routes::media_content_type(&path);
    let mut response = (StatusCode::OK, answer.body).into_response();
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(header::X_CONTENT_TYPE_OPTIONS, NO_SNIFF);
    if content_type == "application/octet-stream" {
        headers.insert(
            header::CONTENT_DISPOSITION,
            HeaderValue::from_static("attachment"),
        );
    }
    Ok(response)
}

pub(super) async fn events(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let vision = Arc::clone(state.vision()?);
    state.vision_session(&connection, &headers, Action::ViewVision)?;
    vision.serving()?;
    let mut stream = vision
        .events()
        .subscribe()
        .ok_or(ServeError::TooManyInFlight(
            crate::vision::events::MAX_STREAMS as u32,
        ))?;
    let (sender, receiver) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(1);
    tokio::spawn(async move {
        while let Some(text) = stream.receiver.recv().await {
            let event = Event::default().event("vision").data(text.as_ref());
            if sender.send(Ok(event)).await.is_err() {
                return;
            }
        }
        if let Some(end) = stream.end_reason() {
            let body = serde_json::json!({
                "error": { "type": end.code, "message": end.message }
            });
            if let Ok(event) = Event::default().event("error").json_data(body) {
                let _ = sender.send(Ok(event)).await;
            }
        }
    });
    Ok(Sse::new(ReceiverStream::new(receiver))
        .keep_alive(KeepAlive::default())
        .into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.insert(*name, HeaderValue::from_str(value).unwrap());
        }
        map
    }

    #[test]
    fn body_types_are_checked_per_route() {
        let settings = ServeSettings::default();
        let add = routes::find("camera/add").unwrap();
        let chunk = routes::find(CHUNK_UPLOAD_ROUTE).unwrap();
        let json = body_kind(
            &add,
            &headers(&[("content-type", "application/json")]),
            &settings,
        )
        .unwrap();
        assert_eq!(json.body_type, WireBodyType::Json);
        assert_eq!(json.limit, settings.vision_max_body_bytes);
        assert_eq!(
            body_kind(&add, &HeaderMap::new(), &settings)
                .unwrap()
                .body_type,
            WireBodyType::Json
        );
        let multipart = body_kind(
            &add,
            &headers(&[("content-type", "multipart/form-data; boundary=x1")]),
            &settings,
        )
        .unwrap();
        assert_eq!(multipart.body_type, WireBodyType::Multipart);
        assert_eq!(multipart.limit, settings.vision_max_upload_bytes);
        assert_eq!(multipart.content_type, "multipart/form-data; boundary=x1");
        for refused in [
            "multipart/form-data",
            "application/octet-stream",
            "text/html",
            "application/x-www-form-urlencoded",
        ] {
            assert!(
                body_kind(&add, &headers(&[("content-type", refused)]), &settings).is_err(),
                "{refused}"
            );
        }
        assert_eq!(
            body_kind(
                &chunk,
                &headers(&[("content-type", "application/octet-stream")]),
                &settings
            )
            .unwrap()
            .body_type,
            WireBodyType::OctetStream
        );
        assert!(
            body_kind(
                &chunk,
                &headers(&[("content-type", "application/json")]),
                &settings
            )
            .is_err()
        );
    }

    #[test]
    fn chunk_positions_are_checked() {
        let good = chunk_upload(&headers(&[
            ("x-upload-id", "a1-b_2"),
            ("x-upload-offset", "4096"),
        ]))
        .unwrap();
        assert_eq!(good.id, "a1-b_2");
        assert_eq!(good.offset, "4096");
        for (id, offset) in [
            ("", "0"),
            ("../x", "0"),
            ("a", ""),
            ("a", "-1"),
            ("a", "1234567890123"),
        ] {
            assert!(
                chunk_upload(&headers(&[
                    ("x-upload-id", id),
                    ("x-upload-offset", offset)
                ]))
                .is_err(),
                "{id:?} {offset:?}"
            );
        }
        assert!(chunk_upload(&headers(&[("x-upload-id", "a")])).is_err());
    }

    #[test]
    fn attachment_names_cannot_break_their_header() {
        assert_eq!(attachment_name("export.tar.gz"), "export.tar.gz");
        assert_eq!(attachment_name("a\"; b=c\r\n.csv"), "ab=c.csv");
        assert_eq!(attachment_name("../../etc/passwd"), "download");
        assert_eq!(attachment_name("日本.csv"), "download");
        assert_eq!(attachment_name(""), "download");
    }
}
