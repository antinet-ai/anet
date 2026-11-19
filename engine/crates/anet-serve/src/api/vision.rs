use super::{ApiError, AppState};
use crate::errors::ServeError;
use crate::peer::ConnectionInfo;
use crate::vision::protocol::{
    VisionServiceMessage, WireBodyType, WireCaller, WireCallerKind, WireMethod, WireRange,
    WireUpload,
};
use crate::vision::routes::{self, CHUNK_UPLOAD_ROUTE, VisionRoute};
use crate::vision::supervisor::{Answer, FileAnswer, StreamPermit, VisionWorker};
use anet_records::ActionInput;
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
/// The task resource vision decisions are acted on as.
const VISION_TASK: &str = "vision";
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

fn json_answer(
    status: u16,
    body: Vec<u8>,
    settings: &ServeSettings,
) -> Result<Response, ServeError> {
    if body.len() as u64 > settings.vision_max_answer_bytes {
        return Err(ServeError::VisionAnswerTooLarge {
            limit: settings.vision_max_answer_bytes,
        });
    }
    let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut response = (status, body).into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    Ok(response)
}

/// One byte range from a `Range` header (specs/0038, VSA-10). Several
/// ranges or a malformed header give none, and the whole file is sent, as
/// RFC 9110 section 14.2 allows.
fn requested_range(headers: &HeaderMap) -> Option<WireRange> {
    let value = headers.get(header::RANGE)?.to_str().ok()?.trim();
    let (unit, spec) = value.split_once('=')?;
    if !unit.trim().eq_ignore_ascii_case("bytes") || spec.contains(',') {
        return None;
    }
    let number = |text: &str| -> Option<u64> {
        let text = text.trim();
        if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        text.parse().ok()
    };
    let (first, last) = spec.split_once('-')?;
    match (first.trim().is_empty(), last.trim().is_empty()) {
        (true, false) => Some(WireRange::Suffix {
            length: number(last)?,
        }),
        (false, true) => Some(WireRange::Bytes {
            first: number(first)?,
            last: None,
        }),
        (false, false) => {
            let (first, last) = (number(first)?, number(last)?);
            (last >= first).then_some(WireRange::Bytes {
                first,
                last: Some(last),
            })
        }
        (true, true) => None,
    }
}

/// A file answer as a body that streams under credit (specs/0038, VSA-5):
/// `Content-Length` is the declared size, and a stream that fails ends the
/// body short of it.
fn file_response(
    file: FileAnswer,
    permit: StreamPermit,
    content_type: &'static str,
    settings: &ServeSettings,
) -> Result<Response, ServeError> {
    if file.size > settings.vision_max_file_bytes {
        return Err(ServeError::VisionAnswerTooLarge {
            limit: settings.vision_max_file_bytes,
        });
    }
    let (status, content_range) = match file.range {
        None => (StatusCode::OK, None),
        Some(range) if range.offset == range.total => (
            StatusCode::RANGE_NOT_SATISFIABLE,
            Some(format!("bytes */{}", range.total)),
        ),
        Some(range) => (
            StatusCode::PARTIAL_CONTENT,
            Some(format!(
                "bytes {}-{}/{}",
                range.offset,
                range.offset + file.size - 1,
                range.total
            )),
        ),
    };
    let size = file.size;
    let (sender, receiver) = tokio::sync::mpsc::channel(1);
    let window = settings.vision_stream_window;
    let idle = Duration::from_secs(u64::from(settings.vision_stream_idle_seconds));
    tokio::spawn(async move {
        let _permit = permit;
        file.forward(window, idle, sender).await;
    });
    let mut response = Response::new(Body::from_stream(ReceiverStream::new(receiver)));
    *response.status_mut() = status;
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(size));
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    if let Some(content_range) = content_range
        && let Ok(value) = HeaderValue::from_str(&content_range)
    {
        headers.insert(header::CONTENT_RANGE, value);
    }
    Ok(response)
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
    let mut response = match answer {
        Answer::Json { status, body } => json_answer(status, body, &settings)?,
        Answer::Live(_) => {
            return Err(ServeError::Engine(
                "the vision worker answered an API request with a live stream".to_string(),
            )
            .into());
        }
        Answer::File(file) => {
            let disposition = format!("attachment; filename=\"{}\"", attachment_name(&file.name));
            // A route that turns out to answer with a file takes its stream
            // only now; refusing it cancels what the worker started.
            let permit = vision.stream_permit()?;
            let mut response = file_response(file, permit, "application/octet-stream", &settings)?;
            response.headers_mut().insert(
                header::CONTENT_DISPOSITION,
                HeaderValue::from_str(&disposition)
                    .unwrap_or(HeaderValue::from_static("attachment")),
            );
            response
        }
    };
    response
        .headers_mut()
        .insert(header::X_CONTENT_TYPE_OPTIONS, NO_SNIFF);
    Ok(response)
}

// The console shows media by its data paths (specs/0042, CON-4); each
// alias answers as the media route.
pub(super) async fn media_event(
    state: State<AppState>,
    connection: ConnectInfo<ConnectionInfo>,
    Path(path): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    media(state, connection, Path(format!("event/{path}")), headers).await
}

pub(super) async fn media_web(
    state: State<AppState>,
    connection: ConnectInfo<ConnectionInfo>,
    Path(path): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    media(state, connection, Path(format!("web/{path}")), headers).await
}

pub(super) async fn media_camera(
    state: State<AppState>,
    connection: ConnectInfo<ConnectionInfo>,
    Path(path): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    media(state, connection, Path(format!("camera/{path}")), headers).await
}

pub(super) async fn media_logo(
    state: State<AppState>,
    connection: ConnectInfo<ConnectionInfo>,
    Path(path): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    media(state, connection, Path(format!("weblogo/{path}")), headers).await
}

pub(super) async fn media_audio(
    state: State<AppState>,
    connection: ConnectInfo<ConnectionInfo>,
    Path(path): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    media(state, connection, Path(format!("audioMng/{path}")), headers).await
}

pub(super) async fn media_libraries(
    state: State<AppState>,
    connection: ConnectInfo<ConnectionInfo>,
    Path(path): Path<String>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    media(
        state,
        connection,
        Path(format!("weblibPic/{path}")),
        headers,
    )
    .await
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
    let permit = vision.stream_permit()?;
    let answer = vision
        .request(
            VisionServiceMessage::Media {
                directory,
                path: below,
                range: requested_range(&headers),
            },
            None,
            request_wait(&settings),
        )
        .await
        .map_err(|error| state.settle(&connection, error))?;
    let file = match answer {
        Answer::File(file) => file,
        Answer::Live(_) => {
            return Err(ServeError::Engine(
                "the vision worker answered a media request with a live stream".to_string(),
            )
            .into());
        }
        Answer::Json { status: 404, .. } => return Err(ServeError::VisionMediaUnknown(path).into()),
        Answer::Json { status, .. } => {
            return Err(ServeError::Engine(format!(
                "the vision worker answered a media request with status {status}"
            ))
            .into());
        }
    };
    let content_type = routes::media_content_type(&path);
    let mut response = file_response(file, permit, content_type, &settings)?;
    let headers = response.headers_mut();
    headers.insert(header::X_CONTENT_TYPE_OPTIONS, NO_SNIFF);
    if content_type == "application/octet-stream" {
        headers.insert(
            header::CONTENT_DISPOSITION,
            HeaderValue::from_static("attachment"),
        );
    }
    Ok(response)
}

/// The FLV suffix of a live path; the algorithm `-` means no task.
const LIVE_SUFFIX: &str = ".flv";
const NO_TASK: &str = "-";
const MAX_LIVE_NAME_BYTES: usize = 64;

fn live_name(name: &str) -> Option<&str> {
    let acceptable = !name.is_empty()
        && name.len() <= MAX_LIVE_NAME_BYTES
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_');
    acceptable.then_some(name)
}

/// The camera and task a live path names (specs/0043, LIV-1).
fn live_target(channel: &str, file: &str) -> Option<(String, String)> {
    let channel = live_name(channel)?;
    let algorithm = live_name(file.strip_suffix(LIVE_SUFFIX)?)?;
    let algorithm = if algorithm == NO_TASK { "" } else { algorithm };
    Some((channel.to_string(), algorithm.to_string()))
}

/// A camera's live view as HTTP-FLV (specs/0043, LIV-1, LIV-6): one stream
/// permit for its whole life, streamed under credit until either side ends
/// it.
pub(super) async fn live(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path((channel, file)): Path<(String, String)>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    let vision = Arc::clone(state.vision()?);
    state.authenticate(&connection, &headers)?;
    let session = state.vision_session(&connection, &headers, Action::ViewVision)?;
    let (channel, algorithm) = live_target(&channel, &file)
        .ok_or_else(|| ServeError::VisionLiveUnknown(format!("{channel}/{file}")))?;
    let settings = state.settings();
    let _slot = state.take_slot(&session, settings.max_requests_per_session)?;
    let permit = vision.stream_permit()?;
    let answer = vision
        .request(
            VisionServiceMessage::Live {
                channel: channel.clone(),
                algorithm: algorithm.clone(),
            },
            None,
            request_wait(&settings),
        )
        .await
        .map_err(|error| state.settle(&connection, error))?;
    let live = match answer {
        Answer::Live(live) => live,
        Answer::Json { status: 404, .. } => {
            return Err(ServeError::VisionLiveUnknown(format!("{channel}/{file}")).into());
        }
        Answer::Json { status, .. } => {
            return Err(ServeError::Engine(format!(
                "the vision worker answered a live request with status {status}"
            ))
            .into());
        }
        Answer::File(_) => {
            return Err(ServeError::Engine(
                "the vision worker answered a live request with a file".to_string(),
            )
            .into());
        }
    };
    let (sender, receiver) = tokio::sync::mpsc::channel(1);
    let window = settings.vision_stream_window;
    let idle = Duration::from_secs(u64::from(settings.vision_stream_idle_seconds));
    tokio::spawn(async move {
        let _permit = permit;
        live.forward(window, idle, sender).await;
    });
    let mut response = Response::new(Body::from_stream(ReceiverStream::new(receiver)));
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("video/x-flv"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(header::X_CONTENT_TYPE_OPTIONS, NO_SNIFF);
    Ok(response)
}

/// An operator's action on a vision decision (specs/0034, VDE-7).
pub(super) async fn act(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    Path(id): Path<String>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Result<StatusCode, ApiError> {
    let vision = Arc::clone(state.vision()?);
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    let id = state.refuse_recorded(&session, super::tasks::decision_id(&id))?;
    let request: super::tasks::ActionRequest =
        state.refuse_recorded(&session, super::parse_body(&body, &settings))?;
    let (action, comment) =
        state.refuse_recorded(&session, super::tasks::bound_action(request, &settings))?;
    state
        .access
        .authorize(&session, Action::ActOnDecision, Resource::Task(VISION_TASK))
        .map_err(|error| state.settle(&connection, error.into()))?;
    let records = Arc::clone(vision.records());
    let input = ActionInput {
        decision: id,
        time: state.access.clock().now(),
        operator: session.principal().to_string(),
        action,
        comment,
    };
    tokio::task::spawn_blocking(move || records.record_action(input))
        .await
        .map_err(|error| ServeError::Engine(format!("the action task failed: {error}")))?
        .map_err(|error| state.settle(&connection, error.into()))?;
    Ok(StatusCode::NO_CONTENT)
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
    fn live_paths_name_a_camera_and_a_task_or_none() {
        assert_eq!(
            live_target("cam_01", "77777.flv"),
            Some(("cam_01".to_string(), "77777".to_string()))
        );
        assert_eq!(
            live_target("cam-1", "-.flv"),
            Some(("cam-1".to_string(), String::new()))
        );
        for (channel, file) in [
            ("cam", "77777"),
            ("cam", ".flv"),
            ("", "a.flv"),
            ("../x", "a.flv"),
            ("cam", "a.b.flv"),
            ("cam", "a/b.flv"),
            ("c".repeat(65).as_str(), "a.flv"),
        ] {
            assert!(live_target(channel, file).is_none(), "{channel}/{file}");
        }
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
    fn single_byte_ranges_are_read_and_others_ignored() {
        let range = |value: &str| requested_range(&headers(&[("range", value)]));
        assert_eq!(
            range("bytes=0-499"),
            Some(WireRange::Bytes {
                first: 0,
                last: Some(499)
            })
        );
        assert_eq!(
            range("bytes=9500-"),
            Some(WireRange::Bytes {
                first: 9500,
                last: None
            })
        );
        assert_eq!(range("Bytes=-500"), Some(WireRange::Suffix { length: 500 }));
        for whole in [
            "bytes=0-1,5-6",
            "bytes=5-1",
            "bytes=-",
            "bytes=a-b",
            "bytes=+1-2",
            "items=0-1",
            "bytes=99999999999999999999999-",
            "bytes 0-1",
        ] {
            assert_eq!(range(whole), None, "{whole}");
        }
        assert_eq!(requested_range(&HeaderMap::new()), None);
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
