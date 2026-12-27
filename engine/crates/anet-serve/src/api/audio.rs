//! OpenAI's speech-to-text routes (specs/0097 CST-3, CST-4): `POST /v1/audio/transcriptions` and
//! `POST /v1/audio/translations` take a `multipart/form-data` body with an audio `file` (WAV, FLAC, MP3,
//! AAC or Vorbis, resampled to 16 kHz, specs/0099) and a `model`, and answer with the text as JSON, as plain text, or with its segments.

use super::{ApiError, AppState, ConnectionInfo, media_room};
use crate::errors::ServeError;
use anet_worker_protocol::{SPEECH_SAMPLE_RATE, SpeechSegment, SpeechTask};
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, header};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use std::sync::Arc;

/// The longest field other than the file a form may carry: a model name or a language code.
const MAX_TEXT_FIELD_BYTES: usize = 256;

fn bound(field: &'static str, reason: impl Into<String>) -> ServeError {
    ServeError::Bound {
        field,
        reason: reason.into(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AnswerFormat {
    Json,
    Text,
    VerboseJson,
}

/// The form as the routes read it.
#[derive(Debug)]
struct AudioForm {
    file: Bytes,
    model: String,
    language: Option<String>,
    format: AnswerFormat,
}

fn text_field(field: &'static str, bytes: &[u8]) -> Result<String, ServeError> {
    if bytes.is_empty() || bytes.len() > MAX_TEXT_FIELD_BYTES {
        return Err(bound(
            field,
            format!("must be 1 to {MAX_TEXT_FIELD_BYTES} bytes"),
        ));
    }
    let text = std::str::from_utf8(bytes).map_err(|_| bound(field, "must be UTF-8 text"))?;
    Ok(text.to_string())
}

/// A language as a lowercase ISO 639-1 code (`en`, `de`), as OpenAI's routes take it.
fn language_code(text: String) -> Result<String, ServeError> {
    let well_formed =
        (2..=3).contains(&text.len()) && text.bytes().all(|byte| byte.is_ascii_lowercase());
    if !well_formed {
        return Err(bound(
            "language",
            format!("{text:?} is not a language code such as \"en\""),
        ));
    }
    Ok(text)
}

/// CST-4: every field in scope once, none other.
async fn read_form(headers: &HeaderMap, body: Bytes) -> Result<AudioForm, ServeError> {
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| bound("body", "must be multipart/form-data"))?;
    let boundary = multer::parse_boundary(content_type)
        .map_err(|_| bound("body", "must be multipart/form-data with a boundary"))?;
    let stream = tokio_stream::once(Ok::<Bytes, std::io::Error>(body));
    let mut multipart = multer::Multipart::new(stream, boundary);
    let mut file = None;
    let mut model = None;
    let mut language = None;
    let mut format = None;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|error| bound("body", format!("is not a well-formed form: {error}")))?
    {
        let name = field.name().unwrap_or_default().to_string();
        let bytes = field
            .bytes()
            .await
            .map_err(|error| bound("body", format!("is not a well-formed form: {error}")))?;
        let duplicate = |field: &'static str| bound(field, "is given twice");
        match name.as_str() {
            "file" if file.is_none() => file = Some(bytes),
            "model" if model.is_none() => model = Some(text_field("model", &bytes)?),
            "language" if language.is_none() => {
                language = Some(language_code(text_field("language", &bytes)?)?)
            }
            "response_format" if format.is_none() => {
                format = Some(match text_field("response_format", &bytes)?.as_str() {
                    "json" => AnswerFormat::Json,
                    "text" => AnswerFormat::Text,
                    "verbose_json" => AnswerFormat::VerboseJson,
                    other => {
                        return Err(bound(
                            "response_format",
                            format!("{other:?} is not served; json, text and verbose_json are"),
                        ));
                    }
                })
            }
            "file" => return Err(duplicate("file")),
            "model" => return Err(duplicate("model")),
            "language" => return Err(duplicate("language")),
            "response_format" => return Err(duplicate("response_format")),
            other => {
                return Err(bound(
                    "body",
                    format!(
                        "the field {other:?} is not served; file, model, language and response_format are"
                    ),
                ));
            }
        }
    }
    Ok(AudioForm {
        file: file.ok_or_else(|| bound("file", "an audio file is required"))?,
        model: model.ok_or_else(|| bound("model", "a model name is required"))?,
        language,
        format: format.unwrap_or(AnswerFormat::Json),
    })
}

fn within_body_bound(body: &Bytes, max_request_bytes: u64) -> Result<(), ServeError> {
    if body.len() as u64 > max_request_bytes {
        return Err(bound("body", format!("at most {max_request_bytes} bytes")));
    }
    Ok(())
}

fn joined_text(segments: &[SpeechSegment]) -> String {
    segments
        .iter()
        .map(|segment| segment.text.as_str())
        .collect::<String>()
        .trim()
        .to_string()
}

fn answer(
    form_format: AnswerFormat,
    task: SpeechTask,
    language: Option<&str>,
    duration_seconds: f64,
    segments: &[SpeechSegment],
) -> Response {
    let text = joined_text(segments);
    match form_format {
        AnswerFormat::Json => axum::Json(serde_json::json!({ "text": text })).into_response(),
        AnswerFormat::Text => {
            ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], text).into_response()
        }
        AnswerFormat::VerboseJson => {
            let listed: Vec<serde_json::Value> = segments
                .iter()
                .enumerate()
                .map(|(id, segment)| {
                    serde_json::json!({
                        "id": id,
                        "start": segment.start_seconds,
                        "end": segment.end_seconds,
                        "text": segment.text,
                    })
                })
                .collect();
            axum::Json(serde_json::json!({
                "task": match task {
                    SpeechTask::Transcribe => "transcribe",
                    SpeechTask::Translate => "translate",
                },
                "language": language,
                "duration": duration_seconds,
                "text": text,
                "segments": listed,
            }))
            .into_response()
        }
    }
}

fn speech_samples(file: &[u8], bounds: &anet_media::AudioBounds) -> Result<Vec<f32>, ServeError> {
    let refused = |error: anet_media::MediaError| bound("file", error.to_string());
    let audio = anet_media::decode_audio(file, bounds).map_err(refused)?;
    anet_media::resample_mono(&audio.samples, audio.sample_rate, SPEECH_SAMPLE_RATE)
        .map_err(refused)
}

async fn speech_to_text(
    state: AppState,
    connection: ConnectionInfo,
    headers: HeaderMap,
    body: Bytes,
    task: SpeechTask,
) -> Result<Response, ApiError> {
    let settings = state.settings();
    let session = state.authenticate(&connection, &headers)?;
    state.refuse_recorded(
        &session,
        within_body_bound(&body, settings.max_request_bytes),
    )?;
    let form = state.refuse_recorded(&session, read_form(&headers, body).await)?;
    let model =
        state.refuse_recorded(&session, super::bounds::bound_model_name(Some(form.model)))?;
    let _slot = state.take_slot(&connection, &session, settings.max_requests_per_session)?;
    let bounds = anet_media::AudioBounds {
        max_seconds: f64::from(settings.max_audio_seconds),
        max_samples: media_room::most_samples_per_request(&settings),
    };
    let file = form.file;
    let unpacked = state
        .media_room
        .unpack(media_room::most_clip_bytes(&settings), move || {
            let samples = speech_samples(&file, &bounds)?;
            let held_bytes = size_of_val(samples.as_slice()) as u64;
            Ok((samples, held_bytes))
        })
        .await;
    let (samples, _held) = state.refuse_recorded(&session, unpacked)?;
    let duration_seconds = samples.len() as f64 / f64::from(SPEECH_SAMPLE_RATE);
    let transcriptions = Arc::clone(&state.transcriptions);
    let language = form.language.clone();
    let segments = tokio::task::spawn_blocking(move || {
        transcriptions.transcribe(&session, &model, &samples, task, language)
    })
    .await
    .map_err(|error| ServeError::Engine(format!("the transcription stopped: {error}")))??;
    Ok(answer(
        form.format,
        task,
        form.language.as_deref(),
        duration_seconds,
        &segments,
    ))
}

pub(super) async fn transcriptions(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    speech_to_text(state, connection, headers, body, SpeechTask::Transcribe).await
}

pub(super) async fn translations(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    speech_to_text(state, connection, headers, body, SpeechTask::Translate).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form(parts: &[(&str, &[u8])]) -> (HeaderMap, Bytes) {
        let boundary = "anet-test-boundary";
        let mut body = Vec::new();
        for (name, value) in parts {
            body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            if *name == "file" {
                body.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes(),
                );
            } else {
                body.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
                );
            }
            body.extend_from_slice(value);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}")
                .parse()
                .unwrap(),
        );
        (headers, Bytes::from(body))
    }

    fn refused_field(parts: &[(&str, &[u8])]) -> String {
        let (headers, body) = form(parts);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        match runtime.block_on(read_form(&headers, body)) {
            Err(ServeError::Bound { field, reason }) => format!("{field}: {reason}"),
            other => panic!("a refusal was expected, not {other:?}"),
        }
    }

    /// specs/0097 CST-4: the fields in scope are read once each; others are refused by name.
    #[test]
    fn the_form_takes_its_fields_once_and_refuses_others() {
        let (headers, body) = form(&[
            ("file", b"RIFF"),
            ("model", b"whisper-base"),
            ("language", b"de"),
            ("response_format", b"verbose_json"),
        ]);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let read = runtime.block_on(read_form(&headers, body)).unwrap();
        assert_eq!(&read.file[..], b"RIFF");
        assert_eq!(read.model, "whisper-base");
        assert_eq!(read.language.as_deref(), Some("de"));
        assert_eq!(read.format, AnswerFormat::VerboseJson);

        assert!(
            refused_field(&[("file", b"RIFF"), ("model", b"m"), ("temperature", b"0")])
                .contains("\"temperature\"")
        );
        assert!(
            refused_field(&[("file", b"RIFF"), ("model", b"m"), ("prompt", b"pumps")])
                .contains("\"prompt\"")
        );
        assert!(
            refused_field(&[
                ("file", b"RIFF"),
                ("model", b"m"),
                ("response_format", b"srt")
            ])
            .starts_with("response_format")
        );
        assert!(
            refused_field(&[("file", b"RIFF"), ("model", b"m"), ("language", b"English")])
                .starts_with("language")
        );
        assert!(
            refused_field(&[("file", b"RIFF"), ("model", b"m"), ("model", b"n")])
                .starts_with("model")
        );
        assert!(refused_field(&[("model", b"m")]).starts_with("file"));
        assert!(refused_field(&[("file", b"RIFF")]).starts_with("model"));
    }

    #[test]
    fn the_answer_joins_segments_and_lists_them_when_asked() {
        let segments = [
            SpeechSegment {
                start_seconds: 0.0,
                end_seconds: 1.5,
                text: " Pump two".to_string(),
            },
            SpeechSegment {
                start_seconds: 1.5,
                end_seconds: 2.5,
                text: " is leaking.".to_string(),
            },
        ];
        assert_eq!(joined_text(&segments), "Pump two is leaking.");
        let response = answer(
            AnswerFormat::Text,
            SpeechTask::Transcribe,
            None,
            2.5,
            &segments,
        );
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/plain; charset=utf-8"
        );
    }
}
