//! Entry points for the request-body fuzz target (specs/0067, TMF-13),
//! compiled only under `cfg(fuzzing)` (TMF-14). Each runs the bytes through
//! the same parse, translation and bound functions as its route, under the
//! site's default settings, up to the point where the engine would start.

use super::types::{ChatCompletionRequest, LoginRequest, ModelRequest};
use super::{bounds, parse_body};
use anet_trust::{ServeSettings, Settings};
use std::sync::LazyLock;

static SETTINGS: LazyLock<ServeSettings> = LazyLock::new(ServeSettings::default);

fn chat(request: ChatCompletionRequest) {
    let _ = bounds::bound_request(request, &SETTINGS);
}

pub fn chat_body(body: &[u8]) {
    if let Ok(request) = parse_body::<ChatCompletionRequest>(body, &SETTINGS) {
        chat(request);
    }
}

pub fn messages_body(body: &[u8]) {
    if let Ok(request) = parse_body::<super::messages::MessagesRequest>(body, &SETTINGS)
        && let Ok(translated) = super::messages::translate(request)
    {
        chat(translated);
    }
}

pub fn responses_body(body: &[u8]) {
    if let Ok(request) = parse_body::<super::responses::ResponsesRequest>(body, &SETTINGS)
        && let Ok(translated) = super::responses::fuzz_translate(request)
    {
        chat(translated);
    }
}

pub fn embeddings_body(body: &[u8]) {
    super::embeddings::fuzz_body(body, &SETTINGS);
}

pub fn task_bodies(body: &[u8]) {
    let _ = parse_body::<super::tasks::DecideRequest>(body, &SETTINGS);
    if let Ok(request) = parse_body::<super::tasks::ActionRequest>(body, &SETTINGS) {
        let _ = super::tasks::bound_action(request, &SETTINGS);
    }
}

pub fn typed_bodies(body: &[u8]) {
    super::typed::fuzz_body(body, &SETTINGS);
}

pub fn import_descriptions(body: &[u8]) {
    super::model_import::fuzz_description(body, SETTINGS.model_max_import_bytes);
}

/// The login, model, settings and password bodies, and the vision tier's.
pub fn administration_bodies(body: &[u8]) {
    let _ = parse_body::<LoginRequest>(body, &SETTINGS);
    let _ = parse_body::<ModelRequest>(body, &SETTINGS);
    if let Ok(settings) = parse_body::<Settings>(body, &SETTINGS) {
        let _ = settings.validate();
    }
    let _ = parse_body::<super::console::PasswordChange>(body, &SETTINGS);
    #[cfg(unix)]
    {
        let _ = parse_body::<super::vision_egress::VisionEgressSet>(body, &SETTINGS);
        let _ = parse_body::<super::vision_listeners::VisionListenersSet>(body, &SETTINGS);
        let _ = parse_body::<super::vision_models::ChangeVisionModels>(body, &SETTINGS);
    }
}
