//! `POST /v1/models/fit` (specs/0191, MSR-13): whether a model that is not
//! downloaded yet would load here, judged from the headers of its files, and
//! whether a drafter or a projector would beside it or beside a model the
//! store holds. The command that pulls sends the headers and no address, and
//! the service downloads nothing.

use super::body::{BodyReader, read_import_description};
use super::model_import::MODEL_IMPORT_HEADER_BYTES;
use super::pull_check::Companion;
use super::{ApiError, AppState, model_kind, validate_model_name};
use crate::engine::served_versions;
use crate::errors::ServeError;
use crate::fit::{Companions, DrafterLeftOut, LoadSettings, ServedAs, Unfit};
use crate::peer::ConnectionInfo;
use anet_explain::errors::{LoadModelError, ProjectorError};
use anet_explain::measure::MeasureError;
use anet_explain::memory::projector_reservation;
use anet_gguf::GgufHeader;
use axum::Json;
use axum::body::Body;
use axum::extract::{ConnectInfo, State};
use axum::http::HeaderMap;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// The largest header seen is 20 MB, nearly all of it the vocabulary.
const MOST_HEADER_BYTES: u64 = 64 << 20;

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SentHeader {
    /// What is sent of the file: all of it up to its weights.
    header_bytes: u64,
    /// The size of the whole file.
    file_bytes: u64,
}

/// What stands before the headers, which follow in the order of these
/// fields.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FitDescription {
    /// The name the model is or would be stored under, whose own limits it
    /// is judged with.
    name: String,
    /// The model's files in order; none for a model the store holds.
    files: Vec<SentHeader>,
    drafter: Option<SentHeader>,
    projector: Option<SentHeader>,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
pub(super) struct Judgement {
    /// Null while the models in use leave no room to measure this one.
    fits: Option<bool>,
    /// Why it does not, or is not judged, for a person; none for a drafter
    /// where the site would load none, whichever it is.
    reason: Option<String>,
    /// False for a projector this release cannot open beside the model, and
    /// left out of every other answer (specs/0203, PRJ-8 and PRJ-10).
    #[serde(skip_serializing_if = "Option::is_none")]
    opens: Option<bool>,
}

impl Judgement {
    fn of(checked: Result<(), Unfit>) -> Self {
        let (fits, reason) = match checked {
            Ok(()) => (Some(true), None),
            Err(Unfit::Refused(reason)) => (Some(false), Some(reason)),
            Err(Unfit::NotJudgedNow(reason)) => (None, Some(reason)),
        };
        Self {
            fits,
            reason,
            opens: None,
        }
    }

    fn is_refused(&self) -> bool {
        self.fits == Some(false)
    }
}

/// Why something is not known to fit whose memory could not be reckoned.
fn unfit(error: &LoadModelError) -> Unfit {
    match error.not_measured() {
        Some(MeasureError::NoRoom { .. }) => Unfit::NotJudgedNow(error.to_string()),
        _ => Unfit::Refused(error.to_string()),
    }
}

#[derive(Debug, Serialize)]
pub(super) struct FitAnswer {
    model: Judgement,
    /// The drafter or the projector beside the model; null where none was
    /// sent or the model itself does not fit.
    companion: Option<Judgement>,
}

fn refused(reason: impl Into<String>) -> ServeError {
    ServeError::ModelImportRefused(reason.into())
}

pub(super) async fn judge(
    State(state): State<AppState>,
    ConnectInfo(connection): ConnectInfo<ConnectionInfo>,
    headers: HeaderMap,
    body: Body,
) -> Result<Json<FitAnswer>, ApiError> {
    let session = state
        .authenticate(&connection, &headers)
        .map_err(|error| state.settle(&connection, error))?;
    // Whoever may import a model may ask, and nobody else can have the
    // service read headers.
    state
        .access
        .site_signing_key_pair(&session)
        .map_err(|error| state.settle(&connection, error.into()))?;
    // The headers of one question at a time, and no import has to wait.
    let hold = Arc::clone(&state.fit_question).lock_owned().await;
    let (description, mut reader): (FitDescription, _) = read_import_description(
        &headers,
        MODEL_IMPORT_HEADER_BYTES,
        body,
        ServeError::ModelImportRefused,
    )
    .await?;
    validate_model_name(&description.name)?;
    let sent_bytes = description
        .files
        .iter()
        .chain(&description.drafter)
        .chain(&description.projector)
        .try_fold(0u64, |total, sent| total.checked_add(sent.header_bytes));
    if sent_bytes.is_none_or(|total| total > MOST_HEADER_BYTES) {
        return Err(refused("the headers are larger than any model's").into());
    }
    if description.drafter.is_some() && description.projector.is_some() {
        return Err(refused("a model is given a drafter or a projector, not both").into());
    }
    let mut parts = Vec::with_capacity(description.files.len());
    for sent in &description.files {
        parts.push(read_header(&mut reader, *sent).await?);
    }
    let companion = match (description.drafter, description.projector) {
        (Some(sent), _) => Some((
            Companion::Drafter,
            read_header(&mut reader, sent).await?,
            sent.file_bytes,
        )),
        (None, Some(sent)) => Some((
            Companion::Projector,
            read_header(&mut reader, sent).await?,
            sent.file_bytes,
        )),
        (None, None) => None,
    };
    let load = LoadSettings::of(
        &state.settings().for_model(&description.name),
        state.engine.weight_reading(),
    );
    let budget_bytes = state.budget.memory_bytes();
    let store = Arc::clone(&state.store);
    let name = description.name;
    let answer = super::import_blocking(Some(hold), move || {
        let mut companion = companion;
        let header = if parts.is_empty() {
            let held = served_versions(store.list(&session)?)
                .remove(&name)
                .ok_or_else(|| ServeError::UnknownModel(name.clone()))?;
            // Asked of the model by its name alone, the answer tells whether
            // the projector it is stored with opens (specs/0203, PRJ-10).
            if let (None, Some(path)) = (&companion, &held.projector_path) {
                let projector = anet_gguf::read(path)
                    .map_err(|error| refused(format!("the stored projector: {error}")))?;
                let file_bytes = projector.data_offset.saturating_add(projector.data_size);
                companion = Some((Companion::Projector, projector, file_bytes));
            }
            let paths: Vec<_> = held.part_paths.iter().map(AsRef::as_ref).collect();
            model_kind::read_model_header(&paths)?
        } else {
            anet_gguf::split::merge_split_parts(parts)
                .map_err(|error| refused(format!("the model's headers: {error}")))?
        };
        judge_header(&load, &header, companion.as_ref(), budget_bytes)
    })
    .await?
    .map_err(|error| state.settle(&connection, error))?;
    Ok(Json(answer))
}

async fn read_header(reader: &mut BodyReader, sent: SentHeader) -> Result<GgufHeader, ServeError> {
    let mut bytes = Vec::new();
    reader
        .read_exact(sent.header_bytes, "a header", |piece| {
            bytes.extend_from_slice(piece);
            Ok(())
        })
        .await?;
    anet_gguf::read_reader(bytes.as_slice(), sent.file_bytes)
        .map_err(|error| refused(format!("the header is not a GGUF file's: {error}")))
}

fn judge_header(
    load: &LoadSettings,
    header: &GgufHeader,
    companion: Option<&(Companion, GgufHeader, u64)>,
    budget_bytes: u64,
) -> Result<FitAnswer, ServeError> {
    let pooled = model_kind::role_of_header(header)?.is_pooled();
    let model = Judgement::of(load.check_fit(header, Companions::default(), pooled, budget_bytes));
    let companion = match companion {
        Some((Companion::Drafter, drafter, file_bytes)) if !model.is_refused() => Some(
            judge_drafter(load, header, drafter, *file_bytes, budget_bytes),
        ),
        Some((Companion::Projector, projector, _)) if !model.is_refused() => {
            Some(judge_projector(load, header, projector, budget_bytes))
        }
        _ => None,
    };
    Ok(FitAnswer { model, companion })
}

fn judge_drafter(
    load: &LoadSettings,
    header: &GgufHeader,
    drafter: &GgufHeader,
    file_bytes: u64,
    budget_bytes: u64,
) -> Judgement {
    let companions = Companions::default();
    let sized = load
        .sized_for(header, companions, ServedAs::Chat, budget_bytes)
        .and_then(|load| {
            let room = load.room_in_the_next_load(header, companions, budget_bytes)?;
            Ok((load, room))
        });
    let (load, room) = match sized {
        Ok(sized) => sized,
        Err(error) => return Judgement::of(Err(unfit(&error.into()))),
    };
    if load.rules_out_a_drafter(&room).is_some() {
        return Judgement {
            fits: Some(false),
            reason: None,
            opens: None,
        };
    }
    let checked = model_kind::check_drafter_header(header, drafter)
        .map_err(|error| Unfit::Refused(error.to_string()))
        .and_then(|()| {
            load.measure_drafter(header, &room, drafter)
                .map_err(|error| unfit(&error))
        })
        .and_then(|()| {
            load.check_drafter(header, &room, drafter, file_bytes)
                .map_err(|reason| Unfit::Refused(in_mebibytes(&reason)))
        });
    Judgement::of(checked)
}

fn in_mebibytes(reason: &DrafterLeftOut) -> String {
    match reason {
        DrafterLeftOut::NoRoom {
            needed_bytes,
            free_bytes,
        } => format!(
            "it needs {} MiB of memory, and the model leaves {} MiB of the engine's",
            needed_bytes.div_ceil(1 << 20),
            free_bytes >> 20
        ),
        other => other.to_string(),
    }
}

fn judge_projector(
    load: &LoadSettings,
    header: &GgufHeader,
    projector: &GgufHeader,
    budget_bytes: u64,
) -> Judgement {
    let reserved = match projector_reservation(header, projector) {
        Ok(reserved) => reserved,
        Err(error @ ProjectorError::NotJudged(_)) => {
            return Judgement::of(Err(Unfit::NotJudgedNow(error.to_string())));
        }
        Err(error) => {
            return Judgement {
                opens: Some(false),
                ..Judgement::of(Err(Unfit::Refused(error.to_string())))
            };
        }
    };
    let companions = Companions {
        projector_bytes: Some(reserved),
    };
    let checked = load
        .check_fit(header, companions, false, budget_bytes)
        .map_err(|unfit| match unfit {
            Unfit::Refused(reason) => Unfit::Refused(format!("with it {reason}")),
            unfit => unfit,
        });
    Judgement::of(checked)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// specs/0174, DRM-24: a person reads how much is needed and how much
    /// there is.
    #[test]
    fn what_is_left_out_is_told_with_both_sizes() {
        let no_room = DrafterLeftOut::NoRoom {
            needed_bytes: (1000 << 20) + 1,
            free_bytes: (800 << 20) + 1,
        };
        assert_eq!(
            in_mebibytes(&no_room),
            "it needs 1001 MiB of memory, and the model leaves 800 MiB of the engine's"
        );
    }
}
