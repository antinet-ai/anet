//! The drafter `anet pull` brings with a model (specs/0174, DRM-20 to
//! DRM-22, DRM-24 and DRM-46): a second, small model that lets the first
//! answer faster, where the catalog names one for this kind of machine.
//! A pull never fails for want of it; it goes on without.

use super::Fit;
use super::companion::{self, FetchedCompanion, Kind, Wanted};
use super::model_files::ModelFiles;
use super::room::StoreNeeds;
use crate::{CliError, Options};
use anet_catalog::MachineKind;
use anet_client::{AnetError, Client};
use anet_gguf::GgufHeader;
use anet_pull::{HttpsClient, ModelReference, PinnedFile};
use anet_serve::api::model_kind;
use anet_serve::fit::{Companions, DrafterLeftOut, RoomForDrafter, ServedAs};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// The drafter the catalog names for the model on the service's machine,
/// unless the person or the site wants none.
pub(super) fn wanted(
    options: &Options,
    reference: &ModelReference,
    status: &Value,
) -> Result<Option<PinnedFile>, CliError> {
    wanted_of(options, status, |machine| {
        Ok(anet_pull::drafter_for(reference, machine)?)
    })
}

fn wanted_of(
    options: &Options,
    status: &Value,
    named_for: impl FnOnce(MachineKind) -> Result<Option<PinnedFile>, CliError>,
) -> Result<Option<PinnedFile>, CliError> {
    if options.no_drafter || runs_workers(status) {
        return Ok(None);
    }
    // A service from before specs/0174 names no machine and adds no drafter
    // to a model it holds, and a later one may name a kind this command does
    // not know.
    match serde_json::from_value::<MachineKind>(status["load"]["machine"].clone()) {
        Ok(machine) => named_for(machine),
        Err(_) => Ok(None),
    }
}

fn runs_workers(status: &Value) -> bool {
    status["runs_models_in_workers"] == true
}

/// What a pull does about the drafter of a model the store already holds.
#[derive(Debug, PartialEq, Eq)]
enum HeldModel {
    /// It is what the pull asks for.
    UpToDate,
    /// It has a drafter this pull would not bring, and keeps it.
    KeepsItsDrafter,
    Lacks(PinnedFile, RoomForDrafter),
}

fn judge_held(
    model: &Value,
    wanted: Option<PinnedFile>,
    status: &Value,
    fit: &Fit,
) -> Result<HeldModel, CliError> {
    if runs_workers(status) {
        return Ok(HeldModel::UpToDate);
    }
    let drafter = &model["drafter"];
    let room: RoomForDrafter = serde_json::from_value(drafter["room"].clone())
        .map_err(|error| AnetError::Answer(format!("a listed model's room: {error}")))?;
    if fit.load.rules_out_a_drafter(&room).is_some() {
        return Ok(HeldModel::UpToDate);
    }
    let held = drafter["sha256"].as_str();
    Ok(match (held, wanted) {
        (Some(held), Some(wanted)) if held == wanted.sha256 => HeldModel::UpToDate,
        (Some(_), _) => HeldModel::KeepsItsDrafter,
        (None, Some(wanted)) => HeldModel::Lacks(wanted, room),
        (None, None) => HeldModel::UpToDate,
    })
}

/// Finishes the pull of a model the store holds: it is up to date, or gets
/// the drafter it lacks where there is room for one.
pub(super) async fn update_held(
    client: &mut Client,
    https: &HttpsClient,
    (model, name): (&Value, &str),
    files: &ModelFiles<'_>,
    wanted: Option<PinnedFile>,
    (status, fit): (&Value, &Fit),
    staging: &Path,
) -> Result<(), CliError> {
    // No chat model of this engine, or a service from before specs/0174.
    if model["drafter"].is_null() {
        eprintln!("anet: {name} is up to date");
        return Ok(());
    }
    let (drafter, room) = match judge_held(model, wanted, status, fit)? {
        HeldModel::UpToDate => {
            eprintln!("anet: {name} is up to date");
            return Ok(());
        }
        HeldModel::KeepsItsDrafter => {
            eprintln!(
                "anet: {name} is up to date. It keeps the drafter it is stored with, which this pull does not bring; draft_tokens 0 in the site's settings turns drafting off"
            );
            return Ok(());
        }
        HeldModel::Lacks(drafter, room) => (drafter, room),
    };
    let size = drafter.size;
    let judged = |header: &GgufHeader| {
        fit.load
            .check_drafter(&room, header, size)
            .map_err(|reason| in_mebibytes(&reason))
    };
    let wanted = Wanted {
        kind: Kind::Drafter,
        pinned: drafter,
        judged: &judged,
        needs: StoreNeeds::of_held(companion::listed_bytes(model)?, size),
        model_name: name,
        staging,
    };
    match wanted.fetch(client, https).await? {
        Some(fetched) => companion::add_to_held(client, model, name, files, fetched).await,
        None => {
            eprintln!("anet: {name} is up to date");
            Ok(())
        }
    }
}

/// Fetches the drafter of a model that was just downloaded to `paths`, and
/// answers with `None` where the pull goes on without one.
pub(super) async fn fetch_for_new(
    client: &mut Client,
    https: &HttpsClient,
    fit: &Fit,
    drafter: PinnedFile,
    (files, paths): (&ModelFiles<'_>, &[PathBuf]),
    (name, staging): (&str, &Path),
) -> Result<Option<FetchedCompanion>, CliError> {
    let parts: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let header = model_kind::read_model_header(&parts)
        .map_err(|error| CliError::Failed(error.to_string()))?;
    let load = fit
        .load
        .sized_for(
            &header,
            Companions::default(),
            ServedAs::Chat,
            fit.budget_bytes,
        )
        .map_err(|error| CliError::Failed(error.to_string()))?;
    let room = load
        .room_in_the_next_load(&header, Companions::default(), fit.budget_bytes)
        .map_err(|error| CliError::Failed(error.to_string()))?;
    if load.rules_out_a_drafter(&room).is_some() {
        return Ok(None);
    }
    let size = drafter.size;
    let judged = |drafter: &GgufHeader| {
        model_kind::check_drafter_header(&header, drafter).map_err(|error| error.to_string())?;
        load.check_drafter(&room, drafter, size)
            .map_err(|reason| in_mebibytes(&reason))
    };
    let wanted = Wanted {
        kind: Kind::Drafter,
        pinned: drafter,
        judged: &judged,
        needs: StoreNeeds::of_new(files.bytes(), size),
        model_name: name,
        staging,
    };
    wanted.fetch(client, https).await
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

#[cfg(test)]
#[path = "drafter_tests.rs"]
mod tests;
