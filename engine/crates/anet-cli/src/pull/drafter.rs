//! The drafter `anet pull` brings with a model (specs/0174, DRM-20 to
//! DRM-22, DRM-24 and DRM-46): a second, small model that lets the first
//! answer faster, where the catalog names one for this kind of machine.
//! A pull never fails for want of room for it; it goes on without.

use super::{
    Fit, Imported, fetch, model_source, remove_downloads, staging_folder, stored_as, was_judged,
};
use crate::{CliError, Options, io_error};
use anet_catalog::MachineKind;
use anet_client::{AnetError, Client, DrafterImport};
use anet_gguf::GgufHeader;
use anet_pull::{HttpsClient, ModelReference, PinnedFile, PullError};
use anet_serve::api::model_kind;
use anet_serve::fit::{Companions, DrafterLeftOut, RoomForDrafter};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// A drafter on this machine's disk, ready to be sent to the service.
pub(super) struct FetchedDrafter {
    pub(super) pinned: PinnedFile,
    pub(super) path: PathBuf,
}

/// The drafter the catalog names for the model on the service's machine,
/// unless the person or the site wants none.
pub(super) fn wanted(
    options: &Options,
    reference: &ModelReference,
    status: &Value,
) -> Result<Option<PinnedFile>, CliError> {
    if options.no_drafter || runs_workers(status) {
        return Ok(None);
    }
    // A service from before specs/0174 names no machine and adds no drafter
    // to a model it holds.
    let machine: Option<MachineKind> = serde_json::from_value(status["load"]["machine"].clone())
        .map_err(|error| AnetError::Answer(format!("the service's kind of machine: {error}")))?;
    match machine {
        Some(machine) => Ok(anet_pull::drafter_for(reference, machine)?),
        None => Ok(None),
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
    options: &Options,
    https: &HttpsClient,
    model: &Value,
    (name, pinned): (&str, &[PinnedFile]),
    wanted: Option<PinnedFile>,
    status: &Value,
) -> Result<(), CliError> {
    // No chat model of this engine, or a service from before specs/0174.
    if model["drafter"].is_null() {
        eprintln!("anet: {name} is up to date");
        return Ok(());
    }
    let mut fit = Fit::of_service(status)?;
    fit.serve_as(Some(model))?;
    let (drafter, room) = match judge_held(model, wanted, status, &fit)? {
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
    let model_bytes = model["bytes"]
        .as_u64()
        .ok_or_else(|| AnetError::Answer("a model is listed without its size".to_string()))?;
    // The drafter arrives, and then the next version is made of a copy of
    // each file.
    let store_needs = model_bytes.saturating_add(drafter.size.saturating_mul(2));
    let staging = staging_folder(options)?;
    let Some(fetched) = fetch_where_it_fits(
        client,
        https,
        &fit,
        &room,
        drafter,
        store_needs,
        (name, &staging),
    )
    .await?
    else {
        eprintln!("anet: {name} is up to date");
        return Ok(());
    };
    let imported = import_next_version(client, model, name, pinned, &fetched).await;
    if imported.as_ref().map_or_else(was_judged, |_| true) {
        remove_downloads(std::slice::from_ref(&fetched.path))?;
    }
    eprintln!(
        "anet: {name} v{} has a drafter now, from {}; the version before it stays in the store",
        imported?.version, fetched.pinned.repository
    );
    Ok(())
}

async fn import_next_version(
    client: &mut Client,
    model: &Value,
    name: &str,
    pinned: &[PinnedFile],
    fetched: &FetchedDrafter,
) -> Result<Imported, CliError> {
    let bundle = model["digest"]
        .as_str()
        .ok_or_else(|| AnetError::Answer("a model is listed without its digest".to_string()))?;
    eprintln!("anet: checking and signing {name}");
    let answer = client
        .import_drafter(&DrafterImport {
            bundle: bundle.to_string(),
            drafter: fetched.path.clone(),
            source: model_source(pinned, Some(&fetched.pinned))?,
        })
        .await?;
    stored_as(&answer)
}

/// Fetches the drafter of a model that was just downloaded to `paths`, and
/// answers with `None` where the pull goes on without one.
pub(super) async fn fetch_for_new(
    client: &mut Client,
    https: &HttpsClient,
    fit: &Fit,
    drafter: PinnedFile,
    paths: &[PathBuf],
    (name, staging): (&str, &Path),
) -> Result<Option<FetchedDrafter>, CliError> {
    let parts: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let header = model_kind::read_model_header(&parts)
        .map_err(|error| CliError::Failed(error.to_string()))?;
    let room = room_beside(fit, &header)?;
    if fit.load.rules_out_a_drafter(&room).is_some() {
        return Ok(None);
    }
    let mut model_bytes: u64 = 0;
    for path in paths {
        let metadata = std::fs::metadata(path).map_err(io_error("inspect", path))?;
        model_bytes = model_bytes.saturating_add(metadata.len());
    }
    // The service takes the files in and then copies them into the store.
    let store_needs = model_bytes.saturating_add(drafter.size).saturating_mul(2);
    fetch_where_it_fits(
        client,
        https,
        fit,
        &room,
        drafter,
        store_needs,
        (name, staging),
    )
    .await
}

fn room_beside(fit: &Fit, header: &GgufHeader) -> Result<RoomForDrafter, CliError> {
    let companions = Companions::default();
    fit.load
        .outlook(header, companions, fit.budget_bytes)
        .and_then(|outlook| {
            fit.load.room_for_drafter(
                header,
                companions,
                outlook.listed_precision(),
                fit.budget_bytes,
            )
        })
        .map_err(|error| CliError::Failed(error.to_string()))
}

async fn fetch_where_it_fits(
    client: &mut Client,
    https: &HttpsClient,
    fit: &Fit,
    room: &RoomForDrafter,
    drafter: PinnedFile,
    store_needs: u64,
    (name, staging): (&str, &Path),
) -> Result<Option<FetchedDrafter>, CliError> {
    let here = anet_host::free_disk_bytes(staging).map_err(io_error("measure", staging))?;
    if drafter.size > here {
        say_left_out(
            &drafter,
            &no_disk("this machine's disk", drafter.size, here),
        );
        return Ok(None);
    }
    if let Err(reason) = check_store_disk(client, store_needs).await? {
        say_left_out(&drafter, &reason);
        return Ok(None);
    }
    let admission = |header: &GgufHeader, _further_bytes: u64| {
        fit.load
            .check_drafter(room, header, drafter.size)
            .map_err(|reason| in_mebibytes(&reason))
    };
    let label = format!("{name}, its drafter");
    let files = std::slice::from_ref(&drafter);
    let path = match fetch(https, files, staging, &label, &admission).await {
        Ok(mut paths) => paths.remove(0),
        Err(CliError::Pull(PullError::DoesNotFit(reason))) => {
            say_left_out(&drafter, &reason);
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    // Where the store shares this machine's disk, the drafter now takes some
    // of the room.
    if let Err(reason) = check_store_disk(client, store_needs).await? {
        say_left_out(&drafter, &reason);
        remove_downloads(&[path])?;
        return Ok(None);
    }
    Ok(Some(FetchedDrafter {
        pinned: drafter,
        path,
    }))
}

async fn check_store_disk(
    client: &mut Client,
    needed_bytes: u64,
) -> Result<Result<(), String>, CliError> {
    let free_bytes = client.status().await?["store_free_bytes"]
        .as_u64()
        .ok_or_else(|| {
            AnetError::Answer("the service's status has no free disk space".to_string())
        })?;
    Ok(if needed_bytes > free_bytes {
        Err(no_disk("the store's disk", needed_bytes, free_bytes))
    } else {
        Ok(())
    })
}

fn no_disk(which: &str, needed_bytes: u64, free_bytes: u64) -> String {
    format!(
        "{which} needs {} MiB for it and has {} MiB free",
        needed_bytes.div_ceil(1 << 20),
        free_bytes >> 20
    )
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

fn say_left_out(drafter: &PinnedFile, reason: &str) {
    eprintln!(
        "anet: going on without the drafter {}: {reason}",
        drafter.file
    );
}

#[cfg(test)]
#[path = "drafter_tests.rs"]
mod tests;
