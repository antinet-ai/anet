//! The drafter `anet pull` brings with a model (specs/0174, DRM-20 to
//! DRM-22, DRM-24 and DRM-46): a second, small model that lets the first
//! answer faster, where the catalog names one for this kind of machine.
//! A pull never fails for want of it; it goes on without.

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

/// What a disk keeps free beside a drafter, for the logs and records that
/// are written on it.
const KEPT_FREE_BYTES: u64 = 1 << 30;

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
    let needs = StoreNeeds {
        import_bytes: model_bytes.saturating_add(drafter.size),
        // The drafter arrives, and then the next version is made of a copy
        // of each file.
        disk_bytes: model_bytes.saturating_add(drafter.size.saturating_mul(2)),
    };
    let staging = staging_folder(options)?;
    let judged = |header: &GgufHeader, file_bytes| {
        fit.load
            .check_drafter(&room, header, file_bytes)
            .map_err(|reason| in_mebibytes(&reason))
    };
    let Some(fetched) =
        fetch_where_it_fits(client, https, &judged, drafter, &needs, (name, &staging)).await?
    else {
        eprintln!("anet: {name} is up to date");
        return Ok(());
    };
    let imported = import_next_version(client, model, name, pinned, &fetched).await;
    if let Err(refusal) = &imported
        && is_about_the_drafter(refusal)
    {
        leave_out(&fetched.pinned, &refusal.to_string(), &staging)?;
        eprintln!("anet: {name} is up to date");
        return Ok(());
    }
    if imported.as_ref().map_or_else(was_judged, |_| true) {
        remove_downloads(std::slice::from_ref(&fetched.path))?;
    }
    eprintln!(
        "anet: {name} v{} has a drafter now, from {}. A model that is loaded gets it when it is loaded again. The version before it stays in the store, {} MiB, and can be removed once it is no longer loaded",
        imported?.version,
        fetched.pinned.repository,
        model_bytes >> 20
    );
    Ok(())
}

/// Whether the service would not add the drafter to the model, which stays
/// as good as it was.
fn is_about_the_drafter(refusal: &CliError) -> bool {
    match refusal {
        CliError::Client(refusal) => matches!(
            refusal.code(),
            Some("model_import_refused" | "not_the_served_version")
        ),
        _ => false,
    }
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
    let import_bytes = model_bytes.saturating_add(drafter.size);
    let needs = StoreNeeds {
        import_bytes,
        // The service takes the files in and then copies them into the
        // store.
        disk_bytes: import_bytes.saturating_mul(2),
    };
    let judged = |drafter: &GgufHeader, file_bytes| {
        model_kind::check_drafter_header(&header, drafter).map_err(|error| error.to_string())?;
        fit.load
            .check_drafter(&room, drafter, file_bytes)
            .map_err(|reason| in_mebibytes(&reason))
    };
    fetch_where_it_fits(client, https, &judged, drafter, &needs, (name, staging)).await
}

fn room_beside(fit: &Fit, header: &GgufHeader) -> Result<RoomForDrafter, CliError> {
    fit.load
        .room_in_the_next_load(header, Companions::default(), fit.budget_bytes)
        .map_err(|error| CliError::Failed(error.to_string()))
}

/// What the service needs to take a model with its drafter.
struct StoreNeeds {
    /// The files of the import.
    import_bytes: u64,
    /// What they take of the store's disk until the import is done.
    disk_bytes: u64,
}

impl StoreNeeds {
    /// Why the service would not take them. `still_to_come` counts the
    /// drafter's download, which may go to the same disk.
    fn check(&self, status: &Value, still_to_come: u64) -> Result<(), String> {
        if let Some(limit) = status["model_max_import_bytes"].as_u64()
            && self.import_bytes > limit
        {
            return Err(format!(
                "with it the model has {} MiB, and the site takes {} MiB (model_max_import_bytes)",
                self.import_bytes.div_ceil(1 << 20),
                limit >> 20
            ));
        }
        let Some(free_bytes) = status["store_free_bytes"].as_u64() else {
            return Err("the service could not measure the store's disk".to_string());
        };
        let needed_bytes = self
            .disk_bytes
            .saturating_add(still_to_come)
            .saturating_add(KEPT_FREE_BYTES);
        if needed_bytes > free_bytes {
            return Err(no_disk("the store's disk", needed_bytes, free_bytes));
        }
        Ok(())
    }
}

type Judged<'a> = dyn Fn(&GgufHeader, u64) -> Result<(), String> + Sync + 'a;

async fn fetch_where_it_fits(
    client: &mut Client,
    https: &HttpsClient,
    judged: &Judged<'_>,
    drafter: PinnedFile,
    needs: &StoreNeeds,
    (name, staging): (&str, &Path),
) -> Result<Option<FetchedDrafter>, CliError> {
    let needed_here = drafter.size.saturating_add(KEPT_FREE_BYTES);
    let room = match anet_host::free_disk_bytes(staging) {
        Err(error) => Err(format!(
            "this machine's disk could not be measured: {error}"
        )),
        Ok(here) if needed_here > here => Err(no_disk("this machine's disk", needed_here, here)),
        Ok(_) => needs.check(&client.status().await?, drafter.size),
    };
    if let Err(reason) = room {
        return leave_out(&drafter, &reason, staging);
    }
    let admission = |header: &GgufHeader, _further_bytes: u64| judged(header, drafter.size);
    let label = format!("{name}, its drafter");
    let files = std::slice::from_ref(&drafter);
    let path = match fetch(https, files, staging, &label, &admission).await {
        Ok(mut paths) => paths.remove(0),
        Err(CliError::Pull(PullError::DoesNotFit(reason))) => {
            return leave_out(&drafter, &reason, staging);
        }
        Err(CliError::Pull(error)) if is_about_the_source(&error) && !error.may_pass() => {
            return leave_out(&drafter, &error.to_string(), staging);
        }
        Err(CliError::Pull(error)) if is_about_the_source(&error) => {
            say_left_out(
                &drafter,
                &format!("{error}. The next pull of the model tries again"),
            );
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    // Where the store shares this machine's disk, the drafter now takes some
    // of the room.
    if let Err(reason) = needs.check(&client.status().await?, 0) {
        return leave_out(&drafter, &reason, staging);
    }
    Ok(Some(FetchedDrafter {
        pinned: drafter,
        path,
    }))
}

/// Whether the drafter could not be had from where it is published. What
/// goes wrong on this machine would go wrong for the model too.
fn is_about_the_source(error: &PullError) -> bool {
    !matches!(
        error,
        PullError::Io { .. } | PullError::Cleanup { .. } | PullError::Tls(_)
    )
}

/// Goes on without the drafter and keeps nothing of it on the disk.
fn leave_out(
    drafter: &PinnedFile,
    reason: &str,
    staging: &Path,
) -> Result<Option<FetchedDrafter>, CliError> {
    say_left_out(drafter, reason);
    anet_pull::discard(drafter, staging)?;
    Ok(None)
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
