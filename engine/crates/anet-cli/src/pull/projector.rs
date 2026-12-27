//! The projector `anet pull` brings with a chat model from the hub
//! (specs/0178, WPM-14 to WPM-20 and WPM-24): the file the model sees or
//! hears with.

use super::companion::{self, FetchedCompanion, Kind, Wanted};
use super::model_files::ModelFiles;
use super::room::StoreNeeds;
use super::{Fit, service_takes};
use crate::screen::printable;
use crate::{CliError, Options, io_error};
use anet_client::Client;
use anet_gguf::GgufHeader;
use anet_pull::{HttpsClient, PinnedFile, PublishedProjector};
use anet_serve::api::model_kind::{self, ProjectorHeader};
use anet_serve::fit::{Companions, projector_reservation};
use anet_trust::ModelRole;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// The projector a pull would bring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Choice {
    /// None is published, or the person asked for none.
    Nothing,
    /// There is one, and this is why it is not brought.
    NotBrought(String),
    One {
        file: PinnedFile,
        has_another_name: bool,
    },
}

pub(super) fn choice(options: &Options, published: &PublishedProjector, status: &Value) -> Choice {
    if options.no_projector || *published == PublishedProjector::None {
        return Choice::Nothing;
    }
    if !service_takes(status, "projector") {
        return Choice::NotBrought(
            "the service takes none from a pull; it has to be restarted to run this release"
                .to_string(),
        );
    }
    match published {
        PublishedProjector::None => Choice::Nothing,
        PublishedProjector::NotTaken(reason) => Choice::NotBrought(reason.clone()),
        PublishedProjector::One {
            file,
            has_another_name,
        } => Choice::One {
            file: file.clone(),
            has_another_name: *has_another_name,
        },
    }
}

/// What the header of the projector says against bringing it.
struct Judge {
    /// The model's embedding length, where only the projector's stated width
    /// shows that the two belong together.
    width_to_state: Option<Option<u32>>,
}

impl Judge {
    fn new(has_another_name: bool, embedding_length: Option<u32>) -> Self {
        Self {
            width_to_state: has_another_name.then_some(embedding_length),
        }
    }

    fn read(&self, header: &GgufHeader) -> Result<ProjectorHeader, String> {
        let projector = ProjectorHeader::of(header).map_err(|error| error.to_string())?;
        let is_shown_to_fit = match self.width_to_state {
            None => true,
            Some(None) => false,
            Some(Some(width)) => projector.states_width(width),
        };
        if is_shown_to_fit {
            Ok(projector)
        } else {
            Err(
                "it is named after another model, and its header does not show that it fits this one"
                    .to_string(),
            )
        }
    }
}

/// Fetches the projector of a model that was just downloaded to `paths`, and
/// answers with `None` where the pull goes on without one.
pub(super) async fn fetch_for_new(
    client: &mut Client,
    https: &HttpsClient,
    fit: &Fit,
    choice: Choice,
    (files, paths): (&ModelFiles<'_>, &[PathBuf]),
    (name, staging): (&str, &Path),
) -> Result<Option<FetchedCompanion>, CliError> {
    if choice == Choice::Nothing {
        return Ok(None);
    }
    let parts: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let header = model_kind::read_model_header(&parts)?;
    let role = model_kind::role_of_header(&header)?;
    if role != ModelRole::explanation() {
        say_takes_none(name, role.as_str());
        return Ok(None);
    }
    let (file, has_another_name) = match choice {
        Choice::Nothing => return Ok(None),
        Choice::NotBrought(reason) => {
            say_none_is_brought(name, &reason);
            return Ok(None);
        }
        Choice::One {
            file,
            has_another_name,
        } => (file, has_another_name),
    };
    let width = if has_another_name {
        embedding_length(&header)
    } else {
        Ok(None)
    };
    let judge = match width {
        Ok(width) => Judge::new(has_another_name, width),
        Err(reason) => {
            Kind::Projector.say_left_out(&file.file, &reason);
            return Ok(None);
        }
    };
    let judged = |projector: &GgufHeader| {
        let projector = judge.read(projector)?;
        let companions = Companions {
            projector_tensor_bytes: Some(projector.tensor_bytes),
        };
        fit.load
            .check_fit(&header, 0, companions, false, fit.budget_bytes)
            .map_err(|reason| format!("with it {reason}"))
    };
    let folder = own_folder(files, staging)?;
    let wanted = Wanted {
        kind: Kind::Projector,
        needs: StoreNeeds::of_new(files.bytes(), file.size),
        pinned: file,
        judged: &judged,
        model_name: name,
        staging: &folder,
    };
    let fetched = wanted.fetch(client, https).await?;
    if fetched.is_none() {
        remove_folder_if_empty(&folder)?;
    }
    Ok(fetched)
}

/// What a pull does about the projector of a model the store holds.
#[derive(Debug, PartialEq, Eq)]
enum HeldModel {
    /// It has one, or none is asked for.
    StaysAsItIs,
    /// It is no chat model.
    TakesNone,
    LacksFor(String),
    Lacks {
        file: PinnedFile,
        has_another_name: bool,
    },
}

fn judge_held(model: &Value, choice: Choice) -> HeldModel {
    let has_one = model["media"]
        .as_array()
        .is_none_or(|media| !media.is_empty());
    if choice == Choice::Nothing {
        return HeldModel::StaysAsItIs;
    }
    if model["role"] != ModelRole::EXPLANATION {
        return HeldModel::TakesNone;
    }
    if has_one {
        return HeldModel::StaysAsItIs;
    }
    match choice {
        Choice::Nothing => HeldModel::StaysAsItIs,
        Choice::NotBrought(reason) => HeldModel::LacksFor(reason),
        Choice::One {
            file,
            has_another_name,
        } => HeldModel::Lacks {
            file,
            has_another_name,
        },
    }
}

/// Gives the model the store holds the projector it lacks, and answers
/// whether anything is said of the model already.
pub(super) async fn update_held(
    client: &mut Client,
    https: &HttpsClient,
    (model, name): (&Value, &str),
    files: &ModelFiles<'_>,
    choice: Choice,
    fit: &Fit,
    staging: &Path,
) -> Result<bool, CliError> {
    let (file, has_another_name) = match judge_held(model, choice) {
        HeldModel::StaysAsItIs => return Ok(false),
        HeldModel::TakesNone => {
            say_takes_none(name, model["role"].as_str().unwrap_or("another use"));
            return Ok(false);
        }
        HeldModel::LacksFor(reason) => {
            say_none_is_brought(name, &reason);
            return Ok(false);
        }
        HeldModel::Lacks {
            file,
            has_another_name,
        } => (file, has_another_name),
    };
    let embedding_length = model["embedding_length"]
        .as_u64()
        .and_then(|length| u32::try_from(length).ok());
    let judge = Judge::new(has_another_name, embedding_length);
    let judged = |projector: &GgufHeader| {
        let projector = judge.read(projector)?;
        check_held_memory(model, &projector, fit.budget_bytes)
    };
    let folder = own_folder(files, staging)?;
    let wanted = Wanted {
        kind: Kind::Projector,
        needs: StoreNeeds::of_held(companion::listed_bytes(model)?, file.size),
        pinned: file,
        judged: &judged,
        model_name: name,
        staging: &folder,
    };
    let Some(fetched) = wanted.fetch(client, https).await? else {
        remove_folder_if_empty(&folder)?;
        return Ok(false);
    };
    let added = companion::add_to_held(client, model, name, files, fetched).await;
    let removed = remove_folder_if_empty(&folder);
    added?;
    removed?;
    Ok(true)
}

/// Whether the least the stored model needs leaves room for the projector.
/// The service judges the whole of it once more, at the limits the model is
/// loaded with next (WPM-21); while those are not the listed ones, only it
/// can tell.
fn check_held_memory(
    model: &Value,
    projector: &ProjectorHeader,
    budget_bytes: u64,
) -> Result<(), String> {
    let may_be_given_less = model["context_follows_the_machine"] == true;
    if may_be_given_less || !model["limits_when_loaded_again"].is_null() {
        return Ok(());
    }
    let cache = &model["cache"];
    let in_full = cache["needed_bytes_in_full"]
        .as_u64()
        .ok_or("the service does not say what the model needs")?;
    let least = cache["needed_bytes_in_eight_bits"]
        .as_u64()
        .map_or(in_full, |bytes| bytes.min(in_full));
    let needed = projector_reservation(projector.tensor_bytes);
    let left = budget_bytes.saturating_sub(least);
    if needed <= left {
        return Ok(());
    }
    Err(format!(
        "it needs {} MiB of memory, and the model leaves {} MiB of the engine's",
        needed.div_ceil(1 << 20),
        left >> 20
    ))
}

fn say_none_is_brought(name: &str, reason: &str) {
    eprintln!(
        "anet: {name} comes without its projector and answers text only: {}",
        printable(reason)
    );
}

fn say_takes_none(name: &str, role: &str) {
    eprintln!(
        "anet: the projector published with {name} is left out: the model is for {role}, not for chat"
    );
}

/// The model itself is judged elsewhere, so a header without a readable
/// description costs it the projector and no more.
fn embedding_length(header: &GgufHeader) -> Result<Option<u32>, String> {
    anet_gguf::ModelDescription::of_header(header)
        .map(|described| described.embedding_length)
        .map_err(|error| format!("the model's header does not show that it fits: {error}"))
}

/// WPM-24: a projector is often shared by several models of a repository, so
/// it arrives in a folder of the model's own.
fn own_folder(files: &ModelFiles<'_>, staging: &Path) -> Result<PathBuf, CliError> {
    let folder = staging.join(format!("{}.projector", files.first()?.sha256));
    anet_trust::store::create_private_directory_if_missing(&folder)?;
    anet_trust::store::open_private_directory(&folder)?;
    Ok(folder)
}

/// Keeps a folder that still holds what a later pull can use.
pub(super) fn remove_folder_if_empty(folder: &Path) -> Result<(), CliError> {
    match std::fs::remove_dir(folder) {
        Ok(()) => Ok(()),
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::DirectoryNotEmpty | std::io::ErrorKind::NotFound
            ) =>
        {
            Ok(())
        }
        Err(source) => Err(io_error("remove", folder)(source)),
    }
}

#[cfg(test)]
#[path = "projector_tests.rs"]
mod tests;
