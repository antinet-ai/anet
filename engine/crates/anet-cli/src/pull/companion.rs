//! The second file a pull brings with a model: a drafter (specs/0174) or a
//! projector (specs/0178). It is judged by its header before it is fetched. A
//! pull never fails for want of it; it goes on without.

use super::model_files::ModelFiles;
use super::room::{KEPT_FREE_BYTES, StoreNeeds, free_here, no_disk};
use super::{Imported, Verdict, fetch, judgement_in, sent_headers, service_takes, stored_as};
use crate::screen::printable;
use crate::{CliError, io_error};
use anet_gguf::GgufHeader;
use anet_pull::{HttpsClient, PinnedFile, PullError};
use antinet::{AntinetError, Client, CompanionImport, FileHeader, ModelQuestion};
use serde_json::Value;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Drafter,
    Projector,
}

impl Kind {
    pub(super) fn word(self) -> &'static str {
        match self {
            Self::Drafter => "drafter",
            Self::Projector => "projector",
        }
    }

    pub(super) fn say_left_out(self, file: &str, reason: &str) {
        let what_that_means = match self {
            Self::Drafter => "",
            Self::Projector => ", so the model answers text only",
        };
        eprintln!(
            "anet: going on without the {} {file}{what_that_means}: {}",
            self.word(),
            printable(reason)
        );
    }
}

/// A second file on this machine's disk, ready to be sent to the service.
pub(super) struct FetchedCompanion {
    pub(super) kind: Kind,
    pub(super) pinned: PinnedFile,
    pub(super) path: PathBuf,
}

/// What decides whether a second file is worth its download.
pub(super) struct Wanted<'a> {
    pub(super) kind: Kind,
    pub(super) pinned: PinnedFile,
    /// What this command can tell from the file's header. Whether there is
    /// memory for it the service says.
    pub(super) judged: &'a Judged<'a>,
    /// The headers of the model it goes with; none for a stored one.
    pub(super) model_headers: Vec<FileHeader>,
    pub(super) needs: StoreNeeds,
    /// The model's name, for the progress line.
    pub(super) model_name: &'a str,
    pub(super) staging: &'a Path,
}

pub(super) type Judged<'a> = dyn Fn(&GgufHeader) -> Result<(), String> + Sync + 'a;

impl StoreNeeds {
    /// A second file of `added_bytes` with a model that is not stored yet:
    /// the service takes the files in and then copies them into the store.
    pub(super) fn of_new(model_bytes: u64, added_bytes: u64) -> Self {
        let import_bytes = model_bytes.saturating_add(added_bytes);
        Self {
            import_bytes,
            disk_bytes: import_bytes.saturating_mul(2),
        }
    }

    /// For a model the store holds the file arrives, and then the next
    /// version is made of a copy of each file.
    pub(super) fn of_held(model_bytes: u64, added_bytes: u64) -> Self {
        Self {
            import_bytes: model_bytes.saturating_add(added_bytes),
            disk_bytes: model_bytes.saturating_add(added_bytes.saturating_mul(2)),
        }
    }
}

impl Wanted<'_> {
    /// Fetches the file, or answers with `None` where the pull goes on
    /// without one.
    pub(super) async fn fetch(
        self,
        client: &mut Client,
        https: &HttpsClient,
    ) -> Result<Option<FetchedCompanion>, CliError> {
        let size = self.pinned.size;
        let needed_here = size.saturating_add(KEPT_FREE_BYTES);
        let room = match free_here(self.staging) {
            Err(reason) => Err(reason),
            Ok(here) if needed_here > here => {
                Err(no_disk("this machine's disk", needed_here, here))
            }
            Ok(_) => self.needs.check(&client.status().await?, size),
        };
        if let Err(reason) = room {
            return self.leave_out(&reason);
        }
        let label = format!("{}, its {}", self.model_name, self.kind.word());
        let files = std::slice::from_ref(&self.pinned);
        let fetched = match self.is_wanted(client, https).await {
            Ok(true) => fetch::files(https, files, self.staging, &label).await,
            Ok(false) => return Ok(None),
            Err(error) => Err(error),
        };
        let path = match fetched {
            Ok(mut paths) => paths.remove(0),
            Err(CliError::Pull(PullError::DoesNotFit(reason))) => {
                return self.leave_out(&reason);
            }
            Err(CliError::Pull(error)) if is_about_the_source(&error) && !error.may_pass() => {
                return self.leave_out(&error.to_string());
            }
            Err(CliError::Pull(error)) if is_about_the_source(&error) => {
                self.kind.say_left_out(
                    &self.pinned.file,
                    &format!("{error}. The next pull of the model tries again"),
                );
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        // Where the store shares this machine's disk, the file now takes
        // some of the room.
        if let Err(reason) = self.needs.check(&client.status().await?, 0) {
            return self.leave_out(&reason);
        }
        Ok(Some(FetchedCompanion {
            kind: self.kind,
            pinned: self.pinned,
            path,
        }))
    }

    /// Refuses the file by its header, before the rest is fetched: what this
    /// command can tell of it, and what the service says of its memory.
    /// Answers whether the site would use one at all.
    async fn is_wanted(&self, client: &mut Client, https: &HttpsClient) -> Result<bool, CliError> {
        let files = std::slice::from_ref(&self.pinned);
        let header = anet_pull::read_headers(https, files).await?.remove(0);
        (self.judged)(&header).map_err(PullError::DoesNotFit)?;
        if !service_takes(&client.status().await?, "headers") {
            return Ok(true);
        }
        let sent = sent_headers(&header).pop();
        let (drafter, projector) = match self.kind {
            Kind::Drafter => (sent, None),
            Kind::Projector => (None, sent),
        };
        let question = ModelQuestion {
            name: self.model_name.to_string(),
            files: self.model_headers.clone(),
            drafter,
            projector,
        };
        let answer = client.judge_model(&question).await?;
        // A model that does not fit by itself is told of where it is judged.
        let judgement = match &answer["companion"] {
            serde_json::Value::Null => &answer["model"],
            companion => companion,
        };
        if judgement["fits"] == false && judgement["reason"].is_null() {
            return Ok(false);
        }
        match judgement_in(judgement)? {
            Verdict::DoesNotFit(reason) => Err(PullError::DoesNotFit(reason).into()),
            // A load leaves out what it finds no room for.
            Verdict::Fits | Verdict::NotNow => Ok(true),
        }
    }

    /// Goes on without the file and keeps nothing of it on the disk.
    fn leave_out(&self, reason: &str) -> Result<Option<FetchedCompanion>, CliError> {
        self.kind.say_left_out(&self.pinned.file, reason);
        anet_pull::discard(&self.pinned, self.staging)?;
        Ok(None)
    }
}

/// Whether the file could not be had from where it is published. What goes
/// wrong on this machine would go wrong for the model too.
pub(super) fn is_about_the_source(error: &PullError) -> bool {
    !matches!(
        error,
        PullError::Io { .. } | PullError::Cleanup { .. } | PullError::Tls(_)
    )
}

/// Whether the service would not add the file to the model, which stays as
/// good as it was.
pub(super) fn is_about_the_companion(refusal: &CliError) -> bool {
    match refusal {
        CliError::Client(refusal) => matches!(
            refusal.code(),
            Some("model_import_refused" | "not_the_served_version")
        ),
        _ => false,
    }
}

/// Adds the fetched file to the model the store holds, and says what became
/// of it: the next version, or the model as it was. Either way the model is
/// in the store.
pub(super) async fn add_to_held(
    client: &mut Client,
    model: &Value,
    name: &str,
    files: &ModelFiles<'_>,
    fetched: FetchedCompanion,
) -> Result<(), CliError> {
    let word = fetched.kind.word();
    let model_bytes = listed_bytes(model)?;
    let imported = import_next_version(client, model, name, files, &fetched).await;
    if let Err(refusal) = &imported
        && is_about_the_companion(refusal)
    {
        fetched
            .kind
            .say_left_out(&fetched.pinned.file, &refusal.to_string());
        fetched.remove()?;
        eprintln!("anet: {name} is up to date");
        return Ok(());
    }
    if imported.as_ref().map_or_else(super::was_judged, |_| true) {
        fetched.remove()?;
    }
    eprintln!(
        "anet: {name} v{} has a {word} now, from {}. A model that is loaded gets it when it is loaded again. The version before it stays in the store, {} MiB, and can be removed once it is no longer loaded",
        imported?.version,
        fetched.pinned.repository,
        model_bytes >> 20
    );
    Ok(())
}

impl FetchedCompanion {
    pub(super) fn remove(&self) -> Result<(), CliError> {
        std::fs::remove_file(&self.path).map_err(io_error("remove", &self.path))
    }
}

pub(super) fn listed_bytes(model: &Value) -> Result<u64, CliError> {
    Ok(model["bytes"]
        .as_u64()
        .ok_or_else(|| AntinetError::Answer("a model is listed without its size".to_string()))?)
}

async fn import_next_version(
    client: &mut Client,
    model: &Value,
    name: &str,
    files: &ModelFiles<'_>,
    fetched: &FetchedCompanion,
) -> Result<Imported, CliError> {
    let bundle = model["digest"]
        .as_str()
        .ok_or_else(|| AntinetError::Answer("a model is listed without its digest".to_string()))?;
    eprintln!("anet: checking and signing {name}");
    let import = CompanionImport {
        bundle: bundle.to_string(),
        file: fetched.path.clone(),
        source: files.source(Some(fetched))?,
    };
    let answer = match fetched.kind {
        Kind::Drafter => client.import_drafter(&import).await?,
        Kind::Projector => client.import_projector(&import).await?,
    };
    stored_as(&answer)
}

#[cfg(test)]
#[path = "companion_tests.rs"]
mod tests;
