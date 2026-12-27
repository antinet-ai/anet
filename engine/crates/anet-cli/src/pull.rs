//! `anet pull` and what builds on it (specs/0147): a model pulled by name
//! (TWI-4 to TWI-6, TWI-15 to TWI-17), pulled by `anet run` when it is
//! missing (TWI-1, TWI-8), and models copied from another engine's store on
//! this machine (TWI-11). The download happens here, in the command; the
//! service checks the file again, signs it and logs it.

use crate::output::print_line;
use crate::service_control::ensure_site;
use crate::{CliError, Options, connect, io_error};
use anet_client::{AnetError, Client, ModelImport, ModelSource};
use anet_gguf::GgufHeader;
use anet_pull::{HttpsClient, ModelReference, PinnedFile};
use anet_serve::api::model_kind;
use anet_serve::fit::{Companions, LoadSettings};
use std::path::{Path, PathBuf};

mod companion;
mod drafter;
mod fetch;
mod model_files;
mod projector;
mod room;

use companion::{FetchedCompanion, Kind};
use model_files::ModelFiles;

/// The store's name for a reference: `name-tag` from the catalog, the
/// file's own name for a hub file, or for a split model the name its parts
/// share (specs/0154), both as the local API maps an app's `name:tag`
/// (specs/0147, amendment 2).
pub fn store_name(reference: &ModelReference, pinned: &[PinnedFile]) -> Result<String, CliError> {
    let first = pinned
        .first()
        .ok_or_else(|| CliError::Failed("the model resolved to no file".to_string()))?;
    match reference {
        ModelReference::Catalog { name, tag } => Ok(anet_catalog::Catalog::embedded()?
            .entry(name, tag.as_deref())?
            .store_name()),
        ModelReference::Hub { .. } => {
            let file_name = first
                .file
                .rsplit_once('/')
                .map_or(first.file.as_str(), |(_, name)| name);
            Ok(anet_pull::model_name(file_name).to_ascii_lowercase())
        }
    }
}

/// The room the service has for a model, and the settings it loads one by
/// (specs/0161).
struct Fit {
    budget_bytes: u64,
    load: LoadSettings,
}

impl Fit {
    fn of_service(status: &serde_json::Value) -> Result<Self, CliError> {
        let unreadable = |what: &str| {
            CliError::from(AnetError::Answer(format!(
                "the service's status has no readable {what}; restart the service so that it runs this release"
            )))
        };
        Ok(Self {
            budget_bytes: status["budget_bytes"]
                .as_u64()
                .ok_or_else(|| unreadable("budget_bytes"))?,
            load: serde_json::from_value(status["load"].clone())
                .map_err(|_| unreadable("load settings"))?,
        })
    }

    /// A build that replaces a model takes over the limits that model has
    /// of its own (specs/0171, CDA-14). One whose context follows the machine
    /// is given what fits, so it is judged by the least it can have
    /// (specs/0182, RFW-7).
    fn replace(&mut self, held: Option<&serde_json::Value>) -> Result<(), CliError> {
        match held {
            Some(model) if model["context_follows_the_machine"] != true => {
                self.serve_as_listed(model)
            }
            _ => Ok(()),
        }
    }

    /// The context the next load of a stored model gives it.
    fn serve_as_listed(&mut self, model: &serde_json::Value) -> Result<(), CliError> {
        let limits = [&model["limits_when_loaded_again"], &model["limits"]]
            .into_iter()
            .find(|limits| limits.is_object());
        if let Some(limits) = limits {
            self.load.context_tokens = limits["context_tokens"]
                .as_u64()
                .and_then(|tokens| u32::try_from(tokens).ok())
                .ok_or_else(|| {
                    AnetError::Answer("a model is listed without its context".to_string())
                })?;
            self.load.context_follows_the_machine = false;
        }
        Ok(())
    }

    /// PFR-1: weights that alone are over the budget need no header.
    fn check_files(&self, pinned: &[PinnedFile]) -> Result<(), CliError> {
        let bytes = pinned
            .iter()
            .fold(0u64, |total, file| total.saturating_add(file.size));
        if bytes <= self.budget_bytes {
            return Ok(());
        }
        Err(CliError::Failed(format!(
            "the model is {} MiB, and the engine's memory budget is {} MiB",
            bytes >> 20,
            self.budget_bytes >> 20
        )))
    }

    /// PFR-2.
    fn check_header(&self, header: &GgufHeader, further_bytes: u64) -> Result<(), String> {
        let pooled = if further_bytes == 0 {
            model_kind::role_of_header(header).map(|role| role.is_pooled())
        } else {
            model_kind::first_part_is_pooled(header)
        }
        .map_err(|error| error.to_string())?;
        self.load.check_fit(
            header,
            further_bytes,
            Companions::default(),
            pooled,
            self.budget_bytes,
        )
    }
}

/// Whether the service takes `what` from a pull; one from before
/// specs/0178 names nothing (WPM-25).
fn service_takes(status: &serde_json::Value, what: &str) -> bool {
    status["pull_takes"]
        .as_array()
        .is_some_and(|taken| taken.iter().any(|taken| taken == what))
}

/// A private folder for downloads in progress: the site's own home for a
/// personal site, else one in the account's data folder. Either is the same
/// at every pull, so an unfinished download is found again (PFR-6).
fn staging_folder(options: &Options) -> Result<PathBuf, CliError> {
    let folder = crate::private_folders::own_folder(options, "pulls")?;
    crate::private_folders::prepare_folders_above(&folder)?;
    if std::fs::symlink_metadata(&folder).is_err() {
        anet_trust::store::create_private_folder(&folder)?;
    }
    anet_trust::store::open_private_directory(&folder)?;
    Ok(folder)
}

/// Pulls `text` into the store and answers with its stored name.
pub async fn pull_model(options: &Options, text: &str) -> Result<String, CliError> {
    let mut client = connect(options).await?;
    pull_model_with(&mut client, options, text).await
}

/// `pull_model` over a connection the caller already holds, so a person
/// who logged in with `--as` types the password once.
async fn pull_model_with(
    client: &mut Client,
    options: &Options,
    text: &str,
) -> Result<String, CliError> {
    let reference = ModelReference::parse(text)?;
    let status = client.status().await?;
    if status["allow_pull"] != true {
        return Err(CliError::Failed(
            "pulling models is off on this site; a ConfigureAdmin turns it on with serve.allow_pull".to_string(),
        ));
    }
    let https = HttpsClient::new()?;
    let published = anet_pull::resolve(&reference, &https).await?;
    if published.are_pieces && !service_takes(&status, "pieces") {
        return Err(CliError::Failed(
            "this model is published in raw pieces, which the service does not take; restart it so that it runs this release".to_string(),
        ));
    }
    let name = store_name(&reference, &published.files)?;
    let wanted_drafter = drafter::wanted(options, &reference, &status)?;
    let projector = projector::choice(options, &published.projector, &status);
    let staging = staging_folder(options)?;
    let mut files = ModelFiles::of(&published, &staging)?;
    let stored = client.models().await?;
    let mut fit = Fit::of_service(&status)?;
    if let Some(model) = stored.iter().find(|model| files.are_of(model, &name)) {
        fit.serve_as_listed(model)?;
        let held = (model, name.as_str());
        let is_told =
            projector::update_held(client, &https, held, &files, projector, &fit, &staging).await?;
        if !is_told {
            let site = (&status, &fit);
            drafter::update_held(client, &https, held, &files, wanted_drafter, site, &staging)
                .await?;
        }
        return Ok(name);
    }
    let held = stored.iter().find(|model| model["id"] == name.as_str());
    fit.replace(held)?;
    fit.check_files(&published.files)?;
    room::ModelRoom {
        model_bytes: files.bytes(),
        still_to_come: files
            .bytes()
            .saturating_sub(anet_pull::already_here(&published, &staging)?),
        free_here: room::free_here(&staging).map_err(CliError::Failed)?,
        store_is_here: options.personal_home()?.is_some(),
    }
    .check(&status)?;
    let admission =
        |header: &GgufHeader, further_bytes: u64| fit.check_header(header, further_bytes);
    let paths = files.fetch(&https, &staging, &name, &admission).await?;
    let place = (name.as_str(), staging.as_path());
    let model = (&files, paths.as_slice());
    // The catalog names drafters and the hub's repositories hold
    // projectors, so a model never gets both.
    let companion = match wanted_drafter {
        Some(wanted) => drafter::fetch_for_new(client, &https, &fit, wanted, model, place).await?,
        None => projector::fetch_for_new(client, &https, &fit, projector, model, place).await?,
    };
    let (imported, companion) = import_pulled(client, model, &name, companion).await?;
    files.note_stored(&staging)?;
    let companion_note = companion.map_or_else(String::new, |companion| match companion.kind {
        Kind::Drafter => format!(", with a drafter from {}", companion.pinned.repository),
        Kind::Projector => format!(", with its projector {}", companion.pinned.file),
    });
    eprintln!(
        "anet: pulled {name} v{} ({}) from {}{companion_note}",
        imported.version,
        imported.role,
        files.first()?.repository
    );
    Ok(name)
}

/// Imports the downloaded files as one model, with the second file where the
/// service takes it, and removes from the disk what the service has judged.
async fn import_pulled(
    client: &mut Client,
    (files, paths): (&ModelFiles<'_>, &[PathBuf]),
    name: &str,
    companion: Option<FetchedCompanion>,
) -> Result<(Imported, Option<FetchedCompanion>), CliError> {
    let mut companion = companion;
    let mut imported = import_files(client, files, paths, name, companion.as_ref()).await;
    if let Some(projector) = companion.take_if(|companion| companion.kind == Kind::Projector) {
        match &imported {
            // The service may run another release than this command and know
            // fewer projectors; the model is not lost for that (WPM-17).
            Err(refusal) if companion::is_about_the_companion(refusal) => {
                let reason = refusal.to_string();
                let alone = import_files(client, files, paths, name, None).await;
                if alone.is_ok() {
                    projector.kind.say_left_out(&projector.pinned.file, &reason);
                }
                imported = after_sent_alone(imported, alone);
                remove_projector(&projector)?;
            }
            Err(refusal) if !was_judged(refusal) => {}
            Err(_) => remove_projector(&projector)?,
            Ok(_) => {
                remove_projector(&projector)?;
                companion = Some(projector);
            }
        }
    } else if let Some(drafter) = &companion
        && imported.as_ref().map_or_else(was_judged, |_| true)
    {
        drafter.remove()?;
    }
    if imported.as_ref().map_or_else(was_judged, |_| true) {
        remove_downloads(paths)?;
    }
    Ok((imported?, companion))
}

/// What came of a model that was refused `with_projector` and then sent
/// alone. Where it is refused both times the first refusal says why. Where
/// nobody judged it alone, its files have to stay for the next pull (PFR-6).
fn after_sent_alone(
    with_projector: Result<Imported, CliError>,
    alone: Result<Imported, CliError>,
) -> Result<Imported, CliError> {
    match &alone {
        Err(refusal) if was_judged(refusal) => with_projector,
        _ => alone,
    }
}

fn remove_projector(projector: &FetchedCompanion) -> Result<(), CliError> {
    projector.remove()?;
    projector
        .path
        .parent()
        .map_or(Ok(()), projector::remove_folder_if_empty)
}

/// Sends the first file as the model and the rest as its further parts, each
/// with the address and digest it was pulled by (specs/0154, SPL-9).
async fn import_files(
    client: &mut Client,
    files: &ModelFiles<'_>,
    paths: &[PathBuf],
    name: &str,
    companion: Option<&FetchedCompanion>,
) -> Result<Imported, CliError> {
    let (first_path, further_paths) = paths
        .split_first()
        .ok_or_else(|| CliError::Failed("the model resolved to no file".to_string()))?;
    let path_of = |kind| {
        companion
            .filter(|companion| companion.kind == kind)
            .map(|companion| companion.path.clone())
    };
    let companions = CompanionPaths {
        projector: path_of(Kind::Projector),
        drafter: path_of(Kind::Drafter),
    };
    let source = files.source(companion)?;
    import_checked(
        client,
        first_path,
        further_paths.to_vec(),
        name,
        companions,
        source,
    )
    .await
}

/// Whether the service looked at the model and refused it. One that was
/// busy, failed, went away or did not permit the import did not, and the next pull hands it the same
/// files (PFR-6).
fn was_judged(error: &CliError) -> bool {
    const NOT_JUDGED: [u16; 5] = [401, 403, 408, 409, 429];
    match error {
        CliError::Client(refusal) => refusal
            .status()
            .is_some_and(|status| (400..500).contains(&status) && !NOT_JUDGED.contains(&status)),
        _ => false,
    }
}

/// Removes every downloaded file, trying each even when one fails, and
/// answers with the first failure.
fn remove_downloads(paths: &[PathBuf]) -> Result<(), CliError> {
    let mut first_failure = None;
    for path in paths {
        if let Err(error) = std::fs::remove_file(path).map_err(io_error("remove", path))
            && first_failure.is_none()
        {
            first_failure = Some(error);
        }
    }
    first_failure.map_or(Ok(()), Err)
}

/// The files that go with a model's own.
struct CompanionPaths {
    projector: Option<PathBuf>,
    drafter: Option<PathBuf>,
}

/// What the service stored a checked model as: the version and role it chose.
struct Imported {
    version: u64,
    role: String,
}

async fn import_checked(
    client: &mut Client,
    model: &Path,
    parts: Vec<PathBuf>,
    name: &str,
    companions: CompanionPaths,
    source: ModelSource,
) -> Result<Imported, CliError> {
    eprintln!("anet: checking and signing {name}");
    let answer = client
        .import_model(&ModelImport {
            model: model.to_path_buf(),
            parts,
            name: name.to_string(),
            version: None,
            role: None,
            projector: companions.projector,
            drafter: companions.drafter,
            for_board: false,
            ports: None,
            source: Some(source),
        })
        .await?;
    stored_as(&answer)
}

fn stored_as(answer: &serde_json::Value) -> Result<Imported, CliError> {
    match (answer["version"].as_u64(), answer["role"].as_str()) {
        (Some(version), Some(role)) => Ok(Imported {
            version,
            role: role.to_string(),
        }),
        _ => Err(AnetError::Answer(format!(
            "the service's import answer names no version and role: {answer}"
        ))
        .into()),
    }
}

/// `anet pull <model>`: on a machine with no site, a personal site is
/// created first, and its service started.
pub async fn pull(arguments: &[String]) -> Result<(), CliError> {
    let options = Options::parse(arguments)?;
    let text = options.positional.first().ok_or_else(|| {
        CliError::Usage("name a model, such as qwen3:4b or hf.co/<owner>/<repository>".to_string())
    })?;
    ensure_site(&options).await?;
    let name = pull_model(&options, text).await?;
    print_line(name)
}

/// The stored name `anet run` uses for `text`, pulling the model first when
/// the store does not hold it (TWI-8), over the chat's own connection.
pub async fn model_for_run(
    client: &mut Client,
    options: &Options,
    text: &str,
) -> Result<String, CliError> {
    let stored = crate::local_name(text);
    if client
        .models()
        .await?
        .iter()
        .any(|model| model["id"] == stored.as_str())
    {
        return Ok(stored);
    }
    match ModelReference::parse(text) {
        Ok(_) => pull_model_with(client, options, text).await,
        Err(_) => Err(AnetError::Answer(format!("{text} is not in the store")).into()),
    }
}

/// `anet import --from-ollama`: every model in the other engine's store on
/// this machine, checked against the digest its file is named by (TWI-11).
/// A model whose name the store already holds stays as it is, so a copy
/// never takes the name of a model that was pulled.
pub async fn import_local_store(options: &Options) -> Result<(), CliError> {
    let root = local_store_root()?;
    let models = crate::local_store::models(&root)?;
    if models.is_empty() {
        eprintln!("anet: {} holds no models", root.display());
        return Ok(());
    }
    let mut client = connect(options).await?;
    let held = client.models().await?;
    for model in models {
        if held
            .iter()
            .any(|stored| stored["id"] == model.name.as_str())
        {
            eprintln!(
                "anet: {} is already in the store and stays as it is; to copy it under another name: anet import {} --name <name>",
                model.name,
                model.blob.display()
            );
            continue;
        }
        eprintln!("anet: copying {} ({} MiB)", model.name, model.size >> 20);
        let source = ModelSource {
            url: format!("local:{}", model.manifest.display()),
            sha256: model.sha256.clone(),
            digest_source: "local-copy".to_string(),
            licence: None,
            parts: Vec::new(),
            drafter: None,
            projector: None,
            pieces: Vec::new(),
        };
        let imported = import_checked(
            &mut client,
            &model.blob,
            Vec::new(),
            &model.name,
            CompanionPaths {
                projector: readable_projector(&model),
                drafter: None,
            },
            source,
        )
        .await?;
        print_line(format!(
            "imported {} v{} ({})",
            model.name, imported.version, imported.role
        ))?;
    }
    Ok(())
}

/// WPM-22: one projector this release cannot read does not end the copy of
/// the store.
fn readable_projector(model: &crate::local_store::LocalModel) -> Option<PathBuf> {
    let projector = model.projector.as_ref()?;
    match model_kind::check_projector(projector) {
        Ok(_) => Some(projector.clone()),
        Err(error) => {
            eprintln!(
                "anet: {} is copied without its projector and answers text only: {error}",
                model.name
            );
            None
        }
    }
}

fn local_store_root() -> Result<PathBuf, CliError> {
    if let Some(folder) = std::env::var_os("OLLAMA_MODELS") {
        return Ok(PathBuf::from(folder));
    }
    let home = std::env::home_dir()
        .ok_or_else(|| CliError::Failed("this account has no home folder".to_string()))?;
    Ok(home.join(".ollama").join("models"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use anet_serve::fit::WeightReading;

    pub(super) fn fit(budget_bytes: u64) -> Fit {
        Fit::of_service(&serde_json::json!({
            "budget_bytes": budget_bytes,
            "load": LoadSettings::of(
                &anet_trust::ServeSettings::default(),
                WeightReading::default(),
            ),
        }))
        .unwrap()
    }

    pub(super) fn file(size: u64) -> PinnedFile {
        PinnedFile {
            repository: "o/r".to_string(),
            revision: "0".repeat(40),
            file: "m.gguf".to_string(),
            sha256: "0".repeat(64),
            size,
            licence: None,
            digest_source: anet_pull::DigestSource::Publisher,
        }
    }

    /// RRK-21 of specs/0149: a model pulled by a short name is stored under
    /// its own.
    #[test]
    fn a_short_name_is_never_a_stored_name() {
        for text in ["reranker", "qwen3-reranker", "qwen3-reranker:0.6b"] {
            let reference = ModelReference::parse(text).unwrap();
            assert_eq!(
                store_name(&reference, &[file(1)]).unwrap(),
                "qwen3-reranker-0.6b"
            );
        }
    }

    /// PFR-1: the files of a split model count together.
    #[test]
    fn weights_over_the_budget_are_refused_before_a_download() {
        let fit = fit(4 << 30);
        assert!(fit.check_files(&[file(2 << 30), file(2 << 30)]).is_ok());
        let error = fit
            .check_files(&[file(3 << 30), file(2 << 30)])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("5120 MiB") && error.contains("4096 MiB"),
            "{error}"
        );
    }

    /// PFR-2: needs `TEST_MODEL`. The bytes of the parts to come are held
    /// at least once.
    #[test]
    fn a_header_decides_the_fit() {
        let path = std::env::var("TEST_MODEL").expect("Set TEST_MODEL to a chat model's GGUF");
        let header = anet_gguf::read(Path::new(&path)).unwrap();
        assert!(fit(8 << 30).check_header(&header, 0).is_ok());
        let error = fit(400 << 20).check_header(&header, 0).unwrap_err();
        for stated in [
            "At a 4096-token context",
            "in full precision",
            "in eight bits",
        ] {
            assert!(error.contains(stated), "{error}");
        }
        assert!(fit(8 << 30).check_header(&header, 8 << 30).is_err());
    }

    /// specs/0171 CDA-14: a new build is judged with the limits the model has.
    #[test]
    fn a_replacement_is_judged_with_the_models_own_limits() {
        let judged_at = |held: serde_json::Value| {
            let mut fit = fit(8 << 30);
            fit.replace(Some(&held)).unwrap();
            fit.load.context_tokens
        };
        let (now, next) = (
            serde_json::json!({ "context_tokens": 8192 }),
            serde_json::json!({ "context_tokens": 65536 }),
        );
        assert_eq!(judged_at(serde_json::json!({ "limits": now })), 8192);
        assert_eq!(
            judged_at(serde_json::json!({ "limits": now, "limits_when_loaded_again": next })),
            65536
        );
        assert_eq!(judged_at(serde_json::json!({ "limits": null })), 4096);
        assert_eq!(
            judged_at(serde_json::json!({ "limits": now, "context_follows_the_machine": true })),
            4096
        );
    }

    /// WPM-22: the copy goes on without a projector this release cannot read.
    #[test]
    fn a_copy_leaves_out_a_projector_that_does_not_open() {
        let folder = anet_test_support::private_temp_dir();
        let projector = folder.path().join("projector");
        let model = crate::local_store::LocalModel {
            name: "m".to_string(),
            manifest: PathBuf::from("manifest"),
            blob: PathBuf::from("blob"),
            sha256: "0".repeat(64),
            size: 1,
            projector: Some(projector.clone()),
        };
        for (projector_type, copied) in [("idefics3", true), ("a-later-type", false)] {
            anet_test_support::write_projector_header(&projector, projector_type);
            assert_eq!(readable_projector(&model).is_some(), copied);
        }
        std::fs::write(&projector, b"no projector").unwrap();
        assert_eq!(readable_projector(&model), None);
    }

    /// WPM-17 and PFR-6: a finished download outlives a second try that
    /// nobody judged, and the first refusal is the one that is told.
    #[test]
    fn a_model_sent_again_without_its_projector_is_kept_until_it_is_judged() {
        let refusal = |status, message: &str| {
            Err(CliError::Client(AnetError::Refused {
                status,
                code: Some("model_import_refused".to_string()),
                message: message.to_string(),
            }))
        };
        let stored = || {
            Ok(Imported {
                version: 1,
                role: "explanation".to_string(),
            })
        };
        let after = |alone| after_sent_alone(refusal(422, "the projector"), alone);
        assert!(after(stored()).is_ok());
        for status in [409, 500, 503] {
            let error = after(refusal(status, "busy")).err().unwrap();
            assert!(!was_judged(&error) && error.to_string().contains("busy"));
        }
        let error = after(refusal(422, "the model")).err().unwrap();
        assert!(was_judged(&error) && error.to_string().contains("the projector"));
    }

    /// A service of an older release does not state its load settings.
    #[test]
    fn a_status_without_load_settings_says_what_to_do() {
        let status = serde_json::json!({ "budget_bytes": 1 });
        let error = Fit::of_service(&status).err().unwrap().to_string();
        assert!(error.contains("restart the service"), "{error}");
    }
}
