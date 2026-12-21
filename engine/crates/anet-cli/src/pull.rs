//! `anet pull` and what builds on it (specs/0147): a model pulled by name
//! (TWI-4 to TWI-6, TWI-15 to TWI-17), pulled by `anet run` when it is
//! missing (TWI-1, TWI-8), and models copied from another engine's store on
//! this machine (TWI-11). The download happens here, in the command; the
//! service checks the file again, signs it and logs it.

use crate::{CliError, Options, connect, io_error, personal};
use anet_client::{AnetError, Client, ModelImport, ModelSource, ModelSourcePart};
use anet_pull::{DigestSource, HttpsClient, ModelReference, PinnedFile, Progress};
use std::path::{Path, PathBuf};

/// The store's name for a reference: `name-tag` from the catalog, the
/// file's own name for a hub file, or for a split model the name its parts
/// share (specs/0154), both as the local API maps an app's `name:tag`
/// (specs/0147, amendment 2).
pub fn store_name(reference: &ModelReference, pinned: &[PinnedFile]) -> Result<String, CliError> {
    let first = pinned
        .first()
        .ok_or_else(|| CliError::Usage("the model resolved to no file".to_string()))?;
    match reference {
        ModelReference::Catalog { name, .. } => {
            let catalog = anet_pull::Catalog::embedded()?;
            let entry = catalog
                .entries()
                .iter()
                .find(|entry| entry.name == *name && entry.sha256 == first.sha256)
                .ok_or_else(|| {
                    CliError::Usage(format!(
                        "{name} resolved to a file its catalog does not list"
                    ))
                })?;
            Ok(format!("{name}-{}", entry.tag))
        }
        ModelReference::Hub { .. } => {
            let file_name = first
                .file
                .rsplit_once('/')
                .map_or(first.file.as_str(), |(_, name)| name);
            let stem = match anet_gguf::split::split_part_name(file_name) {
                Some(part) => part.prefix,
                None => file_name.trim_end_matches(".gguf"),
            };
            Ok(stem.to_ascii_lowercase())
        }
    }
}

/// The progress of one download on stderr (specs/0153, TCH-25).
struct Bar {
    progress: crate::screen::DownloadProgress<std::io::Stderr>,
}

impl Progress for Bar {
    fn advanced(&mut self, received: u64, total: u64) {
        // The download cannot be failed from here; a progress line that
        // cannot be written leaves the download itself unharmed.
        let _ = self.progress.advanced(received, total);
    }
}

/// A private folder for downloads in progress: the site's own home for a
/// personal site, else one under the account's temporary folder.
fn staging_folder(options: &Options) -> Result<PathBuf, CliError> {
    let folder = match options.personal_home()? {
        Some(home) => home.root().join("pulls"),
        None => std::env::temp_dir().join(format!("anet-pull-{}", std::process::id())),
    };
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
        return Err(CliError::Usage(
            "pulling models is off on this site; a ConfigureAdmin turns it on with serve.allow_pull".to_string(),
        ));
    }
    let https = HttpsClient::new()?;
    let pinned = anet_pull::resolve(&reference, &https).await?;
    let name = store_name(&reference, &pinned)?;
    let staging = staging_folder(options)?;
    let mut bar = Bar {
        progress: crate::screen::DownloadProgress::new(
            std::io::stderr(),
            crate::screen::Output::of_stderr(),
            &name,
            crate::screen::stdout_columns(),
        ),
    };
    let downloaded = anet_pull::download(&https, &pinned, &staging, &mut bar).await;
    bar.progress
        .finish()
        .map_err(io_error("write to", Path::new("stderr")))?;
    let paths = downloaded?;
    let imported = import_pulled(client, &pinned, &paths, &name).await;
    remove_downloads(&paths)?;
    let imported = imported?;
    eprintln!(
        "anet: pulled {name} v{} ({}) from {}",
        imported.version, imported.role, pinned[0].repository
    );
    Ok(name)
}

/// Imports the downloaded files as one model, the first as the model and
/// the rest as its further parts, each with the address and digest it was
/// pulled by (specs/0154, SPL-9).
async fn import_pulled(
    client: &mut Client,
    pinned: &[PinnedFile],
    paths: &[PathBuf],
    name: &str,
) -> Result<Imported, CliError> {
    let (Some((first, further)), Some((first_path, further_paths))) =
        (pinned.split_first(), paths.split_first())
    else {
        return Err(CliError::Usage("the model resolved to no file".to_string()));
    };
    let source = ModelSource {
        url: first.download_url(),
        sha256: first.sha256.clone(),
        digest_source: match first.digest_source {
            DigestSource::SignedCatalog => "signed-catalog",
            DigestSource::Publisher => "publisher",
        }
        .to_string(),
        licence: first.licence.clone(),
        parts: further
            .iter()
            .map(|part| ModelSourcePart {
                url: part.download_url(),
                sha256: part.sha256.clone(),
            })
            .collect(),
    };
    import_checked(
        client,
        first_path,
        further_paths.to_vec(),
        name,
        None,
        source,
    )
    .await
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
    projector: Option<PathBuf>,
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
            projector,
            drafter: None,
            for_board: false,
            ports: None,
            source: Some(source),
        })
        .await?;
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
    ensure_ready(&options)?;
    let name = pull_model(&options, text).await?;
    println!("{name}");
    Ok(())
}

/// A personal site exists and its service answers, when the account has
/// no other site to use (TWI-1). A site the person named or the system
/// service is used as it is.
pub fn ensure_ready(options: &Options) -> Result<(), CliError> {
    if options.socket.is_some() || std::env::var_os("ANET_SOCKET").is_some() {
        return Ok(());
    }
    let home = crate::home::SiteHome::find(options.home.as_deref())?;
    if std::fs::symlink_metadata(home.root()).is_err() {
        if Path::new(anet_client::DEFAULT_SOCKET).exists() {
            return Ok(());
        }
        personal::create_personal_site(&home)?;
        eprintln!("anet: set up a personal site in {}", home.root().display());
    }
    if personal::is_personal(&home) {
        personal::ensure_service(&home)?;
    }
    Ok(())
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
pub async fn import_local_store(options: &Options) -> Result<(), CliError> {
    let root = local_store_root()?;
    let models = crate::local_store::models(&root)?;
    if models.is_empty() {
        eprintln!("anet: {} holds no models", root.display());
        return Ok(());
    }
    let mut client = connect(options).await?;
    for model in models {
        eprintln!("anet: copying {} ({} MiB)", model.name, model.size >> 20);
        let source = ModelSource {
            url: format!("local:{}", model.manifest.display()),
            sha256: model.sha256.clone(),
            digest_source: "local-copy".to_string(),
            licence: None,
            parts: Vec::new(),
        };
        let imported = import_checked(
            &mut client,
            &model.blob,
            Vec::new(),
            &model.name,
            model.projector.clone(),
            source,
        )
        .await?;
        println!(
            "imported {} v{} ({})",
            model.name, imported.version, imported.role
        );
    }
    Ok(())
}

fn local_store_root() -> Result<PathBuf, CliError> {
    if let Some(folder) = std::env::var_os("OLLAMA_MODELS") {
        return Ok(PathBuf::from(folder));
    }
    let home = std::env::home_dir()
        .ok_or_else(|| CliError::Usage("this account has no home folder".to_string()))?;
    Ok(home.join(".ollama").join("models"))
}
