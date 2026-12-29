//! `anet pull` (specs/0147, TWI-4, TWI-5, TWI-15 to TWI-17): resolves a model
//! name to its pinned files (one, or every part of a split model, specs/0154),
//! downloads them over HTTPS in the calling process, and checks each one's
//! size, SHA-256 and GGUF header, and the parts as one set, before handing
//! them on. The service never runs this code; it checks the files again when
//! it imports them.

mod download;
mod fetch;
mod header;
mod https;
mod hub;
mod listing;
mod projector_choice;
mod published_name;
mod reference;
mod refusal;
mod sets;
#[cfg(test)]
mod test_files;
mod unfinished;

pub use download::{JoinedModel, Progress, already_here, download, download_joined};
pub use fetch::discard;
pub use header::{read_headers, read_joined_header};
pub use https::HttpsClient;
pub use hub::resolve_hub;
pub use published_name::model_name;
pub use reference::ModelReference;
pub use unfinished::joined_key;

use anet_catalog::{Catalog, CatalogEntry, CatalogError, MachineKind};

/// Where a pinned file's digest came from, which decides what its check
/// proves: a catalog digest was fixed when this release was signed; a hub
/// digest is the publisher's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DigestSource {
    SignedCatalog,
    Publisher,
}

/// One file to download, pinned to an immutable revision of its repository.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinnedFile {
    pub repository: String,
    pub revision: String,
    pub file: String,
    pub sha256: String,
    pub size: u64,
    pub licence: Option<String>,
    pub digest_source: DigestSource,
}

impl PinnedFile {
    pub fn download_url(&self) -> String {
        format!(
            "https://{}/{}/resolve/{}/{}",
            hub::HOST,
            self.repository,
            self.revision,
            self.file
        )
    }
}

/// What a reference stands for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedModel {
    /// The model's files in order: one, or every part of a set.
    pub files: Vec<PinnedFile>,
    /// Whether the files are pieces of one GGUF file, to be joined byte by
    /// byte (specs/0178, WPM-8), rather than the parts of a split model.
    pub are_pieces: bool,
    pub projector: PublishedProjector,
}

/// The projector published for a model (specs/0178, WPM-14).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PublishedProjector {
    None,
    /// There are some, and none is taken for this reason.
    NotTaken(String),
    One {
        file: PinnedFile,
        /// Whether it is named after another model, so that its header has
        /// to show that it fits this one (WPM-15).
        has_another_name: bool,
    },
}

/// Resolves a reference to the model's files: through the catalog carried in this release, or through the
/// hub's listing for an `hf.co/` reference.
pub async fn resolve(
    reference: &ModelReference,
    client: &HttpsClient,
) -> Result<ResolvedModel, PullError> {
    match reference {
        ModelReference::Catalog { name, tag } => {
            let catalog = Catalog::embedded()?;
            Ok(ResolvedModel {
                files: pinned_files(catalog.entry(name, tag.as_deref())?),
                are_pieces: false,
                projector: PublishedProjector::None,
            })
        }
        ModelReference::Hub { repository, label } => {
            resolve_hub(client, repository, label.as_deref()).await
        }
    }
}

/// The entry's file, then its further parts in order (specs/0154, SPL-9).
fn pinned_files(entry: &CatalogEntry) -> Vec<PinnedFile> {
    let first = (&entry.file, &entry.sha256, entry.size);
    let further = entry
        .parts
        .iter()
        .map(|part| (&part.file, &part.sha256, part.size));
    std::iter::once(first)
        .chain(further)
        .map(|(file, sha256, size)| PinnedFile {
            repository: entry.repository.clone(),
            revision: entry.revision.clone(),
            file: file.clone(),
            sha256: sha256.clone(),
            size,
            licence: Some(entry.licence.clone()),
            digest_source: DigestSource::SignedCatalog,
        })
        .collect()
}

/// The drafter the catalog names for the model on `machine` (specs/0174,
/// DRM-19); `None` for a model of the hub's.
pub fn drafter_for(
    reference: &ModelReference,
    machine: MachineKind,
) -> Result<Option<PinnedFile>, PullError> {
    match reference {
        ModelReference::Catalog { name, tag } => {
            let catalog = Catalog::embedded()?;
            Ok(pinned_drafter(
                catalog.entry(name, tag.as_deref())?,
                machine,
            ))
        }
        ModelReference::Hub { .. } => Ok(None),
    }
}

fn pinned_drafter(entry: &CatalogEntry, machine: MachineKind) -> Option<PinnedFile> {
    let drafter = entry.drafter_for(machine)?;
    Some(PinnedFile {
        repository: drafter.repository.clone(),
        revision: drafter.revision.clone(),
        file: drafter.file.clone(),
        sha256: drafter.sha256.clone(),
        size: drafter.size,
        licence: Some(drafter.licence.clone()),
        digest_source: DigestSource::SignedCatalog,
    })
}

#[derive(Debug, thiserror::Error)]
pub enum PullError {
    #[error("{0}")]
    Reference(String),
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error("{0}")]
    NoSuchFile(String),
    #[error(
        "{repository} needs a sign-in (HTTP {status}); anet pull takes public repositories only"
    )]
    NeedsSignIn { repository: String, status: u16 },
    #[error("{url} answered HTTP {status}")]
    Status { url: String, status: u16 },
    #[error("the hub's listing of {repository} is malformed: {reason}")]
    Listing { repository: String, reason: String },
    #[error("refused to follow a redirect to {0}: only HTTPS is allowed")]
    InsecureRedirect(String),
    #[error("more than {0} redirects")]
    TooManyRedirects(usize),
    #[error("the TLS setup failed: {0}")]
    Tls(String),
    #[error("the connection to {host} failed: {reason}")]
    Connection { host: String, reason: String },
    #[error("no data from {host} for {seconds} s")]
    Stalled { host: String, seconds: u64 },
    #[error("{path}: {source}")]
    Io {
        path: std::path::PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("another pull of {0} is under way")]
    UnderWay(String),
    #[error("{0}")]
    DoesNotFit(String),
    #[error("the download is {actual} bytes, but {expected} were expected")]
    Size { expected: u64, actual: u64 },
    #[error("the download's SHA-256 is {actual}, but {expected} was expected")]
    Digest { expected: String, actual: String },
    #[error("{piece} is not the piece that was published: {cause}")]
    WrongPiece {
        piece: String,
        #[source]
        cause: Box<PullError>,
    },
    #[error("the download is not a GGUF model anet can read: {0}")]
    Header(#[from] anet_gguf::GgufError),
    #[error("the downloaded files are not one model's parts: {0}")]
    Split(#[from] anet_gguf::split::SplitError),
    #[error("{cause}; and {path} could not be removed: {source}")]
    Cleanup {
        cause: Box<PullError>,
        path: std::path::PathBuf,
        #[source]
        source: std::io::Error,
    },
}

impl PullError {
    /// Whether the same pull may succeed later, so that what arrived is
    /// worth keeping.
    pub fn may_pass(&self) -> bool {
        matches!(self, PullError::UnderWay(_)) || fetch::is_interruption(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// TWI-16, SPL-9: a catalog model is pinned as the signed catalog
    /// states it, a split one with every part in order.
    #[test]
    fn a_catalog_entry_is_pinned_with_every_part_in_order() {
        let part = |number: u32| format!("M-{number:05}-of-00003.gguf");
        let digest = |digit: &str| digit.repeat(64);
        let json = serde_json::json!({
            "format_version": 1,
            "models": [{
                "name": "m", "tag": "t", "repository": "o/r",
                "revision": "0".repeat(40), "file": part(1),
                "sha256": digest("a"), "size": 10, "licence": "x",
                "parts": [
                    { "file": part(2), "sha256": digest("b"), "size": 20 },
                    { "file": part(3), "sha256": digest("c"), "size": 30 },
                ]
            }]
        });
        let catalog = Catalog::from_bytes(json.to_string().as_bytes()).unwrap();
        let expected =
            [(1, "a", 10), (2, "b", 20), (3, "c", 30)].map(|(number, digit, size)| PinnedFile {
                repository: "o/r".to_string(),
                revision: "0".repeat(40),
                file: part(number),
                sha256: digest(digit),
                size,
                licence: Some("x".to_string()),
                digest_source: DigestSource::SignedCatalog,
            });
        assert_eq!(pinned_files(&catalog.entries()[0]), expected);
    }

    #[test]
    fn a_drafter_is_pinned_where_the_catalog_names_one() {
        let json = serde_json::json!({
            "format_version": 1,
            "models": [{
                "name": "m", "tag": "t", "repository": "o/r",
                "revision": "0".repeat(40), "file": "m.gguf",
                "sha256": "a".repeat(64), "size": 10, "licence": "x",
                "drafters": [{
                    "repository": "o/small", "revision": "1".repeat(40),
                    "file": "small.gguf", "sha256": "b".repeat(64), "size": 5,
                    "licence": "y", "machines": ["x86-64-cpu"],
                }]
            }]
        });
        let catalog = Catalog::from_bytes(json.to_string().as_bytes()).unwrap();
        let entry = &catalog.entries()[0];
        assert_eq!(pinned_drafter(entry, MachineKind::Metal), None);
        let expected = PinnedFile {
            repository: "o/small".to_string(),
            revision: "1".repeat(40),
            file: "small.gguf".to_string(),
            sha256: "b".repeat(64),
            size: 5,
            licence: Some("y".to_string()),
            digest_source: DigestSource::SignedCatalog,
        };
        assert_eq!(
            pinned_drafter(entry, MachineKind::X86_64Cpu),
            Some(expected)
        );
    }
}
