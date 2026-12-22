//! `anet pull` (specs/0147, TWI-4, TWI-5, TWI-15 to TWI-17): resolves a model
//! name to its pinned files (one, or every part of a split model, specs/0154),
//! downloads them over HTTPS in the calling process, and checks each one's
//! size, SHA-256 and GGUF header, and the parts as one set, before handing
//! them on. The service never runs this code; it checks the files again when
//! it imports them.

mod catalog;
mod download;
mod fetch;
mod https;
mod hub;
mod listing;
mod published_name;
mod reference;
#[cfg(test)]
mod test_files;

pub use catalog::{Catalog, CatalogEntry, CatalogPart};
pub use download::{Progress, download};
pub use fetch::Admission;
pub use https::HttpsClient;
pub use hub::resolve_hub;
pub use reference::ModelReference;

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

/// Resolves a reference to its pinned files in order, one or every part of a
/// split model: through the catalog carried in this release, or through the
/// hub's listing for an `hf.co/` reference.
pub async fn resolve(
    reference: &ModelReference,
    client: &HttpsClient,
) -> Result<Vec<PinnedFile>, PullError> {
    match reference {
        ModelReference::Catalog { name, tag } => Catalog::embedded()?.resolve(name, tag.as_deref()),
        ModelReference::Hub {
            repository,
            quantisation,
        } => resolve_hub(client, repository, quantisation.as_deref()).await,
    }
}

#[derive(Debug, thiserror::Error)]
pub enum PullError {
    #[error("{0}")]
    Reference(String),
    #[error("the catalog carried in this release is malformed: {0}")]
    Catalog(String),
    #[error("{0}")]
    NotInCatalog(String),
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
