use crate::catalog::is_lower_hex;
use crate::https::{HttpsClient, check_status, read_small_body};
use crate::listing::{Choice, ListingEntry, choose_in_folder, choose_top_level, listing_error};
use crate::{DigestSource, PinnedFile, PullError};
use serde::Deserialize;

pub(crate) const HOST: &str = "huggingface.co";
const LISTING_LIMIT: usize = 8 * 1024 * 1024;

#[derive(Deserialize)]
struct Revision {
    sha: String,
    #[serde(rename = "cardData", default)]
    card: Option<Card>,
}

#[derive(Deserialize)]
struct Card {
    license: Option<String>,
    license_name: Option<String>,
}

/// Pins an `hf.co/` reference to the files of the repository's current
/// commit that hold its model, with the SHA-256 and size the hub publishes
/// for each (TWI-16): one file, or every part of a split model in order
/// (specs/0154, SPL-9).
pub async fn resolve_hub(
    client: &HttpsClient,
    repository: &str,
    quantisation: Option<&str>,
) -> Result<Vec<PinnedFile>, PullError> {
    let revision_url = format!("https://{HOST}/api/models/{repository}/revision/main");
    let revision: Revision = fetch_json(client, &revision_url, repository).await?;
    if !is_lower_hex(&revision.sha, 40) {
        return Err(listing_error(repository, "the commit is not 40 hex digits"));
    }
    let licence = revision
        .card
        .and_then(|card| match card.license.as_deref() {
            Some("other") => card.license_name,
            _ => card.license,
        });
    let pin = |chosen: Vec<&ListingEntry>| {
        pin_files(repository, &revision.sha, licence.as_deref(), &chosen)
    };
    let listing_url = format!(
        "https://{HOST}/api/models/{repository}/tree/{}",
        revision.sha
    );
    let listing: Vec<ListingEntry> = fetch_json(client, &listing_url, repository).await?;
    match choose_top_level(repository, &listing, quantisation)? {
        Choice::Files(chosen) => pin(chosen),
        Choice::Folder(folder) => {
            let folder_url = format!("{listing_url}/{folder}");
            let folder_listing: Vec<ListingEntry> =
                fetch_json(client, &folder_url, repository).await?;
            pin(choose_in_folder(
                repository,
                folder,
                &folder_listing,
                quantisation,
            )?)
        }
    }
}

/// The chosen files as pinned files, refused when the hub publishes no
/// SHA-256 for one or a digest or size is malformed.
fn pin_files(
    repository: &str,
    revision: &str,
    licence: Option<&str>,
    chosen: &[&ListingEntry],
) -> Result<Vec<PinnedFile>, PullError> {
    chosen
        .iter()
        .map(|entry| {
            let lfs = entry.lfs.as_ref().ok_or_else(|| {
                listing_error(
                    repository,
                    &format!("{} has no published SHA-256", entry.path),
                )
            })?;
            if !is_lower_hex(&lfs.oid, 64) || lfs.size == 0 {
                return Err(listing_error(
                    repository,
                    &format!("the SHA-256 or size of {} is malformed", entry.path),
                ));
            }
            Ok(PinnedFile {
                repository: repository.to_string(),
                revision: revision.to_string(),
                file: entry.path.clone(),
                sha256: lfs.oid.clone(),
                size: lfs.size,
                licence: licence.map(str::to_string),
                digest_source: DigestSource::Publisher,
            })
        })
        .collect()
}

async fn fetch_json<T: serde::de::DeserializeOwned>(
    client: &HttpsClient,
    url: &str,
    repository: &str,
) -> Result<T, PullError> {
    let response = client.get(url).await?;
    check_status(&response, url, repository)?;
    // A listing longer than one page would hide files from the choice.
    let paged = response
        .headers()
        .get_all(http::header::LINK)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .any(|value| value.contains("rel=\"next\""));
    if paged {
        return Err(listing_error(
            repository,
            "the listing runs to more than one page",
        ));
    }
    let body = read_small_body(response, url, LISTING_LIMIT).await?;
    serde_json::from_slice(&body).map_err(|error| listing_error(repository, &error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::listing::LargeFile;

    fn entry(path: &str, lfs: Option<(&str, u64)>) -> ListingEntry {
        ListingEntry {
            path: path.to_string(),
            kind: "file".to_string(),
            lfs: lfs.map(|(oid, size)| LargeFile {
                oid: oid.to_string(),
                size,
            }),
        }
    }

    /// SPL-9: every part is pinned with its own published SHA-256 and size.
    #[test]
    fn every_part_is_pinned_with_its_own_digest_and_size() {
        let first_digest = "a".repeat(64);
        let second_digest = "b".repeat(64);
        let first = entry("Q4_K_M/M-00001-of-00002.gguf", Some((&first_digest, 10)));
        let second = entry("Q4_K_M/M-00002-of-00002.gguf", Some((&second_digest, 20)));
        let revision = "0".repeat(40);
        let pinned = pin_files("o/r", &revision, Some("mit"), &[&first, &second]).unwrap();
        assert_eq!(pinned.len(), 2);
        assert_eq!(pinned[1].file, "Q4_K_M/M-00002-of-00002.gguf");
        assert_eq!(pinned[1].sha256, second_digest);
        assert_eq!(pinned[1].size, 20);
        assert_eq!(pinned[1].licence.as_deref(), Some("mit"));
        assert_eq!(
            pinned[1].download_url(),
            format!("https://{HOST}/o/r/resolve/{revision}/Q4_K_M/M-00002-of-00002.gguf")
        );
    }

    #[test]
    fn a_part_without_a_published_digest_or_with_a_malformed_one_is_refused_by_name() {
        let good_digest = "a".repeat(64);
        let first = entry("M-00001-of-00002.gguf", Some((&good_digest, 10)));
        let revision = "0".repeat(40);
        let cases = [
            (
                entry("M-00002-of-00002.gguf", None),
                "has no published SHA-256",
            ),
            (
                entry("M-00002-of-00002.gguf", Some((&"B".repeat(64), 1))),
                "is malformed",
            ),
            (
                entry("M-00002-of-00002.gguf", Some(("abc", 1))),
                "is malformed",
            ),
            (
                entry("M-00002-of-00002.gguf", Some((&"b".repeat(64), 0))),
                "is malformed",
            ),
        ];
        for (second, expected) in cases {
            let error = pin_files("o/r", &revision, None, &[&first, &second])
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("M-00002-of-00002.gguf") && error.contains(expected),
                "{error}"
            );
        }
    }
}
