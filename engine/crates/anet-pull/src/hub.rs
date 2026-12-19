use crate::catalog::is_lower_hex;
use crate::https::{HttpsClient, check_status, read_small_body};
use crate::reference::is_hub_word;
use crate::{DigestSource, PinnedFile, PullError};
use serde::Deserialize;

pub(crate) const HOST: &str = "huggingface.co";
const LISTING_LIMIT: usize = 8 * 1024 * 1024;
/// The size taken when a repository holds several and none is named.
const DEFAULT_QUANTISATION: &str = "Q4_K_M";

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

#[derive(Debug, Deserialize)]
struct ListingEntry {
    path: String,
    #[serde(rename = "type")]
    kind: String,
    lfs: Option<LargeFile>,
}

#[derive(Debug, Deserialize)]
struct LargeFile {
    oid: String,
    size: u64,
}

/// Pins an `hf.co/` reference to one file of the repository's current
/// commit, with the SHA-256 and size the hub publishes for it (TWI-16).
pub async fn resolve_hub(
    client: &HttpsClient,
    repository: &str,
    quantisation: Option<&str>,
) -> Result<PinnedFile, PullError> {
    let revision_url = format!("https://{HOST}/api/models/{repository}/revision/main");
    let revision: Revision = fetch_json(client, &revision_url, repository).await?;
    if !is_lower_hex(&revision.sha, 40) {
        return Err(listing_error(repository, "the commit is not 40 hex digits"));
    }
    let listing_url = format!(
        "https://{HOST}/api/models/{repository}/tree/{}",
        revision.sha
    );
    let listing: Vec<ListingEntry> = fetch_json(client, &listing_url, repository).await?;
    let chosen = choose_file(repository, &listing, quantisation)?;
    let lfs = chosen
        .lfs
        .as_ref()
        .ok_or_else(|| listing_error(repository, "the model file has no published SHA-256"))?;
    if !is_lower_hex(&lfs.oid, 64) || lfs.size == 0 {
        return Err(listing_error(
            repository,
            "the model file's SHA-256 or size is malformed",
        ));
    }
    let licence = revision
        .card
        .and_then(|card| match card.license.as_deref() {
            Some("other") => card.license_name,
            _ => card.license,
        });
    Ok(PinnedFile {
        repository: repository.to_string(),
        revision: revision.sha,
        file: chosen.path.clone(),
        sha256: lfs.oid.clone(),
        size: lfs.size,
        licence,
        digest_source: DigestSource::Publisher,
    })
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

fn listing_error(repository: &str, reason: &str) -> PullError {
    PullError::Listing {
        repository: repository.to_string(),
        reason: reason.to_string(),
    }
}

/// The one language-model file a reference means. Projector files and
/// split files are never chosen: a projector is not a model, and a split
/// model needs every part.
fn choose_file<'a>(
    repository: &str,
    listing: &'a [ListingEntry],
    quantisation: Option<&str>,
) -> Result<&'a ListingEntry, PullError> {
    let models: Vec<&ListingEntry> = listing
        .iter()
        .filter(|entry| entry.kind == "file" && entry.path.ends_with(".gguf"))
        .filter(|entry| !entry.path.to_ascii_lowercase().contains("mmproj"))
        .collect();
    let (whole, split): (Vec<&ListingEntry>, Vec<&ListingEntry>) = models
        .into_iter()
        .partition(|entry| !is_split_part(&entry.path));
    let wanted = quantisation
        .unwrap_or(DEFAULT_QUANTISATION)
        .to_ascii_lowercase();
    let matching: Vec<&ListingEntry> = whole
        .iter()
        .copied()
        .filter(|entry| quantisation_of(&entry.path) == Some(wanted.clone()))
        .collect();
    let chosen = match (matching.as_slice(), quantisation, whole.as_slice()) {
        ([one], _, _) => *one,
        ([], None, [only]) => *only,
        ([], _, []) if !split.is_empty() => {
            return Err(PullError::NoSuchFile(format!(
                "{repository} holds its model only as split files, which anet pull does not take yet"
            )));
        }
        ([], _, []) => {
            return Err(PullError::NoSuchFile(format!(
                "{repository} holds no GGUF model file"
            )));
        }
        _ => {
            return Err(PullError::NoSuchFile(format!(
                "{repository} has no single {} file; name one of: {}",
                quantisation.unwrap_or(DEFAULT_QUANTISATION),
                whole
                    .iter()
                    .filter_map(|entry| quantisation_of(&entry.path))
                    .map(|found| format!("hf.co/{repository}:{}", found.to_ascii_uppercase()))
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
    };
    if !is_hub_word(&chosen.path) {
        return Err(listing_error(
            repository,
            "the model file's name is not a plain file name",
        ));
    }
    Ok(chosen)
}

fn is_split_part(path: &str) -> bool {
    let stem = path.trim_end_matches(".gguf");
    let Some((_, tail)) = stem.rsplit_once("-of-") else {
        return false;
    };
    tail.len() == 5 && tail.bytes().all(|byte| byte.is_ascii_digit())
}

/// The quantisation a file name ends with, such as `q4_k_m` from
/// `Model-Q4_K_M.gguf`: the text after the last '-' or '.' before `.gguf`.
fn quantisation_of(path: &str) -> Option<String> {
    let stem = path.strip_suffix(".gguf")?;
    let start = stem.rfind(['-', '.']).map_or(0, |index| index + 1);
    let found = &stem[start..];
    (!found.is_empty()).then(|| found.to_ascii_lowercase())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn listing(paths: &[&str]) -> Vec<ListingEntry> {
        paths
            .iter()
            .map(|path| ListingEntry {
                path: path.to_string(),
                kind: "file".to_string(),
                lfs: Some(LargeFile {
                    oid: "a".repeat(64),
                    size: 1,
                }),
            })
            .collect()
    }

    #[test]
    fn the_named_quantisation_is_chosen() {
        let files = listing(&[
            "M-Q4_K_M.gguf",
            "M-Q8_0.gguf",
            "mmproj-M-F16.gguf",
            "README.md",
        ]);
        assert_eq!(
            choose_file("o/r", &files, Some("q8_0")).unwrap().path,
            "M-Q8_0.gguf"
        );
        assert_eq!(
            choose_file("o/r", &files, None).unwrap().path,
            "M-Q4_K_M.gguf"
        );
    }

    #[test]
    fn a_lone_model_file_needs_no_name() {
        let files = listing(&["gpt-oss-20b-MXFP4.gguf", "mmproj-x.gguf"]);
        assert_eq!(
            choose_file("o/r", &files, None).unwrap().path,
            "gpt-oss-20b-MXFP4.gguf"
        );
    }

    #[test]
    fn a_missing_quantisation_lists_the_choices() {
        let files = listing(&["M-Q4_0.gguf", "M-Q8_0.gguf"]);
        let error = choose_file("o/r", &files, None).unwrap_err().to_string();
        assert!(
            error.contains("hf.co/o/r:Q4_0") && error.contains("hf.co/o/r:Q8_0"),
            "{error}"
        );
    }

    #[test]
    fn split_files_are_refused_by_name() {
        let files = listing(&[
            "M-Q4_K_M-00001-of-00002.gguf",
            "M-Q4_K_M-00002-of-00002.gguf",
        ]);
        let error = choose_file("o/r", &files, None).unwrap_err().to_string();
        assert!(error.contains("split"), "{error}");
    }

    #[test]
    fn a_hub_listing_parses() {
        let json = r#"[{"type":"file","oid":"x","size":134,"path":"Qwen3-0.6B-Q8_0.gguf",
            "lfs":{"oid":"9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031","size":639446688,"pointerSize":134}},
            {"type":"directory","oid":"y","size":0,"path":"docs"}]"#;
        let entries: Vec<ListingEntry> = serde_json::from_str(json).unwrap();
        let chosen = choose_file("Qwen/Qwen3-0.6B-GGUF", &entries, None).unwrap();
        assert_eq!(chosen.lfs.as_ref().unwrap().size, 639_446_688);
    }
}
