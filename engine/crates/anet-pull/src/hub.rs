use crate::https::{HttpsClient, check_status, read_small_body};
use crate::listing::{ListingEntry, choose, listing_error};
use crate::projector_choice::{ProjectorChoice, choose_projector};
use crate::published_name::{file_name, is_companion, model_name};
use crate::sets::{Chosen, checked_path};
use crate::{DigestSource, PinnedFile, PublishedProjector, PullError, ResolvedModel};
use anet_catalog::is_lower_hex;
use serde::Deserialize;

pub(crate) const HOST: &str = "huggingface.co";
const LISTING_LIMIT: usize = 8 * 1024 * 1024;
/// The hub lists 1,000 files and folders in one part.
const MAX_LISTING_PARTS: usize = 10;
const MAX_NAMED_PROJECTORS: usize = 5;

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
/// for each (TWI-16), and to the projector that belongs to it (WPM-14).
pub async fn resolve_hub(
    client: &HttpsClient,
    repository: &str,
    label: Option<&str>,
) -> Result<ResolvedModel, PullError> {
    let revision_url = format!("https://{HOST}/api/models/{repository}/revision/main");
    let (revision, _): (Revision, _) = fetch_json(client, &revision_url, repository).await?;
    if !is_lower_hex(&revision.sha, 40) {
        return Err(listing_error(repository, "the commit is not 40 hex digits"));
    }
    let licence = revision
        .card
        .and_then(|card| match card.license.as_deref() {
            Some("other") => card.license_name,
            _ => card.license,
        });
    let listing = fetch_listing(client, repository, &revision.sha).await?;
    let chosen = choose(repository, &listing, label)?;
    let pins = Pins {
        repository,
        revision: &revision.sha,
        licence: licence.as_deref(),
    };
    Ok(ResolvedModel {
        files: pins.of(&chosen.files)?,
        are_pieces: chosen.are_pieces,
        projector: published_projector(&pins, &listing, &chosen),
    })
}

/// Every entry of the repository at `revision`.
async fn fetch_listing(
    client: &HttpsClient,
    repository: &str,
    revision: &str,
) -> Result<Vec<ListingEntry>, PullError> {
    let first_part =
        format!("https://{HOST}/api/models/{repository}/tree/{revision}?recursive=true");
    every_part(repository, &first_part, async |url: String| {
        fetch_json(client, &url, repository).await
    })
    .await
}

/// The hub answers in parts, and only the cursor of the next one is taken
/// from it (WPM-1).
async fn every_part(
    repository: &str,
    first_part: &str,
    fetch: impl AsyncFn(String) -> Result<(Vec<ListingEntry>, Option<String>), PullError>,
) -> Result<Vec<ListingEntry>, PullError> {
    let mut listing = Vec::new();
    let mut url = first_part.to_string();
    for _ in 0..MAX_LISTING_PARTS {
        let (part, cursor) = fetch(url).await?;
        listing.extend(part);
        match cursor {
            Some(cursor) => url = format!("{first_part}&cursor={cursor}"),
            None => return Ok(listing),
        }
    }
    Err(listing_error(
        repository,
        &format!("it holds more than {MAX_LISTING_PARTS},000 files and folders"),
    ))
}

/// What the repository publishes for the model to see or hear with.
fn published_projector(
    pins: &Pins<'_>,
    listing: &[ListingEntry],
    chosen: &Chosen<'_>,
) -> PublishedProjector {
    let model = &chosen.files[0].path;
    if is_companion(file_name(model)) {
        return PublishedProjector::None;
    }
    let names = |entries: Vec<&ListingEntry>| {
        entries
            .iter()
            .take(MAX_NAMED_PROJECTORS)
            .map(|entry| entry.path.clone())
            .collect::<Vec<_>>()
            .join(", ")
    };
    match choose_projector(listing, model, model_name(file_name(model))) {
        ProjectorChoice::NotPublished => PublishedProjector::None,
        ProjectorChoice::OutOfReach(entries) => PublishedProjector::NotTaken(format!(
            "it is not in the model's folder or one above it: {}",
            names(entries)
        )),
        ProjectorChoice::Several(entries) => PublishedProjector::NotTaken(format!(
            "the names do not say which one is this model's: {}",
            names(entries)
        )),
        ProjectorChoice::One {
            entry,
            has_another_name,
        } => {
            let pinned = checked_path(pins.repository, entry).and_then(|entry| pins.one(entry));
            match pinned {
                Ok(file) => PublishedProjector::One {
                    file,
                    has_another_name,
                },
                Err(error) => PublishedProjector::NotTaken(error.to_string()),
            }
        }
    }
}

/// What every file of one resolved repository is pinned with.
struct Pins<'a> {
    repository: &'a str,
    revision: &'a str,
    licence: Option<&'a str>,
}

impl Pins<'_> {
    fn of(&self, chosen: &[&ListingEntry]) -> Result<Vec<PinnedFile>, PullError> {
        chosen.iter().map(|entry| self.one(entry)).collect()
    }

    /// A chosen file as a pinned one, refused when the hub publishes no
    /// SHA-256 for it or its digest or size is malformed.
    fn one(&self, entry: &ListingEntry) -> Result<PinnedFile, PullError> {
        let lfs = entry.lfs.as_ref().ok_or_else(|| {
            listing_error(
                self.repository,
                &format!("{} has no published SHA-256", entry.path),
            )
        })?;
        if !is_lower_hex(&lfs.oid, 64) || lfs.size == 0 {
            return Err(listing_error(
                self.repository,
                &format!("the SHA-256 or size of {} is malformed", entry.path),
            ));
        }
        Ok(PinnedFile {
            repository: self.repository.to_string(),
            revision: self.revision.to_string(),
            file: entry.path.clone(),
            sha256: lfs.oid.clone(),
            size: lfs.size,
            licence: self.licence.map(str::to_string),
            digest_source: DigestSource::Publisher,
        })
    }
}

/// The answer, and the cursor of the part after it.
async fn fetch_json<T: serde::de::DeserializeOwned>(
    client: &HttpsClient,
    url: &str,
    repository: &str,
) -> Result<(T, Option<String>), PullError> {
    let response = client.get(url).await?;
    check_status(&response, url, repository)?;
    let cursor = next_cursor(response.headers(), repository)?;
    let body = read_small_body(response, url, LISTING_LIMIT).await?;
    let answer = serde_json::from_slice(&body)
        .map_err(|error| listing_error(repository, &error.to_string()))?;
    Ok((answer, cursor))
}

/// The cursor in `Link: <…?cursor=…>; rel="next"`. A next part without a
/// usable one is refused, because its files would be hidden from the choice.
fn next_cursor(headers: &http::HeaderMap, repository: &str) -> Result<Option<String>, PullError> {
    let malformed = || listing_error(repository, "the address of its next part is malformed");
    for value in headers.get_all(http::header::LINK) {
        let links = value.to_str().map_err(|_| malformed())?;
        let Some(link) = links.split(',').find(|link| leads_to_the_next_part(link)) else {
            continue;
        };
        let cursor = link
            .split_once('<')
            .and_then(|(_, rest)| rest.split_once('>'))
            .and_then(|(url, _)| url.split_once('?'))
            .and_then(|(_, query)| {
                query
                    .split('&')
                    .find_map(|parameter| parameter.strip_prefix("cursor="))
            })
            .filter(|cursor| !cursor.is_empty() && cursor.bytes().all(is_cursor_byte))
            .ok_or_else(malformed)?;
        return Ok(Some(cursor.to_string()));
    }
    Ok(None)
}

/// Whether a link has the relation `next`, which may stand in quotes and
/// beside others.
fn leads_to_the_next_part(link: &str) -> bool {
    link.split(';')
        .skip(1)
        .filter_map(|parameter| parameter.trim().strip_prefix("rel="))
        .flat_map(|relations| relations.trim_matches('"').split_ascii_whitespace())
        .any(|relation| relation.eq_ignore_ascii_case("next"))
}

fn is_cursor_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || b"%-_=.~".contains(&byte)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::listing::LargeFile;

    const REVISION: &str = "0000000000000000000000000000000000000000";

    fn pins(licence: &str) -> Pins<'_> {
        Pins {
            repository: "o/r",
            revision: REVISION,
            licence: Some(licence),
        }
    }

    fn cursor_of(link: &str) -> Result<Option<String>, PullError> {
        let mut headers = http::HeaderMap::new();
        headers.insert(http::header::LINK, link.parse().unwrap());
        next_cursor(&headers, "o/r")
    }

    /// WPM-1: nothing but the cursor is taken from the answer.
    #[test]
    fn the_next_part_is_named_by_its_cursor_alone() {
        assert_eq!(next_cursor(&http::HeaderMap::new(), "o/r").unwrap(), None);
        assert_eq!(
            cursor_of("<https://h/a?cursor=b>; rel=\"prev\"").unwrap(),
            None
        );
        for link in [
            "<https://h/a?recursive=true&cursor=ZXlK%3D&limit=1000>; rel=\"next\"",
            "<https://h/a?cursor=ZXlK%3D>; title=\"a\"; rel=next",
            "<https://h/a?cursor=ZXlK%3D>; rel=\"last next\"",
            "<https://h/a>; rel=\"first\", <https://elsewhere/?cursor=ZXlK%3D>; rel=\"next\"",
        ] {
            assert_eq!(
                cursor_of(link).unwrap().as_deref(),
                Some("ZXlK%3D"),
                "{link}"
            );
        }
        for link in [
            "<https://h/a>; rel=\"next\"",
            "<https://h/a?cursor=>; rel=\"next\"",
            "<https://h/a?cursor=a/../b>; rel=\"next\"",
            "<https://h/a?cursor=a#b>; rel=\"next\"",
            "<https://h/a?cursor=a b>; rel=\"next\"",
            "cursor=a; rel=\"next\"",
        ] {
            let error = cursor_of(link).unwrap_err().to_string();
            assert!(error.contains("next part is malformed"), "{link}: {error}");
        }
    }

    /// WPM-1: every part is read, at the address the pull chose, and a
    /// listing without an end is refused.
    #[tokio::test]
    async fn a_listing_is_read_part_by_part_to_its_end() {
        let asked = std::cell::RefCell::new(Vec::new());
        let read_to = async |parts: usize| {
            asked.borrow_mut().clear();
            every_part(
                "o/r",
                "https://h/tree?recursive=true",
                async |url: String| {
                    asked.borrow_mut().push(url);
                    let number = asked.borrow().len();
                    let next = (number < parts).then(|| format!("c{number}"));
                    Ok((vec![entry(&format!("{number}.gguf"), None)], next))
                },
            )
            .await
        };
        assert_eq!(read_to(3).await.unwrap().len(), 3);
        let expected = ["", "&cursor=c1", "&cursor=c2"]
            .map(|cursor| format!("https://h/tree?recursive=true{cursor}"));
        assert_eq!(*asked.borrow(), expected);
        assert_eq!(read_to(MAX_LISTING_PARTS).await.unwrap().len(), 10);
        let error = read_to(usize::MAX).await.unwrap_err().to_string();
        assert!(error.contains("more than 10,000 files"), "{error}");
        assert_eq!(asked.borrow().len(), MAX_LISTING_PARTS);
    }

    /// WPM-6, WPM-17: a projector whose path or digest is unusable costs the
    /// model nothing.
    #[test]
    fn an_unusable_projector_is_left_out_with_the_reason() {
        let digest = "a".repeat(64);
        let model = entry("M-Q4_K_M.gguf", Some((&digest, 10)));
        let chosen = Chosen {
            files: vec![&model],
            are_pieces: false,
        };
        for (projector, expected) in [
            (entry("mmproj-F16.gguf", None), "no published SHA-256"),
            (
                entry("mmproj F16.gguf", Some((&digest, 1))),
                "not a plain file name",
            ),
            (entry("mmproj-F16.gguf", Some(("abc", 1))), "is malformed"),
        ] {
            match published_projector(&pins("mit"), &[projector], &chosen) {
                PublishedProjector::NotTaken(reason) => {
                    assert!(reason.contains(expected), "{reason}")
                }
                other => panic!("{other:?}"),
            }
        }
        let usable = [entry("mmproj-F16.gguf", Some((&digest, 7)))];
        match published_projector(&pins("mit"), &usable, &chosen) {
            PublishedProjector::One { file, .. } => assert_eq!(file.size, 7),
            other => panic!("{other:?}"),
        }
    }

    /// WPM-14 is about models; a draft that was asked for by its name is
    /// none.
    #[test]
    fn a_draft_gets_no_projector() {
        let digest = "a".repeat(64);
        let draft = entry("mtp-M-Q8_0.gguf", Some((&digest, 10)));
        let chosen = Chosen {
            files: vec![&draft],
            are_pieces: false,
        };
        let projector = [entry("mmproj-F16.gguf", Some((&digest, 7)))];
        assert_eq!(
            published_projector(&pins("mit"), &projector, &chosen),
            PublishedProjector::None
        );
    }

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
        let pinned = pins("mit").of(&[&first, &second]).unwrap();
        assert_eq!(pinned.len(), 2);
        assert_eq!(pinned[1].file, "Q4_K_M/M-00002-of-00002.gguf");
        assert_eq!(pinned[1].sha256, second_digest);
        assert_eq!(pinned[1].size, 20);
        assert_eq!(pinned[1].licence.as_deref(), Some("mit"));
        assert_eq!(
            pinned[1].download_url(),
            format!("https://{HOST}/o/r/resolve/{REVISION}/Q4_K_M/M-00002-of-00002.gguf")
        );
    }

    #[test]
    fn a_part_without_a_published_digest_or_with_a_malformed_one_is_refused_by_name() {
        let good_digest = "a".repeat(64);
        let first = entry("M-00001-of-00002.gguf", Some((&good_digest, 10)));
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
            let error = pins("mit").of(&[&first, &second]).unwrap_err().to_string();
            assert!(
                error.contains("M-00002-of-00002.gguf") && error.contains(expected),
                "{error}"
            );
        }
    }
}
