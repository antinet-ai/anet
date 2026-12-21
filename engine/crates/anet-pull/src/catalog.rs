use crate::reference::is_hub_word;
use crate::{DigestSource, PinnedFile, PullError};
use serde::Deserialize;

const CATALOG_FORMAT_VERSION: u32 = 1;

/// Compiled into the `anet` executable, so the release's signature covers
/// every digest in it (TWI-16).
const EMBEDDED_CATALOG: &[u8] = include_bytes!("../catalog.json");

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogEntry {
    pub name: String,
    pub tag: String,
    pub repository: String,
    pub revision: String,
    pub file: String,
    pub sha256: String,
    pub size: u64,
    pub licence: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Catalog {
    format_version: u32,
    models: Vec<CatalogEntry>,
}

impl Catalog {
    pub fn embedded() -> Result<Self, PullError> {
        Self::from_bytes(EMBEDDED_CATALOG)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PullError> {
        let catalog: Self =
            serde_json::from_slice(bytes).map_err(|error| PullError::Catalog(error.to_string()))?;
        if catalog.format_version != CATALOG_FORMAT_VERSION {
            return Err(PullError::Catalog(format!(
                "format version {} is not {CATALOG_FORMAT_VERSION}",
                catalog.format_version
            )));
        }
        let mut seen = std::collections::HashSet::new();
        for entry in &catalog.models {
            check_entry(entry)?;
            if !seen.insert((entry.name.as_str(), entry.tag.as_str())) {
                return Err(PullError::Catalog(format!(
                    "{}:{} is listed twice",
                    entry.name, entry.tag
                )));
            }
        }
        Ok(catalog)
    }

    pub fn entries(&self) -> &[CatalogEntry] {
        &self.models
    }

    /// A name alone resolves only when the catalog has one tag for it, so a
    /// person is never handed a size they did not choose.
    pub fn resolve(&self, name: &str, tag: Option<&str>) -> Result<PinnedFile, PullError> {
        let tags: Vec<&CatalogEntry> = self
            .models
            .iter()
            .filter(|entry| entry.name == name)
            .collect();
        if tags.is_empty() {
            let mut names: Vec<&str> = self
                .models
                .iter()
                .map(|entry| entry.name.as_str())
                .collect();
            names.dedup();
            return Err(PullError::NotInCatalog(format!(
                "{name} is not in this release's catalog (it has {}); pull any other GGUF model with hf.co/<owner>/<repository>",
                names.join(", ")
            )));
        }
        let entry = match tag {
            Some(tag) => tags.iter().find(|entry| entry.tag == tag).ok_or_else(|| {
                PullError::NotInCatalog(format!(
                    "{name} has no tag {tag}; its tags are {}",
                    tag_list(&tags)
                ))
            })?,
            None if tags.len() == 1 => &tags[0],
            None => {
                return Err(PullError::NotInCatalog(format!(
                    "{name} comes in more than one size; name one of {}",
                    tags.iter()
                        .map(|entry| format!("{name}:{}", entry.tag))
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
        };
        Ok(PinnedFile {
            repository: entry.repository.clone(),
            revision: entry.revision.clone(),
            file: entry.file.clone(),
            sha256: entry.sha256.clone(),
            size: entry.size,
            licence: Some(entry.licence.clone()),
            digest_source: DigestSource::SignedCatalog,
        })
    }
}

fn tag_list(entries: &[&CatalogEntry]) -> String {
    entries
        .iter()
        .map(|entry| entry.tag.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

fn check_entry(entry: &CatalogEntry) -> Result<(), PullError> {
    let label = format!("{}:{}", entry.name, entry.tag);
    let malformed = |what: &str| Err(PullError::Catalog(format!("{label}: {what}")));
    let mut repository = entry.repository.split('/');
    let repository_is_safe = matches!(
        (repository.next(), repository.next(), repository.next()),
        (Some(owner), Some(name), None) if is_hub_word(owner) && is_hub_word(name)
    );
    if !repository_is_safe {
        return malformed("the repository is not <owner>/<name>");
    }
    if !is_hub_word(&entry.file) || !entry.file.ends_with(".gguf") {
        return malformed("the file is not one GGUF file name");
    }
    if !is_lower_hex(&entry.revision, 40) {
        return malformed("the revision is not a 40-digit commit");
    }
    if !is_lower_hex(&entry.sha256, 64) {
        return malformed("the SHA-256 is not 64 lower-case hex digits");
    }
    if entry.size == 0 {
        return malformed("the size is zero");
    }
    Ok(())
}

pub(crate) fn is_lower_hex(text: &str, length: usize) -> bool {
    text.len() == length
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_embedded_catalog_reads() {
        let catalog = Catalog::embedded().unwrap();
        assert!(!catalog.entries().is_empty());
        let pinned = catalog.resolve("qwen3", Some("4b")).unwrap();
        assert_eq!(pinned.digest_source, DigestSource::SignedCatalog);
        assert_eq!(pinned.file, "Qwen3-4B-Q4_K_M.gguf");
    }

    /// RRK-16: each reranker resolves by its name alone.
    #[test]
    fn the_rerankers_resolve_by_name() {
        let catalog = Catalog::embedded().unwrap();
        for (name, file) in [
            ("bge-reranker-v2-m3", "bge-reranker-v2-m3-F16.gguf"),
            ("qwen3-reranker", "Qwen3-Reranker-0.6B.F16.gguf"),
        ] {
            assert_eq!(catalog.resolve(name, None).unwrap().file, file);
        }
    }

    /// A renaming pass once rewrote a publisher's owner name into ours, and
    /// the hub has no such repository, so every pull of it failed. No
    /// catalog model is published under an anet owner.
    #[test]
    fn no_entry_names_an_anet_owner() {
        let catalog = Catalog::embedded().unwrap();
        for entry in catalog.entries() {
            assert!(
                !entry.repository.to_ascii_lowercase().starts_with("anet"),
                "{}:{} names {}",
                entry.name,
                entry.tag,
                entry.repository
            );
        }
    }

    #[test]
    fn a_name_with_several_sizes_needs_a_tag() {
        let catalog = Catalog::embedded().unwrap();
        let error = catalog.resolve("qwen3", None).unwrap_err().to_string();
        assert!(
            error.contains("qwen3:0.6b") && error.contains("qwen3:4b"),
            "{error}"
        );
        assert!(catalog.resolve("gpt-oss", None).is_ok());
    }

    #[test]
    fn unknown_names_and_tags_are_refused_by_name() {
        let catalog = Catalog::embedded().unwrap();
        let error = catalog.resolve("nope", None).unwrap_err().to_string();
        assert!(error.contains("nope") && error.contains("hf.co"), "{error}");
        let error = catalog
            .resolve("qwen3", Some("99b"))
            .unwrap_err()
            .to_string();
        assert!(error.contains("99b"), "{error}");
    }

    #[test]
    fn malformed_entries_are_refused() {
        let entry = |field: &str, value: &str| {
            let mut json = serde_json::json!({
                "format_version": 1,
                "models": [{
                    "name": "m", "tag": "t", "repository": "o/r",
                    "revision": "0".repeat(40), "file": "m.gguf",
                    "sha256": "a".repeat(64), "size": 1, "licence": "x"
                }]
            });
            json["models"][0][field] = serde_json::Value::String(value.to_string());
            Catalog::from_bytes(json.to_string().as_bytes())
        };
        assert!(entry("licence", "x").is_ok());
        assert!(entry("repository", "o/r/x").is_err());
        assert!(entry("file", "../m.gguf").is_err());
        assert!(entry("file", "m.bin").is_err());
        assert!(entry("revision", "main").is_err());
        assert!(entry("sha256", &"A".repeat(64)).is_err());
    }
}
