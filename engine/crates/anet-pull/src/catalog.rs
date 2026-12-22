use crate::listing::MAX_SPLIT_PARTS;
use crate::reference::{is_catalog_word, is_hub_word};
use crate::{DigestSource, PinnedFile, PullError};
use anet_gguf::split::split_part_name;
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
    /// Further names this entry alone is pulled by. The model is stored
    /// under `name` and `tag` whichever name was asked for (specs/0149,
    /// RRK-21).
    #[serde(default)]
    pub short_names: Vec<String>,
    pub repository: String,
    pub revision: String,
    pub file: String,
    pub sha256: String,
    pub size: u64,
    pub licence: String,
    /// A split model's parts after `file`, which is its first part, in
    /// order (specs/0154, SPL-9). Absent for a model in one file.
    #[serde(default)]
    pub parts: Vec<CatalogPart>,
}

/// One further part of a split model in the catalog.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogPart {
    pub file: String,
    pub sha256: String,
    pub size: u64,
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
        catalog.check_short_names()?;
        Ok(catalog)
    }

    /// RRK-22: a short name means one entry and nothing else.
    fn check_short_names(&self) -> Result<(), PullError> {
        let mut taken: std::collections::HashSet<String> = self
            .models
            .iter()
            .flat_map(|entry| [entry.name.clone(), entry.store_name()])
            .collect();
        for entry in &self.models {
            for short_name in &entry.short_names {
                if !is_catalog_word(short_name) {
                    return Err(PullError::Catalog(format!(
                        "{}:{}: the short name {short_name:?} is not a model name",
                        entry.name, entry.tag
                    )));
                }
                if !taken.insert(short_name.clone()) {
                    return Err(PullError::Catalog(format!(
                        "{}:{}: the short name {short_name} already names a model",
                        entry.name, entry.tag
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn entries(&self) -> &[CatalogEntry] {
        &self.models
    }

    pub fn resolve(&self, name: &str, tag: Option<&str>) -> Result<Vec<PinnedFile>, PullError> {
        self.entry(name, tag).map(CatalogEntry::pinned_files)
    }

    /// A name alone resolves only when the catalog has one tag for it, so a
    /// person is never handed a size they did not choose. A short name is
    /// the exception: it stands for one size the release picked.
    pub fn entry(&self, name: &str, tag: Option<&str>) -> Result<&CatalogEntry, PullError> {
        if let Some(entry) = self
            .models
            .iter()
            .find(|entry| entry.short_names.iter().any(|short| short == name))
        {
            return match tag {
                None => Ok(entry),
                Some(tag) => Err(PullError::NotInCatalog(format!(
                    "{name} stands for {}:{} and takes no tag, but {tag} was given",
                    entry.name, entry.tag
                ))),
            };
        }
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
            names.extend(
                self.models
                    .iter()
                    .flat_map(|entry| entry.short_names.iter().map(String::as_str)),
            );
            return Err(PullError::NotInCatalog(format!(
                "{name} is not in this release's catalog (it has {}); pull any other GGUF model with hf.co/<owner>/<repository>",
                names.join(", ")
            )));
        }
        match tag {
            Some(tag) => tags
                .iter()
                .copied()
                .find(|entry| entry.tag == tag)
                .ok_or_else(|| {
                    PullError::NotInCatalog(format!(
                        "{name} has no tag {tag}; its tags are {}",
                        tag_list(&tags)
                    ))
                }),
            None if tags.len() == 1 => Ok(tags[0]),
            None => Err(PullError::NotInCatalog(format!(
                "{name} comes in more than one size; name one of {}",
                tags.iter()
                    .map(|entry| format!("{name}:{}", entry.tag))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))),
        }
    }
}

impl CatalogEntry {
    /// The name the store keeps a pulled model under.
    pub fn store_name(&self) -> String {
        format!("{}-{}", self.name, self.tag)
    }

    fn pinned_files(&self) -> Vec<PinnedFile> {
        let first = (&self.file, &self.sha256, self.size);
        let further = self
            .parts
            .iter()
            .map(|part| (&part.file, &part.sha256, part.size));
        std::iter::once(first)
            .chain(further)
            .map(|(file, sha256, size)| PinnedFile {
                repository: self.repository.clone(),
                revision: self.revision.clone(),
                file: file.clone(),
                sha256: sha256.clone(),
                size,
                licence: Some(self.licence.clone()),
                digest_source: DigestSource::SignedCatalog,
            })
            .collect()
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
    check_parts(entry).map_err(|what| PullError::Catalog(format!("{label}: {what}")))
}

/// A split entry's `file` is part 1 of `<prefix>-NNNNN-of-MMMMM.gguf` and
/// its `parts` are parts 2 to MMMMM by the same name, each with its own
/// digest and size; an entry whose file is not a split part lists none.
fn check_parts(entry: &CatalogEntry) -> Result<(), String> {
    let Some(first) = split_part_name(&entry.file) else {
        if entry.parts.is_empty() {
            return Ok(());
        }
        return Err("parts are listed, but the file is not a split model's first part".to_string());
    };
    if first.part != 1 {
        return Err(format!(
            "the file is part {} of a split model, not its first",
            first.part
        ));
    }
    if first.count > MAX_SPLIT_PARTS {
        return Err(format!(
            "the model is in {} parts; anet takes at most {MAX_SPLIT_PARTS}",
            first.count
        ));
    }
    if entry.parts.len() + 1 != first.count as usize {
        return Err(format!(
            "the file names {} parts, but {} are listed",
            first.count,
            entry.parts.len() + 1
        ));
    }
    let mut digests = std::collections::HashSet::from([entry.sha256.as_str()]);
    for (number, part) in (2..).zip(&entry.parts) {
        let expected = first.sibling(number);
        if part.file != expected {
            return Err(format!("part {number} is {:?}, not {expected}", part.file));
        }
        if !is_lower_hex(&part.sha256, 64) {
            return Err(format!(
                "the SHA-256 of {expected} is not 64 lower-case hex digits"
            ));
        }
        if !digests.insert(part.sha256.as_str()) {
            return Err(format!("{expected} has the same SHA-256 as another part"));
        }
        if part.size == 0 {
            return Err(format!("the size of {expected} is zero"));
        }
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
        assert_eq!(pinned.len(), 1);
        assert_eq!(pinned[0].digest_source, DigestSource::SignedCatalog);
        assert_eq!(pinned[0].file, "Qwen3-4B-Q4_K_M.gguf");
    }

    /// RRK-20: each reranker resolves by its name alone.
    #[test]
    fn the_rerankers_resolve_by_name() {
        let catalog = Catalog::embedded().unwrap();
        for (name, file) in [
            ("bge-reranker-v2-m3", "bge-reranker-v2-m3-F16.gguf"),
            ("qwen3-reranker", "Qwen3-Reranker-0.6B.F16.gguf"),
        ] {
            assert_eq!(catalog.resolve(name, None).unwrap()[0].file, file);
        }
    }

    /// RRK-21: the short name gives the very file the full name gives, and
    /// the store keeps it under the full name.
    #[test]
    fn the_short_name_reranker_stands_for_one_entry() {
        let catalog = Catalog::embedded().unwrap();
        assert_eq!(
            catalog.resolve("reranker", None).unwrap(),
            catalog.resolve("qwen3-reranker", Some("0.6b")).unwrap()
        );
        let entry = catalog.entry("reranker", None).unwrap();
        assert_eq!(entry.store_name(), "qwen3-reranker-0.6b");
    }

    /// RRK-22.
    #[test]
    fn a_short_name_takes_no_tag_and_is_listed_for_an_unknown_name() {
        let catalog = Catalog::embedded().unwrap();
        for tag in ["latest", "0.6b"] {
            let error = catalog
                .resolve("reranker", Some(tag))
                .unwrap_err()
                .to_string();
            assert!(error.contains("qwen3-reranker:0.6b"), "{error}");
        }
        let error = catalog.resolve("nope", None).unwrap_err().to_string();
        assert!(error.contains(", reranker)"), "{error}");
    }

    /// RRK-22.
    #[test]
    fn malformed_short_names_are_refused() {
        let with_short_names = |first: &[&str], second: &[&str]| {
            let model = |name: &str, digit: &str, short_names: &[&str]| {
                serde_json::json!({
                    "name": name, "tag": "t", "short_names": short_names,
                    "repository": "o/r", "revision": "0".repeat(40),
                    "file": "m.gguf", "sha256": digit.repeat(64), "size": 1,
                    "licence": "x"
                })
            };
            let json = serde_json::json!({
                "format_version": 1,
                "models": [model("m", "a", first), model("n", "b", second)]
            });
            Catalog::from_bytes(json.to_string().as_bytes())
        };
        assert!(with_short_names(&["s"], &["z"]).is_ok());
        for (first, second, expected) in [
            (&["S"][..], &[][..], "is not a model name"),
            (&["a:b"], &[], "is not a model name"),
            (&[""], &[], "is not a model name"),
            (&["m"], &[], "already names a model"),
            (&["n"], &[], "already names a model"),
            (&["n-t"], &[], "already names a model"),
            (&["s", "s"], &[], "already names a model"),
            (&["s"], &["s"], "already names a model"),
        ] {
            let error = with_short_names(first, second).unwrap_err().to_string();
            assert!(error.contains(expected), "{error} lacks {expected:?}");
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

    fn split_entry(parts: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "format_version": 1,
            "models": [{
                "name": "m", "tag": "t", "repository": "o/r",
                "revision": "0".repeat(40), "file": "M-Q4_K_M-00001-of-00003.gguf",
                "sha256": "a".repeat(64), "size": 10, "licence": "x",
                "parts": parts
            }]
        })
    }

    fn part(file: &str, digit: &str, size: u64) -> serde_json::Value {
        serde_json::json!({ "file": file, "sha256": digit.repeat(64), "size": size })
    }

    /// SPL-9: a catalog entry names its parts with a digest and size each,
    /// and resolves to every part in order.
    #[test]
    fn a_split_entry_resolves_to_every_part_in_order() {
        let json = split_entry(serde_json::json!([
            part("M-Q4_K_M-00002-of-00003.gguf", "b", 20),
            part("M-Q4_K_M-00003-of-00003.gguf", "c", 30),
        ]));
        let catalog = Catalog::from_bytes(json.to_string().as_bytes()).unwrap();
        let pinned = catalog.resolve("m", None).unwrap();
        let files: Vec<(&str, &str, u64)> = pinned
            .iter()
            .map(|file| (file.file.as_str(), &file.sha256[..1], file.size))
            .collect();
        assert_eq!(
            files,
            vec![
                ("M-Q4_K_M-00001-of-00003.gguf", "a", 10),
                ("M-Q4_K_M-00002-of-00003.gguf", "b", 20),
                ("M-Q4_K_M-00003-of-00003.gguf", "c", 30),
            ]
        );
        assert!(pinned.iter().all(|file| file.repository == "o/r"
            && file.revision == "0".repeat(40)
            && file.digest_source == DigestSource::SignedCatalog));
    }

    #[test]
    fn malformed_split_entries_are_refused_naming_why() {
        let refused = |json: serde_json::Value, expected: &str| {
            let error = Catalog::from_bytes(json.to_string().as_bytes())
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{error} lacks {expected:?}");
        };
        let second = || part("M-Q4_K_M-00002-of-00003.gguf", "b", 20);
        let third = || part("M-Q4_K_M-00003-of-00003.gguf", "c", 30);

        refused(split_entry(serde_json::json!([])), "names 3 parts, but 1");
        refused(
            split_entry(serde_json::json!([second()])),
            "names 3 parts, but 2",
        );
        refused(
            split_entry(serde_json::json!([third(), second()])),
            "part 2 is",
        );
        refused(
            split_entry(serde_json::json!([
                second(),
                part("N-Q4_K_M-00003-of-00003.gguf", "c", 30)
            ])),
            "part 3 is",
        );
        refused(
            split_entry(serde_json::json!([
                second(),
                part("../M-Q4_K_M-00003-of-00003.gguf", "c", 30)
            ])),
            "part 3 is",
        );
        refused(
            split_entry(serde_json::json!([
                second(),
                part("M-Q4_K_M-00003-of-00003.gguf", "C", 30)
            ])),
            "not 64 lower-case hex",
        );
        refused(
            split_entry(serde_json::json!([
                second(),
                part("M-Q4_K_M-00003-of-00003.gguf", "b", 30)
            ])),
            "same SHA-256",
        );
        refused(
            split_entry(serde_json::json!([
                second(),
                part("M-Q4_K_M-00003-of-00003.gguf", "c", 0)
            ])),
            "size of M-Q4_K_M-00003-of-00003.gguf is zero",
        );

        let mut extra_field = split_entry(serde_json::json!([second(), third()]));
        extra_field["models"][0]["parts"][0]["url"] = serde_json::json!("https://x");
        refused(extra_field, "unknown field");

        let mut not_first = split_entry(serde_json::json!([second(), third()]));
        not_first["models"][0]["file"] = serde_json::json!("M-Q4_K_M-00002-of-00003.gguf");
        refused(not_first, "not its first");

        let mut whole_with_parts = split_entry(serde_json::json!([second()]));
        whole_with_parts["models"][0]["file"] = serde_json::json!("M-Q4_K_M.gguf");
        refused(whole_with_parts, "not a split model's first part");

        let mut too_many = split_entry(serde_json::json!([]));
        too_many["models"][0]["file"] = serde_json::json!("M-00001-of-00065.gguf");
        too_many["models"][0]["parts"] = (2..=65)
            .map(|number| {
                serde_json::json!({
                    "file": format!("M-{number:05}-of-00065.gguf"),
                    "sha256": format!("{number:064x}"),
                    "size": 1
                })
            })
            .collect();
        refused(too_many, "at most 64");
    }
}
