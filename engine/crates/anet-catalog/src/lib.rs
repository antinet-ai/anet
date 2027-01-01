//! The models a release names and the files each one is (specs/0147,
//! TWI-16). It holds data and its reader only: the service uses it too, and
//! may not link the client `anet pull` downloads with (specs/0172).

mod drafters;
mod sampling;

pub use drafters::{CatalogDrafter, MachineKind};
pub use sampling::CatalogSampling;

use anet_gguf::split::split_part_name;
use serde::Deserialize;

/// The most parts of a split model anet takes.
pub const MAX_SPLIT_PARTS: u32 = 64;

const CATALOG_FORMAT_VERSION: u32 = 1;

/// Compiled into the `anet` executable, so the release's signature covers
/// every digest in it (TWI-16).
const EMBEDDED_CATALOG: &[u8] = include_bytes!("../catalog.json");

#[derive(Debug, thiserror::Error)]
pub enum CatalogError {
    #[error("the catalog carried in this release is malformed: {0}")]
    Malformed(String),
    #[error("{0}")]
    NotListed(String),
}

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
    /// The fill-in-the-middle format the model was trained with, by the
    /// name the engine has for it (specs/0172, FIM-20).
    #[serde(default)]
    pub infill_format: Option<String>,
    /// Offered for completing text and not for conversation (FIM-24).
    #[serde(default)]
    pub completion_only: bool,
    #[serde(default)]
    pub drafters: Vec<CatalogDrafter>,
    /// The values the model's maker advises for drawing an answer's words
    /// (specs/0202, SMP-9).
    #[serde(default)]
    pub sampling: Option<CatalogSampling>,
    /// The maker's values for answers made with thinking switched off,
    /// where the maker states others for them (SMP-10).
    #[serde(default)]
    pub sampling_without_thinking: Option<CatalogSampling>,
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
    pub fn embedded() -> Result<Self, CatalogError> {
        Self::from_bytes(EMBEDDED_CATALOG)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CatalogError> {
        let catalog: Self = serde_json::from_slice(bytes)
            .map_err(|error| CatalogError::Malformed(error.to_string()))?;
        if catalog.format_version != CATALOG_FORMAT_VERSION {
            return Err(CatalogError::Malformed(format!(
                "format version {} is not {CATALOG_FORMAT_VERSION}",
                catalog.format_version
            )));
        }
        let mut seen = std::collections::HashSet::new();
        for entry in &catalog.models {
            check_entry(entry)?;
            if !seen.insert((entry.name.as_str(), entry.tag.as_str())) {
                return Err(CatalogError::Malformed(format!(
                    "{}:{} is listed twice",
                    entry.name, entry.tag
                )));
            }
        }
        catalog.check_short_names()?;
        Ok(catalog)
    }

    /// RRK-22: a short name means one entry and nothing else.
    fn check_short_names(&self) -> Result<(), CatalogError> {
        let mut taken: std::collections::HashSet<String> = self
            .models
            .iter()
            .flat_map(|entry| [entry.name.clone(), entry.store_name()])
            .collect();
        for entry in &self.models {
            for short_name in &entry.short_names {
                if !is_catalog_word(short_name) {
                    return Err(CatalogError::Malformed(format!(
                        "{}:{}: the short name {short_name:?} is not a model name",
                        entry.name, entry.tag
                    )));
                }
                if !taken.insert(short_name.clone()) {
                    return Err(CatalogError::Malformed(format!(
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

    /// A name alone resolves only when the catalog has one tag for it, so a
    /// person is never handed a size they did not choose. A short name is
    /// the exception: it stands for one size the release picked.
    pub fn entry(&self, name: &str, tag: Option<&str>) -> Result<&CatalogEntry, CatalogError> {
        if let Some(entry) = self
            .models
            .iter()
            .find(|entry| entry.short_names.iter().any(|short| short == name))
        {
            return match tag {
                None => Ok(entry),
                Some(tag) => Err(CatalogError::NotListed(format!(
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
            return Err(CatalogError::NotListed(format!(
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
                    CatalogError::NotListed(format!(
                        "{name} has no tag {tag}; its tags are {}",
                        tag_list(&tags)
                    ))
                }),
            None if tags.len() == 1 => Ok(tags[0]),
            None => Err(CatalogError::NotListed(format!(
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
}

fn tag_list(entries: &[&CatalogEntry]) -> String {
    entries
        .iter()
        .map(|entry| entry.tag.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

fn check_entry(entry: &CatalogEntry) -> Result<(), CatalogError> {
    check_pinned_file(
        &entry.repository,
        &entry.revision,
        &entry.file,
        &entry.sha256,
        entry.size,
    )
    .map_err(str::to_string)
    .and_then(|()| check_parts(entry))
    .and_then(|()| drafters::check_drafters(entry))
    .and_then(|()| sampling::check_sampling(entry))
    .map_err(|what| CatalogError::Malformed(format!("{}:{}: {what}", entry.name, entry.tag)))
}

fn check_pinned_file(
    repository: &str,
    revision: &str,
    file: &str,
    sha256: &str,
    size: u64,
) -> Result<(), &'static str> {
    let mut words = repository.split('/');
    let repository_is_safe = matches!(
        (words.next(), words.next(), words.next()),
        (Some(owner), Some(name), None) if is_hub_word(owner) && is_hub_word(name)
    );
    if !repository_is_safe {
        return Err("the repository is not <owner>/<name>");
    }
    if !is_hub_word(file) || !file.ends_with(".gguf") {
        return Err("the file is not one GGUF file name");
    }
    if !is_lower_hex(revision, 40) {
        return Err("the revision is not a 40-digit commit");
    }
    if !is_lower_hex(sha256, 64) {
        return Err("the SHA-256 is not 64 lower-case hex digits");
    }
    if size == 0 {
        return Err("the size is zero");
    }
    Ok(())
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

pub fn is_lower_hex(text: &str, length: usize) -> bool {
    text.len() == length
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

pub fn is_catalog_word(word: &str) -> bool {
    !word.is_empty()
        && word.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"._-".contains(&byte)
        })
}

/// The characters the hub allows in an owner, repository or file name; any
/// other character, a slash or a percent sign above all, would change the
/// URL the name is put into.
pub fn is_hub_word(word: &str) -> bool {
    !word.is_empty()
        && !word.starts_with('.')
        && word
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
}

#[cfg(test)]
mod tests;
