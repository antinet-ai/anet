//! Which files of a hub listing a reference means (specs/0147, TWI-16;
//! specs/0154, SPL-9): one whole GGUF file, or every part of one split set
//! (`<prefix>-NNNNN-of-MMMMM.gguf`), at the top level of the repository or
//! in a folder named after the quantisation. The listing comes from outside,
//! so every name that reaches a URL is checked here (SPL-11).

use crate::PullError;
use crate::reference::is_hub_word;
use anet_gguf::split::split_part_name;
use serde::Deserialize;
use std::collections::BTreeMap;

/// The size taken when a repository holds several and none is named.
const DEFAULT_QUANTISATION: &str = "Q4_K_M";
/// The most parts a split model may have (SPL-8).
pub(crate) const MAX_SPLIT_PARTS: u32 = 64;

#[derive(Debug, Deserialize)]
pub(crate) struct ListingEntry {
    pub(crate) path: String,
    #[serde(rename = "type")]
    pub(crate) kind: String,
    pub(crate) lfs: Option<LargeFile>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct LargeFile {
    pub(crate) oid: String,
    pub(crate) size: u64,
}

/// What a reference means in the top level of a repository.
#[derive(Debug)]
pub(crate) enum Choice<'listing> {
    /// The model's files in order: one whole file, or every part of a set.
    Files(Vec<&'listing ListingEntry>),
    /// Nothing at the top level matches, and this folder is named after the
    /// wanted quantisation; its own listing decides.
    Folder(&'listing str),
}

/// The parts of one split model a listing holds, as `<prefix>` and
/// `MMMMM` of `<prefix>-NNNNN-of-MMMMM.gguf` group them.
struct SplitSet<'listing> {
    prefix: &'listing str,
    count: u32,
    /// Every listed part with its number from 1, in the listing's order.
    parts: Vec<(u32, &'listing ListingEntry)>,
}

impl SplitSet<'_> {
    fn quantisation(&self) -> Option<String> {
        quantisation_of(&format!("{}.gguf", self.prefix))
    }

    fn label(&self) -> String {
        format!("{}-*-of-{:05}.gguf", self.prefix, self.count)
    }
}

/// Where a listing's files lie: the repository's top level, or one folder
/// whose name was already checked to be a plain name.
#[derive(Clone, Copy)]
enum Level<'name> {
    Top,
    Folder(&'name str),
}

struct Candidates<'listing> {
    wholes: Vec<&'listing ListingEntry>,
    sets: Vec<SplitSet<'listing>>,
}

/// The model a reference means at the top level: the whole file or split
/// set named after the wanted quantisation, else a folder named after it,
/// else, when no quantisation was named, the repository's only model.
pub(crate) fn choose_top_level<'listing>(
    repository: &str,
    listing: &'listing [ListingEntry],
    quantisation: Option<&str>,
) -> Result<Choice<'listing>, PullError> {
    let candidates = candidates(repository, listing, Level::Top)?;
    let wanted = wanted(quantisation);
    if let Some(chosen) = choose_matching(repository, &candidates, &wanted, Level::Top)? {
        return Ok(Choice::Files(chosen));
    }
    if let Some(folder) = quantisation_folder(repository, listing, &wanted)? {
        return Ok(Choice::Folder(folder));
    }
    if quantisation.is_none()
        && let Some(chosen) = choose_lone(repository, &candidates, Level::Top)?
    {
        return Ok(Choice::Files(chosen));
    }
    Err(nothing_matches(
        repository,
        quantisation,
        &candidates,
        Level::Top,
    ))
}

/// The model in a folder named after the quantisation: the files that name
/// the quantisation themselves, else the folder's only model.
pub(crate) fn choose_in_folder<'listing>(
    repository: &str,
    folder: &str,
    listing: &'listing [ListingEntry],
    quantisation: Option<&str>,
) -> Result<Vec<&'listing ListingEntry>, PullError> {
    if !is_hub_word(folder) {
        return Err(listing_error(
            repository,
            &format!("the folder {folder:?} is not a plain folder name"),
        ));
    }
    let level = Level::Folder(folder);
    let candidates = candidates(repository, listing, level)?;
    let wanted = wanted(quantisation);
    if let Some(chosen) = choose_matching(repository, &candidates, &wanted, level)? {
        return Ok(chosen);
    }
    if let Some(chosen) = choose_lone(repository, &candidates, level)? {
        return Ok(chosen);
    }
    Err(nothing_matches(
        repository,
        quantisation,
        &candidates,
        level,
    ))
}

fn wanted(quantisation: Option<&str>) -> String {
    quantisation
        .unwrap_or(DEFAULT_QUANTISATION)
        .to_ascii_lowercase()
}

/// The language-model files of a listing, whole and split. Projector files
/// are never candidates: a projector is not a model. In a folder's listing
/// every GGUF file must lie directly in that folder, or the listing is not
/// the folder's.
fn candidates<'listing>(
    repository: &str,
    listing: &'listing [ListingEntry],
    level: Level<'_>,
) -> Result<Candidates<'listing>, PullError> {
    let mut wholes = Vec::new();
    let mut sets: BTreeMap<(&str, u32), Vec<(u32, &ListingEntry)>> = BTreeMap::new();
    for entry in listing {
        if entry.kind != "file" || !entry.path.ends_with(".gguf") {
            continue;
        }
        if let Level::Folder(folder) = level
            && name_in_folder(&entry.path, folder).is_none()
        {
            return Err(listing_error(
                repository,
                &format!("the listing of {folder} holds {:?}", entry.path),
            ));
        }
        let name = file_name(&entry.path);
        if name.to_ascii_lowercase().contains("mmproj") {
            continue;
        }
        match split_part_name(name) {
            Some(part) => sets
                .entry((part.prefix, part.count))
                .or_default()
                .push((part.part, entry)),
            None => wholes.push(entry),
        }
    }
    let sets = sets
        .into_iter()
        .map(|((prefix, count), parts)| SplitSet {
            prefix,
            count,
            parts,
        })
        .collect();
    Ok(Candidates { wholes, sets })
}

/// The whole file that names the wanted quantisation, else the one split
/// set that does. A whole file is taken before a set, as it was before split
/// models could be pulled.
fn choose_matching<'listing>(
    repository: &str,
    candidates: &Candidates<'listing>,
    wanted: &str,
    level: Level<'_>,
) -> Result<Option<Vec<&'listing ListingEntry>>, PullError> {
    let matching_wholes: Vec<&ListingEntry> = candidates
        .wholes
        .iter()
        .copied()
        .filter(|entry| quantisation_of(file_name(&entry.path)).as_deref() == Some(wanted))
        .collect();
    match matching_wholes.as_slice() {
        [one] => return Ok(Some(vec![checked_name(repository, one, level)?])),
        [] => {}
        several => {
            return Err(PullError::NoSuchFile(format!(
                "{repository} has more than one {} file: {}",
                wanted.to_ascii_uppercase(),
                several
                    .iter()
                    .map(|entry| entry.path.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
    }
    let matching_sets: Vec<&SplitSet> = candidates
        .sets
        .iter()
        .filter(|set| set.quantisation().as_deref() == Some(wanted))
        .collect();
    match matching_sets.as_slice() {
        [] => Ok(None),
        [one] => Ok(Some(every_part(repository, one, level)?)),
        several => Err(PullError::NoSuchFile(format!(
            "{repository} has more than one split {} model: {}",
            wanted.to_ascii_uppercase(),
            several
                .iter()
                .map(|set| set.label())
                .collect::<Vec<_>>()
                .join(", ")
        ))),
    }
}

/// The only model of a listing: its one whole file, else its one split set.
fn choose_lone<'listing>(
    repository: &str,
    candidates: &Candidates<'listing>,
    level: Level<'_>,
) -> Result<Option<Vec<&'listing ListingEntry>>, PullError> {
    match (candidates.wholes.as_slice(), candidates.sets.as_slice()) {
        ([only], _) => Ok(Some(vec![checked_name(repository, only, level)?])),
        ([], [only]) => Ok(Some(every_part(repository, only, level)?)),
        _ => Ok(None),
    }
}

/// A top-level folder whose name is the wanted quantisation, in any case.
fn quantisation_folder<'listing>(
    repository: &str,
    listing: &'listing [ListingEntry],
    wanted: &str,
) -> Result<Option<&'listing str>, PullError> {
    let folders: Vec<&str> = listing
        .iter()
        .filter(|entry| entry.kind == "directory" && entry.path.eq_ignore_ascii_case(wanted))
        .map(|entry| entry.path.as_str())
        .collect();
    match folders.as_slice() {
        [] => Ok(None),
        [one] if is_hub_word(one) => Ok(Some(one)),
        [one] => Err(listing_error(
            repository,
            &format!("the folder {one:?} is not a plain folder name"),
        )),
        several => Err(PullError::NoSuchFile(format!(
            "{repository} has more than one {} folder: {}",
            wanted.to_ascii_uppercase(),
            several.join(", ")
        ))),
    }
}

/// Every part of `set` in order, refused if the set is too large, a part is
/// missing or listed twice, or a part's name could change the URL.
fn every_part<'listing>(
    repository: &str,
    set: &SplitSet<'listing>,
    level: Level<'_>,
) -> Result<Vec<&'listing ListingEntry>, PullError> {
    if set.count > MAX_SPLIT_PARTS {
        return Err(PullError::NoSuchFile(format!(
            "{} is in {} parts; anet takes at most {MAX_SPLIT_PARTS}",
            set.label(),
            set.count
        )));
    }
    let mut ordered = Vec::with_capacity(set.count as usize);
    for number in 1..=set.count {
        let listed: Vec<&ListingEntry> = set
            .parts
            .iter()
            .filter(|(part, _)| *part == number)
            .map(|(_, entry)| *entry)
            .collect();
        match listed.as_slice() {
            [one] => ordered.push(checked_name(repository, one, level)?),
            [] => {
                return Err(PullError::NoSuchFile(format!(
                    "{repository} lacks {}-{number:05}-of-{:05}.gguf, part {number} of {}",
                    set.prefix,
                    set.count,
                    set.label()
                )));
            }
            _ => {
                return Err(listing_error(
                    repository,
                    &format!("part {number} of {} is listed twice", set.label()),
                ));
            }
        }
    }
    Ok(ordered)
}

/// Refuses a chosen file whose path could change the URL it is put into: at
/// the top level a path is one plain name, in a folder it is the folder's
/// name, a slash and one plain name.
fn checked_name<'listing>(
    repository: &str,
    entry: &'listing ListingEntry,
    level: Level<'_>,
) -> Result<&'listing ListingEntry, PullError> {
    let name = match level {
        Level::Top => Some(entry.path.as_str()),
        Level::Folder(folder) => name_in_folder(&entry.path, folder),
    };
    if !name.is_some_and(is_hub_word) {
        return Err(listing_error(
            repository,
            &format!("the model file {:?} is not a plain file name", entry.path),
        ));
    }
    Ok(entry)
}

fn name_in_folder<'path>(path: &'path str, folder: &str) -> Option<&'path str> {
    path.strip_prefix(folder)?
        .strip_prefix('/')
        .filter(|name| !name.contains('/'))
}

fn nothing_matches(
    repository: &str,
    quantisation: Option<&str>,
    candidates: &Candidates<'_>,
    level: Level<'_>,
) -> PullError {
    let place = match level {
        Level::Top => repository.to_string(),
        Level::Folder(folder) => format!("{repository}'s folder {folder}"),
    };
    let mut found: Vec<String> = candidates
        .wholes
        .iter()
        .filter_map(|entry| quantisation_of(file_name(&entry.path)))
        .chain(candidates.sets.iter().filter_map(SplitSet::quantisation))
        .collect();
    found.sort();
    found.dedup();
    if found.is_empty() {
        return PullError::NoSuchFile(format!("{place} holds no GGUF model file"));
    }
    PullError::NoSuchFile(format!(
        "{place} has no single {} model; name one of: {}",
        quantisation.unwrap_or(DEFAULT_QUANTISATION),
        found
            .iter()
            .map(|quantisation| format!("hf.co/{repository}:{}", quantisation.to_ascii_uppercase()))
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

pub(crate) fn listing_error(repository: &str, reason: &str) -> PullError {
    PullError::Listing {
        repository: repository.to_string(),
        reason: reason.to_string(),
    }
}

fn file_name(path: &str) -> &str {
    path.rsplit_once('/').map_or(path, |(_, name)| name)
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
#[path = "listing_tests.rs"]
mod tests;
