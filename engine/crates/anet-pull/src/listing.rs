//! Which files of a hub listing a reference means (specs/0147, TWI-16;
//! specs/0154, SPL-9): one whole GGUF file, or every part of one split set
//! (`<prefix>-NNNNN-of-MMMMM.gguf`), at the top level of the repository or
//! in a folder named after the quantisation. The listing comes from outside,
//! so every name that reaches a URL is checked here (SPL-11).

use crate::PullError;
use crate::published_name::{
    MATCH_ORDER, NameMatch, file_name, is_companion, is_projector, name_in_folder, name_match,
    names_a_draft, quantisation_of,
};
use crate::reference::is_hub_word;
use anet_gguf::split::split_part_name;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

/// The size taken when a repository holds several and none is named.
const DEFAULT_QUANTISATION: &str = "Q4_K_M";
/// The most parts a split model may have (SPL-8).
pub(crate) const MAX_SPLIT_PARTS: u32 = 64;
/// The most quantisations, and the most folders, a refusal names (SPL-15).
const MAX_NAMED_CHOICES: usize = 20;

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

impl Candidates<'_> {
    fn is_empty(&self) -> bool {
        self.wholes.is_empty() && self.sets.is_empty()
    }
}

/// The GGUF files of a listing: the models, and the drafts and importance
/// matrices that go beside one (SPL-14).
struct Listed<'listing> {
    models: Candidates<'listing>,
    companions: Candidates<'listing>,
}

/// The model a reference means at the top level: a file, split set or folder
/// by its name (SPL-13), else, when no quantisation was named, the
/// repository's only model.
pub(crate) fn choose_top_level<'listing>(
    repository: &str,
    listing: &'listing [ListingEntry],
    quantisation: Option<&str>,
) -> Result<Choice<'listing>, PullError> {
    let listed = listed_files(repository, listing, Level::Top)?;
    let folders: Vec<&str> = listing
        .iter()
        .filter(|entry| entry.kind == "directory")
        .map(|entry| entry.path.as_str())
        .collect();
    let companions_alone = listed.models.is_empty() && folders.is_empty();
    let search = Search {
        repository,
        wanted: wanted(quantisation),
        level: Level::Top,
        takes_only_model: quantisation.is_none(),
        takes_companions: companions_alone || names_a_draft(repository),
    };
    search
        .choose(&listed, &folders)?
        .ok_or_else(|| nothing_matches(repository, quantisation, &listed, &folders, Level::Top))
}

/// The model in a folder that matched the reference: the files that match it
/// themselves, else the folder's only model.
pub(crate) fn choose_in_folder<'listing>(
    repository: &str,
    folder: &str,
    listing: &'listing [ListingEntry],
    quantisation: Option<&str>,
) -> Result<Vec<&'listing ListingEntry>, PullError> {
    if !is_hub_word(folder) {
        return Err(not_a_plain_folder(repository, folder));
    }
    let level = Level::Folder(folder);
    let listed = listed_files(repository, listing, level)?;
    let search = Search {
        repository,
        wanted: wanted(quantisation),
        level,
        takes_only_model: true,
        takes_companions: names_a_draft(repository),
    };
    match search.choose(&listed, &[])? {
        Some(Choice::Files(chosen)) => Ok(chosen),
        Some(Choice::Folder(_)) | None => Err(nothing_matches(
            repository,
            quantisation,
            &listed,
            &[],
            level,
        )),
    }
}

fn wanted(quantisation: Option<&str>) -> String {
    quantisation
        .unwrap_or(DEFAULT_QUANTISATION)
        .to_ascii_lowercase()
}

/// The GGUF files of a listing, whole and split. Projector files are left
/// out: a projector is never the model. In a folder's listing every GGUF
/// file must lie directly in that folder, or the listing is not the folder's.
fn listed_files<'listing>(
    repository: &str,
    listing: &'listing [ListingEntry],
    level: Level<'_>,
) -> Result<Listed<'listing>, PullError> {
    let mut models = Vec::new();
    let mut companions = Vec::new();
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
        if is_projector(name) {
            continue;
        }
        if is_companion(name) {
            companions.push(entry);
        } else {
            models.push(entry);
        }
    }
    Ok(Listed {
        models: grouped(models),
        companions: grouped(companions),
    })
}

/// The files with the parts of each split set put together.
fn grouped(files: Vec<&ListingEntry>) -> Candidates<'_> {
    let mut wholes = Vec::new();
    let mut sets: BTreeMap<(&str, u32), Vec<(u32, &ListingEntry)>> = BTreeMap::new();
    for entry in files {
        match split_part_name(file_name(&entry.path)) {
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
    Candidates { wholes, sets }
}

/// One look through a listing for the model a reference means.
struct Search<'search> {
    repository: &'search str,
    /// The quantisation asked for, in lower case.
    wanted: String,
    level: Level<'search>,
    /// Whether a listing's only model is taken when no name matches.
    takes_only_model: bool,
    /// Whether a draft or importance matrix is taken when no model matches.
    takes_companions: bool,
}

impl Search<'_> {
    fn choose<'listing>(
        &self,
        listed: &Listed<'listing>,
        folders: &[&'listing str],
    ) -> Result<Option<Choice<'listing>>, PullError> {
        // Whoever gives a companion's whole name means that file.
        if let Some(chosen) = self.files_matching(&listed.companions, NameMatch::Whole)? {
            return Ok(Some(Choice::Files(chosen)));
        }
        if let Some(choice) = self.choose_among(&listed.models, folders)? {
            return Ok(Some(choice));
        }
        if self.takes_companions {
            return self.choose_among(&listed.companions, &[]);
        }
        Ok(None)
    }

    fn choose_among<'listing>(
        &self,
        candidates: &Candidates<'listing>,
        folders: &[&'listing str],
    ) -> Result<Option<Choice<'listing>>, PullError> {
        for matches in MATCH_ORDER {
            for expected in matches {
                if let Some(chosen) = self.files_matching(candidates, *expected)? {
                    return Ok(Some(Choice::Files(chosen)));
                }
            }
            for expected in matches {
                if let Some(folder) = self.folder_matching(folders, *expected)? {
                    return Ok(Some(Choice::Folder(folder)));
                }
            }
        }
        if self.takes_only_model {
            return Ok(self.only_model(candidates)?.map(Choice::Files));
        }
        Ok(None)
    }

    /// The one whole file or split set whose name matches as `expected`. A
    /// whole file and a set of one name are the same model, and the file is
    /// taken; any other two are refused by name.
    fn files_matching<'listing>(
        &self,
        candidates: &Candidates<'listing>,
        expected: NameMatch,
    ) -> Result<Option<Vec<&'listing ListingEntry>>, PullError> {
        let matches = |name: &str| name_match(name, &self.wanted) == Some(expected);
        let wholes: Vec<&ListingEntry> = candidates
            .wholes
            .iter()
            .copied()
            .filter(|entry| matches(whole_name(entry)))
            .collect();
        let sets: Vec<&SplitSet> = candidates
            .sets
            .iter()
            .filter(|set| matches(set.prefix))
            .collect();
        match (wholes.as_slice(), sets.as_slice()) {
            ([], []) => Ok(None),
            ([], [set]) => every_part(self.repository, set, self.level).map(Some),
            ([whole], sets)
                if sets
                    .iter()
                    .all(|set| set.prefix.eq_ignore_ascii_case(whole_name(whole))) =>
            {
                Ok(Some(vec![checked_name(
                    self.repository,
                    whole,
                    self.level,
                )?]))
            }
            (wholes, sets) => Err(PullError::NoSuchFile(format!(
                "{} has more than one {} model: {}",
                self.repository,
                self.wanted.to_ascii_uppercase(),
                wholes
                    .iter()
                    .map(|entry| entry.path.clone())
                    .chain(sets.iter().map(|set| set.label()))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))),
        }
    }

    fn folder_matching<'listing>(
        &self,
        folders: &[&'listing str],
        expected: NameMatch,
    ) -> Result<Option<&'listing str>, PullError> {
        let matching: Vec<&str> = folders
            .iter()
            .copied()
            .filter(|folder| name_match(folder, &self.wanted) == Some(expected))
            .collect();
        match matching.as_slice() {
            [] => Ok(None),
            [one] if is_hub_word(one) => Ok(Some(one)),
            [one] => Err(not_a_plain_folder(self.repository, one)),
            several => Err(PullError::NoSuchFile(format!(
                "{} has more than one {} folder: {}",
                self.repository,
                self.wanted.to_ascii_uppercase(),
                several.join(", ")
            ))),
        }
    }

    /// The only model of a listing: its one whole file, else its one split set.
    fn only_model<'listing>(
        &self,
        candidates: &Candidates<'listing>,
    ) -> Result<Option<Vec<&'listing ListingEntry>>, PullError> {
        match (candidates.wholes.as_slice(), candidates.sets.as_slice()) {
            ([only], _) => Ok(Some(vec![checked_name(self.repository, only, self.level)?])),
            ([], [only]) => every_part(self.repository, only, self.level).map(Some),
            _ => Ok(None),
        }
    }
}

fn not_a_plain_folder(repository: &str, folder: &str) -> PullError {
    listing_error(
        repository,
        &format!("the folder {folder:?} is not a plain folder name"),
    )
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

/// SPL-15: says what a reference can name instead.
fn nothing_matches(
    repository: &str,
    quantisation: Option<&str>,
    listed: &Listed<'_>,
    folders: &[&str],
    level: Level<'_>,
) -> PullError {
    let place = match level {
        Level::Top => repository.to_string(),
        Level::Folder(folder) => format!("{repository}'s folder {folder}"),
    };
    let models = &listed.models;
    let quantisations = named_choices(
        repository,
        models
            .wholes
            .iter()
            .map(|entry| whole_name(entry))
            .chain(models.sets.iter().map(|set| set.prefix))
            .filter_map(quantisation_of),
    );
    let folders = named_choices(repository, folders.iter().map(|folder| folder.to_string()));
    let mut reason = if models.is_empty() && folders.is_empty() {
        format!("{place} holds no GGUF model file")
    } else {
        format!(
            "{place} has no single {} model",
            quantisation.unwrap_or(DEFAULT_QUANTISATION)
        )
    };
    if !quantisations.is_empty() {
        reason.push_str(&format!("; name one of: {quantisations}"));
    }
    if !folders.is_empty() {
        reason.push_str(&format!("; a model in a folder is named by it: {folders}"));
    }
    if !listed.companions.is_empty() {
        reason.push_str("; its draft and importance-matrix files are pulled by their whole name");
    }
    PullError::NoSuchFile(reason)
}

/// The first names as references to give, without those a reference cannot
/// hold, since the names are the publisher's text.
fn named_choices(repository: &str, names: impl Iterator<Item = String>) -> String {
    names
        .filter(|name| is_hub_word(name))
        .collect::<BTreeSet<_>>()
        .iter()
        .take(MAX_NAMED_CHOICES)
        .map(|name| format!("hf.co/{repository}:{name}"))
        .collect::<Vec<_>>()
        .join(", ")
}

pub(crate) fn listing_error(repository: &str, reason: &str) -> PullError {
    PullError::Listing {
        repository: repository.to_string(),
        reason: reason.to_string(),
    }
}

/// A whole file's name without `.gguf`.
fn whole_name(entry: &ListingEntry) -> &str {
    let name = file_name(&entry.path);
    name.strip_suffix(".gguf").unwrap_or(name)
}

#[cfg(test)]
#[path = "listing_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "listing_layout_tests.rs"]
mod layout_tests;
