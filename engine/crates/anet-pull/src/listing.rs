//! Which files of a hub listing a reference means (specs/0147, TWI-16;
//! specs/0154, SPL-9; specs/0178): one whole GGUF file, every part of one
//! split set, or every raw piece of one file, at the top level of the
//! repository or in any folder of it. The listing comes from outside, so
//! every name that reaches a URL is checked here (WPM-6).

use crate::PullError;
use crate::published_name::{
    MATCH_ORDER, NameMatch, file_name, folder_of, is_companion, is_plain_path, is_projector,
    name_match, names_a_draft, piece_name,
};
use crate::refusal::{nothing_matches, several_match};
use crate::sets::{Candidates, Chosen, FileSet, checked_path, grouped};
use serde::Deserialize;
use std::collections::BTreeSet;

/// The size taken when a repository holds several and none is named.
pub(crate) const DEFAULT_QUANTISATION: &str = "Q4_K_M";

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

/// The GGUF files of a listing: the models, and the drafts and importance
/// matrices that go beside one (SPL-14). A projector is never the model.
pub(crate) struct Listed<'listing> {
    pub(crate) models: Candidates<'listing>,
    pub(crate) companions: Candidates<'listing>,
    /// The folders that hold a model themselves, or a companion where one
    /// may be taken for the model.
    pub(crate) folders: BTreeSet<&'listing str>,
    /// The folders that hold a model or a companion themselves.
    all_folders: BTreeSet<&'listing str>,
    /// Whether a draft or importance matrix is taken when no model matches.
    takes_companions: bool,
}

impl<'listing> Listed<'listing> {
    fn of(repository: &str, listing: &'listing [ListingEntry]) -> Self {
        let mut models = Vec::new();
        let mut companions = Vec::new();
        for entry in listing {
            let name = file_name(&entry.path);
            let is_model_file = name.ends_with(".gguf") || piece_name(name).is_some();
            if entry.kind != "file" || !is_model_file || is_projector(name) {
                continue;
            }
            if is_companion(name) {
                companions.push(entry);
            } else {
                models.push(entry);
            }
        }
        let takes_companions = models.is_empty() || names_a_draft(repository);
        let model_folders = folders_of(&models);
        let all_folders = &model_folders | &folders_of(&companions);
        Self {
            models: grouped(models),
            companions: grouped(companions),
            folders: if takes_companions {
                all_folders.clone()
            } else {
                model_folders
            },
            all_folders,
            takes_companions,
        }
    }
}

fn folders_of<'listing>(entries: &[&'listing ListingEntry]) -> BTreeSet<&'listing str> {
    entries
        .iter()
        .map(|entry| folder_of(&entry.path))
        .filter(|folder| !folder.is_empty())
        .collect()
}

/// What a person typed after the repository, taken apart.
#[derive(Clone, Copy)]
pub(crate) struct Label<'label> {
    pub(crate) typed: Option<&'label str>,
    /// The folders before the last word, empty for none (WPM-3).
    folder: &'label str,
    pub(crate) word: &'label str,
}

impl<'label> Label<'label> {
    fn of(typed: Option<&'label str>) -> Self {
        let text = typed.unwrap_or(DEFAULT_QUANTISATION);
        let word = file_name(text);
        Self {
            typed,
            folder: folder_of(text),
            word: word.strip_suffix(".gguf").unwrap_or(word),
        }
    }
}

/// Where a look through the listing takes files from.
#[derive(Clone, Copy)]
pub(crate) enum Place<'folder> {
    /// The files directly in one folder, and the folders directly in it.
    /// The empty folder is the repository's top level.
    Folder(&'folder str),
    /// The files in any folder, and the folders inside folders.
    BelowTheTop,
}

impl Place<'_> {
    pub(crate) fn holds_file_of(self, folder: &str) -> bool {
        match self {
            Place::Folder(own) => folder == own,
            Place::BelowTheTop => !folder.is_empty(),
        }
    }

    fn holds_folder(self, folder: &str) -> bool {
        match self {
            Place::Folder(own) => folder_of(folder) == own,
            Place::BelowTheTop => folder.contains('/'),
        }
    }
}

/// The model a reference means: at the top level or in the folder it names,
/// by the order of SPL-13; else anywhere below the top level (WPM-2); else,
/// when no label was given, the repository's only model (WPM-4).
pub(crate) fn choose<'listing>(
    repository: &str,
    listing: &'listing [ListingEntry],
    label: Option<&str>,
) -> Result<Chosen<'listing>, PullError> {
    let listed = Listed::of(repository, listing);
    let label = Label::of(label);
    let search = Search {
        repository,
        listed: &listed,
        wanted: label.word.to_ascii_lowercase(),
    };
    let folder = search.typed_folder(label.folder)?;
    let is_unnamed = label.typed.is_none();
    if let Some(chosen) = search.choose_in(Place::Folder(folder), is_unnamed)? {
        return Ok(chosen);
    }
    if folder.is_empty() {
        let takes_only_model = is_unnamed && count_of_models(&listed.models) == 1;
        if let Some(chosen) = search.choose_in(Place::BelowTheTop, takes_only_model)? {
            return Ok(chosen);
        }
    }
    Err(nothing_matches(repository, label, &listed, folder))
}

/// One look through a listing for the model a reference means.
struct Search<'search, 'listing> {
    repository: &'search str,
    listed: &'search Listed<'listing>,
    /// The name asked for, in lower case.
    wanted: String,
}

impl<'listing> Search<'_, 'listing> {
    /// The listed folder that a label's folders name, whatever the case.
    fn typed_folder(&self, typed: &str) -> Result<&'listing str, PullError> {
        if typed.is_empty() {
            return Ok("");
        }
        let mut found = BTreeSet::new();
        for folder in &self.listed.all_folders {
            let Some(start) = folder.get(..typed.len()) else {
                continue;
            };
            let ends_a_word = matches!(folder.as_bytes().get(typed.len()), None | Some(b'/'));
            if ends_a_word && start.eq_ignore_ascii_case(typed) {
                found.insert(start);
            }
        }
        if let Some(same) = found.get(typed) {
            return Ok(same);
        }
        let mut found = found.into_iter();
        match (found.next(), found.next()) {
            (Some(one), None) => Ok(one),
            (Some(_), Some(_)) => Err(PullError::NoSuchFile(format!(
                "{} has several folders {typed} that differ in capitals only",
                self.repository
            ))),
            (None, _) => Err(PullError::NoSuchFile(format!(
                "{} has no folder {typed} that holds a GGUF model file",
                self.repository
            ))),
        }
    }

    fn choose_in(
        &self,
        place: Place<'_>,
        takes_only_model: bool,
    ) -> Result<Option<Chosen<'listing>>, PullError> {
        let Listed {
            models, companions, ..
        } = self.listed;
        // Whoever gives a companion's whole name means that file.
        if let Some(chosen) = self.files_matching(companions, place, NameMatch::Whole)? {
            return Ok(Some(chosen));
        }
        for matches in MATCH_ORDER {
            for expected in matches {
                if let Some(chosen) = self.files_matching(models, place, *expected)? {
                    return Ok(Some(chosen));
                }
            }
            for expected in matches {
                if let Some(folder) = self.folder_matching(place, *expected)? {
                    return self.choose_in_matching_folder(folder).map(Some);
                }
            }
        }
        if takes_only_model && let Some(chosen) = self.only_model(models, place)? {
            return Ok(Some(chosen));
        }
        if self.listed.takes_companions {
            return self.choose_companion(place, takes_only_model);
        }
        Ok(None)
    }

    /// The model in a folder that matched the reference: the files that
    /// match it themselves, else the folder's only model.
    fn choose_in_matching_folder(
        &self,
        folder: &'listing str,
    ) -> Result<Chosen<'listing>, PullError> {
        let place = Place::Folder(folder);
        for expected in MATCH_ORDER.into_iter().flatten() {
            if let Some(chosen) = self.files_matching(&self.listed.models, place, *expected)? {
                return Ok(chosen);
            }
        }
        let label = Label {
            typed: Some(&self.wanted),
            folder,
            word: &self.wanted,
        };
        if let Some(chosen) = self.only_model(&self.listed.models, place)? {
            return Ok(chosen);
        }
        let companion = if self.listed.takes_companions {
            self.choose_companion(place, true)?
        } else {
            None
        };
        companion.ok_or_else(|| nothing_matches(self.repository, label, self.listed, folder))
    }

    fn choose_companion(
        &self,
        place: Place<'_>,
        takes_only_model: bool,
    ) -> Result<Option<Chosen<'listing>>, PullError> {
        let companions = &self.listed.companions;
        for expected in MATCH_ORDER.into_iter().flatten() {
            if let Some(chosen) = self.files_matching(companions, place, *expected)? {
                return Ok(Some(chosen));
            }
        }
        if takes_only_model {
            return self.only_model(companions, place);
        }
        Ok(None)
    }

    /// The one whole file or set whose name matches as `expected`. A whole
    /// file and a set of one name in one folder are the same model, and the
    /// file is taken; any other two are refused by name.
    fn files_matching(
        &self,
        candidates: &Candidates<'listing>,
        place: Place<'_>,
        expected: NameMatch,
    ) -> Result<Option<Chosen<'listing>>, PullError> {
        let matches = |name: &str| name_match(name, &self.wanted) == Some(expected);
        let wholes: Vec<&ListingEntry> = wholes_in(candidates, place)
            .filter(|entry| matches(whole_name(entry)))
            .collect();
        let sets: Vec<&FileSet> = sets_in(candidates, place)
            .filter(|set| matches(set.name))
            .collect();
        match (wholes.as_slice(), sets.as_slice()) {
            ([], []) => Ok(None),
            ([], [set]) => set.complete(self.repository).map(Some),
            ([whole], sets) if sets.iter().all(|set| is_same_model(whole, set)) => {
                self.whole_file(whole).map(Some)
            }
            (wholes, sets) => Err(several_match(
                self.repository,
                &format!("{} model", self.wanted.to_ascii_uppercase()),
                wholes
                    .iter()
                    .map(|entry| (entry.path.clone(), entry.path.clone()))
                    .chain(sets.iter().map(|set| (set.path(), set.label()))),
            )),
        }
    }

    fn folder_matching(
        &self,
        place: Place<'_>,
        expected: NameMatch,
    ) -> Result<Option<&'listing str>, PullError> {
        let matching: Vec<&'listing str> = self
            .listed
            .folders
            .iter()
            .copied()
            .filter(|folder| {
                place.holds_folder(folder)
                    && name_match(file_name(folder), &self.wanted) == Some(expected)
            })
            .collect();
        match matching.as_slice() {
            [] => Ok(None),
            [one] if is_plain_path(one) => Ok(Some(one)),
            [one] => Err(listing_error(
                self.repository,
                &format!("the folder {one:?} is not a plain folder name"),
            )),
            several => Err(several_match(
                self.repository,
                &format!("{} folder", self.wanted.to_ascii_uppercase()),
                several
                    .iter()
                    .map(|folder| (folder.to_string(), folder.to_string())),
            )),
        }
    }

    /// The only model of a place: its one whole file, else its one set.
    fn only_model(
        &self,
        candidates: &Candidates<'listing>,
        place: Place<'_>,
    ) -> Result<Option<Chosen<'listing>>, PullError> {
        let mut wholes = wholes_in(candidates, place);
        let mut sets = sets_in(candidates, place);
        match (wholes.next(), wholes.next(), sets.next(), sets.next()) {
            (Some(only), None, _, _) => self.whole_file(only).map(Some),
            (None, _, Some(only), None) => only.complete(self.repository).map(Some),
            _ => Ok(None),
        }
    }

    fn whole_file(&self, entry: &'listing ListingEntry) -> Result<Chosen<'listing>, PullError> {
        Ok(Chosen {
            files: vec![checked_path(self.repository, entry)?],
            are_pieces: false,
        })
    }
}

fn wholes_in<'candidates, 'listing>(
    candidates: &'candidates Candidates<'listing>,
    place: Place<'candidates>,
) -> impl Iterator<Item = &'listing ListingEntry> {
    candidates
        .wholes
        .iter()
        .copied()
        .filter(move |entry| place.holds_file_of(folder_of(&entry.path)))
}

fn sets_in<'candidates, 'listing>(
    candidates: &'candidates Candidates<'listing>,
    place: Place<'candidates>,
) -> impl Iterator<Item = &'candidates FileSet<'listing>> {
    candidates
        .sets
        .iter()
        .filter(move |set| place.holds_file_of(set.folder))
}

/// How many models there are, where a whole file and the set it was cut
/// into are one.
fn count_of_models(models: &Candidates<'_>) -> usize {
    let is_apart =
        |set: &&FileSet<'_>| !models.wholes.iter().any(|whole| is_same_model(whole, set));
    models.wholes.len() + models.sets.iter().filter(is_apart).count()
}

fn is_same_model(whole: &ListingEntry, set: &FileSet<'_>) -> bool {
    folder_of(&whole.path) == set.folder && set.name.eq_ignore_ascii_case(whole_name(whole))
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
pub(crate) mod tests;

#[cfg(test)]
#[path = "listing_layout_tests.rs"]
mod layout_tests;
