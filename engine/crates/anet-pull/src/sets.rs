//! The model files of a listing: whole files, split sets, whose parts are
//! each a GGUF file (specs/0154, SPL-9), and raw pieces, which are one GGUF
//! file cut at any byte (specs/0178, WPM-8).

use crate::PullError;
use crate::listing::{ListingEntry, listing_error};
use crate::published_name::{file_name, folder_of, is_plain_path, piece_name};
use anet_catalog::MAX_SPLIT_PARTS;
use anet_gguf::split::split_part_name;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum SetKind {
    Split,
    Pieces,
}

/// The files a reference means, in order.
#[derive(Debug)]
pub(crate) struct Chosen<'listing> {
    pub(crate) files: Vec<&'listing ListingEntry>,
    /// Whether they are pieces of one file, to be joined byte by byte.
    pub(crate) are_pieces: bool,
}

/// The files of one model that a listing holds in more than one file.
pub(crate) struct FileSet<'listing> {
    pub(crate) folder: &'listing str,
    /// The model's name without `.gguf` and numbers.
    pub(crate) name: &'listing str,
    kind: SetKind,
    count: u32,
    /// Every listed file with its number from 1, in the listing's order.
    files: Vec<(u32, &'listing ListingEntry)>,
}

#[derive(Default)]
pub(crate) struct Candidates<'listing> {
    pub(crate) wholes: Vec<&'listing ListingEntry>,
    pub(crate) sets: Vec<FileSet<'listing>>,
}

impl Candidates<'_> {
    pub(crate) fn is_empty(&self) -> bool {
        self.wholes.is_empty() && self.sets.is_empty()
    }

    /// The path of each model without `.gguf` and numbers.
    pub(crate) fn model_paths(&self) -> impl Iterator<Item = String> {
        let wholes = self
            .wholes
            .iter()
            .map(|entry| entry.path.trim_end_matches(".gguf").to_string());
        wholes.chain(self.sets.iter().map(FileSet::path))
    }
}

/// The files with those of each set put together.
pub(crate) fn grouped<'listing>(files: Vec<&'listing ListingEntry>) -> Candidates<'listing> {
    type Key<'listing> = (&'listing str, &'listing str, SetKind, u32);
    let mut wholes = Vec::new();
    let mut sets: BTreeMap<Key<'listing>, Vec<(u32, &'listing ListingEntry)>> = BTreeMap::new();
    for entry in files {
        let (folder, name) = (folder_of(&entry.path), file_name(&entry.path));
        let (key, number) = if let Some(piece) = piece_name(name) {
            let key = (folder, piece.model, SetKind::Pieces, piece.count);
            (key, piece.number)
        } else if let Some(part) = split_part_name(name) {
            ((folder, part.prefix, SetKind::Split, part.count), part.part)
        } else {
            wholes.push(entry);
            continue;
        };
        sets.entry(key).or_default().push((number, entry));
    }
    let sets = sets
        .into_iter()
        .map(|((folder, name, kind, count), files)| FileSet {
            folder,
            name,
            kind,
            count,
            files,
        })
        .collect();
    Candidates { wholes, sets }
}

impl<'listing> FileSet<'listing> {
    pub(crate) fn path(&self) -> String {
        match self.folder {
            "" => self.name.to_string(),
            folder => format!("{folder}/{}", self.name),
        }
    }

    pub(crate) fn label(&self) -> String {
        match self.kind {
            SetKind::Split => format!("{}-*-of-{:05}.gguf", self.path(), self.count),
            SetKind::Pieces => format!("{}.gguf.part*of{}", self.path(), self.count),
        }
    }

    fn file_label(&self, number: u32) -> String {
        match self.kind {
            SetKind::Split => {
                format!(
                    "{}-{number:05}-of-{:05}.gguf, part",
                    self.path(),
                    self.count
                )
            }
            SetKind::Pieces => {
                format!("{}.gguf.part{number}of{}, piece", self.path(), self.count)
            }
        }
    }

    /// Every file of the set in order, refused if there are too many, one is
    /// missing or listed twice, or a path could change the URL.
    pub(crate) fn complete(&self, repository: &str) -> Result<Chosen<'listing>, PullError> {
        let fewest = match self.kind {
            SetKind::Split => 1,
            SetKind::Pieces => 2,
        };
        if !(fewest..=MAX_SPLIT_PARTS).contains(&self.count) {
            return Err(PullError::NoSuchFile(format!(
                "{} is in {} parts; anet takes {fewest} to {MAX_SPLIT_PARTS}",
                self.label(),
                self.count
            )));
        }
        let files = (1..=self.count)
            .map(|number| self.numbered(repository, number))
            .collect::<Result<Vec<_>, _>>()?;
        if self.files.len() != files.len() {
            return Err(listing_error(
                repository,
                &format!("{} holds a file with a number outside it", self.label()),
            ));
        }
        Ok(Chosen {
            files,
            are_pieces: self.kind == SetKind::Pieces,
        })
    }

    fn numbered(&self, repository: &str, number: u32) -> Result<&'listing ListingEntry, PullError> {
        let mut listed = self.files.iter().filter(|(found, _)| *found == number);
        match (listed.next(), listed.next()) {
            (Some((_, one)), None) => checked_path(repository, one),
            (None, _) => Err(PullError::NoSuchFile(format!(
                "{repository} lacks {} {number} of {}",
                self.file_label(number),
                self.label()
            ))),
            (Some(_), Some(_)) => Err(listing_error(
                repository,
                &format!("part {number} of {} is listed twice", self.label()),
            )),
        }
    }
}

/// Refuses a chosen file whose path could change the URL it is put into:
/// each of its words is a plain name (WPM-6).
pub(crate) fn checked_path<'listing>(
    repository: &str,
    entry: &'listing ListingEntry,
) -> Result<&'listing ListingEntry, PullError> {
    if is_plain_path(&entry.path) {
        return Ok(entry);
    }
    Err(listing_error(
        repository,
        &format!("the model file {:?} is not a plain file name", entry.path),
    ))
}
