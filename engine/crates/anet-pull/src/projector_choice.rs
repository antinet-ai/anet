//! Which projector of a repository belongs to the chosen model (specs/0178,
//! WPM-14 to WPM-16). Names only choose; the header read while the file
//! arrives decides whether it is a projector this runtime can use.

use crate::listing::ListingEntry;
use crate::published_name::{file_name, folder_of, is_projector};

/// The word of a projector's name that says nothing about its model.
const NAMELESS_WORD: &str = "model";

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ProjectorChoice<Entry> {
    /// The repository holds none.
    NotPublished,
    /// There are projectors, but none in the model's folder or above it.
    OutOfReach(Vec<Entry>),
    /// Several that the names do not tell apart.
    Several(Vec<Entry>),
    One {
        entry: Entry,
        /// Whether its name is that of another model, so that its header has
        /// to show that it fits.
        has_another_name: bool,
    },
}

/// The projector for the model whose first file is `model`.
pub(crate) fn choose_projector<'listing>(
    listing: &'listing [ListingEntry],
    model: &str,
    model_name: &str,
) -> ProjectorChoice<&'listing ListingEntry> {
    let published: Vec<&ListingEntry> = listing
        .iter()
        .filter(|entry| {
            let name = file_name(&entry.path);
            entry.kind == "file" && name.ends_with(".gguf") && is_projector(name)
        })
        .collect();
    if published.is_empty() {
        return ProjectorChoice::NotPublished;
    }
    let model_folder = folder_of(model);
    let nearest = published
        .iter()
        .map(|entry| folder_of(&entry.path))
        .filter(|folder| is_same_or_above(folder, model_folder))
        .max_by_key(|folder| folder.len());
    let Some(nearest) = nearest else {
        return ProjectorChoice::OutOfReach(published);
    };
    let model = NameParts::of(model_name);
    let model_precision = model
        .precision
        .or_else(|| NameParts::of(file_name(model_folder)).precision);
    let near = published
        .into_iter()
        .filter(|entry| folder_of(&entry.path) == nearest)
        .map(|entry| (entry, NameParts::of(projector_stem(entry))));
    choose_near(near.collect(), &model.words, model_precision.as_deref())
}

fn is_same_or_above(folder: &str, model_folder: &str) -> bool {
    folder.is_empty()
        || model_folder
            .strip_prefix(folder)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

fn projector_stem(entry: &ListingEntry) -> &str {
    let name = file_name(&entry.path);
    name.strip_suffix(".gguf").unwrap_or(name)
}

fn choose_near<'listing>(
    near: Vec<(&'listing ListingEntry, NameParts)>,
    model_words: &[String],
    model_precision: Option<&str>,
) -> ProjectorChoice<&'listing ListingEntry> {
    let kinship = |parts: &NameParts| Kinship::of(&parts.words, model_words);
    let Some(closest) = near.iter().map(|(_, parts)| kinship(parts)).max() else {
        return ProjectorChoice::NotPublished;
    };
    let closest_ones: Vec<_> = near
        .into_iter()
        .filter(|(_, parts)| kinship(parts) == closest)
        .collect();
    let is_one_name = closest == Kinship::Nameless
        || closest_ones
            .windows(2)
            .all(|pair| pair[0].1.words == pair[1].1.words);
    let distance = |parts: &NameParts| precision_order(parts.precision.as_deref(), model_precision);
    let first = closest_ones.iter().map(|(_, parts)| distance(parts)).min();
    let left: Vec<&ListingEntry> = closest_ones
        .iter()
        .filter(|(_, parts)| !is_one_name || Some(distance(parts)) == first)
        .map(|(entry, _)| *entry)
        .collect();
    match left.as_slice() {
        [entry] => ProjectorChoice::One {
            entry,
            has_another_name: closest == Kinship::AnotherName,
        },
        _ => ProjectorChoice::Several(left),
    }
}

/// How near a projector's name is to the model's; the later the nearer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Kinship {
    AnotherName,
    Nameless,
    /// The name is this many letters of the model's.
    PartOfTheName(usize),
    SameName,
}

impl Kinship {
    fn of(projector: &[String], model: &[String]) -> Self {
        if projector.is_empty() || projector == [NAMELESS_WORD] {
            return Self::Nameless;
        }
        if projector == model {
            return Self::SameName;
        }
        if model
            .windows(projector.len())
            .any(|words| words == projector)
        {
            return Self::PartOfTheName(projector.iter().map(String::len).sum());
        }
        Self::AnotherName
    }
}

/// Which precision goes first beside a model: its own label, the closest
/// number of bits, F16 before BF16, and more bits before fewer. One that
/// states none goes last.
fn precision_order(projector: Option<&str>, model: Option<&str>) -> (bool, bool, u32, u32, i64) {
    let states_none = projector.is_none();
    let bits = projector.map_or(0, bits_of);
    let sixteen_bit_order = match projector {
        Some("f16" | "fp16") => 0,
        Some("bf16") => 1,
        _ => 2,
    };
    let more_bits_first = -i64::from(bits);
    match model {
        Some(model) => (
            states_none,
            projector != Some(model),
            bits_of(model).abs_diff(bits),
            sixteen_bit_order,
            more_bits_first,
        ),
        None => (states_none, false, 0, sixteen_bit_order, more_bits_first),
    }
}

/// A file's name in words, without `mmproj`, in lower case.
struct NameParts {
    words: Vec<String>,
    precision: Option<String>,
}

impl NameParts {
    fn of(name: &str) -> Self {
        let name = name.to_ascii_lowercase().replace("mmproj", "-");
        let mut words = Vec::new();
        let mut precision = None;
        for chunk in name.split(['-', '.', ' ']) {
            let (before, found) = split_at_precision(chunk);
            words.extend(
                before
                    .split('_')
                    .filter(|word| !word.is_empty())
                    .map(str::to_string),
            );
            if let Some(found) = found {
                if words.last().is_some_and(|word| word == "ud") {
                    words.pop();
                }
                precision = Some(found.to_string());
            }
        }
        Self { words, precision }
    }
}

/// The part of `chunk` that is a precision such as `q4_k_m`, which runs to
/// its end, and what stands before it.
fn split_at_precision(chunk: &str) -> (&str, Option<&str>) {
    let starts = std::iter::once(0).chain(chunk.match_indices('_').map(|(index, _)| index + 1));
    for start in starts {
        if bits_of(&chunk[start..]) > 0 {
            return (&chunk[..start], Some(&chunk[start..]));
        }
    }
    (chunk, None)
}

/// The bits of a precision's label in lower case, 0 for any other text.
fn bits_of(label: &str) -> u32 {
    match label {
        "f16" | "bf16" | "fp16" => return 16,
        "f32" => return 32,
        _ => {}
    }
    let digits = ["int", "iq", "tq", "q"]
        .iter()
        .find_map(|start| label.strip_prefix(start));
    digits
        .and_then(|rest| rest.chars().next())
        .and_then(|digit| digit.to_digit(10))
        .unwrap_or(0)
}

#[cfg(test)]
#[path = "projector_choice_tests.rs"]
mod tests;
