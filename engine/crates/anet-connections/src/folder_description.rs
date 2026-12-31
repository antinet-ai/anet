//! What the tools of a connected folder say that the folder holds, so that a model knows what
//! it would look into (specs/0201, WIC-1, WIC-2).

use std::collections::BTreeMap;

const MOST_NAMED_FILES: usize = 12;
const MOST_NAMED_FOLDERS: usize = 12;
const MOST_ENDINGS: usize = 5;
const MOST_NAME_BYTES: usize = 48;
const MOST_ENDING_BYTES: usize = 12;
/// An ending is named where at least one file in this many has it.
const FILES_FOR_ONE_WITH_AN_ENDING: usize = 10;
/// The most bytes of a description that are read from a folder.
pub const MOST_DESCRIPTION_BYTES: usize = 1024;

/// What a folder holds, in the words its tools give a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FolderDescription {
    text: String,
}

/// The names at a folder's top that a description gives, and how many it
/// does not.
struct NamesAtTop {
    files: Vec<String>,
    files_not_named: usize,
    folders: Vec<String>,
    folders_not_named: usize,
}

impl FolderDescription {
    /// Describes a folder from the paths of the files in it that can be read,
    /// each from the folder with `/` between names. `is_whole` says whether
    /// those are all of them. `None` where no file was found before the look
    /// at the folder had to end, so that nothing can be said of it.
    pub fn of<'path>(
        readable_paths: impl IntoIterator<Item = &'path str>,
        is_whole: bool,
    ) -> Option<Self> {
        let mut file_count = 0;
        let mut files_with_ending: BTreeMap<String, usize> = BTreeMap::new();
        let mut top_files: Vec<&str> = Vec::new();
        let mut top_folders: Vec<&str> = Vec::new();
        for path in readable_paths {
            file_count += 1;
            let name = match path.split_once('/') {
                Some((folder, rest)) => {
                    // The paths come in the order of their names, so a folder's files follow
                    // each other; a file an answer is preparing may come after them all.
                    if top_folders.last() != Some(&folder) && !top_folders.contains(&folder) {
                        top_folders.push(folder);
                    }
                    rest.rsplit('/').next().unwrap_or(rest)
                }
                None => {
                    top_files.push(path);
                    path
                }
            };
            if let Some(ending) = ending_of(name) {
                *files_with_ending.entry(ending).or_default() += 1;
            }
        }
        if file_count == 0 && !is_whole {
            return None;
        }
        let mut names = NamesAtTop::of(&top_files, &top_folders);
        let held = files_held(file_count, is_whole, &files_with_ending);
        loop {
            let text = match names.sentence() {
                Some(at_top) => format!("{held} {at_top}"),
                None => held.clone(),
            };
            if text.len() <= MOST_DESCRIPTION_BYTES || !names.name_one_less() {
                return Some(Self { text });
            }
        }
    }

    /// One or two sentences, of at most [`MOST_DESCRIPTION_BYTES`].
    pub fn text(&self) -> &str {
        &self.text
    }
}

impl NamesAtTop {
    fn of(top_files: &[&str], top_folders: &[&str]) -> Self {
        let (files, files_not_named) = named_and_not(top_files, MOST_NAMED_FILES);
        let (folders, folders_not_named) = named_and_not(top_folders, MOST_NAMED_FOLDERS);
        Self {
            files,
            files_not_named,
            folders,
            folders_not_named,
        }
    }

    /// Takes the last name out of the longer list, and says whether there
    /// was one.
    fn name_one_less(&mut self) -> bool {
        let (names, not_named) = if self.files.len() >= self.folders.len() {
            (&mut self.files, &mut self.files_not_named)
        } else {
            (&mut self.folders, &mut self.folders_not_named)
        };
        let was_named = names.pop().is_some();
        *not_named += usize::from(was_named);
        was_named
    }

    fn sentence(&self) -> Option<String> {
        let files = listed("file", &self.files, self.files_not_named);
        let folders = listed("folder", &self.folders, self.folders_not_named);
        match (files, folders) {
            (Some(files), Some(folders)) => Some(format!("At its top are {files} and {folders}.")),
            (Some(one_kind), None) | (None, Some(one_kind)) => {
                let entries = self.files.len()
                    + self.files_not_named
                    + self.folders.len()
                    + self.folders_not_named;
                let verb = if entries == 1 { "is" } else { "are" };
                Some(format!("At its top {verb} {one_kind}."))
            }
            (None, None) => None,
        }
    }
}

/// Whether a name may stand in a prompt: short, and made of nothing a chat
/// template or a reader could take for something else (WIC-2).
pub fn may_be_named(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MOST_NAME_BYTES
        && name.chars().all(|character| {
            character.is_alphanumeric() || matches!(character, ' ' | '.' | '-' | '_')
        })
}

/// The first of `names` that may be named, up to `most`, and how many are
/// left.
fn named_and_not(names: &[&str], most: usize) -> (Vec<String>, usize) {
    let named: Vec<String> = names
        .iter()
        .filter(|name| may_be_named(name))
        .take(most)
        .map(|name| name.to_string())
        .collect();
    let not_named = names.len() - named.len();
    (named, not_named)
}

/// "the files a, b and 3 more", or `None` where there is nothing of the kind.
fn listed(kind: &str, names: &[String], not_named: usize) -> Option<String> {
    let plural = |count: usize| if count == 1 { "" } else { "s" };
    if names.is_empty() {
        return (not_named > 0).then(|| {
            format!(
                "{} {kind}{} not named here",
                with_thousands(not_named),
                plural(not_named)
            )
        });
    }
    let mut parts: Vec<String> = names.to_vec();
    if not_named > 0 {
        parts.push(format!("{} more", with_thousands(not_named)));
    }
    let count = names.len() + not_named;
    Some(format!("the {kind}{} {}", plural(count), joined(&parts)))
}

/// "a", "a and b", "a, b and c".
fn joined(parts: &[String]) -> String {
    match parts {
        [] => String::new(),
        [only] => only.clone(),
        [first @ .., last] => format!("{} and {last}", first.join(", ")),
    }
}

/// The sentence that says how many files can be read and what most are.
fn files_held(
    file_count: usize,
    is_whole: bool,
    files_with_ending: &BTreeMap<String, usize>,
) -> String {
    if file_count == 0 {
        return "It holds no file that can be read.".to_string();
    }
    let count = if !is_whole {
        format!(
            "more than {} files",
            with_thousands(to_two_figures(file_count, Rounding::Down))
        )
    } else if file_count == 1 {
        "1 file".to_string()
    } else {
        let rounded = to_two_figures(file_count, Rounding::Nearest);
        let about = if rounded == file_count { "" } else { "about " };
        format!("{about}{} files", with_thousands(rounded))
    };
    let endings = endings_of_most(file_count, files_with_ending);
    // One file is named at the top, which says more of it than its ending.
    if endings.is_empty() || file_count == 1 {
        return format!("It holds {count} that can be read.");
    }
    format!(
        "It holds {count} that can be read, most of them {} files.",
        joined(&endings)
    )
}

/// The endings that at least a tenth of the files have, the most frequent
/// first, where more than half of the files have one of them.
fn endings_of_most(file_count: usize, files_with_ending: &BTreeMap<String, usize>) -> Vec<String> {
    let mut frequent: Vec<(&String, usize)> = files_with_ending
        .iter()
        .map(|(ending, count)| (ending, *count))
        .filter(|(_, count)| count * FILES_FOR_ONE_WITH_AN_ENDING >= file_count)
        .collect();
    frequent.sort_by(|(left, left_count), (right, right_count)| {
        right_count.cmp(left_count).then_with(|| left.cmp(right))
    });
    frequent.truncate(MOST_ENDINGS);
    let covered: usize = frequent.iter().map(|(_, count)| count).sum();
    if covered * 2 <= file_count {
        return Vec::new();
    }
    frequent
        .into_iter()
        .map(|(ending, _)| format!(".{ending}"))
        .collect()
}

/// What stands after the last `.` of a file's name, in small letters, where
/// it is short and made of letters and digits.
fn ending_of(name: &str) -> Option<String> {
    let (before, ending) = name.rsplit_once('.')?;
    let is_an_ending = !before.is_empty()
        && !ending.is_empty()
        && ending.len() <= MOST_ENDING_BYTES
        && ending.chars().all(char::is_alphanumeric);
    is_an_ending.then(|| ending.to_lowercase())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rounding {
    Nearest,
    Down,
}

/// `count` with every figure after its second one made zero.
fn to_two_figures(count: usize, rounding: Rounding) -> usize {
    let mut step = 1;
    while count / step >= 100 {
        step *= 10;
    }
    let added = match rounding {
        Rounding::Nearest => step / 2,
        Rounding::Down => 0,
    };
    (count + added) / step * step
}

/// "9,100" for 9100.
fn with_thousands(count: usize) -> String {
    let digits = count.to_string();
    let mut written = String::with_capacity(digits.len() + digits.len() / 3);
    for (place, digit) in digits.chars().enumerate() {
        if place > 0 && (digits.len() - place).is_multiple_of(3) {
            written.push(',');
        }
        written.push(digit);
    }
    written
}

#[cfg(test)]
#[path = "folder_description_tests.rs"]
mod tests;
