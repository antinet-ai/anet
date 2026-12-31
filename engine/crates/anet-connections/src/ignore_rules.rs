//! The ignore rules of a checkout, which say what a listing of a connected folder passes over
//! (specs/0200, FIL-2 to FIL-4).
//!
//! They order what is searched and protect nothing: a file they name is still read when a call
//! names it. The rule files are opened here, without following a link and within a size, and
//! only their lines are given to the matcher.

use crate::folder_files::read_up_to;
use crate::text_encoding::without_mark;
use cap_fs_ext::MetadataExt;
use cap_std::ambient_authority;
use cap_std::fs::Dir;
use ignore::Match;
use ignore::gitignore::{Gitignore, GitignoreBuilder};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

const RULE_FILE_NAME: &str = ".gitignore";
/// What the top folder of a checkout holds, as a folder or as a file.
const CHECKOUT_MARK: &str = ".git";
const MAX_RULE_FILE_BYTES: u64 = 1024 * 1024;
/// A rule file of the allowed size can still hold more lines than a matcher
/// is built from in a moment.
const MAX_LINES_IN_A_RULE_FILE: usize = 20_000;
/// How far above the connected folder the top of its checkout is looked for.
/// A folder that lies deeper is read as one in no checkout.
const MAX_FOLDERS_ABOVE: usize = 32;
/// The matcher takes paths as they are where its root is this.
const ROOT_THAT_STRIPS_NOTHING: &str = ".";

/// What the rules left out of a listing.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LeftOutByRules {
    pub files: usize,
    /// Folders that were not entered, so the files in them are not counted.
    pub folders: usize,
    /// Rule files whose rules were not applied: a link, a file with a second
    /// name, not UTF-8, too large, unreadable, or with a line that is no rule
    /// (FIL-4).
    pub rule_files_not_applied: usize,
    /// Whether the folders above the connected one could not be looked at,
    /// so that rules there, if any, were not applied.
    pub rules_above_not_read: bool,
}

/// The rules of one rule file.
struct RuleSet {
    matcher: Gitignore,
    /// How many bytes of a path from the top of the checkout name the folder
    /// the rule file lies in. Its rules read the rest of the path.
    folder_path_bytes: usize,
}

enum RuleFile {
    /// No rule file, or one that holds no rule.
    NoRules,
    Rules(Gitignore),
    NotApplied,
}

/// Where a connected folder lies in its checkout.
struct PlaceInCheckout {
    top: PathBuf,
    /// The folders from the top down to the connected one, which is the last.
    /// Empty where the connected folder is the top.
    names_below_top: Vec<String>,
}

/// The folders above could not be looked at.
struct PlaceNotRead;

/// The rules that hold where a walk of a connected folder stands.
#[derive(Default)]
pub(crate) struct IgnoreRules {
    /// Whether the connected folder lies in a checkout. Outside one no rule
    /// file is read, as the checkout's own program reads none there.
    is_in_checkout: bool,
    /// The folders from the top of the checkout down to the connected one,
    /// each followed by `/`. Empty where the connected folder is the top.
    path_above: String,
    /// The outermost first. A later set decides before an earlier one.
    active: Vec<RuleSet>,
    left_out: LeftOutByRules,
}

impl IgnoreRules {
    /// The rules of the rule files above `connected_folder`, up to the top of
    /// its checkout. Those of the folder itself and of the folders within it
    /// are added as a walk enters them.
    pub(crate) fn above(connected_folder: &Path) -> Self {
        let mut rules = Self::default();
        match place_in_checkout(connected_folder) {
            Ok(None) => {}
            Ok(Some(place)) => {
                rules.is_in_checkout = true;
                rules.read_rule_files_above(&place);
            }
            Err(PlaceNotRead) => {
                // The rule files within the folder can still be read, and are.
                rules.is_in_checkout = true;
                rules.left_out.rules_above_not_read = true;
            }
        }
        rules
    }

    /// Reads the rule file of each folder from the top down to the one above
    /// the connected folder. A connected folder that these rules themselves
    /// name, or that lies in a folder they name, was connected on purpose, so
    /// none of the rules above it holds in it.
    fn read_rule_files_above(&mut self, place: &PlaceInCheckout) {
        let mut folder = place.top.clone();
        let mut path_of_folder = String::new();
        let mut is_named_by_the_rules = false;
        for name_below in &place.names_below_top {
            match Dir::open_ambient_dir(&folder, ambient_authority()) {
                Ok(open_folder) => {
                    self.add(rule_file_of(&open_folder), path_of_folder.len());
                }
                Err(_) => self.left_out.rules_above_not_read = true,
            }
            path_of_folder.push_str(name_below);
            is_named_by_the_rules |= self.decision_for(&path_of_folder, true) == Some(true);
            path_of_folder.push('/');
            folder.push(name_below);
        }
        if is_named_by_the_rules {
            self.active.clear();
        }
        self.path_above = path_of_folder;
    }

    /// Reads the rule file of a folder the walk enters, whose path within
    /// the connection is `path_of_folder`: empty, or names that each end in
    /// `/`. Returns whether [`Self::leave`] has rules to take away again.
    pub(crate) fn enter(&mut self, folder: &Dir, path_of_folder: &str) -> bool {
        if !self.is_in_checkout {
            return false;
        }
        let folder_path_bytes = self.path_above.len() + path_of_folder.len();
        self.add(rule_file_of(folder), folder_path_bytes)
    }

    pub(crate) fn leave(&mut self) {
        self.active.pop();
    }

    /// Whether the rules leave out the entry at `path`, its path within the
    /// connection. An entry that is left out is counted here.
    pub(crate) fn is_left_out_and_counted(&mut self, path: &str, is_folder: bool) -> bool {
        let path_from_top = format!("{}{path}", self.path_above);
        let is_left_out = self.decision_for(&path_from_top, is_folder) == Some(true);
        if is_left_out && is_folder {
            self.left_out.folders += 1;
        } else if is_left_out {
            self.left_out.files += 1;
        }
        is_left_out
    }

    pub(crate) fn left_out(&self) -> LeftOutByRules {
        self.left_out
    }

    /// What the active rules say of a path from the top of the checkout:
    /// left out, kept by a rule that takes it back, or nothing.
    fn decision_for(&self, path_from_top: &str, is_folder: bool) -> Option<bool> {
        self.active.iter().rev().find_map(|rule_set| {
            let path_from_rule_file = &path_from_top[rule_set.folder_path_bytes..];
            decision_of(&rule_set.matcher, path_from_rule_file, is_folder)
        })
    }

    fn add(&mut self, rule_file: RuleFile, folder_path_bytes: usize) -> bool {
        match rule_file {
            RuleFile::NoRules => false,
            RuleFile::NotApplied => {
                self.left_out.rule_files_not_applied += 1;
                false
            }
            RuleFile::Rules(matcher) => {
                self.active.push(RuleSet {
                    matcher,
                    folder_path_bytes,
                });
                true
            }
        }
    }
}

fn decision_of(matcher: &Gitignore, path: &str, is_folder: bool) -> Option<bool> {
    match matcher.matched(path, is_folder) {
        Match::Ignore(_) => Some(true),
        Match::Whitelist(_) => Some(false),
        Match::None => None,
    }
}

/// Finds the top of the checkout that holds `connected_folder`: the nearest
/// folder, itself included, that holds the mark of one. `None` where there is
/// none within [`MAX_FOLDERS_ABOVE`].
fn place_in_checkout(connected_folder: &Path) -> Result<Option<PlaceInCheckout>, PlaceNotRead> {
    let connected_folder = connected_folder.canonicalize().map_err(|_| PlaceNotRead)?;
    for candidate in connected_folder.ancestors().take(MAX_FOLDERS_ABOVE + 1) {
        match candidate.join(CHECKOUT_MARK).symlink_metadata() {
            Ok(_) => {
                let names_below_top = names_below(candidate, &connected_folder)?;
                return Ok(Some(PlaceInCheckout {
                    top: candidate.to_path_buf(),
                    names_below_top,
                }));
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(_) => return Err(PlaceNotRead),
        }
    }
    Ok(None)
}

/// The names of the folders from `top` down to `folder`. The rules read
/// paths as text, so a name that is not text cannot be given to them.
fn names_below(top: &Path, folder: &Path) -> Result<Vec<String>, PlaceNotRead> {
    let below_top = folder.strip_prefix(top).map_err(|_| PlaceNotRead)?;
    below_top
        .components()
        .map(|name| {
            name.as_os_str()
                .to_str()
                .map(str::to_string)
                .ok_or(PlaceNotRead)
        })
        .collect()
}

fn rule_file_of(folder: &Dir) -> RuleFile {
    match folder.symlink_metadata(RULE_FILE_NAME) {
        Err(error) if error.kind() == ErrorKind::NotFound => return RuleFile::NoRules,
        Err(_) => return RuleFile::NotApplied,
        // A link is not followed, and a file with a second name could be one
        // that was never meant to be read as rules.
        Ok(found) if !found.is_file() || found.nlink() != 1 => return RuleFile::NotApplied,
        Ok(_) => {}
    }
    match read_up_to(folder, RULE_FILE_NAME, MAX_RULE_FILE_BYTES + 1) {
        Ok(bytes) => rules_of(&bytes),
        Err(_) => RuleFile::NotApplied,
    }
}

/// The rules that the bytes of a rule file give. A line the matcher cannot
/// read leaves the whole file unapplied, since a later rule may take back
/// what an earlier one names.
fn rules_of(bytes: &[u8]) -> RuleFile {
    if bytes.len() as u64 > MAX_RULE_FILE_BYTES {
        return RuleFile::NotApplied;
    }
    let Ok(text) = std::str::from_utf8(bytes) else {
        return RuleFile::NotApplied;
    };
    let mut builder = GitignoreBuilder::new(ROOT_THAT_STRIPS_NOTHING);
    for (line_index, line) in without_mark(text).lines().enumerate() {
        if line_index >= MAX_LINES_IN_A_RULE_FILE || builder.add_line(None, line).is_err() {
            return RuleFile::NotApplied;
        }
    }
    match builder.build() {
        Ok(matcher) if matcher.is_empty() => RuleFile::NoRules,
        Ok(matcher) => RuleFile::Rules(matcher),
        Err(_) => RuleFile::NotApplied,
    }
}

/// What the rules of a rule file with these bytes say of `path`, for the
/// fuzz target. The rule file lies in the folder `folder_above` of a
/// checkout, which is empty or names that each end in `/`, and `path` is a
/// path below that folder. `None` where the rules are not applied or say
/// nothing of it.
#[cfg(fuzzing)]
pub fn decision_of_rules(
    rule_file_bytes: &[u8],
    folder_above: &str,
    path: &str,
    is_folder: bool,
) -> Option<bool> {
    let mut rules = IgnoreRules {
        is_in_checkout: true,
        path_above: folder_above.to_string(),
        ..IgnoreRules::default()
    };
    rules.add(rules_of(rule_file_bytes), folder_above.len());
    rules.decision_for(&format!("{folder_above}{path}"), is_folder)
}

#[cfg(test)]
#[path = "ignore_rules_tests.rs"]
mod tests;
