//! What a refused reference says: the names that can be typed instead
//! (specs/0154, SPL-15; specs/0178, WPM-2, WPM-5). The names are the
//! publisher's text, so one that a reference cannot hold is left out.

use crate::PullError;
use crate::listing::{DEFAULT_QUANTISATION, Label, Listed, Place};
use crate::published_name::{file_name, folder_of, is_plain_path, quantisation_of};
use std::collections::BTreeSet;

/// The most quantisations, and the most folders, a refusal names (SPL-15).
pub(crate) const MAX_NAMED_CHOICES: usize = 20;

/// `found` gives the path of each match and how it is listed.
pub(crate) fn several_match(
    repository: &str,
    kind: &str,
    found: impl Iterator<Item = (String, String)>,
) -> PullError {
    let (paths, labels): (Vec<_>, Vec<_>) = found.unzip();
    let distinct: BTreeSet<&String> = paths.iter().collect();
    let names = if distinct.len() == paths.len() {
        named_choices(repository, paths.into_iter())
    } else {
        // Two sets of one name and different counts have one reference.
        first_choices(labels.into_iter().filter(|label| is_plain_set(label)))
    };
    let mut reason = format!("{repository} has more than one {kind}");
    if !names.is_empty() {
        reason.push_str(&format!(": {names}"));
    }
    PullError::NoSuchFile(reason)
}

fn is_plain_set(label: &str) -> bool {
    is_plain_path(&label.replace('*', ""))
}

/// SPL-15: says what a reference can name instead of a label that nothing
/// in `folder` answers.
pub(crate) fn nothing_matches(
    repository: &str,
    label: Label<'_>,
    listed: &Listed<'_>,
    folder: &str,
) -> PullError {
    let place = match folder {
        "" => repository.to_string(),
        folder => format!("{repository}'s folder {folder}"),
    };
    let quantisations = named_choices(
        repository,
        listed
            .models
            .model_paths()
            .filter(|path| Place::Folder(folder).holds_file_of(folder_of(path)))
            .filter_map(|path| {
                let quantisation = quantisation_of(file_name(&path))?;
                Some(match folder {
                    "" => quantisation,
                    folder => format!("{folder}/{quantisation}"),
                })
            }),
    );
    let folders_in_reach = listed.folders.iter().filter(|found| {
        folder.is_empty()
            || found
                .strip_prefix(folder)
                .is_some_and(|rest| rest.starts_with('/'))
    });
    let folders = named_choices(
        repository,
        folders_in_reach.map(|folder| folder.to_string()),
    );
    let mut reason = if listed.models.is_empty() {
        format!("{place} holds no GGUF model file")
    } else {
        let wanted = label.typed.unwrap_or(DEFAULT_QUANTISATION);
        format!("{place} has no single {wanted} model")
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

fn named_choices(repository: &str, names: impl Iterator<Item = String>) -> String {
    let plain: BTreeSet<String> = names.filter(|name| is_plain_path(name)).collect();
    first_choices(
        plain
            .into_iter()
            .map(|name| format!("hf.co/{repository}:{name}")),
    )
}

fn first_choices(names: impl Iterator<Item = String>) -> String {
    names.take(MAX_NAMED_CHOICES).collect::<Vec<_>>().join(", ")
}
