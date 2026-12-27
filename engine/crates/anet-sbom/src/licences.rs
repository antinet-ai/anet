//! `LICENSES.txt` of a release (specs/0181, OPR-2 and OPR-3): the
//! repository's licence, every registry crate, their licence texts once
//! each, and the notices of the Rust standard library.

use super::graph::RegistryCrate;
use super::licence_expression::is_met_by_apache_2;
use super::licence_texts::{UnreadableText, carried_texts, kept_text};
use super::rust_notices::{NoticesError, plain_text};
use std::collections::BTreeMap;

const SEPARATOR: &str =
    "================================================================================";

#[derive(Debug, thiserror::Error)]
pub enum LicencesError {
    #[error(transparent)]
    Text(#[from] UnreadableText),
    #[error("These crates carry no licence text this release could give: {}", .0.join("; "))]
    TextMissing(Vec<String>),
    #[error("The toolchain's notices do not read: {0}")]
    Notices(#[from] NoticesError),
}

/// The words of a text, by which two copies that differ only in their
/// spaces and lines count as one.
type Words = Vec<u8>;

struct LicenceText {
    text: Vec<u8>,
    crates: Vec<String>,
}

/// The whole file. The same inputs give the same bytes: crates stand by
/// name and version, and texts in the order of the first crate that has
/// them.
pub fn document(
    repository_licence: &[u8],
    crates: Vec<RegistryCrate>,
    notices_page: &str,
) -> Result<Vec<u8>, LicencesError> {
    let crates: BTreeMap<(String, String), RegistryCrate> = crates
        .into_iter()
        .map(|package| ((package.name.clone(), package.version.clone()), package))
        .collect();
    let standard_library = plain_text(notices_page)?;

    let mut list = String::new();
    let mut texts: Vec<LicenceText> = Vec::new();
    let mut places: BTreeMap<Words, usize> = BTreeMap::new();
    let mut missing = Vec::new();
    for package in crates.values() {
        let label = format!("{} {}", package.name, package.version);
        let expression = match (&package.licence, &package.licence_file) {
            (Some(expression), _) => expression.as_str(),
            (None, Some(_)) => "in its own licence file",
            (None, None) => {
                missing.push(format!("{label} states no licence"));
                continue;
            }
        };
        list.push_str(&format!(
            "{label}\n    Licence: {expression}\n    Page and source: https://crates.io/crates/{}/{}\n",
            package.name, package.version
        ));
        let mut carried = carried_texts(package)?;
        if carried.is_empty() {
            if is_met_by_apache_2(expression) {
                list.push_str("    Text: Apache-2.0, at the beginning of this file\n");
                continue;
            }
            match kept_text(package) {
                Some(text) => carried.push(text.to_vec()),
                None => {
                    missing.push(format!("{label} ({expression}) holds no text"));
                    continue;
                }
            }
        }
        for text in carried {
            let place = *places.entry(words_of(&text)).or_insert_with(|| {
                texts.push(LicenceText {
                    text,
                    crates: Vec::new(),
                });
                texts.len() - 1
            });
            if texts[place].crates.last() != Some(&label) {
                texts[place].crates.push(label.clone());
            }
        }
    }
    if !missing.is_empty() {
        return Err(LicencesError::TextMissing(missing));
    }

    let mut document = repository_licence.to_vec();
    push_heading(
        &mut document,
        &format!(
            "Libraries compiled into this release: {}\n\nTheir licence texts follow this list.",
            crates.len()
        ),
    );
    document.extend_from_slice(list.as_bytes());
    for licence in &texts {
        push_heading(
            &mut document,
            &format!("Licence text of: {}", licence.crates.join(", ")),
        );
        document.extend_from_slice(&licence.text);
    }
    push_heading(&mut document, "The Rust standard library");
    document.extend_from_slice(standard_library.as_bytes());
    Ok(document)
}

fn words_of(text: &[u8]) -> Words {
    text.split(u8::is_ascii_whitespace)
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join(&b' ')
}

fn push_heading(document: &mut Vec<u8>, heading: &str) {
    if !document.ends_with(b"\n") {
        document.push(b'\n');
    }
    document.extend_from_slice(format!("\n{SEPARATOR}\n{heading}\n{SEPARATOR}\n\n").as_bytes());
}

#[cfg(test)]
#[path = "licences_tests.rs"]
mod tests;
