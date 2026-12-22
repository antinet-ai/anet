//! What a published GGUF file's or folder's name says about it (specs/0154,
//! SPL-13, SPL-14). Names come from outside and only choose among files; the
//! header checks after the download decide what a file is.

/// How a name answers the quantisation a reference asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NameMatch {
    /// The name is the reference's text.
    Whole,
    /// The name ends with the text after a `-` or `.`.
    Ending,
    /// The same with `UD-` before the text, which publishers put on a
    /// second, different file of the quantisation.
    MarkedEnding,
}

/// The order in which matches are looked for; within one group files come
/// before folders.
pub(crate) const MATCH_ORDER: [&[NameMatch]; 2] = [
    &[NameMatch::Whole, NameMatch::Ending],
    &[NameMatch::MarkedEnding],
];

const MARK: &str = "ud";
const DRAFT_WORDS: [&str; 3] = ["dflash", "eagle3", "dspark"];

/// How `name`, without `.gguf` and part numbers, answers `wanted`, which is
/// in lower case.
pub(crate) fn name_match(name: &str, wanted: &str) -> Option<NameMatch> {
    let name = name.to_ascii_lowercase();
    if name == wanted {
        return Some(NameMatch::Whole);
    }
    let before = name.strip_suffix(wanted)?.strip_suffix(['-', '.'])?;
    if ends_with_mark(before) {
        Some(NameMatch::MarkedEnding)
    } else {
        Some(NameMatch::Ending)
    }
}

/// The quantisation a name ends with, as a reference can give it: the text
/// after its last `-` or `.`, with a `UD-` before it kept.
pub(crate) fn quantisation_of(name: &str) -> Option<String> {
    let start = name.rfind(['-', '.']).map_or(0, |index| index + 1);
    let found = name[start..].to_ascii_uppercase();
    if found.is_empty() {
        return None;
    }
    let is_marked = start > 0 && ends_with_mark(&name[..start - 1].to_ascii_lowercase());
    Some(if is_marked {
        format!("UD-{found}")
    } else {
        found
    })
}

fn ends_with_mark(name: &str) -> bool {
    name.strip_suffix(MARK)
        .is_some_and(|before| before.is_empty() || before.ends_with(['-', '.']))
}

pub(crate) fn file_name(path: &str) -> &str {
    path.rsplit_once('/').map_or(path, |(_, name)| name)
}

pub(crate) fn name_in_folder<'path>(path: &'path str, folder: &str) -> Option<&'path str> {
    path.strip_prefix(folder)?
        .strip_prefix('/')
        .filter(|name| !name.contains('/'))
}

pub(crate) fn is_projector(name: &str) -> bool {
    name.to_ascii_lowercase().contains("mmproj")
}

/// Whether a file goes beside a model: a draft or an importance matrix.
/// `mtp-` counts in lower case only, because full models that keep their
/// multi-token-prediction head carry `MTP` in their names.
pub(crate) fn is_companion(name: &str) -> bool {
    name.contains("mtp-") || names_a_draft(name) || name.to_ascii_lowercase().contains("imatrix")
}

/// Whether a file's or repository's name holds a drafter's name.
pub(crate) fn names_a_draft(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    DRAFT_WORDS.iter().any(|word| name.contains(word))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_matches_whole_or_by_its_ending() {
        for (name, wanted, expected) in [
            ("Q4_K_M", "q4_k_m", Some(NameMatch::Whole)),
            ("UD-Q4_K_XL", "ud-q4_k_xl", Some(NameMatch::Whole)),
            ("M-Q4_K_M", "q4_k_m", Some(NameMatch::Ending)),
            ("M.Q4_K_M", "q4_k_m", Some(NameMatch::Ending)),
            ("M-UD-Q4_K_M", "ud-q4_k_m", Some(NameMatch::Ending)),
            ("M-UD-Q4_K_M", "q4_k_m", Some(NameMatch::MarkedEnding)),
            ("UD-Q4_K_M", "q4_k_m", Some(NameMatch::MarkedEnding)),
            ("Cloud-Q4_K_M", "q4_k_m", Some(NameMatch::Ending)),
            ("M-BF16", "f16", None),
            ("M-IQ4_K_M", "q4_k_m", None),
            ("M_Q4_K_M", "q4_k_m", None),
            ("M-Q4_K_M-v2", "q4_k_m", None),
        ] {
            assert_eq!(name_match(name, wanted), expected, "{name} for {wanted}");
        }
    }

    #[test]
    fn a_quantisation_is_named_as_a_reference_can_give_it() {
        for (name, expected) in [
            ("M-q4_k_m", Some("Q4_K_M")),
            ("M-UD-IQ1_M", Some("UD-IQ1_M")),
            ("UD-IQ1_M", Some("UD-IQ1_M")),
            ("Cloud-Q8_0", Some("Q8_0")),
            ("model", Some("MODEL")),
            ("M-", None),
        ] {
            assert_eq!(quantisation_of(name).as_deref(), expected, "{name}");
        }
    }

    #[test]
    fn files_beside_a_model_are_told_from_models() {
        for companion in [
            "mtp-Qwen4-35B-A3B-Q8_0",
            "Step3.7-flash-mtp-Q8_0",
            "dspark-DeepSeek-V4.1-Flash-1214-Q8_0",
            "Laguna-S-2.1-DFlash-BF16",
            "eagle3-gpt-oss-20b-Q8_0",
            "imatrix_unsloth",
        ] {
            assert!(is_companion(companion), "{companion}");
        }
        for model in ["Qwopus3.6-27B-v2-MTP-Q4_K_M", "Qwen4-35B-A3B-Q8_0"] {
            assert!(!is_companion(model), "{model}");
        }
    }
}
