//! What a published GGUF file's or folder's name says about it (specs/0154,
//! SPL-13, SPL-14; specs/0178). Names come from outside and only choose among files; the
//! header checks after the download decide what a file is.

use anet_catalog::is_hub_word;
use anet_gguf::split::split_part_name;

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

/// A model file's name without `.gguf` and the numbers of a set.
pub fn model_name(name: &str) -> &str {
    piece_name(name)
        .map(|piece| piece.model)
        .or_else(|| split_part_name(name).map(|part| part.prefix))
        .or_else(|| name.strip_suffix(".gguf"))
        .unwrap_or(name)
}

/// The folders a listed file lies in, empty at the top level.
pub(crate) fn folder_of(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(folder, _)| folder)
}

/// Whether each word of a path can stand in a URL as it is (specs/0178,
/// WPM-6).
pub(crate) fn is_plain_path(path: &str) -> bool {
    path.split('/').all(is_hub_word)
}

/// What the name of a raw piece says (specs/0178, WPM-8).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct PieceName<'name> {
    /// The model's name without `.gguf`.
    pub(crate) model: &'name str,
    pub(crate) number: u32,
    pub(crate) count: u32,
}

/// Reads `<model>.gguf.part<N>of<M>` and `<model>.gguf.part<N>-of-<M>`;
/// `None` for any other name. The numbers are taken as they stand.
pub(crate) fn piece_name(name: &str) -> Option<PieceName<'_>> {
    const WORD: &str = "part";
    const MOST_DIGITS: usize = 5;
    let number = |digits: &str| -> Option<u32> {
        let is_number = (1..=MOST_DIGITS).contains(&digits.len())
            && digits.bytes().all(|byte| byte.is_ascii_digit());
        is_number.then(|| digits.parse().ok()).flatten()
    };
    let (file, ending) = name.rsplit_once('.')?;
    let model = file.strip_suffix(".gguf").filter(|name| !name.is_empty())?;
    let (word, numbers) = ending.split_at_checked(WORD.len())?;
    if !word.eq_ignore_ascii_case(WORD) {
        return None;
    }
    let (piece, count) = numbers
        .split_once("-of-")
        .or_else(|| numbers.split_once("of"))?;
    Some(PieceName {
        model,
        number: number(piece)?,
        count: number(count)?,
    })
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

    /// WPM-8: both spellings published, in either case and with zeros.
    #[test]
    fn a_raw_piece_is_told_by_its_ending() {
        for (name, expected) in [
            ("M.Q4_K_M.gguf.part1of2", Some(("M.Q4_K_M", 1, 2))),
            ("M.gguf.PART02of07", Some(("M", 2, 7))),
            ("M.gguf.part00001-of-00040", Some(("M", 1, 40))),
            ("M.gguf.part9of2", Some(("M", 9, 2))),
            ("M.gguf.part1", None),
            ("M.gguf.part1of", None),
            ("M.gguf.part+1of2", None),
            ("M.gguf.part1of123456", None),
            ("M.gguf.par", None),
            ("M.gguf.pa\u{e9}t1of2", None),
            ("M.gguf-split-a", None),
            ("M.bin.part1of2", None),
            (".gguf.part1of2", None),
            ("M.gguf", None),
        ] {
            let expected = expected.map(|(model, number, count)| PieceName {
                model,
                number,
                count,
            });
            assert_eq!(piece_name(name), expected, "{name}");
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
