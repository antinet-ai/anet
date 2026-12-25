//! Text as it can be shown to a person who decides on it: nothing in it moves the cursor, turns the
//! reading order or stays unseen (specs/0177, CHG-16).

use std::fmt::Write;
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_security::confusable_detection::skeleton;

/// Characters that take no room, none that can be told from a space, or the
/// room of the letter they are drawn over, though their category is one of
/// letters, marks or symbols.
const UNSEEN: [(u32, u32); 14] = [
    (0x0334, 0x0338),
    (0x034F, 0x034F),
    (0x115F, 0x1160),
    (0x17B4, 0x17B5),
    (0x180B, 0x180F),
    (0x20D0, 0x20F0),
    (0x2800, 0x2800),
    (0x2D7F, 0x2D7F),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFFA0, 0xFFA0),
    (0x16FE4, 0x16FE4),
    (0x1D159, 0x1D159),
    (0xE0100, 0xE01EF),
];
/// The most differing characters that are named one by one.
const MOST_NAMED_CHARACTERS: usize = 12;

/// `text` with every character that is not plainly seen as its code, such as
/// `<U+200B>`.
pub fn visible(text: &str) -> String {
    let mut shown = String::with_capacity(text.len());
    for character in text.chars() {
        if is_seen(character) {
            shown.push(character);
        } else {
            push_code(&mut shown, character);
        }
    }
    shown
}

fn is_seen(character: char) -> bool {
    let code = u32::from(character);
    if UNSEEN
        .iter()
        .any(|&(first, last)| (first..=last).contains(&code))
    {
        return false;
    }
    // Not the standard library's debug form: which marks it escapes differs between compilers.
    character == ' '
        || !matches!(
            get_general_category(character),
            GeneralCategory::Control
                | GeneralCategory::Format
                | GeneralCategory::Surrogate
                | GeneralCategory::PrivateUse
                | GeneralCategory::Unassigned
                | GeneralCategory::LineSeparator
                | GeneralCategory::ParagraphSeparator
                | GeneralCategory::SpaceSeparator
        )
}

fn push_code(shown: &mut String, character: char) {
    // Writing to a string does not fail.
    let _ = write!(shown, "<U+{:04X}>", u32::from(character));
}

/// What tells two lines apart that look the same, or `None` where they look
/// different or are equal.
pub fn hidden_difference(old: &str, new: &str) -> Option<String> {
    if old == new || as_seen(old) != as_seen(new) {
        return None;
    }
    let old: Vec<char> = old.chars().collect();
    let new: Vec<char> = new.chars().collect();
    let start = old.iter().zip(&new).take_while(|(a, b)| a == b).count();
    let end = old[start..]
        .iter()
        .rev()
        .zip(new[start..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    Some(format!(
        "after {start} equal characters, {} became {}",
        named(&old[start..old.len() - end]),
        named(&new[start..new.len() - end])
    ))
}

/// The same for all lines that look the same.
pub(crate) fn as_seen(line: &str) -> String {
    let words: Vec<&str> = line.split_whitespace().collect();
    skeleton(&words.join(" ")).collect()
}

fn named(characters: &[char]) -> String {
    if characters.is_empty() {
        return "nothing".to_string();
    }
    let mut codes = String::new();
    for character in characters.iter().take(MOST_NAMED_CHARACTERS) {
        push_code(&mut codes, *character);
    }
    if characters.len() > MOST_NAMED_CHARACTERS {
        let more = characters.len() - MOST_NAMED_CHARACTERS;
        let _ = write!(codes, " and {more} more");
    }
    codes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_moves_turns_or_hides_is_a_code() {
        for (text, shown) in [
            (
                "plain text, \"quoted\" \\ it\'s",
                "plain text, \"quoted\" \\ it\'s",
            ),
            ("\u{1b}[2J", "<U+001B>[2J"),
            ("a\tb\rc", "a<U+0009>b<U+000D>c"),
            ("\u{202e}txt.exe", "<U+202E>txt.exe"),
            ("no\u{200b}thing", "no<U+200B>thing"),
            ("a\u{a0}b", "a<U+00A0>b"),
            ("a\u{fe0f}\u{3164}", "a<U+FE0F><U+3164>"),
            ("\u{e0041}", "<U+E0041>"),
            ("a\u{336}\u{20dd}", "a<U+0336><U+20DD>"),
            ("a\u{2028}\u{e000}\u{378}", "a<U+2028><U+E000><U+0378>"),
            ("pay\u{16fe4}\u{1d159}", "pay<U+16FE4><U+1D159>"),
        ] {
            assert_eq!(visible(text), shown);
        }
    }

    #[test]
    fn letters_of_other_languages_stay_as_they_are() {
        for text in ["yoğurt, şeker", "молоко", "दूध", "牛乳", "e\u{301}", "חלב"]
        {
            assert_eq!(visible(text), text);
        }
    }

    #[test]
    fn a_difference_nobody_sees_is_spelled_out() {
        let spelled = hidden_difference("pay ada", "pay \u{430}da").unwrap();
        assert_eq!(
            spelled,
            "after 4 equal characters, <U+0061> became <U+0430>"
        );
        let spelled = hidden_difference("two  spaces", "two spaces").unwrap();
        assert!(spelled.ends_with("<U+0020> became nothing"), "{spelled}");
        assert!(hidden_difference("milk ", "milk").is_some());
        assert!(hidden_difference("e\u{301}", "\u{e9}").is_some());
        assert_eq!(hidden_difference("milk", "oat milk"), None);
        assert_eq!(hidden_difference("süt", "sut"), None);
        assert_eq!(hidden_difference("milk", "milk"), None);
    }
}
