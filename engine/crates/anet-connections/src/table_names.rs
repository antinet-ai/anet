//! Names of columns that a statement can use without quotes (specs/0186, TQA-6). A name such as
//! `order` is a word of the language, and every statement a model wrote with it failed.

use std::collections::{HashMap, HashSet};

pub(crate) const MOST_NAME_CHARACTERS: usize = 40;
const NAME_WITHOUT_LETTERS: &str = "column";

/// The database's own words, as its manual lists them.
const RESERVED_WORDS: &str = "abort action add after all alter always analyze and as asc attach \
    autoincrement before begin between by cascade case cast check collate column commit conflict \
    constraint create cross current current_date current_time current_timestamp database default \
    deferrable deferred delete desc detach distinct do drop each else end escape except exclude \
    exclusive exists explain fail filter first following for foreign from full generated glob \
    group groups having if ignore immediate in index indexed initially inner insert instead \
    intersect into is isnull join key last left like limit match materialized natural no not \
    nothing notnull null nulls of offset on or order others outer over partition plan pragma \
    preceding primary query raise range recursive references regexp reindex release rename \
    replace restrict returning right rollback row rows savepoint select set table temp temporary \
    then ties to transaction trigger unbounded union unique update using vacuum values view \
    virtual when where window with without";

/// Letters with marks and the ones nearest to them, so that `Geräusch` does
/// not become `ger_usch`.
const NEAREST_LETTERS: [(&str, &str); 25] = [
    ("àáâãåāă", "a"),
    ("ä", "ae"),
    ("æ", "ae"),
    ("çćč", "c"),
    ("ďđ", "d"),
    ("èéêëēęě", "e"),
    ("ğ", "g"),
    ("ìíîïīı", "i"),
    // What is left of a capital `İ` beside its `i`.
    ("\u{307}", ""),
    ("ł", "l"),
    ("ñńň", "n"),
    ("òóôõōő", "o"),
    ("ö", "oe"),
    ("ø", "o"),
    ("œ", "oe"),
    ("řŕ", "r"),
    ("śšş", "s"),
    ("ß", "ss"),
    ("ťţț", "t"),
    ("ùúûūůű", "u"),
    ("ü", "ue"),
    ("ýÿ", "y"),
    ("źżž", "z"),
    ("ș", "s"),
    ("þ", "th"),
];

/// A name for each header, in its order, no two of them the same.
pub(crate) fn column_names(header: &[String]) -> Vec<String> {
    let mut taken = HashSet::new();
    // Trying each name from the start again would take the square of the time
    // for a header whose names are all the same.
    let mut next_numbers: HashMap<String, usize> = HashMap::new();
    header
        .iter()
        .map(|written| {
            let name = usable_name(written);
            let mut unique = name.clone();
            let number = next_numbers.entry(name.clone()).or_insert(2);
            while !taken.insert(unique.clone()) {
                let ending = format!("_{number}");
                unique = format!(
                    "{}{ending}",
                    cut(&name, MOST_NAME_CHARACTERS - ending.len())
                );
                *number += 1;
            }
            unique
        })
        .collect()
}

/// Whether every letter and digit of a heading is in the name made of it, so
/// that the heading need not stand beside the name.
pub(crate) fn name_tells_all_of(written: &str) -> bool {
    let lower_case = written.to_lowercase();
    let mut letters = lower_case
        .chars()
        .filter(|character| character.is_alphanumeric())
        .peekable();
    letters.peek().is_some()
        && letters.all(|letter| letter.is_ascii() || nearest_letters(letter).is_some())
        && name_in_plain_letters(written).len() <= MOST_NAME_CHARACTERS
}

fn nearest_letters(character: char) -> Option<&'static str> {
    NEAREST_LETTERS
        .iter()
        .find(|(letters, _)| letters.contains(character))
        .map(|(_, nearest)| *nearest)
}

fn name_in_plain_letters(written: &str) -> String {
    let mut name = String::new();
    for character in written.to_lowercase().chars() {
        if character.is_ascii_alphanumeric() {
            name.push(character);
        } else if let Some(nearest) = nearest_letters(character) {
            name.push_str(nearest);
        } else if !name.ends_with('_') {
            name.push('_');
        }
    }
    name.trim_matches('_').to_string()
}

fn usable_name(written: &str) -> String {
    let name = name_in_plain_letters(written);
    let name = cut(&name, MOST_NAME_CHARACTERS);
    if name.is_empty() {
        return NAME_WITHOUT_LETTERS.to_string();
    }
    let is_unusable = name.starts_with(|character: char| character.is_ascii_digit())
        || RESERVED_WORDS.split_whitespace().any(|word| word == name);
    if !is_unusable {
        return name.to_string();
    }
    let ending = format!("_{NAME_WITHOUT_LETTERS}");
    let start = cut(name, MOST_NAME_CHARACTERS - ending.len());
    if start.starts_with(|character: char| character.is_ascii_digit()) {
        return format!("{NAME_WITHOUT_LETTERS}_{start}");
    }
    format!("{start}{ending}")
}

fn cut(name: &str, most: usize) -> &str {
    name[..name.floor_char_boundary(most)].trim_end_matches('_')
}

#[cfg(test)]
mod tests {
    use super::{MOST_NAME_CHARACTERS, column_names, name_tells_all_of};

    fn names(header: &[&str]) -> Vec<String> {
        column_names(&header.iter().map(ToString::to_string).collect::<Vec<_>>())
    }

    #[test]
    fn a_heading_is_needed_beside_a_name_that_lost_some_of_it() {
        for written in [
            "Part no.",
            "Order",
            "Use (kWh)",
            "2026 total",
            "Größe",
            "SİPARİŞ",
        ] {
            assert!(name_tells_all_of(written), "{written}");
        }
        for written in ["数量", "Цена EUR", "%", "", &"long heading ".repeat(5)] {
            assert!(!name_tells_all_of(written), "{written}");
        }
    }

    #[test]
    fn a_name_needs_no_quotes_and_is_no_word_of_the_language() {
        assert_eq!(
            names(&[
                "Part no.",
                "Order",
                "Use (kWh)",
                "2026 total",
                "Sipariş",
                "Größe",
                "数量",
                "%"
            ]),
            [
                "part_no",
                "order_column",
                "use_kwh",
                "column_2026_total",
                "siparis",
                "groesse",
                "column",
                "column_2"
            ]
        );
    }

    #[test]
    fn names_that_differ_only_in_case_or_signs_stay_apart() {
        assert_eq!(
            names(&["Name", "name", "Qty (kg)", "Qty kg", "qty_kg_2"]),
            ["name", "name_2", "qty_kg", "qty_kg_2", "qty_kg_2_2"]
        );
    }

    #[test]
    fn a_long_name_is_cut_and_stays_unique() {
        let long = "a".repeat(300);
        let found = names(&[&long, &format!("{long}b")]);
        assert!(
            found.iter().all(|name| name.len() <= MOST_NAME_CHARACTERS),
            "{found:?}"
        );
        assert_ne!(found[0], found[1]);
    }

    /// Tried from the start for each column, these take minutes.
    #[test]
    fn many_columns_of_one_name_are_told_apart_at_once() {
        let start = std::time::Instant::now();
        let found = names(&vec!["量"; 100_000]);
        assert!(start.elapsed() < std::time::Duration::from_secs(10));
        assert_eq!(found[99_999], "column_100000");
    }
}
