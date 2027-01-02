use super::*;
use std::time::Duration;

fn no_stop() -> StopSignal {
    StopSignal::after(Duration::from_secs(60))
}

fn best(query: &str, texts: &[(&str, &str)]) -> Vec<(String, usize, usize)> {
    let mut search = PassageSearch::of(query).unwrap();
    for (file, text) in texts {
        search.read(file, text, &no_stop()).unwrap();
    }
    search
        .finish()
        .into_iter()
        .map(|passage| (passage.file, passage.first_line, passage.last_line))
        .collect()
}

#[test]
fn a_rare_word_outweighs_common_ones() {
    let common = "What is the weather like?\n\nThis is the page on what to pack.\n\n".repeat(10);
    let found = best(
        "what is the deposit",
        &[
            ("a.txt", &common),
            (
                "b.txt",
                "Rent is due on the first.\nThe deposit is 900.\n\nPets are fine.",
            ),
        ],
    );
    assert_eq!(found[0], ("b.txt".to_string(), 1, 2));
}

#[test]
fn a_file_name_counts_for_its_passages() {
    let found = best(
        "insurance number",
        &[
            ("car/insurance.txt", "The number is 77-12."),
            ("phone.txt", "The number is 555."),
        ],
    );
    assert_eq!(found[0].0, "car/insurance.txt");
}

#[test]
fn a_query_without_words_finds_nothing_to_look_for() {
    assert!(PassageSearch::of(" ?! ").is_none());
}

#[test]
fn only_the_best_passages_are_kept_while_many_texts_are_read() {
    let mut search = PassageSearch::of("needle hay").unwrap();
    for index in 0..5 * KEPT_PASSAGES {
        search
            .read(&format!("{index}.txt"), "only hay here", &no_stop())
            .unwrap();
        assert!(search.found.len() <= 2 * KEPT_PASSAGES);
    }
    search
        .read("last.txt", "a needle in the hay", &no_stop())
        .unwrap();
    assert_eq!(search.finish()[0].file, "last.txt");
}

#[test]
fn passages_end_at_blank_lines_and_keep_their_line_numbers() {
    let text = "one\ntwo\n\n  \nthree\r\n\r\nfour";
    let places: Vec<(&str, usize, usize)> = passages_of(text)
        .into_iter()
        .map(|place| (&text[place.bytes], place.first_line, place.last_line))
        .collect();
    assert_eq!(
        places,
        [("one\ntwo", 1, 2), ("three", 5, 5), ("four", 7, 7)]
    );
}

#[test]
fn long_paragraphs_and_long_lines_are_split_without_losing_text() {
    let paragraph = "sözcük kelime\n".repeat(300);
    let line = "ş".repeat(5000);
    for text in [paragraph, line] {
        let places = passages_of(&text);
        assert!(places.len() > 1);
        assert!(
            places
                .iter()
                .all(|place| place.bytes.len() <= MAX_PASSAGE_BYTES)
        );
        let joined: String = places
            .iter()
            .map(|place| text[place.bytes.clone()].replace('\n', ""))
            .collect();
        assert_eq!(joined, text.replace('\n', ""));
    }
}

#[test]
fn the_word_itself_comes_before_another_form_of_it() {
    let found = best(
        "dog",
        &[
            ("a.txt", "All dogs sleep at night."),
            ("b.txt", "The dog sleeps at night."),
        ],
    );
    assert_eq!(found[0].0, "b.txt");
    assert_eq!(found.len(), 2);
}

#[test]
fn a_rare_form_is_no_rarer_than_its_word() {
    let common = "The contract is long.\n\n".repeat(20);
    let found = best(
        "contract",
        &[("a.txt", &common), ("b.txt", "Contracting is long.")],
    );
    assert_eq!(found[0].0, "a.txt");
}

#[test]
fn a_stop_ends_the_reading_of_a_large_file() {
    let stop = StopSignal::after(Duration::ZERO);
    let mut search = PassageSearch::of("needle").unwrap();
    assert!(matches!(
        search.read("a.txt", "only hay here", &stop),
        Err(CallError::TimedOut)
    ));
}
