use super::*;

fn is_found(searched: &str, written: &str) -> bool {
    halves_found(searched, written)
        .iter()
        .all(|halves| *halves > 0)
}

#[test]
fn a_word_is_found_in_another_form() {
    for (searched, written) in [
        ("dog", "Dogs"),
        ("dogs", "dog"),
        ("city", "cities"),
        ("taxes", "tax"),
        ("running", "run"),
        ("ev", "Evim"),
        ("su", "suyu"),
        ("kedi", "kedisi"),
        ("kitap", "Kitabı"),
        ("köpek", "köpeği"),
        ("ağaç", "ağacı"),
        ("Haus", "Häuser"),
        ("Buch", "Bücher"),
        ("Vertrag", "Verträge"),
        ("casa", "casas"),
        ("cheval", "chevaux"),
        ("factuur", "facturen"),
    ] {
        assert!(is_found(searched, written), "{searched} in {written}");
        assert_eq!(halves_found(searched, written), [HALVES_IN_A_FORM]);
    }
}

#[test]
fn a_word_is_found_without_the_marks_of_its_letters() {
    for (searched, written) in [
        ("kopek", "köpeği"),
        ("sozlesme", "sözleşmesi"),
        ("Strasse", "Straße"),
        ("bjorn", "Bjørn"),
        ("lodz", "Łódź"),
        ("oeuvre", "œuvre"),
        ("café", "cafe"),
    ] {
        assert!(is_found(searched, written), "{searched} in {written}");
    }
    assert!(!is_found("й", "и"), "a mark of another script is a letter");
}

#[test]
fn words_that_only_look_alike_are_not_found() {
    for (searched, written) in [
        ("car", "carpet"),
        ("cat", "verification"),
        ("oda", "o"),
        ("adam", "ada"),
        ("2024", "20241"),
        ("dog2", "dogs2"),
        ("köln2024", "koln2024"),
        ("art", "party"),
    ] {
        assert!(!is_found(searched, written), "{searched} in {written}");
    }
}

#[test]
fn what_was_found_before_is_still_found() {
    for (searched, written) in [
        ("contract", "contracts"),
        ("sözleşme", "sözleşmesi"),
        ("report", "report2024"),
        ("request2", "request"),
        ("text", "fn readText()"),
        ("догов", "договор"),
    ] {
        assert!(is_found(searched, written), "{searched} in {written}");
    }
}

#[test]
fn chinese_japanese_and_korean_are_found_inside_a_sentence() {
    for (searched, written) in [
        ("租金", "每月租金为三千元，押金是两个月的租金。"),
        ("保証金", "入居時の保証金は二か月分です。"),
        ("월세", "월세는 매달 5일에 냅니다."),
        ("佐々木", "管理人の佐々木さん"),
        ("ｶﾒﾗ", "新しいｶﾒﾗです"),
        ("手机", "我的iPhone手机坏了"),
        ("iphone", "我的iPhone手机坏了"),
        ("猫", "我的猫很小"),
        ("집", "우리 집은 작다"),
    ] {
        assert!(is_found(searched, written), "{searched} in {written}");
    }
    assert!(!is_found("押金", "每月租金为三千元"));
    assert_eq!(halves_found("租金", "每月租金，两个月的租金"), [4]);
    assert_eq!(halves_found("猫", "猫和猫"), [4], "each is counted once");
}

#[test]
fn a_letter_written_as_two_characters_is_the_same_letter() {
    for word in ["köpek", "が", "がき", "한국어", "é"] {
        let apart: String = word.nfd().collect();
        assert_ne!(apart, word);
        for (searched, written) in [(word, &*apart), (&*apart, word), (&*apart, &*apart)] {
            let halves = halves_found(searched, written);
            assert!(!halves.is_empty());
            assert!(halves.iter().all(|halves| *halves == HALVES_IN_A_WORD));
        }
    }
}

#[test]
fn words_are_counted_as_they_are_compared() {
    let count = |text: &str| SearchedWords::of("x", 1).count_in(text, &mut [0]);
    assert_eq!(count("One two, three."), 3);
    assert_eq!(count("readText"), 3);
    assert_eq!(count("每月租金"), 3);
    assert_eq!(count("猫"), 1);
    assert_eq!(count("iPhone手机"), 4);
    assert_eq!(count(" ?! "), 0);
}

#[test]
fn a_search_has_no_more_words_than_it_may() {
    assert_eq!(SearchedWords::of("a b c a B", 16).len(), 3);
    assert_eq!(SearchedWords::of("a b c", 2).len(), 2);
    assert_eq!(SearchedWords::of("每月租金", 2).len(), 2);
    assert!(SearchedWords::of(" ?! ", 16).is_empty());
}

#[test]
fn a_very_long_word_is_found_by_its_start_and_not_remembered() {
    let long = format!("dogs{}", "x".repeat(MOST_CHARACTERS_WITH_FORMS));
    let mut searched = SearchedWords::of("dogs dog", 16);
    let mut halves = [0, 0];
    searched.count_in(&long, &mut halves);
    assert_eq!(halves, [HALVES_IN_A_FORM, 0]);
    assert!(searched.remembered.is_empty());
}

#[test]
fn no_more_words_are_remembered_than_allowed() {
    let mut searched = SearchedWords::of("zone", 16);
    let text: String = (0..MOST_REMEMBERED_WORDS + 10)
        .map(|number| format!("zo{number} "))
        .collect();
    let mut halves = [0];
    searched.count_in(&text, &mut halves);
    assert_eq!(searched.remembered.len(), MOST_REMEMBERED_WORDS);
    searched.count_in("zones", &mut halves);
    assert_eq!(halves, [HALVES_IN_A_FORM]);
}
