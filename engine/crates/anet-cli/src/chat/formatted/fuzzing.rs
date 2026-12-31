//! The entry point of the fuzz target for formatted answers (specs/0199,
//! TSC-29), compiled only under `cfg(fuzzing)` (specs/0067, TMF-14).

use super::document::draw_whole;
use super::layout::Page;
use super::row::Look;
use super::test_terminal::TestTerminal;
use super::writer::AnswerWriter;
use crate::screen::{Accent, TerminalSize, printable};
use std::collections::HashMap;
use unicode_width::UnicodeWidthChar;

const INDENT: usize = 4;
/// Taller than any answer the target is given, so that no row leaves the
/// screen and the streamed answer must equal the whole one in every row.
const TERMINAL_ROWS: usize = 1 << 20;

/// Any text as an answer, in any pieces, at any width: the writer ends,
/// what stands on the terminal equals the same answer given whole, nothing
/// that steers a terminal stands there, and every letter of the answer does.
pub fn streamed_answer(answer: &str, piece_sizes: &[u8], columns: u8) {
    let size = TerminalSize {
        columns: usize::from(columns).max(2),
        rows: TERMINAL_ROWS,
    };
    let page = Page {
        columns: size.columns,
        indent: INDENT,
        dim: false,
    };
    let styled = Look {
        styled: true,
        accent: Accent::Orange,
    };
    let mut whole = TestTerminal::new(size.columns, size.rows);
    for row in draw_whole(&printable(answer), &page) {
        let mut bytes = String::new();
        row.write_from(0, styled, &mut bytes);
        bytes.push('\n');
        whole.write(&bytes);
    }

    let on_a_terminal = written_in_pieces(answer, piece_sizes, styled, size);
    let mut streamed = TestTerminal::new(size.columns, size.rows);
    streamed.write(&on_a_terminal);
    assert!(
        streamed.screen() == whole.screen(),
        "the streamed answer differs from the whole one"
    );

    let shown = whole.text();
    assert!(
        shown
            .chars()
            .all(|character| character == '\n' || !character.is_control()),
        "a control character stands on the terminal"
    );
    let plain = Look {
        styled: false,
        accent: Accent::Orange,
    };
    let without_escapes = written_in_pieces(answer, piece_sizes, plain, size);
    assert!(!without_escapes.contains('\x1b'));
    // A character reference such as `&amp;` is drawn as the character it
    // names, so its own letters are rightly gone.
    if !answer.contains('&') {
        // The terminal of this target keeps what takes a column; a mark
        // that takes none, such as a combining accent, is checked in the
        // bytes that were written.
        let with_a_column: String = answer
            .chars()
            .filter(|character| character.width().is_some_and(|width| width > 0))
            .collect();
        assert_holds_every_letter(&with_a_column, &shown);
        assert_holds_every_letter(answer, &on_a_terminal);
        assert_holds_every_letter(answer, &without_escapes);
    }
}

fn written_in_pieces(answer: &str, piece_sizes: &[u8], look: Look, size: TerminalSize) -> String {
    let mut writer = AnswerWriter::new(look, INDENT, false);
    let mut out = Vec::new();
    let mut sizes = piece_sizes.iter().cycle();
    let mut from = 0;
    while from < answer.len() {
        let bytes = 1 + usize::from(*sizes.next().unwrap_or(&0));
        let mut to = (from + bytes).min(answer.len());
        while !answer.is_char_boundary(to) {
            to += 1;
        }
        writer
            .piece(&mut out, &answer[from..to], size)
            .expect("a vector takes every write");
        from = to;
    }
    writer
        .finish(&mut out, size)
        .expect("a vector takes every write");
    String::from_utf8(out).expect("the writer writes text")
}

/// The answer without the digits that may be the number of a list's item:
/// a list is numbered from its start, whatever each item wrote, so those
/// digits need not be shown.
fn without_item_numbers(answer: &str) -> String {
    let characters: Vec<char> = answer.chars().collect();
    let mut kept = String::new();
    let mut index = 0;
    while index < characters.len() {
        let digits = characters[index..]
            .iter()
            .take_while(|character| character.is_ascii_digit())
            .count();
        let ends_as_a_marker = matches!(characters.get(index + digits), Some('.' | ')'));
        if digits > 0 && ends_as_a_marker {
            index += digits;
            continue;
        }
        kept.extend(&characters[index..index + digits.max(1)]);
        index += digits.max(1);
    }
    kept
}

fn assert_holds_every_letter(answer: &str, shown: &str) {
    let mut owed: HashMap<char, i64> = HashMap::new();
    // The answer as it is read: without what steers a terminal.
    for letter in without_item_numbers(&printable(answer))
        .chars()
        .filter(|character| character.is_alphanumeric())
    {
        *owed.entry(letter).or_default() += 1;
    }
    for character in shown.chars() {
        if let Some(count) = owed.get_mut(&character) {
            *count -= 1;
        }
    }
    let missing: Vec<char> = owed
        .into_iter()
        .filter(|(_, count)| *count > 0)
        .map(|(letter, _)| letter)
        .collect();
    assert!(
        missing.is_empty(),
        "letters of the answer are not shown: {missing:?}"
    );
}
