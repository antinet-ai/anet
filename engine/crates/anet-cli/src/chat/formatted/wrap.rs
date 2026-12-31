//! A run of styled text wrapped at words to a width (specs/0199, TSC-28).

use super::row::{Cell, width_of};

/// The cell that stands for a break the answer asked for.
pub const HARD_BREAK: char = '\n';

/// `cells` as lines no wider than `limit`, broken only at spaces and at
/// [`HARD_BREAK`]. The spaces at a break and at the edges are dropped; every
/// other character is kept. A word wider than `limit` gets a line of its
/// own and is left whole, so that an address can still be selected in one
/// piece.
pub fn wrap(cells: &[Cell], limit: usize) -> Vec<Vec<Cell>> {
    let limit = limit.max(1);
    let mut lines = Vec::new();
    let mut line: Vec<Cell> = Vec::new();
    let mut held_spaces: Vec<Cell> = Vec::new();
    let mut index = 0;
    while index < cells.len() {
        let cell = cells[index];
        if cell.character == HARD_BREAK {
            lines.push(std::mem::take(&mut line));
            held_spaces.clear();
            index += 1;
            continue;
        }
        if cell.character == ' ' {
            if !line.is_empty() {
                held_spaces.push(cell);
            }
            index += 1;
            continue;
        }
        let word_end = cells[index..]
            .iter()
            .position(|cell| cell.character == ' ' || cell.character == HARD_BREAK)
            .map_or(cells.len(), |length| index + length);
        let word = &cells[index..word_end];
        let needed = width_of(&line) + width_of(&held_spaces) + width_of(word);
        if !line.is_empty() && needed > limit {
            lines.push(std::mem::take(&mut line));
            held_spaces.clear();
        }
        line.append(&mut held_spaces);
        line.extend_from_slice(word);
        index = word_end;
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}

/// Plain text wrapped in the same way, for a line of the screen that holds
/// a sentence of the service.
pub fn wrap_plain(text: &str, limit: usize) -> Vec<String> {
    let cells: Vec<Cell> = text
        .chars()
        .map(|character| Cell {
            character: if character.is_whitespace() {
                ' '
            } else {
                character
            },
            style: super::row::Style::PLAIN,
        })
        .collect();
    wrap(&cells, limit)
        .iter()
        .map(|line| line.iter().map(|cell| cell.character).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::row::{Style, cells_of};
    use super::*;

    fn wrapped(text: &str, limit: usize) -> Vec<String> {
        wrap(&cells_of(text, Style::PLAIN), limit)
            .iter()
            .map(|line| line.iter().map(|cell| cell.character).collect())
            .collect()
    }

    #[test]
    fn lines_break_at_spaces_and_never_pass_the_limit() {
        assert_eq!(
            wrapped("one two three four", 9),
            ["one two", "three", "four"]
        );
        assert_eq!(wrapped("exactly ten", 11), ["exactly ten"]);
        assert_eq!(wrapped("  edges  ", 10), ["edges"]);
        assert_eq!(wrapped("", 10), Vec::<String>::new());
    }

    #[test]
    fn a_break_that_was_asked_for_is_kept_and_a_long_word_stays_whole() {
        assert_eq!(wrapped("a\nb c", 10), ["a", "b c"]);
        assert_eq!(wrapped("a\n\nb", 10), ["a", "", "b"]);
        assert_eq!(
            wrapped("see http://example.test/a/long/path now", 10),
            ["see", "http://example.test/a/long/path", "now"]
        );
    }

    #[test]
    fn spaces_inside_a_line_are_kept_as_written() {
        assert_eq!(wrapped("a  b", 10), ["a  b"]);
        assert_eq!(wrapped("日本 語", 5), ["日本", "語"]);
    }
}
