//! The marks an arriving answer has opened and not closed yet (specs/0199,
//! TSC-28): while text still arrives they are closed for the moment, so
//! that `**Answering` is drawn bold and not with its stars. The finished
//! answer is never changed here; a mark that never closes is then shown as
//! it was sent (TSC-29).

/// The characters that open and close emphasis and code.
fn is_mark(character: char) -> bool {
    matches!(character, '*' | '_' | '`')
}

fn is_punctuation(character: char) -> bool {
    !character.is_alphanumeric() && !character.is_whitespace()
}

/// The text of one paragraph, heading or list item that is still being
/// written, as it is read for the moment: without the marks at its very end,
/// which may be the start of a mark or its close, and with every mark that
/// is open closed.
pub fn closed_for_the_moment(text: &str) -> String {
    let without_last_marks = text.trim_end().trim_end_matches(is_mark).trim_end();
    let mut closed = without_last_marks.to_string();
    closed.push_str(&closing_marks(without_last_marks));
    closed
}

/// One run of `*` or `_` that opened and has found no close.
struct Opened {
    mark: char,
    count: usize,
}

/// What closes everything `text` leaves open, innermost first.
fn closing_marks(text: &str) -> String {
    let characters: Vec<char> = text.chars().collect();
    let mut opened: Vec<Opened> = Vec::new();
    let mut index = 0;
    while index < characters.len() {
        let character = characters[index];
        match character {
            '\\' => index += 2,
            '`' => {
                let run = run_length(&characters, index);
                match code_span_end(&characters, index + run, run) {
                    Some(after) => index = after,
                    None => return format!("{}{}", "`".repeat(run), close_all(&opened)),
                }
            }
            ']' if characters.get(index + 1) == Some(&'(') => {
                let closing = characters[index + 2..]
                    .iter()
                    .position(|character| *character == ')');
                match closing {
                    Some(length) => index += 2 + length + 1,
                    None => {
                        let destination = &characters[index + 2..];
                        let still_an_address = !destination
                            .iter()
                            .any(|character| character.is_whitespace());
                        let close_address = if still_an_address { ")" } else { "" };
                        return format!("{close_address}{}", close_all(&opened));
                    }
                }
            }
            '*' | '_' => {
                let run = run_length(&characters, index);
                let before = index
                    .checked_sub(1)
                    .map_or(' ', |before| characters[before]);
                let after = characters.get(index + run).copied().unwrap_or(' ');
                let left_flanking = !after.is_whitespace()
                    && (!is_punctuation(after) || before.is_whitespace() || is_punctuation(before));
                let right_flanking = !before.is_whitespace()
                    && (!is_punctuation(before) || after.is_whitespace() || is_punctuation(after));
                let (can_open, can_close) = if character == '*' {
                    (left_flanking, right_flanking)
                } else {
                    (
                        left_flanking && (!right_flanking || is_punctuation(before)),
                        right_flanking && (!left_flanking || is_punctuation(after)),
                    )
                };
                let mut left = run;
                if can_close {
                    left = close_with(&mut opened, character, left);
                }
                if can_open && left > 0 {
                    opened.push(Opened {
                        mark: character,
                        count: left,
                    });
                }
                index += run;
            }
            _ => index += 1,
        }
    }
    close_all(&opened)
}

fn run_length(characters: &[char], start: usize) -> usize {
    characters[start..]
        .iter()
        .take_while(|character| **character == characters[start])
        .count()
}

/// Where the code span opened by `run` backticks ends, if it does: after
/// the next run of exactly as many.
fn code_span_end(characters: &[char], from: usize, run: usize) -> Option<usize> {
    let mut index = from;
    while index < characters.len() {
        if characters[index] != '`' {
            index += 1;
            continue;
        }
        let length = run_length(characters, index);
        if length == run {
            return Some(index + length);
        }
        index += length;
    }
    None
}

/// Closes opened runs of `mark` with a closing run of `count`, nearest
/// first, two marks at a time where both sides have two. Returns what is
/// left of the closing run.
fn close_with(opened: &mut Vec<Opened>, mark: char, count: usize) -> usize {
    let mut left = count;
    while left > 0 {
        let Some(nearest) = opened.iter().rposition(|opened| opened.mark == mark) else {
            break;
        };
        opened.truncate(nearest + 1);
        let opener = &mut opened[nearest];
        let used = if left >= 2 && opener.count >= 2 { 2 } else { 1 };
        opener.count -= used;
        left -= used;
        if opener.count == 0 {
            opened.pop();
        }
    }
    left
}

fn close_all(opened: &[Opened]) -> String {
    opened
        .iter()
        .rev()
        .map(|opened| opened.mark.to_string().repeat(opened.count))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_emphasis_and_code_are_closed_innermost_first() {
        assert_eq!(closed_for_the_moment("**Answering"), "**Answering**");
        assert_eq!(closed_for_the_moment("**bold *ital"), "**bold *ital***");
        assert_eq!(
            closed_for_the_moment("run `pip install"),
            "run `pip install`"
        );
        assert_eq!(closed_for_the_moment("``a ` b"), "``a ` b``");
        assert_eq!(closed_for_the_moment("__name"), "__name__");
        assert_eq!(closed_for_the_moment("**a** and *b"), "**a** and *b*");
    }

    #[test]
    fn marks_at_the_very_end_wait_for_what_follows() {
        assert_eq!(closed_for_the_moment("1. **"), "1.");
        assert_eq!(closed_for_the_moment("**bold*"), "**bold**");
        assert_eq!(closed_for_the_moment("**bold**"), "**bold**");
        assert_eq!(closed_for_the_moment("see `"), "see");
        assert_eq!(closed_for_the_moment("snake_"), "snake");
        assert_eq!(
            closed_for_the_moment("``a\n`\n"),
            "``a``",
            "what closes a mark never joins marks at the end into a fence"
        );
    }

    #[test]
    fn what_opens_nothing_is_left_alone() {
        assert_eq!(closed_for_the_moment("2 * 3 = 6"), "2 * 3 = 6");
        assert_eq!(closed_for_the_moment("snake_case_name"), "snake_case_name");
        assert_eq!(closed_for_the_moment("a \\*star"), "a \\*star");
        assert_eq!(
            closed_for_the_moment("`done` and **done**."),
            "`done` and **done**."
        );
        assert_eq!(closed_for_the_moment("plain words"), "plain words");
    }

    #[test]
    fn an_address_still_being_written_is_closed_and_its_marks_are_not_read() {
        assert_eq!(
            closed_for_the_moment("see [the page](http://example.test/_a"),
            "see [the page](http://example.test/_a)"
        );
        assert_eq!(
            closed_for_the_moment("**see [docs](http://x"),
            "**see [docs](http://x)**"
        );
        assert_eq!(
            closed_for_the_moment("[a](http://x/_b_) and *c"),
            "[a](http://x/_b_) and *c*"
        );
    }
}
