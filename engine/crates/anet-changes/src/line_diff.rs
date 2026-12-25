//! Which lines two texts share, and which only one of them has.

/// How many pairs of lines are compared at most. Where two texts differ by
/// more, all the lines between their equal start and end are shown.
const MOST_COMPARISONS: usize = 4_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffLine {
    /// Places of the line in the old text and in the new one.
    Both {
        old: usize,
        new: usize,
    },
    Removed {
        old: usize,
    },
    Added {
        new: usize,
    },
}

/// Every line of both texts in order, removed ones before the added ones
/// that stand in their place.
pub fn line_diff(old: &[&str], new: &[&str]) -> Vec<DiffLine> {
    let start = old.iter().zip(new).take_while(|(a, b)| a == b).count();
    let end = old[start..]
        .iter()
        .rev()
        .zip(new[start..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    let (old_end, new_end) = (old.len() - end, new.len() - end);
    let mut lines: Vec<DiffLine> = (0..start)
        .map(|line| DiffLine::Both {
            old: line,
            new: line,
        })
        .collect();
    let shared = shared_lines(&old[start..old_end], &new[start..new_end]);
    let (mut next_old, mut next_new) = (start, start);
    let ends = std::iter::once((old_end, new_end));
    for (old, new) in shared
        .into_iter()
        .map(|(old, new)| (start + old, start + new))
        .chain(ends)
    {
        lines.extend((next_old..old).map(|old| DiffLine::Removed { old }));
        lines.extend((next_new..new).map(|new| DiffLine::Added { new }));
        if old < old_end {
            lines.push(DiffLine::Both { old, new });
        }
        (next_old, next_new) = (old + 1, new + 1);
    }
    lines.extend((0..end).map(|line| DiffLine::Both {
        old: old_end + line,
        new: new_end + line,
    }));
    lines
}

/// The places of the longest run of lines that both have in the same order.
fn shared_lines(old: &[&str], new: &[&str]) -> Vec<(usize, usize)> {
    if old.len().saturating_mul(new.len()) > MOST_COMPARISONS {
        return Vec::new();
    }
    // `longest[place(o, n)]` counts the lines that old[o..] and new[n..] share.
    let width = new.len() + 1;
    let place = |old_line: usize, new_line: usize| old_line * width + new_line;
    let mut longest = vec![0_u32; (old.len() + 1) * width];
    for (old_line, old_text) in old.iter().enumerate().rev() {
        for (new_line, new_text) in new.iter().enumerate().rev() {
            longest[place(old_line, new_line)] = if old_text == new_text {
                longest[place(old_line + 1, new_line + 1)] + 1
            } else {
                longest[place(old_line + 1, new_line)].max(longest[place(old_line, new_line + 1)])
            };
        }
    }
    let mut shared = Vec::new();
    let (mut old_line, mut new_line) = (0, 0);
    while old_line < old.len() && new_line < new.len() {
        if old[old_line] == new[new_line] {
            shared.push((old_line, new_line));
            old_line += 1;
            new_line += 1;
        } else if longest[place(old_line + 1, new_line)] >= longest[place(old_line, new_line + 1)] {
            old_line += 1;
        } else {
            new_line += 1;
        }
    }
    shared
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shown(old: &str, new: &str) -> String {
        let old: Vec<&str> = old.split(' ').collect();
        let new: Vec<&str> = new.split(' ').collect();
        let lines: Vec<String> = line_diff(&old, &new)
            .into_iter()
            .map(|line| match line {
                DiffLine::Both {
                    old: place,
                    new: other,
                } => {
                    assert_eq!(old[place], new[other]);
                    old[place].to_string()
                }
                DiffLine::Removed { old: place } => format!("-{}", old[place]),
                DiffLine::Added { new: place } => format!("+{}", new[place]),
            })
            .collect();
        lines.join(" ")
    }

    #[test]
    fn only_what_differs_is_removed_or_added() {
        for (old, new, expected) in [
            ("a b c", "a b c", "a b c"),
            ("a b c", "a x c", "a -b +x c"),
            ("a b c", "a c", "a -b c"),
            ("a c", "a b c", "a +b c"),
            ("a b c d e", "a c x e", "a -b c -d +x e"),
            ("a a", "a a a", "a a +a"),
        ] {
            assert_eq!(shown(old, new), expected);
        }
    }

    #[test]
    fn long_texts_that_share_little_are_shown_whole() {
        let old: Vec<String> = (0..3000).map(|line| format!("old {line}")).collect();
        let new: Vec<String> = (0..3000).map(|line| format!("new {line}")).collect();
        let texts = |lines: &[String]| -> Vec<String> { lines.to_vec() };
        let (old, new) = (texts(&old), texts(&new));
        let old: Vec<&str> = old.iter().map(String::as_str).collect();
        let new: Vec<&str> = new.iter().map(String::as_str).collect();
        let lines = line_diff(&old, &new);
        assert_eq!(lines.len(), 6000);
        assert_eq!(lines[2999], DiffLine::Removed { old: 2999 });
        assert_eq!(lines[3000], DiffLine::Added { new: 0 });
    }
}
