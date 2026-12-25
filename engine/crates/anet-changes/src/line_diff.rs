//! Which lines two texts share, and which only one of them has.

/// By how many lines two texts may differ for the equal ones among them to be
/// found, since the memory grows with the square of it. Past that, all the
/// lines between the equal start and end are shown.
const MOST_DIFFERENCES: usize = 2_000;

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
/// The work grows with the number of lines that differ, not with the texts.
fn shared_lines(old: &[&str], new: &[&str]) -> Vec<(usize, usize)> {
    if old.is_empty() || new.is_empty() {
        return Vec::new();
    }
    let Some(reached) = lines_reached(old, new) else {
        return Vec::new();
    };
    let mut shared = Vec::new();
    let (mut old_line, mut new_line) = (old.len(), new.len());
    for differences in (1..reached.len()).rev() {
        let way = (differences + old_line - new_line) / 2;
        let step = last_step(&reached[differences - 1], way);
        while old_line > step.old_line {
            old_line -= 1;
            new_line -= 1;
            shared.push((old_line, new_line));
        }
        if step.is_removal {
            old_line -= 1;
        } else {
            new_line -= 1;
        }
    }
    while old_line > 0 {
        old_line -= 1;
        new_line -= 1;
        shared.push((old_line, new_line));
    }
    shared.reverse();
    shared
}

/// How far into `old` one comes with 0, 1, 2 and more lines removed or added,
/// up to the number that turns `old` into `new`. With `differences` of them
/// there are that many ways and one more: `way` counts those that are
/// removals, which also says how far into `new` one is. `None` where the
/// texts differ by too much.
fn lines_reached(old: &[&str], new: &[&str]) -> Option<Vec<Vec<usize>>> {
    let mut reached: Vec<Vec<usize>> = Vec::new();
    for differences in 0..=MOST_DIFFERENCES {
        let mut furthest = Vec::with_capacity(differences + 1);
        for way in 0..=differences {
            let mut old_line = match reached.last() {
                Some(before) => last_step(before, way).old_line,
                None => 0,
            };
            let mut new_line = old_line + differences - 2 * way;
            while old_line < old.len() && new_line < new.len() && old[old_line] == new[new_line] {
                old_line += 1;
                new_line += 1;
            }
            furthest.push(old_line);
            if old_line == old.len() && new_line == new.len() {
                reached.push(furthest);
                return Some(reached);
            }
        }
        reached.push(furthest);
    }
    None
}

struct Step {
    is_removal: bool,
    /// Where in the old text it ends.
    old_line: usize,
}

/// The removal or addition that leads furthest on `way`, from the ways with
/// one difference less.
fn last_step(before: &[usize], way: usize) -> Step {
    let by_removal = way.checked_sub(1).map(|way| before[way] + 1);
    let by_addition = before.get(way).copied();
    match (by_removal, by_addition) {
        (Some(removal), addition) if addition.is_none_or(|addition| removal > addition) => Step {
            is_removal: true,
            old_line: removal,
        },
        (_, addition) => Step {
            is_removal: false,
            old_line: addition.unwrap_or_default(),
        },
    }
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
    fn as_few_lines_as_can_be_differ() {
        fn most_shared(old: &[&str], new: &[&str]) -> usize {
            match (old, new) {
                ([a, old_rest @ ..], [b, new_rest @ ..]) if a == b => {
                    1 + most_shared(old_rest, new_rest)
                }
                ([_, old_rest @ ..], [_, new_rest @ ..]) => {
                    most_shared(old_rest, new).max(most_shared(old, new_rest))
                }
                _ => 0,
            }
        }
        let texts: Vec<Vec<&str>> = (0..3_usize.pow(5))
            .map(|text| {
                let line = |place: u32| ["", "a", "b"][text / 3_usize.pow(place) % 3];
                (0..5).map(line).filter(|line| !line.is_empty()).collect()
            })
            .collect();
        for old in &texts {
            for new in &texts {
                let lines = line_diff(old, new);
                let shared = lines
                    .iter()
                    .filter(|line| matches!(line, DiffLine::Both { .. }))
                    .count();
                assert_eq!(shared, most_shared(old, new), "{old:?} {new:?}");
                assert_eq!(lines.len(), old.len() + new.len() - shared);
            }
        }
    }

    #[test]
    fn two_edits_far_apart_are_two_edits() {
        let old: Vec<String> = (0..100_000)
            .map(|line| format!("line {}", line % 7))
            .collect();
        let mut new = old.clone();
        new[0] = "first".to_string();
        new[99_999] = "last".to_string();
        let lines = |text: &[String]| -> Vec<String> { text.to_vec() };
        let (old, new) = (lines(&old), lines(&new));
        let old: Vec<&str> = old.iter().map(String::as_str).collect();
        let new: Vec<&str> = new.iter().map(String::as_str).collect();
        let differing: Vec<DiffLine> = line_diff(&old, &new)
            .into_iter()
            .filter(|line| !matches!(line, DiffLine::Both { .. }))
            .collect();
        assert_eq!(
            differing,
            [
                DiffLine::Removed { old: 0 },
                DiffLine::Added { new: 0 },
                DiffLine::Removed { old: 99_999 },
                DiffLine::Added { new: 99_999 },
            ]
        );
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
