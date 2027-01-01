//! A stored change as its person is shown it before they decide (specs/0177, CHG-15). It is built
//! from the stored change alone, and every line of a file stands behind a mark, so that no
//! contents can pass for the engine's own words.

use crate::line_diff::{DiffLine, line_diff};
use crate::record::{ChangeRecord, ReadBefore};
use crate::store::Direction;
use crate::visible::{as_seen, hidden_difference, visible};
use anet_connections::{FileChange, Source, SourceChange};
use chrono::Local;
use std::collections::HashMap;
use std::path::Path;

/// Equal lines shown around those that change.
const LINES_AROUND: usize = 2;

/// What the store does not know of a change, for its view.
#[derive(Debug, Clone, Default)]
pub struct Beside {
    /// The name of the person whose answer prepared it.
    pub person: String,
    /// Other waiting changes that touch the same files or rows.
    pub overlapping: Vec<u64>,
}

/// `None` where the change is over and nothing of it is kept.
pub fn view(record: &ChangeRecord, direction: Direction, beside: &Beside) -> Option<String> {
    let change = record.change.as_ref()?;
    let summary = &record.summary;
    let mut lines = vec![
        match direction {
            Direction::Make => format!("Change {} to {:?}", summary.number, summary.connection),
            Direction::TakeBack => format!(
                "Taking back change {} to {:?}",
                summary.number, summary.connection
            ),
        },
        format!(
            "Prepared for {} on {}",
            visible(&beside.person),
            summary
                .prepared_at
                .with_timezone(&Local)
                .format("%Y-%m-%d at %H:%M (%:z)")
        ),
        format!("Place: {}", shown_path(&summary.place)),
        read_before_line(&record.read_before),
    ];
    lines.extend(overlap_line(&beside.overlapping));
    let change = match direction {
        Direction::Make => change.clone(),
        Direction::TakeBack => change.reversed(),
    };
    match &change {
        SourceChange::Folder(folder) => {
            let files: Vec<FileView> = folder.files.iter().map(file_view).collect();
            lines.push(counts_line(&files));
            for file in files {
                lines.push(String::new());
                lines.extend(file.lines);
            }
        }
    }
    Some(lines.join("\n"))
}

fn shown_path(path: &Path) -> String {
    match path.to_str() {
        Some(path) => visible(path),
        None => format!("{path:?}"),
    }
}

fn read_before_line(read: &[ReadBefore]) -> String {
    const EARLIER: &str = "Earlier answers of the conversation are not listed";
    let mut named: Vec<String> = Vec::new();
    for read in read {
        let source = match &read.source {
            Source::FileLines {
                file,
                first_line,
                last_line,
                ..
            } => format!("{} lines {first_line} to {last_line}", visible(file)),
            // The statement is the model's own text, which has no place among these lines.
            Source::Query { row_count, .. } => format!("{row_count} rows"),
        };
        let line = format!("{:?}: {source}", read.connection);
        if !named.contains(&line) {
            named.push(line);
        }
    }
    if named.is_empty() {
        return format!("The answer had read nothing before it. {EARLIER}.");
    }
    format!(
        "The answer had read before it: {}. {EARLIER}.",
        named.join("; ")
    )
}

fn overlap_line(overlapping: &[u64]) -> Option<String> {
    if overlapping.is_empty() {
        return None;
    }
    let numbers: Vec<String> = overlapping.iter().map(u64::to_string).collect();
    Some(format!(
        "The same place is touched by waiting change {}; a yes to one of them ends the others",
        numbers.join(", ")
    ))
}

struct FileView {
    lines: Vec<String>,
    added: usize,
    removed: usize,
}

fn counts_line(files: &[FileView]) -> String {
    let count = |number: usize, what: &str| {
        format!("{number} {what}{}", if number == 1 { "" } else { "s" })
    };
    format!(
        "{}, {} added, {} removed",
        count(files.len(), "file"),
        count(files.iter().map(|file| file.added).sum(), "line"),
        count(files.iter().map(|file| file.removed).sum(), "line")
    )
}

fn file_view(change: &FileChange) -> FileView {
    let name = visible(&change.file);
    let heading = match (&change.before, &change.after) {
        (None, _) => format!("New file {name}"),
        (_, None) => format!("Removed file {name}"),
        _ => format!("Changed file {name}"),
    };
    let old = LinesOf::new(change.before.as_deref());
    let new = LinesOf::new(change.after.as_deref());
    let sides = [&old, &new];
    let has_windows_lines = sides.iter().any(|side| side.has_windows_lines)
        && sides
            .iter()
            .all(|side| side.lines.is_empty() || side.has_windows_lines);
    let diff = line_diff(&old.lines, &new.lines);
    let is_shown = near_a_difference(&diff);
    let mut view = FileView {
        lines: vec![heading],
        added: 0,
        removed: 0,
    };
    if has_windows_lines {
        view.lines.push("  Its lines end as on Windows".to_string());
    }
    let shown = |line: &str| {
        let line = if has_windows_lines {
            line.strip_suffix('\r').unwrap_or(line)
        } else {
            line
        };
        visible(line)
    };
    let mut was_shown = true;
    let mut removed_here: HashMap<String, usize> = HashMap::new();
    for (line, is_shown) in diff.iter().zip(is_shown) {
        if !is_shown {
            if was_shown {
                view.lines.push("  ...".to_string());
            }
            was_shown = false;
            continue;
        }
        was_shown = true;
        match *line {
            DiffLine::Both {
                old: place,
                new: other,
            } => {
                removed_here.clear();
                let text = shown(old.lines[place]);
                view.lines.push(format!("    {:>5}  {text}", other + 1));
            }
            DiffLine::Removed { old: place } => {
                view.removed += 1;
                removed_here
                    .entry(as_seen(old.lines[place]))
                    .or_insert(place);
                let text = shown(old.lines[place]);
                view.lines.push(format!("  - {:>5}  {text}", place + 1));
            }
            DiffLine::Added { new: place } => {
                view.added += 1;
                let text = shown(new.lines[place]);
                view.lines.push(format!("  + {:>5}  {text}", place + 1));
                if !removed_here.is_empty()
                    && let Some(&removed) = removed_here.get(&as_seen(new.lines[place]))
                    && let Some(difference) =
                        hidden_difference(old.lines[removed], new.lines[place])
                {
                    view.lines.push(format!(
                        "  ! this looks like removed line {}, and differs: {difference}",
                        removed + 1
                    ));
                }
            }
        }
    }
    if change.before.is_some() && change.after.is_some() && old.ends_whole != new.ends_whole {
        view.lines.push(if new.ends_whole {
            "  ! the last line now has a line end, which it had not".to_string()
        } else {
            "  ! the last line now has no line end, which it had".to_string()
        });
    }
    if view.added == 0 && view.removed == 0 && (change.before.is_none() || change.after.is_none()) {
        view.lines.push("  The file is empty".to_string());
    }
    view
}

/// The lines of one side, without their ends.
struct LinesOf<'text> {
    lines: Vec<&'text str>,
    ends_whole: bool,
    has_windows_lines: bool,
}

impl<'text> LinesOf<'text> {
    fn new(text: Option<&'text str>) -> Self {
        let text = text.unwrap_or_default();
        let whole = text.strip_suffix('\n');
        let lines: Vec<&str> = if text.is_empty() {
            Vec::new()
        } else {
            whole.unwrap_or(text).split('\n').collect()
        };
        let ended = if whole.is_some() {
            lines.len()
        } else {
            lines.len().saturating_sub(1)
        };
        Self {
            has_windows_lines: ended > 0 && lines[..ended].iter().all(|line| line.ends_with('\r')),
            ends_whole: whole.is_some(),
            lines,
        }
    }
}

fn near_a_difference(diff: &[DiffLine]) -> Vec<bool> {
    let mut is_shown = vec![false; diff.len()];
    for (place, line) in diff.iter().enumerate() {
        if !matches!(line, DiffLine::Both { .. }) {
            let last = (place + LINES_AROUND).min(diff.len() - 1);
            is_shown[place.saturating_sub(LINES_AROUND)..=last].fill(true);
        }
    }
    is_shown
}

#[cfg(test)]
#[path = "view_tests.rs"]
mod tests;
