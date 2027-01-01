//! The sources under an answer that was read from a connection (specs/0170, CNX-6).

use crate::screen;
use antinet::{ConnectionNotOffered, Evidence, EvidenceSource, WhyNotOffered};

/// The lines to print, or `None` where the answer used no connection. Each
/// place is named once, in the order the answer first read it.
pub(super) fn sources_text(evidence: &[Evidence]) -> Option<String> {
    let mut places: Vec<(String, Found)> = Vec::new();
    let reads = evidence.iter().filter(|call| call.change.is_none());
    for call in reads {
        let name = &call.connection;
        if let Some(error) = &call.error {
            add(
                &mut places,
                format!("{name}, {}: {error}", call.tool),
                Found::Nothing,
            );
        } else if call.sources.is_empty() {
            add(
                &mut places,
                format!("{name}, {}", call.tool),
                Found::Nothing,
            );
        }
        for source in &call.sources {
            let (place, found) = match source {
                // A person opens a document at a page; its lines are the reader's own.
                EvidenceSource::FileLines {
                    file,
                    first_page: Some(first_page),
                    last_page: Some(last_page),
                    ..
                } => (
                    format!("{name}: {file}"),
                    Found::Pages(vec![(*first_page, *last_page)]),
                ),
                EvidenceSource::FileLines {
                    file,
                    first_line,
                    last_line,
                    ..
                } => (
                    format!("{name}: {file}"),
                    Found::Lines(vec![(*first_line, *last_line)]),
                ),
                EvidenceSource::Query {
                    statement,
                    row_count,
                } => (format!("{name}: {statement}"), Found::Rows(*row_count)),
                EvidenceSource::Unknown => (format!("{name}, {}", call.tool), Found::Nothing),
            };
            add(&mut places, place, found);
        }
    }
    if places.is_empty() {
        return None;
    }
    let mut totals: Vec<&str> = evidence
        .iter()
        .flat_map(|call| &call.totals_left_out)
        .map(String::as_str)
        .collect();
    totals.sort_unstable();
    totals.dedup();
    let mut text = "Sources:\n".to_string();
    for (place, found) in places {
        text.push_str(&format!("  {}{}\n", on_one_line(&place), found.text()));
    }
    if !totals.is_empty() {
        text.push_str(&format!(
            "  not counted: the row of totals of {}\n",
            on_one_line(&totals.join(", "))
        ));
    }
    Some(text)
}

/// One line that names the connections an answer could not read, each group
/// with its reason, or `None` where there is none (specs/0201, WIC-4).
pub(super) fn not_offered_text(not_offered: &[ConnectionNotOffered]) -> Option<String> {
    let mut by_reason: Vec<(WhyNotOffered, Vec<String>)> = Vec::new();
    for entry in not_offered {
        let name = on_one_line(&entry.connection);
        match by_reason
            .iter_mut()
            .find(|(reason, _)| *reason == entry.reason)
        {
            Some((_, names)) => names.push(name),
            None => by_reason.push((entry.reason, vec![name])),
        }
    }
    if by_reason.is_empty() {
        return None;
    }
    let groups: Vec<String> = by_reason
        .into_iter()
        .map(|(reason, names)| format!("{}, because {}", names.join(", "), why(reason)))
        .collect();
    Some(format!("Not read: {}.", groups.join("; ")))
}

fn why(reason: WhyNotOffered) -> &'static str {
    match reason {
        WhyNotOffered::NoToolFormat => "this model has no tool format of its own",
        WhyNotOffered::NoRoom => "the model's context has no room left for it",
        WhyNotOffered::TextNotTaken => "the model cannot take the text of its tools",
        WhyNotOffered::Unknown => "of something this version of the command does not know",
    }
}

/// What an answer read at one place.
enum Found {
    Nothing,
    /// The first and last lines of each part.
    Lines(Vec<(usize, usize)>),
    /// The first and last pages of each part of a document.
    Pages(Vec<(usize, usize)>),
    Rows(usize),
}

fn add(places: &mut Vec<(String, Found)>, place: String, found: Found) {
    match places.iter_mut().find(|(known, _)| *known == place) {
        None => places.push((place, found)),
        Some((_, earlier)) => match (earlier, found) {
            (Found::Lines(parts), Found::Lines(more))
            | (Found::Pages(parts), Found::Pages(more)) => parts.extend(more),
            _ => {}
        },
    }
}

impl Found {
    fn text(self) -> String {
        match self {
            Self::Nothing => String::new(),
            Self::Rows(1) => " (1 row)".to_string(),
            Self::Rows(count) => format!(" ({count} rows)"),
            Self::Lines(parts) => named_parts(parts, "line"),
            Self::Pages(parts) => named_parts(parts, "page"),
        }
    }
}

/// " (lines 3 to 5, line 9)", or the same of pages.
fn named_parts(parts: Vec<(usize, usize)>, unit: &str) -> String {
    let parts: Vec<String> = joined(parts)
        .into_iter()
        .map(|(first, last)| {
            if first == last {
                format!("{unit} {first}")
            } else {
                format!("{unit}s {first} to {last}")
            }
        })
        .collect();
    format!(" ({})", parts.join(", "))
}

/// The parts in the file's order, those that touch or overlap as one.
fn joined(mut parts: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    parts.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::new();
    for (first, last) in parts {
        match joined.last_mut() {
            Some((_, end)) if first <= end.saturating_add(1) => *end = last.max(*end),
            _ => joined.push((first, last)),
        }
    }
    joined
}

/// A file name or a statement may hold line breaks and terminal codes, which
/// are not to reach the terminal.
fn on_one_line(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    screen::printable(&words.join(" ")).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call(sources: Vec<EvidenceSource>, error: Option<&str>) -> Evidence {
        Evidence {
            connection: "notes".to_string(),
            tool: "read".to_string(),
            arguments: json!({}),
            sources,
            result_sha256: String::new(),
            was_cut: false,
            totals_left_out: Vec::new(),
            sees_prepared_change: false,
            change: None,
            error: error.map(str::to_string),
        }
    }

    fn lines(file: &str, first_line: usize, last_line: usize) -> EvidenceSource {
        EvidenceSource::FileLines {
            file: file.to_string(),
            first_line,
            last_line,
            first_page: None,
            last_page: None,
        }
    }

    #[test]
    fn a_document_is_named_with_its_pages() {
        let pages = |first_page, last_page| EvidenceSource::FileLines {
            file: "lease.pdf".to_string(),
            first_line: 40,
            last_line: 52,
            first_page: Some(first_page),
            last_page: Some(last_page),
        };
        let text = sources_text(&[call(vec![pages(3, 4), pages(9, 9), pages(4, 5)], None)]);
        assert_eq!(
            text.unwrap(),
            "Sources:\n  notes: lease.pdf (pages 3 to 5, page 9)\n"
        );
    }

    #[test]
    fn an_answer_without_a_connection_has_no_sources() {
        assert_eq!(sources_text(&[]), None);
    }

    #[test]
    fn each_file_is_named_once_with_all_its_lines_in_order() {
        let read = call(
            vec![lines("flat.txt", 9, 12), lines("bike.txt", 2, 2)],
            None,
        );
        let again = call(
            vec![
                lines("flat.txt", 1, 4),
                lines("flat.txt", 12, 13),
                lines("flat.txt", 5, 5),
            ],
            None,
        );
        assert_eq!(
            sources_text(&[read, again]).unwrap(),
            "Sources:\n  notes: flat.txt (lines 1 to 5, lines 9 to 13)\n  notes: bike.txt (line 2)\n"
        );
    }

    #[test]
    fn a_row_of_totals_that_was_not_counted_is_named_once() {
        let query = |rows| Evidence {
            connection: "this conversation".to_string(),
            totals_left_out: vec!["table_1".to_string()],
            ..call(
                vec![EvidenceSource::Query {
                    statement: format!("SELECT {rows}"),
                    row_count: rows,
                }],
                None,
            )
        };
        assert_eq!(
            sources_text(&[query(1), query(2)]).unwrap(),
            "Sources:\n  this conversation: SELECT 1 (1 row)\n  \
             this conversation: SELECT 2 (2 rows)\n  \
             not counted: the row of totals of table_1\n"
        );
    }

    #[test]
    fn queries_and_failures_are_named_and_no_terminal_code_gets_through() {
        let query = EvidenceSource::Query {
            statement: "SELECT name\nFROM bills\u{1b}[2J".to_string(),
            row_count: 3,
        };
        let text = sources_text(&[
            call(vec![query], None),
            call(Vec::new(), Some("The call failed: that file is not text")),
            call(Vec::new(), None),
        ])
        .unwrap();
        assert_eq!(
            text,
            "Sources:\n  notes: SELECT name FROM bills[2J (3 rows)\n  \
             notes, read: The call failed: that file is not text\n  \
             notes, read\n"
        );
    }

    #[test]
    fn the_connections_an_answer_could_not_read_stand_on_one_line_with_the_reason() {
        let entry = |connection: &str, reason| ConnectionNotOffered {
            connection: connection.to_string(),
            reason,
        };
        assert_eq!(not_offered_text(&[]), None);
        assert_eq!(
            not_offered_text(&[entry("cnet", WhyNotOffered::NoToolFormat)]).as_deref(),
            Some("Not read: cnet, because this model has no tool format of its own.")
        );
        let several = [
            entry("cnet", WhyNotOffered::NoRoom),
            entry("letters", WhyNotOffered::TextNotTaken),
            entry("notes\n\u{1b}[31m", WhyNotOffered::NoRoom),
        ];
        let line = not_offered_text(&several).unwrap();
        assert!(!line.contains('\n') && !line.contains('\u{1b}'), "{line:?}");
        assert!(line.starts_with("Not read: cnet, notes"), "{line}");
        assert!(
            line.ends_with(
                "because the model's context has no room left for it; letters, because the \
                 model cannot take the text of its tools."
            ),
            "{line}"
        );
    }
}
