//! The sources under an answer that was read from a connection (specs/0170, CNX-6).

use crate::screen;
use anet_client::{Evidence, EvidenceSource};

/// The lines to print, or `None` where the answer used no connection.
pub(super) fn sources_text(evidence: &[Evidence]) -> Option<String> {
    let mut entries: Vec<(String, Vec<String>)> = Vec::new();
    let mut note = |place: String, detail: Option<String>| {
        let entry = match entries.iter_mut().find(|(known, _)| *known == place) {
            Some((_, details)) => details,
            None => {
                entries.push((place, Vec::new()));
                &mut entries.last_mut().expect("it was just added").1
            }
        };
        entry.extend(detail.filter(|detail| !entry.contains(detail)));
    };
    for call in evidence {
        let connection = &call.connection;
        if let Some(error) = &call.error {
            note(format!("{connection}, {}: {error}", call.tool), None);
            continue;
        }
        for source in &call.sources {
            match source {
                EvidenceSource::FileLines {
                    file,
                    first_line,
                    last_line,
                } => {
                    let lines = if first_line == last_line {
                        format!("line {first_line}")
                    } else {
                        format!("lines {first_line} to {last_line}")
                    };
                    note(format!("{connection}: {file}"), Some(lines));
                }
                EvidenceSource::Query {
                    statement,
                    row_count,
                } => note(
                    format!("{connection}: {statement}"),
                    Some(match row_count {
                        1 => "1 row".to_string(),
                        count => format!("{count} rows"),
                    }),
                ),
                EvidenceSource::Unknown => note(format!("{connection}, {}", call.tool), None),
            }
        }
        if call.sources.is_empty() {
            note(format!("{connection}, {}: nothing found", call.tool), None);
        }
    }
    if entries.is_empty() {
        return None;
    }
    let mut text = "Sources:\n".to_string();
    for (place, details) in entries {
        text.push_str("  ");
        text.push_str(&on_one_line(&place));
        if !details.is_empty() {
            text.push_str(&format!(" ({})", details.join(", ")));
        }
        text.push('\n');
    }
    Some(text)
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
            error: error.map(str::to_string),
        }
    }

    fn lines(file: &str, first_line: usize, last_line: usize) -> EvidenceSource {
        EvidenceSource::FileLines {
            file: file.to_string(),
            first_line,
            last_line,
        }
    }

    #[test]
    fn an_answer_without_a_connection_has_no_sources() {
        assert_eq!(sources_text(&[]), None);
    }

    #[test]
    fn each_file_is_named_once_with_all_its_lines() {
        let read = call(vec![lines("flat.txt", 1, 4), lines("bike.txt", 2, 2)], None);
        let again = call(
            vec![lines("flat.txt", 1, 4), lines("flat.txt", 9, 12)],
            None,
        );
        assert_eq!(
            sources_text(&[read, again]).unwrap(),
            "Sources:\n  notes: flat.txt (lines 1 to 4, lines 9 to 12)\n  notes: bike.txt (line 2)\n"
        );
    }

    #[test]
    fn queries_failures_and_empty_results_are_named_and_no_terminal_code_gets_through() {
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
             notes, read: nothing found\n"
        );
    }
}
