//! A table of an answer (specs/0199, TSC-27): set as the screen sets its
//! own tables, with the header dim, the first column bold and no rule; and
//! as one record a row where the terminal is too narrow for its columns.

use super::row::{Cell, Style, cells_of, width_of};
use super::wrap::wrap;
use pulldown_cmark::Alignment;

/// The space between two columns, widest first: the first that lets the
/// table fit is taken.
const COLUMN_GAPS: [usize; 3] = [5, 3, 2];
/// Between a header's name and its value in a record.
const RECORD_GAP: usize = 2;

#[derive(Default)]
pub struct Table {
    pub alignments: Vec<Alignment>,
    pub head: Vec<Vec<Cell>>,
    pub body: Vec<Vec<Vec<Cell>>>,
}

/// The table's lines, none wider than `limit`.
pub fn lines_of(table: &Table, limit: usize) -> Vec<Vec<Cell>> {
    let head: Vec<Vec<Cell>> = table.head.iter().map(|cell| dimmed(cell)).collect();
    let body: Vec<Vec<Vec<Cell>>> = table.body.iter().map(|row| first_bold(row)).collect();
    let columns = head.len().max(body.iter().map(Vec::len).max().unwrap_or(0));
    let widths: Vec<usize> = (0..columns)
        .map(|column| {
            std::iter::once(&head)
                .chain(&body)
                .filter_map(|row| row.get(column))
                .map(|cell| width_of(cell))
                .max()
                .unwrap_or(0)
        })
        .collect();
    let content: usize = widths.iter().sum();
    let fitting_gap = COLUMN_GAPS
        .into_iter()
        .find(|gap| content + gap * columns.saturating_sub(1) <= limit);
    match fitting_gap {
        Some(gap) => std::iter::once(&head)
            .chain(&body)
            .map(|row| aligned_line(row, &widths, &table.alignments, gap))
            .collect(),
        None => records(&head, &body, limit),
    }
}

fn dimmed(cell: &[Cell]) -> Vec<Cell> {
    cell.iter()
        .map(|cell| Cell {
            character: cell.character,
            style: Style::DIM,
        })
        .collect()
}

fn first_bold(row: &[Vec<Cell>]) -> Vec<Vec<Cell>> {
    let mut row = row.to_vec();
    if let Some(first) = row.first_mut() {
        for cell in first {
            cell.style.bold = true;
        }
    }
    row
}

fn aligned_line(
    row: &[Vec<Cell>],
    widths: &[usize],
    alignments: &[Alignment],
    gap: usize,
) -> Vec<Cell> {
    let mut line = Vec::new();
    let empty = Vec::new();
    for (column, width) in widths.iter().enumerate() {
        let cell = row.get(column).unwrap_or(&empty);
        let spare = width - width_of(cell);
        let before = match alignments.get(column) {
            Some(Alignment::Right) => spare,
            Some(Alignment::Center) => spare / 2,
            _ => 0,
        };
        line.extend(cells_of(&" ".repeat(before), Style::PLAIN));
        line.extend_from_slice(cell);
        if column + 1 < widths.len() {
            line.extend(cells_of(&" ".repeat(spare - before + gap), Style::PLAIN));
        }
    }
    while line.last().is_some_and(|cell| cell.character == ' ') {
        line.pop();
    }
    line
}

/// Each row as its header's names with their values, one below the other,
/// and a blank line between two rows.
fn records(head: &[Vec<Cell>], body: &[Vec<Vec<Cell>>], limit: usize) -> Vec<Vec<Cell>> {
    let label_width = head.iter().map(|cell| width_of(cell)).max().unwrap_or(0);
    let value_column = label_width + RECORD_GAP;
    let value_limit = limit.saturating_sub(value_column).max(1);
    let mut lines = Vec::new();
    if body.is_empty() {
        return head.to_vec();
    }
    for (index, row) in body.iter().enumerate() {
        if index > 0 {
            lines.push(Vec::new());
        }
        let empty = Vec::new();
        for column in 0..head.len().max(row.len()) {
            let label = head.get(column).unwrap_or(&empty);
            let value = row.get(column).unwrap_or(&empty);
            let mut wrapped = wrap(value, value_limit).into_iter();
            let mut line = label.clone();
            if let Some(first) = wrapped.next() {
                line.extend(cells_of(
                    &" ".repeat(value_column - width_of(label)),
                    Style::PLAIN,
                ));
                line.extend(first);
            }
            lines.push(line);
            for more in wrapped {
                let mut line = cells_of(&" ".repeat(value_column), Style::PLAIN);
                line.extend(more);
                lines.push(line);
            }
        }
    }
    lines
}

/// The one line shown while a table arrives.
pub fn coming_line(rows_so_far: usize) -> Vec<Cell> {
    let text = match rows_so_far {
        0 => "a table is coming".to_string(),
        1 => "a table is coming · 1 row so far".to_string(),
        rows => format!("a table is coming · {rows} rows so far"),
    };
    cells_of(&text, Style::DIM)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(alignments: &[Alignment], head: &[&str], body: &[&[&str]]) -> Table {
        let cell = |text: &&str| cells_of(text, Style::PLAIN);
        Table {
            alignments: alignments.to_vec(),
            head: head.iter().map(cell).collect(),
            body: body
                .iter()
                .map(|row| row.iter().map(cell).collect())
                .collect(),
        }
    }

    fn text(lines: &[Vec<Cell>]) -> Vec<String> {
        lines
            .iter()
            .map(|line| line.iter().map(|cell| cell.character).collect())
            .collect()
    }

    #[test]
    fn columns_are_aligned_as_the_marks_ask_with_the_header_dim_and_the_first_column_bold() {
        let table = table(
            &[Alignment::Left, Alignment::Right, Alignment::Center],
            &["Route", "Calls", "State"],
            &[&["/v1/chat", "12", "open"], &["/v1/rerank", "7", "ok"]],
        );
        let lines = lines_of(&table, 60);
        assert_eq!(
            text(&lines),
            [
                "Route          Calls     State",
                "/v1/chat          12     open",
                "/v1/rerank         7      ok",
            ]
        );
        let header_words = lines[0].iter().filter(|cell| cell.character != ' ');
        assert!(header_words.clone().all(|cell| cell.style == Style::DIM));
        let first_column = &lines[1][.."/v1/chat".len()];
        assert!(first_column.iter().all(|cell| cell.style.bold));
        assert!(
            lines[1]["/v1/chat".len()..]
                .iter()
                .all(|cell| !cell.style.bold)
        );
    }

    #[test]
    fn a_tighter_gap_is_taken_before_the_table_is_given_up() {
        let table = table(&[], &["a", "b"], &[&["1234567", "1234567"]]);
        assert_eq!(text(&lines_of(&table, 17))[1], "1234567   1234567");
        assert_eq!(text(&lines_of(&table, 16))[1], "1234567  1234567");
    }

    #[test]
    fn a_table_wider_than_the_terminal_becomes_one_record_a_row() {
        let table = table(
            &[],
            &["Route", "What it answers"],
            &[
                &[
                    "/v1/chat/completions",
                    "text, as it is written, word by word",
                ],
                &["/v1/rerank", "the documents in order"],
            ],
        );
        assert_eq!(
            text(&lines_of(&table, 40)),
            [
                "Route            /v1/chat/completions",
                "What it answers  text, as it is written,",
                "                 word by word",
                "",
                "Route            /v1/rerank",
                "What it answers  the documents in order",
            ]
        );
    }

    #[test]
    fn a_row_with_fewer_cells_leaves_its_columns_empty() {
        let table = table(&[], &["a", "b", "c"], &[&["1"]]);
        assert_eq!(text(&lines_of(&table, 40)), ["a     b     c", "1"]);
    }
}
