//! Tables in the text of a conversation (specs/0186, TQA-1): lines with a header and the same
//! number of columns, separated by one character or written in Markdown. A table that cannot be
//! taken whole is left as text, so that no figure is ever worked out from a part of one.

use crate::table_values::{is_empty, reads_as_value};
use csv::ReaderBuilder;

const FEWEST_ROWS: usize = 5;
const FEWEST_COLUMNS: usize = 2;
const MOST_HEADER_CHARACTERS: usize = 80;
const MARKDOWN_BAR: char = '|';
const SEPARATORS: [u8; 3] = [b'\t', b';', b','];

/// A table as it stands in the text: its header, and rows of as many cells.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct TableText {
    /// `None` in Markdown.
    separator: Option<u8>,
    pub(crate) header: Vec<String>,
    pub(crate) rows: Vec<Vec<String>>,
}

impl TableText {
    fn from_lines(mut lines: Vec<Vec<String>>, separator: Option<u8>) -> Option<Self> {
        if lines.len() <= FEWEST_ROWS {
            return None;
        }
        let rows = lines.split_off(1);
        let header = lines.pop()?;
        names_columns(&header).then_some(Self {
            separator,
            header,
            rows,
        })
    }
}

/// What the lines between two blank ones hold.
enum Found {
    Table(TableText),
    Nothing,
    /// Lines that look like a table and are not a whole one. Looked at with
    /// another separator, they could pass for a different table.
    Broken,
    /// A quoted cell goes on past the blank line, so nothing after it can be
    /// told apart from the inside of a cell.
    OpenQuote,
}

/// The tables of `text`, in its order.
pub(crate) fn tables_in(text: &str) -> Vec<TableText> {
    let blocks = blocks_of(text);
    let mut found = Vec::new();
    for block in &blocks {
        match table_in(block) {
            Found::Table(table) => found.push(Some(table)),
            Found::Nothing | Found::Broken => found.push(None),
            Found::OpenQuote => break,
        }
    }
    let goes_on_in = |table: &TableText, neighbour: Option<usize>| {
        neighbour.is_some_and(|place| {
            !matches!(found.get(place), Some(Some(_)))
                && blocks
                    .get(place)
                    .is_some_and(|block| holds_rows_of(table, block))
        })
    };
    let is_whole = |place: usize, table: &TableText| {
        !goes_on_in(table, place.checked_sub(1)) && !goes_on_in(table, Some(place + 1))
    };
    found
        .iter()
        .enumerate()
        .filter_map(|(place, table)| table.as_ref().filter(|table| is_whole(place, table)))
        .cloned()
        .collect()
}

/// Whether the lines beside a table, behind a blank one, are more of its
/// rows. Without them, every figure from the table would be one of a part.
fn holds_rows_of(table: &TableText, block: &[&str]) -> bool {
    let Some(row) = table.rows.first() else {
        return false;
    };
    let lines: Vec<Vec<String>> = block.iter().map(|line| cells_like(table, line)).collect();
    if table.separator == Some(b',') && !holds_values(&table.rows) && are_sentences(block, &lines) {
        return false;
    }
    lines.iter().all(|cells| {
        cells.len() == row.len()
            && cells.iter().zip(row).all(|(cell, first)| {
                is_empty(cell) || reads_as_value(cell) == reads_as_value(first)
            })
    })
}

fn cells_like(table: &TableText, line: &str) -> Vec<String> {
    match table.separator {
        Some(separator) => line
            .split(char::from(separator))
            .map(|cell| cell.trim().to_string())
            .collect(),
        None => cells_of(line),
    }
}

fn blocks_of(text: &str) -> Vec<Vec<&str>> {
    let mut blocks: Vec<Vec<&str>> = vec![Vec::new()];
    for line in text.lines() {
        let Some(block) = blocks.last_mut() else {
            continue;
        };
        let tabs = |line: &str| line.matches('\t').count();
        let is_row_of_empty_cells = tabs(line) > 0
            && block
                .last()
                .is_some_and(|line_before| tabs(line_before) == tabs(line));
        if line.trim().is_empty() && !is_row_of_empty_cells {
            blocks.push(Vec::new());
        } else {
            block.push(line);
        }
    }
    blocks.retain(|block| !block.is_empty());
    blocks
}

fn table_in(block: &[&str]) -> Found {
    if let Some(dashes) = block.iter().position(|line| is_line_of_dashes(line)) {
        return markdown_table(block, dashes).map_or(Found::Nothing, Found::Table);
    }
    for separator in SEPARATORS {
        match separated_table(block, separator) {
            Found::Nothing => {}
            found => return found,
        }
    }
    Found::Nothing
}

fn separated_table(block: &[&str], separator: u8) -> Found {
    if !block
        .iter()
        .any(|line| line.contains(char::from(separator)))
    {
        return Found::Nothing;
    }
    // One line alone is a sentence that opens a quotation.
    if block.len() > 1 && ends_inside_quotes(block, char::from(separator)) {
        return Found::OpenQuote;
    }
    let text = block.join("\n");
    let mut reader = ReaderBuilder::new()
        .delimiter(separator)
        .has_headers(false)
        .flexible(true)
        .from_reader(text.as_bytes());
    let mut lines: Vec<Vec<String>> = Vec::new();
    for record in reader.records() {
        // Reading text from memory fails nowhere, and the text is valid already.
        let Ok(record) = record else {
            return Found::Nothing;
        };
        lines.push(record.iter().map(|cell| cell.trim().to_string()).collect());
    }
    // A line that does not hold the separator is a sentence above or below the table.
    let Some(first) = lines.iter().position(|line| line.len() > 1) else {
        return Found::Nothing;
    };
    let after_last = lines
        .iter()
        .rposition(|line| line.len() > 1)
        .map_or(first, |last| last + 1);
    lines.truncate(after_last);
    let lines = lines.split_off(first);
    if separator == b',' && are_sentences(block, &lines) {
        return Found::Nothing;
    }
    let holds_enough_for_a_table = lines.iter().filter(|line| line.len() > 1).count() > FEWEST_ROWS;
    match whole_table(lines, Some(separator)) {
        Some(table) => Found::Table(table),
        None if holds_enough_for_a_table => Found::Broken,
        None => Found::Nothing,
    }
}

fn whole_table(lines: Vec<Vec<String>>, separator: Option<u8>) -> Option<TableText> {
    let columns = lines.first()?.len();
    if columns < FEWEST_COLUMNS || lines.iter().any(|line| line.len() != columns) {
        return None;
    }
    TableText::from_lines(lines, separator)
}

/// Lines of prose can hold a comma each. They have a space behind it, and no
/// cell of theirs is a number or a date.
fn are_sentences(block: &[&str], lines: &[Vec<String>]) -> bool {
    let has_a_space_behind_each_comma = |line: &&str| {
        line.split(',')
            .skip(1)
            .all(|rest| rest.is_empty() || rest.starts_with(' '))
    };
    block.iter().all(has_a_space_behind_each_comma) && !holds_values(lines)
}

fn holds_values(lines: &[Vec<String>]) -> bool {
    lines.iter().flatten().any(|cell| reads_as_value(cell))
}

/// Whether a quoted cell is still open at the end of the block. A quote opens
/// a cell only where the cell starts with it, as RFC 4180 has it.
fn ends_inside_quotes(block: &[&str], separator: char) -> bool {
    let mut is_inside = false;
    for line in block {
        let mut starts_a_cell = !is_inside;
        let mut characters = line.chars().peekable();
        while let Some(character) = characters.next() {
            if is_inside {
                if character == '"' && characters.next_if_eq(&'"').is_none() {
                    is_inside = false;
                }
            } else if character == '"' && starts_a_cell {
                is_inside = true;
            }
            starts_a_cell = !is_inside && character == separator;
        }
    }
    is_inside
}

fn is_line_of_dashes(line: &str) -> bool {
    let line = line.trim();
    line.contains(MARKDOWN_BAR)
        && cells_of(line).iter().all(|cell| {
            let dashes = cell.strip_prefix(':').unwrap_or(cell);
            let dashes = dashes.strip_suffix(':').unwrap_or(dashes);
            !dashes.is_empty() && dashes.bytes().all(|byte| byte == b'-')
        })
}

fn markdown_table(block: &[&str], dashes: usize) -> Option<TableText> {
    let header = dashes.checked_sub(1)?;
    let holds_bar = |line: &&str| line.contains(MARKDOWN_BAR);
    // The lines above and below the table are sentences, or the table is not whole.
    if block[..header].iter().any(|line| holds_bar(line)) {
        return None;
    }
    let rows = &block[dashes + 1..];
    let after_last = rows.iter().rposition(holds_bar).map_or(0, |last| last + 1);
    let columns = cells_of(block[dashes]).len();
    let mut lines = vec![cells_of(block[header])];
    lines.extend(rows[..after_last].iter().map(|line| cells_of(line)));
    whole_table(lines, None).filter(|table| table.header.len() == columns)
}

/// The cells between the bars of a line; `\|` is a bar inside a cell.
fn cells_of(line: &str) -> Vec<String> {
    let line = line.trim();
    let line = line.strip_prefix(MARKDOWN_BAR).unwrap_or(line);
    let mut cells = vec![String::new()];
    let mut characters = line.chars().peekable();
    while let Some(character) = characters.next() {
        if character == MARKDOWN_BAR {
            cells.push(String::new());
            continue;
        }
        let is_escaped_bar = character == '\\' && characters.next_if_eq(&MARKDOWN_BAR).is_some();
        if let Some(cell) = cells.last_mut() {
            cell.push(if is_escaped_bar {
                MARKDOWN_BAR
            } else {
                character
            });
        }
    }
    if cells.len() > 1 && cells.last().is_some_and(|cell| cell.trim().is_empty()) {
        cells.pop();
    }
    cells.iter().map(|cell| cell.trim().to_string()).collect()
}

/// Whether a line can be a header: every column has a name of its own, and
/// none is a number, a date or a sentence.
fn names_columns(header: &[String]) -> bool {
    let mut seen = std::collections::HashSet::new();
    header.iter().all(|name| {
        !name.is_empty()
            && name.chars().count() <= MOST_HEADER_CHARACTERS
            && !reads_as_value(name)
            && seen.insert(name.as_str())
    })
}

#[cfg(test)]
#[path = "table_text_tests.rs"]
mod tests;
