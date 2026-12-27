//! Tables in the text of a conversation (specs/0186, TQA-1): lines with a header and the same
//! number of columns, separated by one character or written in Markdown. A table that cannot be
//! taken whole is left as text, so that no figure is ever worked out from a part of one.

use crate::table_values::reads_as_value;
use csv::ReaderBuilder;

const FEWEST_ROWS: usize = 5;
const FEWEST_COLUMNS: usize = 2;
const MOST_HEADER_CHARACTERS: usize = 80;
const MARKDOWN_BAR: char = '|';
const SEPARATORS: [u8; 3] = *b"\t;,";

/// A table as it stands in the text: its header, and rows of as many cells.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct TableText {
    /// `None` in Markdown.
    separator: Option<u8>,
    pub(crate) header: Vec<String>,
    pub(crate) rows: Vec<Vec<String>>,
    /// For each column, whether a number or a date stands in it.
    holds_values: Vec<bool>,
}

impl TableText {
    fn from_lines(mut lines: Vec<Vec<String>>, separator: Option<u8>) -> Option<Self> {
        // A spreadsheet writes the empty rows below its table too.
        lines.retain(|line| line.iter().any(|cell| !cell.is_empty()));
        if lines.len() <= FEWEST_ROWS {
            return None;
        }
        let rows = lines.split_off(1);
        let header = lines.pop()?;
        if !names_columns(&header) {
            return None;
        }
        let holds_values = (0..header.len())
            .map(|place| rows.iter().any(|row| reads_as_value(&row[place])))
            .collect();
        Some(Self {
            holds_values,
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

/// The tables of `text`, in its order. One that has more of its rows behind a
/// blank line is none of them, because every figure from it would be one of a
/// part.
pub(crate) fn tables_in(text: &str) -> Vec<TableText> {
    let mut tables: Vec<TableText> = Vec::new();
    let mut is_whole: Vec<bool> = Vec::new();
    // Lines since the last table, or since the start of the text.
    let mut lines_between: Vec<&str> = Vec::new();
    for block in blocks_of(text) {
        let found = table_in(&block);
        if let Found::Table(table) = found {
            let goes_on_in_this = tables
                .last()
                .is_some_and(|earlier| earlier.has_as_row(&table));
            if goes_on_in_this && let Some(earlier) = is_whole.last_mut() {
                *earlier = false;
            }
            let has_rows_before = tables.is_empty() && table.has_rows_in(&lines_between);
            is_whole.push(!goes_on_in_this && !has_rows_before);
            tables.push(table);
            lines_between.clear();
            continue;
        }
        if let (Some(table), Some(whole)) = (tables.last(), is_whole.last_mut())
            && table.has_rows_in(&block)
        {
            *whole = false;
        }
        if !has_line_of_dashes(&block) {
            lines_between.extend(block);
        }
        if matches!(found, Found::OpenQuote) {
            break;
        }
    }
    tables
        .into_iter()
        .zip(is_whole)
        .filter_map(|(table, is_whole)| is_whole.then_some(table))
        .collect()
}

impl TableText {
    /// Whether one of these lines, which stand apart from the table, can be a
    /// row of it. In doubt it is one: a table left as text gives no wrong
    /// figure, and a part of a table does.
    fn has_rows_in(&self, lines: &[&str]) -> bool {
        if has_line_of_dashes(lines) || self.stands_above_another(lines) {
            return false;
        }
        lines.iter().any(|line| {
            let cells = cells_like(self, line);
            cells.len() == self.header.len()
                && cells.iter().any(|cell| !cell.is_empty())
                && !(self.may_be_a_sentence(line) && !self.shares_a_value_column(&cells))
        })
    }

    /// Whether `lines` begin with a header of their own. One that shares some
    /// names with this table's, such as `State;Count` below `City;Count`, is.
    fn stands_above_another(&self, lines: &[&str]) -> bool {
        lines
            .iter()
            .map(|line| cells_like(self, line))
            .find(|cells| cells.len() == self.header.len())
            .is_some_and(|cells| {
                let shares = cells
                    .iter()
                    .zip(&self.header)
                    .any(|(cell, name)| cell == name);
                shares && cells != self.header && names_columns(&cells)
            })
    }

    /// Sentences hold commas and semicolons too, with a space behind each.
    fn may_be_a_sentence(&self, line: &str) -> bool {
        matches!(self.separator, Some(b',' | b';'))
            && self.separator.is_some_and(|separator| {
                line.split(char::from(separator))
                    .skip(1)
                    .all(|rest| rest.starts_with(' '))
            })
    }

    /// Whether one of `cells` is a number or date where the table has some.
    fn shares_a_value_column(&self, cells: &[String]) -> bool {
        cells
            .iter()
            .zip(&self.holds_values)
            .any(|(cell, holds_values)| *holds_values && reads_as_value(cell))
    }

    /// Whether the header of `next` can be one more row of this table. That
    /// happens where every cell is text, and nothing tells the two apart.
    fn has_as_row(&self, next: &Self) -> bool {
        self.separator == next.separator
            && self.separator.is_some()
            && self.header.len() == next.header.len()
            && self.header != next.header
            && !self.holds_values.contains(&true)
            && !next.holds_values.contains(&true)
    }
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
    if block.len() <= FEWEST_ROWS {
        return Found::Nothing;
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

/// Only Markdown has one, below a header.
fn has_line_of_dashes(lines: &[&str]) -> bool {
    lines.iter().any(|line| is_line_of_dashes(line))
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
    if block[..header].iter().any(holds_bar) {
        return None;
    }
    let rows = &block[dashes + 1..];
    let after_last = rows.iter().rposition(holds_bar).map_or(0, |last| last + 1);
    let columns = cells_of(block[dashes]).len();
    let lines = std::iter::once(&block[header])
        .chain(&rows[..after_last])
        .map(|line| {
            let cells = cells_of(line);
            cells.iter().map(|cell| without_emphasis(cell)).collect()
        })
        .collect();
    whole_table(lines, None).filter(|table| table.header.len() == columns)
}

/// The text of a cell that is written in bold as a whole.
fn without_emphasis(cell: &str) -> String {
    ["**", "__"]
        .iter()
        .find_map(|mark| cell.strip_prefix(mark)?.strip_suffix(mark))
        .filter(|inside| !inside.is_empty() && !inside.contains(['*', '_']))
        .unwrap_or(cell)
        .to_string()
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
