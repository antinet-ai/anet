//! One block of an answer, read as Markdown and set as rows (specs/0199,
//! TSC-25 to TSC-27, TSC-30): what each element looks like on the terminal.

use super::row::{Cell, Row, Style, cells_of, width_of, with_tabs_as_spaces};
use super::table::{self, Table};
use super::wrap::wrap;
use crate::screen::printable;
use pulldown_cmark::{Options, Parser};
use std::ops::Range;

mod events;

/// The widest a rule is drawn, and the widest the two rules of a code
/// block are.
const RULE_COLUMNS: usize = 74;
const BULLET: &str = "• ";
const QUOTE_BAR: &str = "│ ";

/// CommonMark with tables, and nothing else (TSC-25).
pub fn reader_options() -> Options {
    Options::ENABLE_TABLES
}

pub struct Page {
    /// The terminal's columns.
    pub columns: usize,
    /// The columns every row starts after.
    pub indent: usize,
    /// Reasoning is drawn dim throughout.
    pub dim: bool,
}

impl Page {
    /// Text never stands in the terminal's last column, where a terminal
    /// holds the cursor back and the next row could not be counted.
    fn text_columns(&self) -> usize {
        self.columns.saturating_sub(1)
    }
}

pub struct Drawn {
    pub rows: Vec<Row>,
    /// The first row of the last paragraph, item, heading or other block,
    /// counted from the blank row before it.
    pub last_block_from: usize,
    /// What of the text is a mark and not a word of the answer, though it
    /// holds letters or digits: a character reference (`&amp;`), which is
    /// drawn as the character it names, and the number an item of a
    /// numbered list wrote for itself.
    pub references: Vec<Range<usize>>,
    /// A table that is still arriving stands as one line.
    pub holds_a_table: bool,
}

/// What a block is to the one before it, which decides the blank row
/// between them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Text,
    List,
    Other,
}

/// A list item or a quotation: what its first row and its other rows start
/// with.
struct Container {
    first: Vec<Cell>,
    rest: Vec<Cell>,
    first_used: bool,
    is_item: bool,
    /// The block before the next one inside this container.
    previous: Option<Kind>,
}

/// The text of a link or a picture while it is read.
struct Address {
    text_from: usize,
    destination: String,
    title: String,
}

#[derive(Default)]
struct TableDraft {
    table: Table,
    row: Vec<Vec<Cell>>,
    in_head: bool,
    range: Range<usize>,
}

struct Layout<'text> {
    text: &'text str,
    page: &'text Page,
    /// The text is still arriving, so a table at its end is held.
    arriving: bool,
    rows: Vec<Row>,
    last_block_from: usize,
    references: Vec<Range<usize>>,
    holds_a_table: bool,
    containers: Vec<Container>,
    previous_at_top: Option<Kind>,
    /// The next number of each open list; `None` for a bulleted one.
    lists: Vec<Option<u64>>,
    /// The text of the paragraph, heading, item or table cell being read.
    inline: Option<Vec<Cell>>,
    inline_range: Range<usize>,
    strong: usize,
    emphasis: usize,
    heading: bool,
    addresses: Vec<Address>,
    code: Option<(String, String)>,
    html: Option<String>,
    table: Option<TableDraft>,
}

/// The rows of `text`, one block of an answer or several.
pub fn draw(text: &str, page: &Page, arriving: bool) -> Drawn {
    let mut layout = Layout {
        text,
        page,
        arriving,
        rows: Vec::new(),
        last_block_from: 0,
        references: Vec::new(),
        holds_a_table: false,
        containers: Vec::new(),
        previous_at_top: None,
        lists: Vec::new(),
        inline: None,
        inline_range: 0..0,
        strong: 0,
        emphasis: 0,
        heading: false,
        addresses: Vec::new(),
        code: None,
        html: None,
        table: None,
    };
    for (event, range) in Parser::new_ext(text, reader_options()).into_offset_iter() {
        layout.take(event, range);
    }
    layout.end_text();
    Drawn {
        rows: layout.rows,
        last_block_from: layout.last_block_from,
        references: layout.references,
        holds_a_table: layout.holds_a_table,
    }
}

/// Lines of text as they were sent, for what cannot be read as Markdown
/// without losing a word of it (TSC-29).
pub fn as_sent(text: &str, page: &Page) -> Vec<Row> {
    let style = if page.dim { Style::DIM } else { Style::PLAIN };
    let margin = " ".repeat(page.indent);
    let lines: Vec<&str> = text.lines().collect();
    let first = lines.iter().position(|line| !line.trim().is_empty());
    let last = lines.iter().rposition(|line| !line.trim().is_empty());
    let (Some(first), Some(last)) = (first, last) else {
        return Vec::new();
    };
    lines[first..=last]
        .iter()
        .map(|line| {
            let line = printable(line);
            if line.trim().is_empty() {
                return Row::default();
            }
            Row::of(cells_of(
                &format!("{margin}{}", with_tabs_as_spaces(&line)),
                style,
            ))
        })
        .collect()
}

impl Layout<'_> {
    fn text_style(&self) -> Style {
        Style {
            bold: self.strong > 0 || self.heading,
            italic: self.emphasis > 0,
            dim: self.page.dim,
            accent: false,
        }
    }

    /// The text being read; the words of a list item that stand in no
    /// paragraph open one.
    fn open_text(&mut self, range: &Range<usize>) -> &mut Vec<Cell> {
        if self.inline.is_none() {
            self.begin_block(Kind::Text);
            self.inline_range = range.clone();
        }
        self.inline_range.end = self.inline_range.end.max(range.end);
        self.inline.get_or_insert_default()
    }

    /// Text into the paragraph being read, without what would steer the
    /// terminal (TSC-17, TSC-30); a character reference can name such a
    /// character, so this is done after the Markdown is read.
    fn write_inline(&mut self, text: &str, style: Style, range: &Range<usize>) {
        let cells = self.open_text(range);
        for character in printable(text).chars() {
            let character = match character {
                '\n' | '\t' => ' ',
                other => other,
            };
            cells.push(Cell { character, style });
        }
    }

    /// A link is its text and then its address, dim; a picture its
    /// description and its address (TSC-30).
    fn end_address(&mut self) {
        let Some(address) = self.addresses.pop() else {
            return;
        };
        let Some(cells) = &mut self.inline else {
            return;
        };
        let text: String = cells[address.text_from.min(cells.len())..]
            .iter()
            .map(|cell| cell.character)
            .collect();
        let destination = printable(&address.destination).replace(['\n', '\t'], " ");
        let names_itself =
            text == destination || destination.strip_prefix("mailto:") == Some(text.as_str());
        let dim = Style::DIM;
        if !names_itself && !destination.is_empty() {
            if !text.is_empty() {
                cells.push(Cell {
                    character: ' ',
                    style: dim,
                });
            }
            cells.extend(cells_of(&destination, dim));
        }
        if !address.title.is_empty() {
            let title = printable(&address.title).replace(['\n', '\t'], " ");
            cells.extend(cells_of(&format!(" \"{title}\""), dim));
        }
    }

    /// A new block starts: the text before it ends, and a blank row stands
    /// between the two unless a list follows its own item's words.
    fn begin_block(&mut self, kind: Kind) {
        self.end_text();
        self.last_block_from = self.rows.len();
        let (previous, inside_item) = match self.containers.last_mut() {
            Some(container) => (&mut container.previous, container.is_item),
            None => (&mut self.previous_at_top, false),
        };
        let blank_before = match *previous {
            None => false,
            Some(_) => !(inside_item && kind == Kind::List),
        };
        *previous = Some(kind);
        if blank_before {
            self.push_row(Vec::new());
        }
    }

    /// The paragraph, heading or item text being read becomes rows.
    fn end_text(&mut self) {
        if self.table.is_some() {
            return;
        }
        let Some(cells) = self.inline.take() else {
            return;
        };
        if self.arriving && self.is_a_table_that_starts() {
            self.holds_a_table = true;
            self.push_row(table::coming_line(0));
            return;
        }
        let limit = self.text_limit();
        for line in wrap(&cells, limit) {
            self.push_row(line);
        }
    }

    fn end_code(&mut self) {
        let Some((language, code)) = self.code.take() else {
            return;
        };
        let columns = self.rule_columns();
        let language = printable(language.trim()).replace(['\n', '\t'], " ");
        let upper = if language.is_empty() {
            "─".repeat(columns)
        } else {
            let named = format!("── {language} ");
            let fill = columns.saturating_sub(named.chars().count()).max(2);
            format!("{named}{}", "─".repeat(fill))
        };
        self.push_row(cells_of(&upper, Style::DIM));
        let style = if self.page.dim {
            Style::DIM
        } else {
            Style::PLAIN
        };
        let code = printable(&code);
        let lines = code.strip_suffix('\n').unwrap_or(&code);
        if !code.is_empty() {
            for line in lines.split('\n') {
                self.push_row(cells_of(&with_tabs_as_spaces(line), style));
            }
        }
        self.push_row(cells_of(&"─".repeat(columns), Style::DIM));
    }

    fn end_table(&mut self) {
        let Some(draft) = self.table.take() else {
            return;
        };
        if self.arriving && self.reaches_the_end(&draft.range) {
            self.holds_a_table = true;
            self.push_row(table::coming_line(draft.table.body.len()));
            return;
        }
        let limit = self.text_limit();
        for line in table::lines_of(&draft.table, limit) {
            self.push_row(line);
        }
    }

    /// Nothing follows `range` but the rest of its own last line: no blank
    /// line has ended it yet.
    fn reaches_the_end(&self, range: &Range<usize>) -> bool {
        let after = &self.text[range.end.min(self.text.len())..];
        after.trim().is_empty() && !after.contains('\n')
    }

    /// A paragraph of one line that starts with `|`, or of that line and
    /// the start of the line of dashes below it, is a table's header
    /// arriving.
    fn is_a_table_that_starts(&self) -> bool {
        if !self.reaches_the_end(&self.inline_range) {
            return false;
        }
        let source = &self.text[self.inline_range.clone()];
        let mut lines = source.lines().map(str::trim);
        let header = lines.next().unwrap_or_default();
        let dashes = lines.next().unwrap_or_default();
        header.starts_with('|')
            && dashes
                .chars()
                .all(|character| matches!(character, '|' | '-' | ':' | ' '))
            && lines.next().is_none()
    }

    fn prefix_columns(&self) -> usize {
        let containers: usize = self
            .containers
            .iter()
            .map(|container| width_of(&container.rest))
            .sum();
        self.page.indent + containers
    }

    fn text_limit(&self) -> usize {
        self.page
            .text_columns()
            .saturating_sub(self.prefix_columns())
            .max(1)
    }

    fn rule_columns(&self) -> usize {
        self.text_limit().min(RULE_COLUMNS)
    }

    /// One row: the margin, what each open item or quotation starts its
    /// rows with, then `content`. A row without content keeps no space at
    /// its end.
    fn push_row(&mut self, content: Vec<Cell>) {
        let mut cells = cells_of(&" ".repeat(self.page.indent), Style::PLAIN);
        for container in &mut self.containers {
            if container.first_used {
                cells.extend_from_slice(&container.rest);
            } else {
                cells.extend_from_slice(&container.first);
                container.first_used = true;
            }
        }
        if content.is_empty() {
            while cells.last().is_some_and(|cell| cell.character == ' ') {
                cells.pop();
            }
        }
        cells.extend(content);
        self.rows.push(Row::of(cells));
    }
}
