//! An answer as rows (specs/0199, TSC-28, TSC-29). The answer is cut into
//! its top-level blocks and each is read by itself, so that a block once
//! followed by another never changes with what arrives later, and the rows
//! of a streamed answer end equal to those of the same answer given whole.

use super::layout::{self, Drawn, Page, reader_options};
use super::open_marks::closed_for_the_moment;
use super::row::Row;
use pulldown_cmark::{Event, Parser, Tag};
use std::collections::HashMap;
use std::ops::Range;

/// One top-level piece of the answer.
struct Block {
    range: Range<usize>,
    /// Text the reader gave no block for, such as the definition of a link
    /// that is used nowhere in its own block: shown as sent.
    unread: bool,
}

/// An answer while it arrives. The rows of its finished blocks are kept
/// from piece to piece, so that each piece costs the reading of the block
/// being written and not of the whole answer.
#[derive(Default)]
pub struct Document {
    /// The terminal's columns the rows were set for.
    columns: usize,
    /// Where the last top-level block of the finished lines starts: all
    /// before it is drawn in the kept rows and never read again.
    finished_bytes: usize,
    /// Every row of the answer as it was last drawn.
    rows: Vec<Row>,
    /// How many of the rows, from the first, belong to finished blocks.
    kept_rows: usize,
    /// The bytes of the answer's finished lines the kept rows were made
    /// for. A line still being written is left out, because its first
    /// characters can look like a block of their own (`#`, `|`) and then
    /// turn out to continue the block above.
    finished_lines: usize,
    settled: usize,
}

impl Document {
    /// Draws `answer`, which holds everything given to this document before
    /// and may hold more. While it is `arriving`, the block at its end is
    /// drawn as if every mark still open were closed there, and a table at
    /// its end is held as one line. Returns how many rows can no longer
    /// change, whatever arrives next: those above the paragraph, list item
    /// or other block that the finished lines of the answer end in.
    pub fn draw(&mut self, answer: &str, page: &Page, arriving: bool) -> usize {
        if self.columns != page.columns {
            *self = Self {
                columns: page.columns,
                ..Self::default()
            };
        }
        let finished_lines = answer.rfind('\n').map_or(0, |at| at + 1);
        if arriving && finished_lines != self.finished_lines {
            self.keep_finished_blocks(&answer[..finished_lines], page);
        }
        self.rows.truncate(self.kept_rows);
        let open = &answer[self.finished_bytes..];
        let open = if arriving {
            without_a_row_just_begun(open)
        } else {
            open
        };
        let blocks = top_level_blocks(open);
        for (index, block) in blocks.iter().enumerate() {
            let is_last = index + 1 == blocks.len();
            let drawn = draw_block(&open[block.range.clone()], block, page, arriving && is_last);
            append_block(&mut self.rows, drawn.rows);
        }
        if arriving {
            self.settled.min(self.rows.len())
        } else {
            self.rows.len()
        }
    }

    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// The rows of finished blocks, which no later drawing changes.
    pub fn kept_rows(&self) -> usize {
        self.kept_rows
    }

    /// Draws for good every block of the finished lines but the last, which
    /// lines still to come can change, and counts the rows of that last one
    /// that stand above its own last paragraph or item.
    fn keep_finished_blocks(&mut self, finished: &str, page: &Page) {
        let unkept = &finished[self.finished_bytes..];
        let blocks = top_level_blocks(unkept);
        let Some((last, before_it)) = blocks.split_last() else {
            self.finished_lines = finished.len();
            return;
        };
        self.rows.truncate(self.kept_rows);
        for block in before_it {
            let drawn = draw_block(&unkept[block.range.clone()], block, page, false);
            append_block(&mut self.rows, drawn.rows);
        }
        self.kept_rows = self.rows.len();
        let drawn = draw_block(&unkept[last.range.clone()], last, page, true);
        let separator = usize::from(self.kept_rows > 0);
        self.settled = if drawn.rows.is_empty() || drawn.last_block_from == 0 {
            self.kept_rows
        } else {
            self.kept_rows + separator + drawn.last_block_from
        };
        self.finished_bytes += last.range.start;
        self.finished_lines = finished.len();
    }
}

/// The rows of a finished answer.
#[cfg(any(test, fuzzing))]
pub fn draw_whole(answer: &str, page: &Page) -> Vec<Row> {
    let mut document = Document::default();
    document.draw(answer, page, false);
    document.rows
}

fn draw_block(text: &str, block: &Block, page: &Page, still_written: bool) -> Drawn {
    if block.unread {
        unread(text, page)
    } else if still_written {
        draw_arriving(text, page)
    } else {
        draw_kept(text, page, false)
    }
}

/// One blank row stands between two blocks.
fn append_block(rows: &mut Vec<Row>, block: Vec<Row>) {
    if block.is_empty() {
        return;
    }
    if !rows.is_empty() {
        rows.push(Row::default());
    }
    rows.extend(block);
}

/// A last line that so far holds only the bar a table's row starts with is
/// read once more of it has arrived: alone it is no row yet, and the table
/// above it would be drawn whole and then taken back.
fn without_a_row_just_begun(answer: &str) -> &str {
    let last_line_from = answer.rfind('\n').map_or(0, |at| at + 1);
    if answer[last_line_from..].trim() == "|" {
        &answer[..last_line_from]
    } else {
        answer
    }
}

fn unread(text: &str, page: &Page) -> Drawn {
    Drawn {
        rows: layout::as_sent(text, page),
        last_block_from: 0,
        references: Vec::new(),
        holds_a_table: false,
    }
}

/// The last block while the answer arrives: its open marks closed for the
/// moment.
fn draw_arriving(text: &str, page: &Page) -> Drawn {
    match text_still_written(text) {
        Some(from) => {
            let settled = format!("{}{}", &text[..from], closed_for_the_moment(&text[from..]));
            draw_kept(&settled, page, true)
        }
        None => draw_kept(text, page, true),
    }
}

/// `text` set as Markdown, or as it was sent where setting it would lose
/// one of its letters (TSC-29): a cell beyond a table's columns or a link's
/// definition would otherwise vanish.
fn draw_kept(text: &str, page: &Page, arriving: bool) -> Drawn {
    let drawn = layout::draw(text, page, arriving);
    if drawn.holds_a_table || keeps_every_letter(text, &drawn) {
        return drawn;
    }
    unread(text, page)
}

fn keeps_every_letter(text: &str, drawn: &Drawn) -> bool {
    let mut owed: HashMap<char, i64> = HashMap::new();
    for (offset, character) in text.char_indices() {
        let in_a_reference = drawn
            .references
            .iter()
            .any(|reference| reference.contains(&offset));
        if character.is_alphanumeric() && !in_a_reference {
            *owed.entry(character).or_default() += 1;
        }
    }
    for cell in drawn.rows.iter().flat_map(|row| &row.cells) {
        if let Some(count) = owed.get_mut(&cell.character) {
            *count -= 1;
        }
    }
    owed.values().all(|count| *count <= 0)
}

/// Where the paragraph, heading or item text at the end of `text` starts,
/// if text is still being written there: it has not been ended by a blank
/// line, and it is no code, table or HTML, whose marks mean nothing.
fn text_still_written(text: &str) -> Option<usize> {
    let written = text.trim_end();
    let ended_by_a_blank_line = text[written.len()..].matches('\n').count() > 1;
    if ended_by_a_blank_line {
        return None;
    }
    let mut last_text_block: Option<Range<usize>> = None;
    let mut inside_item: Vec<Range<usize>> = Vec::new();
    for (event, range) in Parser::new_ext(text, reader_options()).into_offset_iter() {
        match event {
            Event::Start(Tag::Paragraph | Tag::Heading { .. }) => {
                last_text_block = Some(range);
            }
            Event::Start(Tag::Item) => inside_item.push(range),
            Event::End(pulldown_cmark::TagEnd::Item) => {
                inside_item.pop();
            }
            Event::Start(Tag::CodeBlock(_) | Tag::HtmlBlock | Tag::Table(_)) | Event::Rule => {
                last_text_block = None;
            }
            // The words of a tight list item stand in no paragraph.
            Event::Text(_) | Event::Code(_) | Event::InlineHtml(_) => {
                let covered = last_text_block
                    .as_ref()
                    .is_some_and(|block| block.contains(&range.start));
                if !covered && let Some(item) = inside_item.last() {
                    last_text_block = Some(range.start..item.end);
                }
            }
            _ => {}
        }
    }
    let block = last_text_block?;
    (block.end >= written.len()).then_some(block.start)
}

/// The answer's top-level blocks in order, each from the start of its first
/// line; the last one runs to the end of the answer.
fn top_level_blocks(answer: &str) -> Vec<Block> {
    let mut read: Vec<Range<usize>> = Vec::new();
    let mut depth = 0usize;
    for (event, range) in Parser::new_ext(answer, reader_options()).into_offset_iter() {
        match event {
            Event::Start(_) => {
                if depth == 0 {
                    read.push(range);
                }
                depth += 1;
            }
            Event::End(_) => depth = depth.saturating_sub(1),
            _ if depth == 0 => read.push(range),
            _ => {}
        }
    }
    let mut blocks = Vec::new();
    let mut covered = 0;
    for range in read {
        let line_start = answer[..range.start].rfind('\n').map_or(0, |at| at + 1);
        let start = line_start.max(covered);
        push_unread(&mut blocks, answer, covered..start);
        let end = range.end.max(start);
        blocks.push(Block {
            range: start..end,
            unread: false,
        });
        covered = end;
    }
    push_unread(&mut blocks, answer, covered..answer.len());
    if let Some(last) = blocks.last_mut() {
        last.range.end = answer.len();
    }
    blocks
}

fn push_unread(blocks: &mut Vec<Block>, answer: &str, range: Range<usize>) {
    if !answer[range.clone()].trim().is_empty() {
        blocks.push(Block {
            range,
            unread: true,
        });
    }
}
