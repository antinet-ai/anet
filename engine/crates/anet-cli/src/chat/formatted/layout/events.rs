//! What each event of the Markdown reader does to the layout (specs/0199,
//! TSC-25 to TSC-27, TSC-30).

use super::{Address, BULLET, Container, Kind, Layout, QUOTE_BAR, TableDraft};
use crate::chat::formatted::row::{Cell, Style, cells_of, with_tabs_as_spaces};
use crate::chat::formatted::table::Table;
use crate::chat::formatted::wrap::HARD_BREAK;
use crate::screen::printable;
use pulldown_cmark::{CodeBlockKind, Event, Tag, TagEnd};
use std::ops::Range;

impl Layout<'_> {
    pub(super) fn take(&mut self, event: Event<'_>, range: Range<usize>) {
        match event {
            Event::Start(tag) => self.start(tag, range),
            Event::End(tag) => self.end(tag),
            Event::Text(text) => {
                if let Some((_, code)) = &mut self.code {
                    code.push_str(&text);
                    return;
                }
                let source = &self.text[range.clone()];
                if source != &*text && source.starts_with('&') {
                    self.references.push(range.clone());
                }
                let style = self.text_style();
                self.write_inline(&text, style, &range);
            }
            Event::Code(code) => {
                let style = Style {
                    accent: true,
                    ..self.text_style()
                };
                self.write_inline(&code, style, &range);
            }
            Event::InlineHtml(html) => {
                let style = self.text_style();
                self.write_inline(&html, style, &range);
            }
            Event::Html(html) => match &mut self.html {
                Some(block) => block.push_str(&html),
                None => {
                    let style = self.text_style();
                    self.write_inline(&html, style, &range);
                }
            },
            Event::SoftBreak => {
                let style = self.text_style();
                self.write_inline(" ", style, &range);
            }
            Event::HardBreak => {
                let style = self.text_style();
                let in_a_cell = self.table.is_some();
                let mark = if in_a_cell { ' ' } else { HARD_BREAK };
                self.open_text(&range).push(Cell {
                    character: mark,
                    style,
                });
            }
            Event::Rule => {
                self.begin_block(Kind::Other);
                let rule = "─".repeat(self.rule_columns());
                self.push_row(cells_of(&rule, Style::DIM));
            }
            // Footnotes, task lists and mathematics are not read (TSC-25),
            // so the reader never gives these.
            Event::FootnoteReference(_)
            | Event::TaskListMarker(_)
            | Event::InlineMath(_)
            | Event::DisplayMath(_) => {}
        }
    }

    fn start(&mut self, tag: Tag<'_>, range: Range<usize>) {
        match tag {
            Tag::Paragraph => {
                self.begin_block(Kind::Text);
                self.inline = Some(Vec::new());
                self.inline_range = range;
            }
            Tag::Heading { .. } => {
                self.begin_block(Kind::Text);
                self.heading = true;
                self.inline = Some(Vec::new());
                self.inline_range = range;
            }
            Tag::BlockQuote(_) => {
                self.begin_block(Kind::Other);
                let bar = cells_of(QUOTE_BAR, Style::DIM);
                self.containers.push(Container {
                    first: bar.clone(),
                    rest: bar,
                    first_used: false,
                    is_item: false,
                    previous: None,
                });
            }
            Tag::List(first_number) => {
                self.begin_block(Kind::List);
                self.lists.push(first_number);
            }
            Tag::Item => {
                self.end_text();
                self.last_block_from = self.rows.len();
                // An item's own number is a mark: the list is numbered
                // from its start, whatever each item wrote.
                let item = &self.text[range.clone()];
                let marker = item.find(char::is_whitespace).unwrap_or(item.len());
                self.references.push(range.start..range.start + marker);
                let marker = match self.lists.last_mut() {
                    Some(Some(number)) => {
                        let marker = format!("{number}. ");
                        *number += 1;
                        marker
                    }
                    _ => BULLET.to_string(),
                };
                let indent = " ".repeat(marker.chars().count());
                self.containers.push(Container {
                    first: cells_of(&marker, Style::DIM),
                    rest: cells_of(&indent, Style::PLAIN),
                    first_used: false,
                    is_item: true,
                    previous: None,
                });
            }
            Tag::CodeBlock(kind) => {
                self.begin_block(Kind::Other);
                let language = match kind {
                    CodeBlockKind::Fenced(language) => language.to_string(),
                    CodeBlockKind::Indented => String::new(),
                };
                self.code = Some((language, String::new()));
            }
            Tag::HtmlBlock => {
                self.begin_block(Kind::Other);
                self.html = Some(String::new());
            }
            Tag::Table(alignments) => {
                self.begin_block(Kind::Other);
                self.table = Some(TableDraft {
                    table: Table {
                        alignments,
                        ..Table::default()
                    },
                    range,
                    ..TableDraft::default()
                });
            }
            Tag::TableHead => {
                if let Some(draft) = &mut self.table {
                    draft.in_head = true;
                }
            }
            Tag::TableRow => {}
            Tag::TableCell => {
                self.inline = Some(Vec::new());
                self.inline_range = range;
            }
            Tag::Emphasis => self.emphasis += 1,
            Tag::Strong => self.strong += 1,
            Tag::Link {
                dest_url, title, ..
            }
            | Tag::Image {
                dest_url, title, ..
            } => {
                let text_from = self.open_text(&range).len();
                self.addresses.push(Address {
                    text_from,
                    destination: dest_url.to_string(),
                    title: title.to_string(),
                });
            }
            // Not read (TSC-25), so the reader never opens these.
            Tag::FootnoteDefinition(_)
            | Tag::DefinitionList
            | Tag::DefinitionListTitle
            | Tag::DefinitionListDefinition
            | Tag::Strikethrough
            | Tag::Superscript
            | Tag::Subscript
            | Tag::MetadataBlock(_) => {}
        }
    }

    fn end(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Paragraph => self.end_text(),
            TagEnd::Heading(_) => {
                self.end_text();
                self.heading = false;
            }
            TagEnd::BlockQuote(_) => {
                self.end_text();
                self.containers.pop();
            }
            TagEnd::List(_) => {
                self.lists.pop();
            }
            TagEnd::Item => {
                self.end_text();
                let marker_unused = self.containers.last().is_some_and(|item| !item.first_used);
                if marker_unused {
                    self.push_row(Vec::new());
                }
                self.containers.pop();
            }
            TagEnd::CodeBlock => self.end_code(),
            TagEnd::HtmlBlock => {
                if let Some(html) = self.html.take() {
                    let style = self.text_style();
                    for line in html.trim_end_matches('\n').split('\n') {
                        self.push_row(cells_of(&with_tabs_as_spaces(&printable(line)), style));
                    }
                }
            }
            TagEnd::Table => self.end_table(),
            TagEnd::TableHead => {
                if let Some(draft) = &mut self.table {
                    draft.table.head = std::mem::take(&mut draft.row);
                    draft.in_head = false;
                }
            }
            TagEnd::TableRow => {
                if let Some(draft) = &mut self.table {
                    let row = std::mem::take(&mut draft.row);
                    draft.table.body.push(row);
                }
            }
            TagEnd::TableCell => {
                let cell = self.inline.take().unwrap_or_default();
                if let Some(draft) = &mut self.table {
                    draft.row.push(cell);
                }
            }
            TagEnd::Emphasis => self.emphasis = self.emphasis.saturating_sub(1),
            TagEnd::Strong => self.strong = self.strong.saturating_sub(1),
            TagEnd::Link | TagEnd::Image => self.end_address(),
            TagEnd::FootnoteDefinition
            | TagEnd::DefinitionList
            | TagEnd::DefinitionListTitle
            | TagEnd::DefinitionListDefinition
            | TagEnd::Strikethrough
            | TagEnd::Superscript
            | TagEnd::Subscript
            | TagEnd::MetadataBlock(_) => {}
        }
    }
}
