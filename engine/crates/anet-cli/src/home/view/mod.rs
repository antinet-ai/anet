//! The screen drawn from its state into a buffer of cells (specs/0199,
//! TSC-3, TSC-4, TSC-6, TSC-19, TSC-33): the header with the mark, a table
//! at the left, two cards at the right, and one line of keys.

mod cards;
mod header;
pub mod keys;
mod tables;
#[cfg(test)]
pub(crate) mod tests;

use super::state::{Card, Focus, State, View};
use crate::screen::{Accent, printable};
use ratatui_core::buffer::Buffer;
use ratatui_core::layout::Rect;
use ratatui_core::style::{Color, Modifier, Style};
use unicode_width::UnicodeWidthStr;

/// The orange of the screen: colour 166 of the 256 (TSC-6).
const ACCENT_COLOUR: Color = Color::Indexed(166);
/// Below this width the two cards stand below the table (TSC-19).
const WIDE_FROM_COLUMNS: u16 = 100;
/// The width of the cards at the right of a wide screen.
const SIDE_COLUMNS: u16 = 43;
/// The rows of a card at the right, its edge included.
const SIDE_CARD_ROWS: u16 = 6;
/// From this height the whole mark is drawn; below it the small one
/// (TSC-24).
pub const WHOLE_MARK_FROM_ROWS: u16 = 26;

/// The styles the screen may use, and no others (TSC-6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Paint {
    pub accent: Accent,
    /// False under `NO_COLOR`: no colour is written, only bold, dim and the
    /// selected row.
    pub colours: bool,
}

impl Paint {
    pub fn plain(self) -> Style {
        Style::default()
    }

    pub fn bold(self) -> Style {
        Style::default().add_modifier(Modifier::BOLD)
    }

    pub fn dim(self) -> Style {
        Style::default().add_modifier(Modifier::DIM)
    }

    /// The edge and title of the card in focus and the key letters.
    pub fn accent(self) -> Style {
        match (self.colours, self.accent) {
            (true, Accent::Orange) => Style::default().fg(ACCENT_COLOUR),
            (true, Accent::Bold) | (false, _) => self.bold(),
        }
    }

    /// The selected row: the accent as its ground, by exchanging the two
    /// colours of the cell, since the terminal's own ground is not known.
    pub fn selected(self) -> Style {
        self.accent()
            .add_modifier(Modifier::REVERSED | Modifier::BOLD)
    }

    fn state(self, colour: Color) -> Style {
        if self.colours {
            Style::default().fg(colour)
        } else {
            Style::default()
        }
    }

    /// What runs or succeeded.
    pub fn green(self) -> Style {
        self.state(Color::Green)
    }

    /// What needs the person's attention.
    pub fn yellow(self) -> Style {
        self.state(Color::Yellow)
    }

    /// A failure or a refusal.
    pub fn red(self) -> Style {
        self.state(Color::Red)
    }
}

/// Text written into the buffer, cleaned first: nothing from the service, a
/// model file or the catalog can steer the terminal from here (TSC-17).
pub struct Canvas<'buffer> {
    buffer: &'buffer mut Buffer,
    pub paint: Paint,
}

impl Canvas<'_> {
    /// Writes `text` from a column on and returns the column after it.
    /// What does not fit before `until` is cut with an ellipsis.
    pub fn put(&mut self, column: u16, row: u16, until: u16, text: &str, style: Style) -> u16 {
        let area = self.buffer.area;
        let until = until.min(area.right());
        if row >= area.bottom() || column >= until {
            return column;
        }
        let cleaned = printable(text).replace(['\n', '\t'], " ");
        let room = usize::from(until - column);
        let shown = if cleaned.width() > room {
            let mut cut = String::new();
            for character in cleaned.chars() {
                if cut.width() + character.to_string().width() + 1 > room {
                    break;
                }
                cut.push(character);
            }
            cut.push('…');
            cut
        } else {
            cleaned
        };
        self.buffer.set_string(column, row, &shown, style);
        column + u16::try_from(shown.width()).unwrap_or(u16::MAX)
    }

    /// Writes `text` so that it ends before `right`.
    pub fn put_right(&mut self, right: u16, row: u16, from: u16, text: &str, style: Style) {
        let cleaned = printable(text).replace(['\n', '\t'], " ");
        let width = u16::try_from(cleaned.width()).unwrap_or(u16::MAX);
        let column = right.saturating_sub(width).max(from);
        self.put(column, row, right, &cleaned, style);
    }

    /// One thin rounded edge with the title set into it (TSC-33). The card
    /// in focus has its edge and title in the accent.
    pub fn card(&mut self, area: Rect, title: &str, focused: bool) {
        if area.width < 6 || area.height < 2 {
            return;
        }
        let (edge, title_style) = if focused {
            (
                self.paint.accent(),
                self.paint.accent().add_modifier(Modifier::BOLD),
            )
        } else {
            (self.paint.dim(), self.paint.bold())
        };
        let (left, right) = (area.x, area.right() - 1);
        let (top, bottom) = (area.y, area.bottom() - 1);
        self.put(left, top, area.right(), "╭─ ", edge);
        let after_title = self.put(left + 3, top, right - 2, title, title_style);
        let rule = "─".repeat(usize::from(right.saturating_sub(after_title + 1)));
        self.put(after_title, top, area.right(), &format!(" {rule}╮"), edge);
        for row in top + 1..bottom {
            self.put(left, row, area.right(), "│", edge);
            self.put(right, row, area.right(), "│", edge);
        }
        let floor = "─".repeat(usize::from(area.width - 2));
        self.put(left, bottom, area.right(), &format!("╰{floor}╯"), edge);
    }

    /// Gives a row of the selected look from `from` to before `until`.
    pub fn select_row(&mut self, row: u16, from: u16, until: u16) {
        let style = self.paint.selected();
        for column in from..until.min(self.buffer.area.right()) {
            self.buffer[(column, row)].set_style(style);
        }
    }
}

/// Where each part of the screen stands at a size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Places {
    pub header_rows: u16,
    pub table: Rect,
    pub upper_card: Rect,
    pub lower_card: Rect,
    pub key_row: u16,
}

impl Places {
    pub fn of(columns: u16, rows: u16) -> Self {
        let header_rows = if rows >= WHOLE_MARK_FROM_ROWS { 11 } else { 6 };
        let body_top = header_rows + 1;
        let key_row = rows - 1;
        let body_rows = key_row.saturating_sub(1).saturating_sub(body_top);
        if columns >= WIDE_FROM_COLUMNS {
            let table_columns = columns - SIDE_COLUMNS - 3;
            let side = table_columns + 2;
            let upper_rows = SIDE_CARD_ROWS.min(body_rows);
            return Self {
                header_rows,
                table: Rect::new(1, body_top, table_columns, body_rows),
                upper_card: Rect::new(side, body_top, SIDE_COLUMNS, upper_rows),
                lower_card: Rect::new(
                    side,
                    body_top + upper_rows,
                    SIDE_COLUMNS,
                    body_rows - upper_rows,
                ),
                key_row,
            };
        }
        let card_rows = SIDE_CARD_ROWS.min(body_rows / 2);
        let table_rows = body_rows - card_rows;
        let half = (columns - 2) / 2;
        let cards_top = body_top + table_rows;
        Self {
            header_rows,
            table: Rect::new(1, body_top, columns - 2, table_rows),
            upper_card: Rect::new(1, cards_top, half, card_rows),
            lower_card: Rect::new(1 + half, cards_top, columns - 2 - half, card_rows),
            key_row,
        }
    }
}

/// Draws the whole screen.
pub fn draw(state: &State, paint: Paint, buffer: &mut Buffer) {
    let area = buffer.area;
    let mut canvas = Canvas { buffer, paint };
    // Judged by the cells there are to draw on, whatever the state was
    // last told of the terminal's size.
    let too_small = area.width < super::state::MIN_COLUMNS || area.height < super::state::MIN_ROWS;
    if too_small {
        let needs = format!(
            "anet needs {} columns and {} rows; this terminal has {} and {}",
            super::state::MIN_COLUMNS,
            super::state::MIN_ROWS,
            area.width,
            area.height
        );
        canvas.put(0, 0, area.width, &needs, paint.plain());
        return;
    }
    let places = Places::of(area.width, area.height);
    header::draw(&mut canvas, state, places.header_rows);
    if state.card == Card::Keys {
        let whole = Rect::new(
            1,
            places.table.y,
            area.width - 2,
            places.key_row - 1 - places.table.y,
        );
        keys::draw_every_key(&mut canvas, state, whole);
    } else {
        let dialog_open = !matches!(state.card, Card::Resting);
        let table_focused = state.focus == Focus::Table && !dialog_open;
        match state.view {
            View::Models => tables::draw_models(&mut canvas, state, places.table, table_focused),
            View::Catalog => tables::draw_catalog(&mut canvas, state, places.table, table_focused),
            View::Connections => {
                tables::draw_connections(&mut canvas, state, places.table, table_focused);
            }
        }
        cards::draw_upper(&mut canvas, state, places.upper_card);
        cards::draw_activity(&mut canvas, state, places.lower_card);
    }
    keys::draw_line(&mut canvas, state, places.key_row);
}

/// A file's size as the screen writes it: the figure and its unit apart, so
/// that the figure can stand plain and the unit dim (TSC-33).
pub fn file_size_parts(bytes: u64) -> (String, &'static str) {
    const GIGABYTE: f64 = 1e9;
    const MEGABYTE: f64 = 1e6;
    let bytes = bytes as f64;
    if bytes >= GIGABYTE / 10.0 {
        (format!("{:.1}", bytes / GIGABYTE), "GB")
    } else {
        (format!("{:.0}", bytes / MEGABYTE), "MB")
    }
}

/// Memory as computers are sold with it, in units of 2^30 bytes: a whole
/// number of them without a decimal.
pub fn memory_parts(bytes: u64) -> (String, &'static str) {
    const GIBIBYTE: u64 = 1 << 30;
    if bytes.is_multiple_of(GIBIBYTE) {
        return ((bytes / GIBIBYTE).to_string(), "GB");
    }
    (format!("{:.1}", bytes as f64 / GIBIBYTE as f64), "GB")
}
