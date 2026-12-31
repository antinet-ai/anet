//! One row of a formatted answer as it stands on the terminal (specs/0199,
//! TSC-25): its characters, each with its style, and how the row is written
//! and how many terminal rows it takes.

use crate::screen::Accent;
use unicode_width::UnicodeWidthChar;

/// Where the terminal's own tab stops stand.
const TAB_STOP: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct Style {
    pub bold: bool,
    pub dim: bool,
    pub italic: bool,
    /// The one accent colour (TSC-6): inline code and the prompt mark.
    pub accent: bool,
}

impl Style {
    pub const PLAIN: Self = Self {
        bold: false,
        dim: false,
        italic: false,
        accent: false,
    };
    pub const BOLD: Self = Self {
        bold: true,
        ..Self::PLAIN
    };
    pub const DIM: Self = Self {
        dim: true,
        ..Self::PLAIN
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Cell {
    pub character: char,
    pub style: Style,
}

/// How rows reach this terminal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Look {
    /// Escapes are allowed (TCH-4); without them only the layout is kept
    /// (TSC-32).
    pub styled: bool,
    pub accent: Accent,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Hash)]
pub struct Row {
    pub cells: Vec<Cell>,
}

impl Row {
    pub fn of(cells: Vec<Cell>) -> Self {
        Self { cells }
    }

    #[cfg(test)]
    pub fn text(&self) -> String {
        self.cells.iter().map(|cell| cell.character).collect()
    }

    /// The rows of the terminal this row takes at `columns`. A row we
    /// wrapped takes one; a line of code is never wrapped by us (TSC-26), so
    /// the terminal wraps a long one, as it also does a word wider than the
    /// terminal.
    pub fn terminal_rows(&self, columns: usize) -> usize {
        let columns = columns.max(1);
        let mut rows = 1;
        let mut column = 0;
        for cell in &self.cells {
            if cell.character == '\t' {
                column = ((column / TAB_STOP + 1) * TAB_STOP).min(columns - 1);
                continue;
            }
            let width = cell.character.width().unwrap_or(0);
            if width == 0 {
                continue;
            }
            if column + width > columns {
                rows += 1;
                column = 0;
            }
            column += width;
        }
        rows
    }

    /// The row as bytes for the terminal, from cell `from` on. Each run of
    /// one style is set from a reset, so nothing depends on what was written
    /// before, and the row ends with every style off.
    pub fn write_from(&self, from: usize, look: Look, out: &mut String) {
        let mut current = RESET.to_string();
        for cell in &self.cells[from..] {
            if look.styled {
                let escape = escape_for(cell.style, look.accent);
                if escape != current {
                    out.push_str(&escape);
                    current = escape;
                }
            }
            out.push(cell.character);
        }
        if current != RESET {
            out.push_str(RESET);
        }
    }
}

pub const RESET: &str = "\x1b[0m";
/// Colour 166 of the 256 every current terminal draws the same (TSC-6).
const ACCENT_COLOUR: &str = ";38;5;166";

/// The escape that sets `style` and nothing else.
pub fn escape_for(style: Style, accent: Accent) -> String {
    let mut escape = String::from("\x1b[0");
    let accent_is_bold = style.accent && accent == Accent::Bold;
    if style.bold || accent_is_bold {
        escape.push_str(";1");
    }
    if style.dim {
        escape.push_str(";2");
    }
    if style.italic {
        escape.push_str(";3");
    }
    if style.accent && accent == Accent::Orange {
        escape.push_str(ACCENT_COLOUR);
    }
    escape.push('m');
    escape
}

/// A line that is shown as it was sent, with each tab as the spaces to its
/// next stop, counted from the start of the line. A tab itself is not
/// written: where one lands on the terminal's last column, the terminal
/// writes the next character over the one before it (found by the fuzz
/// target `formatted_answer`).
pub fn with_tabs_as_spaces(line: &str) -> String {
    let mut shown = String::new();
    let mut column = 0;
    for character in line.chars() {
        if character == '\t' {
            let spaces = TAB_STOP - column % TAB_STOP;
            shown.push_str(&" ".repeat(spaces));
            column += spaces;
        } else {
            shown.push(character);
            column += character.width().unwrap_or(0);
        }
    }
    shown
}

/// The columns `cells` take on one line.
pub fn width_of(cells: &[Cell]) -> usize {
    cells
        .iter()
        .map(|cell| cell.character.width().unwrap_or(0))
        .sum()
}

pub fn cells_of(text: &str, style: Style) -> Vec<Cell> {
    text.chars()
        .map(|character| Cell { character, style })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORANGE: Look = Look {
        styled: true,
        accent: Accent::Orange,
    };

    fn written(row: &Row, look: Look) -> String {
        let mut out = String::new();
        row.write_from(0, look, &mut out);
        out
    }

    #[test]
    fn a_row_sets_each_style_from_a_reset_and_ends_plain() {
        let mut cells = cells_of("a ", Style::PLAIN);
        cells.extend(cells_of("b", Style::BOLD));
        cells.extend(cells_of(
            "c",
            Style {
                accent: true,
                ..Style::PLAIN
            },
        ));
        let row = Row::of(cells);
        assert_eq!(
            written(&row, ORANGE),
            "a \x1b[0;1mb\x1b[0;38;5;166mc\x1b[0m"
        );
        let bold_accent = Look {
            styled: true,
            accent: Accent::Bold,
        };
        assert_eq!(written(&row, bold_accent), "a \x1b[0;1mbc\x1b[0m");
        let plain = Look {
            styled: false,
            accent: Accent::Orange,
        };
        assert_eq!(written(&row, plain), "a bc");
    }

    #[test]
    fn a_long_line_counts_the_rows_the_terminal_wraps_it_to() {
        let row = |text: &str| Row::of(cells_of(text, Style::PLAIN));
        assert_eq!(row("").terminal_rows(10), 1);
        assert_eq!(row("0123456789").terminal_rows(10), 1);
        assert_eq!(row("01234567890").terminal_rows(10), 2);
        assert_eq!(row(&"x".repeat(30)).terminal_rows(10), 3);
        assert_eq!(
            row("123456789日").terminal_rows(10),
            2,
            "a wide character that does not fit moves down whole"
        );
        assert_eq!(
            row("\t\t\txy").terminal_rows(10),
            2,
            "a tab stops at the last column, and one character still fits there"
        );
    }
}
