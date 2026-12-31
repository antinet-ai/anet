//! A terminal's main screen, for tests: what stands on it, scrolled-away
//! rows included, after the bytes a writer sent. It knows what the chat
//! sends: text that wraps at the last column, line ends, the cursor moved
//! up, erasing, and styles.

use unicode_width::UnicodeWidthChar;

const TAB_STOP: usize = 8;
/// What stands in the second cell of a character two columns wide.
const SECOND_HALF: char = '\u{0}';

/// A character and the styles it was written under: bold 1, dim 2, italic
/// 4, the accent 8.
pub type Shown = (char, u8);

pub struct TestTerminal {
    columns: usize,
    rows: usize,
    lines: Vec<Vec<Option<Shown>>>,
    row: usize,
    column: usize,
    style: u8,
    /// The lowest row the cursor has stood on; the screen's last row.
    lowest_row: usize,
    first_row_touched: Option<usize>,
}

impl TestTerminal {
    pub fn new(columns: usize, rows: usize) -> Self {
        Self {
            columns,
            rows,
            lines: vec![Vec::new()],
            row: 0,
            column: 0,
            style: 0,
            lowest_row: 0,
            first_row_touched: None,
        }
    }

    pub fn write(&mut self, bytes: &str) {
        let mut characters = bytes.chars();
        while let Some(character) = characters.next() {
            match character {
                '\x1b' => self.escape(&mut characters),
                '\n' => {
                    self.move_to_row(self.row + 1);
                    self.column = 0;
                }
                '\r' => self.column = 0,
                '\t' => {
                    self.column = ((self.column / TAB_STOP + 1) * TAB_STOP).min(self.columns - 1);
                }
                other => self.print(other),
            }
        }
    }

    /// The topmost row written or erased since this was last asked.
    pub fn take_first_row_touched(&mut self) -> Option<usize> {
        self.first_row_touched.take()
    }

    /// Every row from the first, without the blank cells and rows at the
    /// ends.
    pub fn screen(&self) -> Vec<Vec<Shown>> {
        let mut screen: Vec<Vec<Shown>> = self
            .lines
            .iter()
            .map(|line| {
                let mut cells: Vec<Shown> =
                    line.iter().map(|cell| cell.unwrap_or((' ', 0))).collect();
                while cells.last().is_some_and(|(character, _)| *character == ' ') {
                    cells.pop();
                }
                cells
            })
            .collect();
        while screen.last().is_some_and(Vec::is_empty) {
            screen.pop();
        }
        screen
    }

    pub fn text(&self) -> String {
        let lines: Vec<String> = self
            .screen()
            .iter()
            .map(|line| {
                line.iter()
                    .map(|(character, _)| *character)
                    .filter(|character| *character != SECOND_HALF)
                    .collect()
            })
            .collect();
        lines.join("\n")
    }

    pub fn cursor(&self) -> (usize, usize) {
        (self.row, self.column)
    }

    fn top_row(&self) -> usize {
        (self.lowest_row + 1).saturating_sub(self.rows)
    }

    fn move_to_row(&mut self, row: usize) {
        self.row = row;
        self.lowest_row = self.lowest_row.max(row);
        while self.lines.len() <= row {
            self.lines.push(Vec::new());
        }
    }

    fn touch(&mut self) {
        let touched = self
            .first_row_touched
            .map_or(self.row, |row| row.min(self.row));
        self.first_row_touched = Some(touched);
    }

    fn print(&mut self, character: char) {
        let width = character.width().unwrap_or(0);
        if width == 0 {
            return;
        }
        if self.column + width > self.columns {
            self.move_to_row(self.row + 1);
            self.column = 0;
        }
        self.touch();
        let line = &mut self.lines[self.row];
        while line.len() < self.column + width {
            line.push(None);
        }
        line[self.column] = Some((character, self.style));
        for covered in 1..width {
            line[self.column + covered] = Some((SECOND_HALF, self.style));
        }
        self.column += width;
    }

    fn escape(&mut self, characters: &mut std::str::Chars<'_>) {
        assert_eq!(characters.next(), Some('['), "only CSI escapes are written");
        let mut parameters = String::new();
        let last = loop {
            let character = characters.next().expect("an escape ends");
            if character.is_ascii_alphabetic() {
                break character;
            }
            parameters.push(character);
        };
        match last {
            'm' => {
                let set = parameters
                    .strip_prefix('0')
                    .unwrap_or_else(|| panic!("a style is set from a reset: {parameters:?}"));
                self.style = 0;
                for parameter in set.replace("38;5;166", "accent").split(';') {
                    self.style |= match parameter {
                        "" => 0,
                        "1" => 1,
                        "2" => 2,
                        "3" => 4,
                        "accent" => 8,
                        other => panic!("a style this terminal does not know: {other:?}"),
                    };
                }
            }
            'A' => {
                let up: usize = parameters.parse().expect("how many rows up");
                self.row = self.row.saturating_sub(up).max(self.top_row());
                self.column = self.column.min(self.columns - 1);
            }
            'J' => {
                assert!(parameters.is_empty(), "only erasing below is used");
                self.touch();
                self.lines[self.row].truncate(self.column);
                for line in &mut self.lines[self.row + 1..] {
                    line.clear();
                }
            }
            'K' => {
                self.touch();
                match parameters.as_str() {
                    "" => self.lines[self.row].truncate(self.column),
                    "2" => self.lines[self.row].clear(),
                    other => panic!("an erase this terminal does not know: {other:?}"),
                }
            }
            'h' | 'l' => assert_eq!(parameters, "?25", "only the cursor is hidden and shown"),
            other => panic!("an escape this terminal does not know: {other:?}"),
        }
    }
}
