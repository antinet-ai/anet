//! An answer written to the terminal's main screen while it arrives
//! (specs/0199, TSC-28). The whole answer is read again at each piece, and
//! only the rows from the first one that differs are written again; that
//! row lies in the block being written, whose rows are still on the screen.

use super::document::Document;
use super::layout::Page;
use super::row::{Look, Row};
use crate::screen::{TerminalSize, printable};
use std::io::{self, Write};

const ERASE_TO_THE_END_OF_THE_SCREEN: &str = "\x1b[J";

pub struct AnswerWriter {
    look: Look,
    indent: usize,
    dim: bool,
    /// The answer as the service sent it so far.
    answer: String,
    /// The rows that stand on the terminal.
    shown: Vec<Row>,
    /// The cursor stands at the start of an empty line; otherwise at the
    /// end of the last row shown.
    at_line_start: bool,
    /// The columns the shown rows were written at.
    columns: usize,
    /// Rows before this one can no longer be reached: the terminal was
    /// resized and has laid them out again in its own way.
    reachable_from: usize,
    document: Document,
    /// The rows that could no longer change at the last drawing.
    settled: usize,
}

impl AnswerWriter {
    /// A writer whose rows start `indent` columns in; `dim` draws
    /// reasoning.
    pub fn new(look: Look, indent: usize, dim: bool) -> Self {
        Self {
            look,
            indent,
            dim,
            answer: String::new(),
            shown: Vec::new(),
            at_line_start: true,
            columns: 0,
            reachable_from: 0,
            document: Document::default(),
            settled: 0,
        }
    }

    /// The terminal rows that stand above the block being written, as of
    /// the last piece.
    #[cfg(test)]
    pub fn settled_terminal_rows(&self) -> usize {
        self.document.rows()[..self.settled]
            .iter()
            .map(|row| row.terminal_rows(self.columns))
            .sum()
    }

    /// The next piece of the answer.
    pub fn piece(
        &mut self,
        out: &mut impl Write,
        text: &str,
        size: TerminalSize,
    ) -> io::Result<()> {
        // What steers a terminal is taken out before the text is read as
        // Markdown too, so that no such character decides where a block
        // ends (found by the fuzz target `formatted_answer`).
        self.answer.push_str(&printable(text));
        self.bring_up_to_date(out, size, true)
    }

    /// The answer has ended, however it ended: it is drawn as the same
    /// answer given whole, and the cursor is left at the start of a line.
    pub fn finish(&mut self, out: &mut impl Write, size: TerminalSize) -> io::Result<()> {
        self.bring_up_to_date(out, size, false)?;
        if !self.at_line_start {
            out.write_all(b"\n")?;
            self.at_line_start = true;
        }
        out.flush()
    }

    fn bring_up_to_date(
        &mut self,
        out: &mut impl Write,
        size: TerminalSize,
        arriving: bool,
    ) -> io::Result<()> {
        let page = Page {
            columns: size.columns,
            indent: self.indent,
            dim: self.dim,
        };
        let mut document = std::mem::take(&mut self.document);
        let kept_before = document.kept_rows();
        let settled = document.draw(&self.answer, &page, arriving);
        let rows = document.rows();
        let mut bytes = String::new();
        if !self.look.styled {
            self.append_settled_rows(&rows[..settled], &mut bytes);
        } else if self.columns != size.columns && !self.shown.is_empty() {
            self.start_again_below(rows, settled, &mut bytes);
        } else {
            self.write_what_differs(rows, kept_before, size, &mut bytes);
        }
        self.document = document;
        self.settled = settled;
        self.columns = size.columns;
        if bytes.is_empty() {
            return Ok(());
        }
        out.write_all(bytes.as_bytes())?;
        out.flush()
    }

    /// Without escapes nothing written can be changed (TSC-32), so a block
    /// is written once it can no longer change: when the next one has
    /// started, or the answer has ended.
    fn append_settled_rows(&mut self, settled: &[Row], bytes: &mut String) {
        // A block that was written and then turns out to read otherwise is
        // written again below from where it differs, so that a row may
        // stand twice and none is ever left out.
        let same = self
            .shown
            .iter()
            .zip(settled)
            .take_while(|(shown, settled)| shown == settled)
            .count();
        self.shown.truncate(same);
        for row in settled.iter().skip(same) {
            row.write_from(0, self.look, bytes);
            bytes.push('\n');
            self.shown.push(row.clone());
        }
    }

    /// After a resize the rows above have been laid out again by the
    /// terminal and where they stand is not known, so the block being
    /// written is written once more below them, at the new width.
    fn start_again_below(&mut self, rows: &[Row], settled: usize, bytes: &mut String) {
        self.reachable_from = settled;
        self.shown = rows.to_vec();
        self.append_rows(settled, bytes);
    }

    /// Writes again from the first row that differs from what is shown.
    /// The first `kept_before` rows were of finished blocks at the last
    /// drawing already, so they are the same and are not compared.
    fn write_what_differs(
        &mut self,
        rows: &[Row],
        kept_before: usize,
        size: TerminalSize,
        bytes: &mut String,
    ) {
        let shown = self.shown.len();
        let compared_from = kept_before.min(shown).min(rows.len());
        let same = compared_from
            + self.shown[compared_from..]
                .iter()
                .zip(&rows[compared_from..])
                .take_while(|(old, new)| old == new)
                .count();
        if same == shown {
            self.shown.extend_from_slice(&rows[same..]);
            self.append_rows(same, bytes);
            return;
        }
        let last = shown - 1;
        let grows_its_last_row = same == last
            && !self.at_line_start
            && rows
                .get(last)
                .is_some_and(|new| new.cells.starts_with(&self.shown[last].cells));
        if grows_its_last_row {
            rows[last].write_from(self.shown[last].cells.len(), self.look, bytes);
            self.show_from(same, rows);
            self.append_rows(shown, bytes);
            return;
        }
        let rows_below_cursor = usize::from(self.at_line_start);
        let mut from = shown;
        let mut rows_up = rows_below_cursor;
        while from > same.max(self.reachable_from) {
            let taller = rows_up + self.shown[from - 1].terminal_rows(size.columns);
            if taller > size.rows {
                break;
            }
            rows_up = taller;
            from -= 1;
        }
        self.show_from(same, rows);
        if from == shown {
            // Nothing that changed is still on the screen: those rows keep
            // what they showed, and what is new goes below.
            self.append_rows(shown, bytes);
            return;
        }
        let cursor_rows_up = rows_up - 1;
        if cursor_rows_up > 0 {
            bytes.push_str(&format!("\x1b[{cursor_rows_up}A"));
        }
        bytes.push('\r');
        bytes.push_str(ERASE_TO_THE_END_OF_THE_SCREEN);
        self.at_line_start = true;
        self.append_rows(from, bytes);
    }

    /// What is taken to stand on the terminal from row `from` on.
    fn show_from(&mut self, from: usize, rows: &[Row]) {
        self.shown.truncate(from);
        self.shown.extend_from_slice(&rows[from.min(rows.len())..]);
    }

    /// The shown rows from `from` on, below what stands on the terminal.
    fn append_rows(&mut self, from: usize, bytes: &mut String) {
        for row in self.shown.iter().skip(from) {
            if !self.at_line_start {
                bytes.push('\n');
            }
            row.write_from(0, self.look, bytes);
            self.at_line_start = false;
        }
    }
}
