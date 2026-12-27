//! Rows as the text a model reads, within a limit.

use crate::call::cut_to;
use rusqlite::Row;
use rusqlite::types::ValueRef;

const MAX_SHOWN_VALUE_BYTES: usize = 1000;
/// Room kept for what is said after the rows, where nothing else is asked.
const NOTICE_BYTES: usize = 160;

pub(crate) struct RowText {
    text: String,
    max_bytes: usize,
    line_count: usize,
    has_cut_values: bool,
    notice_bytes: usize,
    rounds_decimals: bool,
}

impl RowText {
    pub(crate) fn within(max_result_bytes: usize) -> Self {
        Self {
            text: String::new(),
            max_bytes: max_result_bytes,
            line_count: 0,
            has_cut_values: false,
            notice_bytes: NOTICE_BYTES,
            rounds_decimals: false,
        }
    }

    /// Keeps `notice_bytes` free for what is said after the rows, and writes
    /// decimals without the last bits a computer cannot hold exactly.
    pub(crate) fn for_figures(max_result_bytes: usize, notice_bytes: usize) -> Self {
        Self {
            notice_bytes,
            rounds_decimals: true,
            ..Self::within(max_result_bytes)
        }
    }

    pub(crate) fn line_count(&self) -> usize {
        self.line_count
    }

    pub(crate) fn has_cut_values(&self) -> bool {
        self.has_cut_values
    }

    /// Adds a line, or returns `false` where it does not fit.
    pub(crate) fn push_line(&mut self, line: &str) -> bool {
        if self.text.len() + line.len() + 1 > self.max_bytes.saturating_sub(self.notice_bytes) {
            return false;
        }
        self.text.push_str(line);
        self.text.push('\n');
        self.line_count += 1;
        true
    }

    pub(crate) fn push_row(
        &mut self,
        row: &Row<'_>,
        column_count: usize,
    ) -> rusqlite::Result<bool> {
        let mut values = Vec::with_capacity(column_count);
        for column in 0..column_count {
            values.push(self.value_text(row.get_ref(column)?));
        }
        Ok(self.push_line(&values.join(" | ")))
    }

    pub(crate) fn push_notice(&mut self, notice: &str) {
        self.text.push_str(cut_to(notice, self.room_left()));
    }

    pub(crate) fn room_left(&self) -> usize {
        self.max_bytes.saturating_sub(self.text.len())
    }

    pub(crate) fn finish(self) -> String {
        self.text.trim_end().to_string()
    }

    fn value_text(&mut self, value: ValueRef<'_>) -> String {
        match value {
            ValueRef::Null => "NULL".to_string(),
            ValueRef::Integer(number) => number.to_string(),
            ValueRef::Real(number) if self.rounds_decimals => decimal_text(number),
            ValueRef::Real(number) => number.to_string(),
            ValueRef::Blob(bytes) => format!("({} bytes of data)", bytes.len()),
            ValueRef::Text(bytes) => {
                let text = String::from_utf8_lossy(bytes);
                let shown = cut_to(&text, MAX_SHOWN_VALUE_BYTES);
                let one_line = shown.replace('\r', "").replace('\n', "\\n");
                if shown.len() == text.len() {
                    return one_line;
                }
                self.has_cut_values = true;
                format!("{one_line}... (cut, {} bytes in all)", text.len())
            }
        }
    }
}

/// A decimal number to the fifteen digits that survive being stored, so that
/// a sum reads `177659.17` and not `177659.16999999998`.
pub(crate) fn decimal_text(number: f64) -> String {
    format!("{number:.14e}")
        .parse::<f64>()
        .unwrap_or(number)
        .to_string()
}
