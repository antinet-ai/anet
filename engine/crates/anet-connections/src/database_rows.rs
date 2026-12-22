//! Rows as the text a model reads, within a limit.

use crate::call::cut_to;
use rusqlite::Row;
use rusqlite::types::ValueRef;

const MAX_SHOWN_VALUE_BYTES: usize = 1000;
/// Room kept for what is said after the rows.
const NOTICE_BYTES: usize = 160;

pub(crate) struct RowText {
    text: String,
    max_bytes: usize,
    line_count: usize,
    has_cut_values: bool,
}

impl RowText {
    pub(crate) fn within(max_result_bytes: usize) -> Self {
        Self {
            text: String::new(),
            max_bytes: max_result_bytes,
            line_count: 0,
            has_cut_values: false,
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
        if self.text.len() + line.len() + 1 > self.max_bytes.saturating_sub(NOTICE_BYTES) {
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
        let room = self.max_bytes.saturating_sub(self.text.len());
        self.text.push_str(cut_to(notice, room));
    }

    pub(crate) fn finish(self) -> String {
        self.text.trim_end().to_string()
    }

    fn value_text(&mut self, value: ValueRef<'_>) -> String {
        match value {
            ValueRef::Null => "NULL".to_string(),
            ValueRef::Integer(number) => number.to_string(),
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
