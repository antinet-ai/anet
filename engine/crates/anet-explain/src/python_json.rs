//! JSON text as Python's `json.dumps` lays it out, which is how the models
//! behind chat templates saw it in training (specs/0183, CCO-13).

use std::io::{self, Write};

use serde::Serialize;
use serde_json::ser::{Formatter, Serializer};

pub(crate) const LONGEST_INDENT: usize = 256;

pub(crate) struct PythonJson {
    between_items: String,
    after_key: String,
    indent: Option<usize>,
    ascii_only: bool,
    depth: usize,
    holds_items: bool,
}

impl PythonJson {
    pub(crate) fn new(indent: Option<usize>, ascii_only: bool) -> Self {
        let between_items = if indent.is_some() { "," } else { ", " };
        Self {
            between_items: between_items.to_string(),
            after_key: ": ".to_string(),
            indent,
            ascii_only,
            depth: 0,
            holds_items: false,
        }
    }

    pub(crate) fn with_separators(mut self, between_items: String, after_key: String) -> Self {
        self.between_items = between_items;
        self.after_key = after_key;
        self
    }

    pub(crate) fn written(
        self,
        value: &impl Serialize,
        sort_keys: bool,
    ) -> Result<String, serde_json::Error> {
        let mut text = Vec::new();
        let mut serializer = Serializer::with_formatter(&mut text, self);
        if sort_keys {
            with_sorted_keys(serde_json::to_value(value)?).serialize(&mut serializer)?;
        } else {
            value.serialize(&mut serializer)?;
        }
        String::from_utf8(text).map_err(serde::ser::Error::custom)
    }

    fn open(&mut self) {
        self.depth += 1;
        self.holds_items = false;
    }

    fn start_line<W: ?Sized + Write>(&self, writer: &mut W) -> io::Result<()> {
        if let Some(spaces) = self.indent {
            write!(writer, "\n{:width$}", "", width = spaces * self.depth)?;
        }
        Ok(())
    }

    fn start_item<W: ?Sized + Write>(&self, writer: &mut W, first: bool) -> io::Result<()> {
        if !first {
            writer.write_all(self.between_items.as_bytes())?;
        }
        self.start_line(writer)
    }

    fn close<W: ?Sized + Write>(&mut self, writer: &mut W, bracket: &[u8]) -> io::Result<()> {
        self.depth -= 1;
        if self.holds_items {
            self.start_line(writer)?;
        }
        writer.write_all(bracket)
    }
}

impl Formatter for PythonJson {
    fn begin_array<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.open();
        writer.write_all(b"[")
    }

    fn end_array<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.close(writer, b"]")
    }

    fn begin_array_value<W: ?Sized + Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.start_item(writer, first)
    }

    fn end_array_value<W: ?Sized + Write>(&mut self, _writer: &mut W) -> io::Result<()> {
        self.holds_items = true;
        Ok(())
    }

    fn begin_object<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.open();
        writer.write_all(b"{")
    }

    fn end_object<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        self.close(writer, b"}")
    }

    fn begin_object_key<W: ?Sized + Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.start_item(writer, first)
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(self.after_key.as_bytes())
    }

    fn end_object_value<W: ?Sized + Write>(&mut self, _writer: &mut W) -> io::Result<()> {
        self.holds_items = true;
        Ok(())
    }

    fn write_string_fragment<W: ?Sized + Write>(
        &mut self,
        writer: &mut W,
        fragment: &str,
    ) -> io::Result<()> {
        if !self.ascii_only {
            return writer.write_all(fragment.as_bytes());
        }
        let mut units = [0u16; 2];
        for character in fragment.chars() {
            if matches!(character, ' '..='~') {
                write!(writer, "{character}")?;
                continue;
            }
            for unit in character.encode_utf16(&mut units) {
                write!(writer, "\\u{unit:04x}")?;
            }
        }
        Ok(())
    }
}

fn with_sorted_keys(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Array(items) => items.into_iter().map(with_sorted_keys).collect(),
        serde_json::Value::Object(fields) => {
            let mut fields: Vec<_> = fields.into_iter().collect();
            fields.sort_by(|(left, _), (right, _)| left.cmp(right));
            fields
                .into_iter()
                .map(|(key, value)| (key, with_sorted_keys(value)))
                .collect()
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_character_outside_the_first_plane_becomes_a_pair_of_escapes() {
        let written = PythonJson::new(None, true)
            .written(&"a\u{1F600}\u{7f}\n", false)
            .unwrap();
        assert_eq!(written, r#""a\ud83d\ude00\u007f\n""#);
    }

    #[test]
    fn keys_are_sorted_at_every_depth() {
        let value = serde_json::json!({ "b": [{ "d": 1, "c": 2 }], "a": null });
        let written = PythonJson::new(None, false).written(&value, true).unwrap();
        assert_eq!(written, r#"{"a": null, "b": [{"c": 2, "d": 1}]}"#);
    }
}
