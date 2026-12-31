//! Answers drawn as the formatted text their model meant (specs/0199,
//! TSC-25 to TSC-32). The reader of the Markdown is `pulldown-cmark`; the
//! writer is ours, because an answer arrives in pieces on the terminal's
//! main screen, where a line once scrolled away cannot be written again.

mod document;
#[cfg(fuzzing)]
pub mod fuzzing;
#[cfg(test)]
mod generated;
mod layout;
mod open_marks;
#[cfg(test)]
mod property;
mod row;
mod table;
#[cfg(any(test, fuzzing))]
mod test_terminal;
#[cfg(test)]
mod tests;
mod wrap;
mod writer;

pub use row::{Look, RESET, Style, escape_for};
pub use wrap::wrap_plain;
pub use writer::AnswerWriter;
