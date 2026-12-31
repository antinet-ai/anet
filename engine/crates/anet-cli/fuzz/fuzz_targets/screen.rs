//! The files of `anet-cli` that the drawing code needs of its `screen`
//! module, built here by themselves under the path they have in the
//! command. The command as a whole links the model runtimes, which a fuzz
//! build cannot instrument; what is fuzzed here needs none of them.

#[path = "../../src/screen/layout.rs"]
mod layout;
#[path = "../../src/screen/terminal.rs"]
mod terminal;

pub use layout::{MARK, SMALL_MARK};
pub use terminal::{Accent, TerminalSize, printable};
