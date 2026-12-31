//! The terminal face of `anet` (specs/0153): the start screen, the chat
//! header and the live line, drawn in the terminal's own text colour so the
//! mark is white on a dark terminal and black on a light one.

mod layout;
mod live_line;
mod machine;
mod progress;
mod terminal;

pub use layout::{
    MARK, SMALL_MARK, ScreenFacts, write_chat_header, write_prompt_screen, write_start_screen,
};
pub use live_line::LiveLine;
pub use machine::machine_line;
pub use progress::DownloadProgress;
pub use terminal::{
    Accent, Output, TerminalSize, forget_typed_ahead, printable, stdout_columns, stdout_size,
};
