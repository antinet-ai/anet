//! A streamed reply on its way to stdout (TCH-7 to TCH-9): the live line
//! until the first visible piece, reasoning hidden or dimmed, and nothing
//! that could steer the terminal.

use crate::screen::{LiveLine, Output, printable};
use std::io::{self, Write};

const DIM: &str = "\x1b[2m";
const RESET: &str = "\x1b[0m";
const ERASE_LINE: &str = "\r\x1b[2K";
const THINKING_HINT: &str = "thinking...";

/// The part of the reply being written to a terminal.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Section {
    Nothing,
    /// Shown reasoning, dimmed.
    Reasoning,
    Answer,
}

pub struct ReplyPrinter<W: Write, L: Write + Send + 'static> {
    out: W,
    output: Output,
    /// `--think`: reasoning is shown dimmed rather than hinted at.
    show_reasoning: bool,
    live: Option<LiveLine<L>>,
    section: Section,
    /// The `thinking...` hint is on the line.
    hinted: bool,
    /// Newlines at the end of what was written so far, held back: written
    /// when more text follows, dropped at the end of a section, so a model's
    /// blank lines around its reasoning and answer never reach the screen.
    held_newlines: usize,
    /// The last byte written was not a newline.
    line_open: bool,
}

impl<W: Write, L: Write + Send + 'static> ReplyPrinter<W, L> {
    pub fn new(out: W, output: Output, show_reasoning: bool, live: Option<LiveLine<L>>) -> Self {
        Self {
            out,
            output,
            show_reasoning,
            live,
            section: Section::Nothing,
            hinted: false,
            held_newlines: 0,
            line_open: false,
        }
    }

    /// A piece of the model's reasoning. It reaches only a terminal, never a
    /// pipe or a file, whose reader asked for the answer (TCH-15).
    pub fn reasoning(&mut self, text: &str) -> io::Result<()> {
        if text.is_empty() || self.section == Section::Answer || !self.output.terminal {
            return Ok(());
        }
        if self.show_reasoning {
            return self.write_on_terminal(Section::Reasoning, text);
        }
        if self.output.styled && !self.hinted {
            self.stop_live_line()?;
            write!(self.out, "{DIM}{THINKING_HINT}{RESET}")?;
            self.hinted = true;
            self.out.flush()?;
        }
        Ok(())
    }

    /// A piece of the answer: on a terminal made printable and without blank
    /// lines at its edges, elsewhere exactly as the service sent it.
    pub fn answer(&mut self, text: &str) -> io::Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        if self.output.terminal {
            return self.write_on_terminal(Section::Answer, text);
        }
        self.section = Section::Answer;
        self.out.write_all(text.as_bytes())?;
        self.line_open = !text.ends_with('\n');
        self.out.flush()
    }

    /// After the reply, however it ended: the live line and the hint gone,
    /// styles off and the cursor at the start of a line.
    pub fn finish(&mut self) -> io::Result<()> {
        self.stop_live_line()?;
        self.erase_hint()?;
        if self.section == Section::Reasoning && self.output.styled {
            self.out.write_all(RESET.as_bytes())?;
        }
        self.section = Section::Nothing;
        self.held_newlines = 0;
        if self.line_open {
            self.out.write_all(b"\n")?;
            self.line_open = false;
        }
        self.out.flush()
    }

    fn write_on_terminal(&mut self, section: Section, text: &str) -> io::Result<()> {
        let text = printable(text);
        let starting = self.section != section;
        let text = if starting {
            text.trim_start_matches('\n')
        } else {
            &text
        };
        let body = text.trim_end_matches('\n');
        let trailing_newlines = text.len() - body.len();
        if body.is_empty() {
            if !starting {
                self.held_newlines += trailing_newlines;
            }
            return Ok(());
        }
        self.stop_live_line()?;
        if starting {
            self.erase_hint()?;
            if self.section == Section::Reasoning {
                if self.output.styled {
                    self.out.write_all(RESET.as_bytes())?;
                }
                // The reasoning's last line ends, then one blank line.
                self.out.write_all(b"\n\n")?;
            }
            if section == Section::Reasoning && self.output.styled {
                self.out.write_all(DIM.as_bytes())?;
            }
            self.section = section;
        } else {
            self.out
                .write_all("\n".repeat(self.held_newlines).as_bytes())?;
        }
        self.out.write_all(body.as_bytes())?;
        self.held_newlines = trailing_newlines;
        self.line_open = true;
        self.out.flush()
    }

    fn stop_live_line(&mut self) -> io::Result<()> {
        match self.live.take() {
            Some(live) => live.stop(),
            None => Ok(()),
        }
    }

    fn erase_hint(&mut self) -> io::Result<()> {
        if self.hinted {
            self.out.write_all(ERASE_LINE.as_bytes())?;
            self.hinted = false;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STYLED: Output = Output {
        terminal: true,
        styled: true,
    };
    const PLAIN_TERMINAL: Output = Output {
        terminal: true,
        styled: false,
    };
    const PIPE: Output = Output {
        terminal: false,
        styled: false,
    };

    type Printer<'a> = ReplyPrinter<&'a mut Vec<u8>, io::Sink>;

    fn printed(output: Output, show_reasoning: bool, play: impl FnOnce(&mut Printer)) -> String {
        let mut out = Vec::new();
        let mut printer = ReplyPrinter::new(&mut out, output, show_reasoning, None);
        play(&mut printer);
        printer.finish().unwrap();
        String::from_utf8(out).unwrap()
    }

    fn think_then_answer(printer: &mut Printer) {
        printer.reasoning("The user greets.").unwrap();
        printer.reasoning(" Reply kindly.").unwrap();
        printer.answer("").unwrap();
        printer.answer("Hello").unwrap();
        printer.answer(" there.").unwrap();
    }

    #[test]
    fn hidden_reasoning_shows_one_hint_that_the_answer_erases() {
        assert_eq!(
            printed(STYLED, false, think_then_answer),
            format!("{DIM}thinking...{RESET}{ERASE_LINE}Hello there.\n")
        );
        assert_eq!(
            printed(PLAIN_TERMINAL, false, think_then_answer),
            "Hello there.\n"
        );
    }

    #[test]
    fn shown_reasoning_is_dimmed_with_a_blank_line_before_the_answer() {
        assert_eq!(
            printed(STYLED, true, think_then_answer),
            format!("{DIM}The user greets. Reply kindly.{RESET}\n\nHello there.\n")
        );
        assert_eq!(
            printed(PLAIN_TERMINAL, true, |printer| {
                printer.reasoning("Line.\n").unwrap();
                printer.answer("Hi").unwrap();
            }),
            "Line.\n\nHi\n"
        );
    }

    #[test]
    fn blank_lines_at_the_edges_of_reasoning_and_answer_are_dropped_and_paragraphs_kept() {
        let shown = printed(STYLED, true, |printer| {
            printer.reasoning("\n").unwrap();
            printer.reasoning("Okay.\n\nThen").unwrap();
            printer.reasoning(" done.\n").unwrap();
            printer.reasoning("\n").unwrap();
            printer.answer("\n\n").unwrap();
            printer.answer("The sky.\n").unwrap();
            printer.answer("\nIt is blue.\n\n").unwrap();
        });
        assert_eq!(
            shown,
            format!("{DIM}Okay.\n\nThen done.{RESET}\n\nThe sky.\n\nIt is blue.\n")
        );
        assert_eq!(
            printed(PLAIN_TERMINAL, false, |printer| {
                printer.answer("\n\n").unwrap();
                printer.answer("\n").unwrap();
            }),
            ""
        );
    }

    #[test]
    fn a_pipe_gets_the_answer_alone_as_the_service_sent_it() {
        let piped = printed(PIPE, true, |printer| {
            think_then_answer(printer);
            printer.answer(" \u{1b}[1mraw\u{7}\n").unwrap();
        });
        assert_eq!(piped, "Hello there. \u{1b}[1mraw\u{7}\n");
    }

    #[test]
    fn a_terminal_never_gets_a_control_character_from_a_reply() {
        let shown = printed(STYLED, true, |printer| {
            printer.reasoning("think\u{1b}[2J").unwrap();
            printer
                .answer("a\u{1b}]0;title\u{7}b\rc\u{9b}d\te\n")
                .unwrap();
        });
        assert_eq!(shown, format!("{DIM}think[2J{RESET}\n\na]0;titlebcd\te\n"));
    }

    #[test]
    fn reasoning_after_the_answer_started_is_not_shown_and_an_empty_reply_prints_nothing() {
        assert_eq!(
            printed(STYLED, true, |printer| {
                printer.answer("Done.").unwrap();
                printer.reasoning("late").unwrap();
            }),
            "Done.\n"
        );
        assert_eq!(printed(STYLED, false, |_| {}), "");
        assert_eq!(
            printed(STYLED, false, |printer| printer.reasoning("only").unwrap()),
            format!("{DIM}thinking...{RESET}{ERASE_LINE}")
        );
    }
}
