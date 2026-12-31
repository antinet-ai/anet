//! A streamed reply on its way to stdout (TCH-7 to TCH-9; specs/0199,
//! TSC-25 to TSC-32): the live line until the first visible piece,
//! reasoning hidden or dimmed, the answer drawn as the formatted text its
//! model meant, and nothing that could steer the terminal. A pipe gets the
//! answer as the service sent it.

use super::formatted::{AnswerWriter, Look, RESET, Style, escape_for};
use crate::screen::{LiveLine, Output, TerminalSize};
use std::io::{self, Write};

const ERASE_LINE: &str = "\r\x1b[2K";
const THINKING_HINT: &str = "thinking...";

/// The columns an answer starts after: below a typed message it stands two
/// columns inside the prompt mark (TSC-25); an answer to a message given on
/// the command line stands at the margin of the screens.
pub const INDENT_IN_A_CONVERSATION: usize = 4;
pub const INDENT_OF_ONE_ANSWER: usize = 2;

/// The size a terminal is taken to have when it reports none.
pub const UNKNOWN_SIZE: TerminalSize = TerminalSize {
    columns: 80,
    rows: 24,
};

pub struct ReplyPrinter<W: Write, L: Write + Send + 'static> {
    out: W,
    output: Output,
    look: Look,
    indent: usize,
    /// `--think`: reasoning is shown dimmed rather than hinted at.
    show_reasoning: bool,
    live: Option<LiveLine<L>>,
    /// The `thinking...` hint is on the line.
    hinted: bool,
    reasoning: AnswerWriter,
    answer: AnswerWriter,
    answer_started: bool,
    /// The terminal's size now; asked at every piece, since a terminal can
    /// be resized while an answer arrives.
    size: fn() -> TerminalSize,
    /// Through a pipe: the last byte written was not a newline.
    line_open: bool,
}

impl<W: Write, L: Write + Send + 'static> ReplyPrinter<W, L> {
    pub fn new(
        out: W,
        output: Output,
        look: Look,
        indent: usize,
        show_reasoning: bool,
        live: Option<LiveLine<L>>,
        size: fn() -> TerminalSize,
    ) -> Self {
        Self {
            out,
            output,
            look,
            indent,
            show_reasoning,
            live,
            hinted: false,
            reasoning: AnswerWriter::new(look, indent, true),
            answer: AnswerWriter::new(look, indent, false),
            answer_started: false,
            size,
            line_open: false,
        }
    }

    /// A piece of the model's reasoning. It reaches only a terminal, never a
    /// pipe or a file, whose reader asked for the answer (TCH-15).
    pub fn reasoning(&mut self, text: &str) -> io::Result<()> {
        if text.is_empty() || self.answer_started || !self.output.terminal {
            return Ok(());
        }
        if self.show_reasoning {
            let mut drawn = Vec::new();
            self.reasoning.piece(&mut drawn, text, (self.size)())?;
            return self.write_drawn(&drawn);
        }
        if self.output.styled && !self.hinted {
            self.stop_live_line()?;
            let margin = " ".repeat(self.indent);
            let dim = escape_for(Style::DIM, self.look.accent);
            write!(self.out, "{margin}{dim}{THINKING_HINT}{RESET}")?;
            self.hinted = true;
            self.out.flush()?;
        }
        Ok(())
    }

    /// A piece of the answer: on a terminal formatted, elsewhere exactly as
    /// the service sent it.
    pub fn answer(&mut self, text: &str) -> io::Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        if !self.output.terminal {
            self.answer_started = true;
            self.out.write_all(text.as_bytes())?;
            self.line_open = !text.ends_with('\n');
            return self.out.flush();
        }
        let mut drawn = Vec::new();
        self.answer.piece(&mut drawn, text, (self.size)())?;
        if drawn.is_empty() {
            return Ok(());
        }
        self.end_reasoning()?;
        self.write_drawn(&drawn)
    }

    /// After the reply, however it ended: the live line and the hint gone,
    /// the answer drawn as the same answer given whole (TSC-28), styles off
    /// and the cursor at the start of a line.
    pub fn finish(&mut self) -> io::Result<()> {
        self.stop_live_line()?;
        if self.output.terminal {
            let mut drawn = Vec::new();
            self.answer.finish(&mut drawn, (self.size)())?;
            if !drawn.is_empty() {
                self.end_reasoning()?;
            }
            self.erase_hint()?;
            self.out.write_all(&drawn)?;
            if !self.answer_started {
                self.reasoning.finish(&mut self.out, (self.size)())?;
            }
        }
        if self.line_open {
            self.out.write_all(b"\n")?;
            self.line_open = false;
        }
        self.out.flush()
    }

    /// The answer's first rows are about to be written: shown reasoning
    /// ends, with one blank line below it.
    fn end_reasoning(&mut self) -> io::Result<()> {
        if self.answer_started {
            return Ok(());
        }
        self.answer_started = true;
        self.stop_live_line()?;
        self.erase_hint()?;
        let mut drawn = Vec::new();
        self.reasoning.finish(&mut drawn, (self.size)())?;
        if !drawn.is_empty() {
            self.out.write_all(&drawn)?;
            self.out.write_all(b"\n")?;
        }
        Ok(())
    }

    fn write_drawn(&mut self, drawn: &[u8]) -> io::Result<()> {
        if drawn.is_empty() {
            return Ok(());
        }
        self.stop_live_line()?;
        self.erase_hint()?;
        self.out.write_all(drawn)?;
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
    use crate::screen::Accent;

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
    const DIM: &str = "\x1b[0;2m";

    type Printer<'a> = ReplyPrinter<&'a mut Vec<u8>, io::Sink>;

    fn printed(output: Output, show_reasoning: bool, play: impl FnOnce(&mut Printer)) -> String {
        let mut out = Vec::new();
        let look = Look {
            styled: output.styled,
            accent: Accent::Orange,
        };
        let mut printer = ReplyPrinter::new(
            &mut out,
            output,
            look,
            INDENT_IN_A_CONVERSATION,
            show_reasoning,
            None,
            || UNKNOWN_SIZE,
        );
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
            format!("    {DIM}thinking...{RESET}{ERASE_LINE}    Hello there.\n")
        );
        assert_eq!(
            printed(PLAIN_TERMINAL, false, think_then_answer),
            "    Hello there.\n"
        );
    }

    #[test]
    fn shown_reasoning_is_dimmed_with_a_blank_line_before_the_answer() {
        assert_eq!(
            printed(STYLED, true, think_then_answer),
            format!(
                "    {DIM}The user greets.{RESET}{DIM} Reply kindly.{RESET}\n\n    Hello there.\n"
            )
        );
        assert_eq!(
            printed(PLAIN_TERMINAL, true, |printer| {
                printer.reasoning("Line.\n").unwrap();
                printer.answer("Hi").unwrap();
            }),
            "    Line.\n\n    Hi\n"
        );
    }

    #[test]
    fn blank_lines_at_the_edges_of_reasoning_and_answer_are_dropped_and_paragraphs_kept() {
        let shown = printed(PLAIN_TERMINAL, true, |printer| {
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
            "    Okay.\n\n    Then done.\n\n    The sky.\n\n    It is blue.\n"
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
    fn an_answer_is_formatted_on_a_terminal() {
        let shown = printed(STYLED, false, |printer| {
            printer.answer("1. **Answering").unwrap();
            printer.answer(" questions**: yes").unwrap();
        });
        assert_eq!(
            shown,
            "    \x1b[0;2m1. \x1b[0;1mAnswering\x1b[0m\x1b[0;1m questions\x1b[0m: yes\n"
        );
        assert_eq!(
            printed(PLAIN_TERMINAL, false, |printer| {
                printer.answer("1. **Answering questions**: yes").unwrap();
            }),
            "    1. Answering questions: yes\n"
        );
    }

    #[test]
    fn a_pipe_gets_the_answer_alone_as_the_service_sent_it() {
        let piped = printed(PIPE, true, |printer| {
            think_then_answer(printer);
            printer.answer(" **bold** \u{1b}[1mraw\u{7}\n").unwrap();
        });
        assert_eq!(piped, "Hello there. **bold** \u{1b}[1mraw\u{7}\n");
    }

    #[test]
    fn a_terminal_never_gets_a_control_character_from_a_reply() {
        let shown = printed(STYLED, true, |printer| {
            printer.reasoning("think\u{1b}[2J").unwrap();
            printer
                .answer("a\u{1b}]0;title\u{7}b\u{8}c\u{9b}d\te\n")
                .unwrap();
        });
        assert_eq!(
            shown,
            format!("    {DIM}think[2J{RESET}\n\n    a]0;titlebcd e\n")
        );
    }

    #[test]
    fn reasoning_after_the_answer_started_is_not_shown_and_an_empty_reply_prints_nothing() {
        assert_eq!(
            printed(STYLED, true, |printer| {
                printer.answer("Done.").unwrap();
                printer.reasoning("late").unwrap();
            }),
            "    Done.\n"
        );
        assert_eq!(printed(STYLED, false, |_| {}), "");
        assert_eq!(
            printed(STYLED, false, |printer| printer.reasoning("only").unwrap()),
            format!("    {DIM}thinking...{RESET}{ERASE_LINE}")
        );
    }
}
