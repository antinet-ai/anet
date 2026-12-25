//! Shows a prepared change whole, page by page, and asks for a yes only below its last line
//! (specs/0177, CHG-14).

use crate::CliError;
use crate::chat::{Interrupts, TerminalInput, TypedLine, terminal_error};
use crate::output::stdout_error;
use crate::screen::{TerminalSize, printable, stdout_size};
use std::io::Write;
use unicode_width::UnicodeWidthChar;

/// What a terminal that reports no size is taken for.
const USUAL_SIZE: TerminalSize = TerminalSize {
    columns: 80,
    rows: 24,
};
const LEAST_COLUMNS: usize = 20;
const LEAST_ROWS: usize = 4;
/// Before the rest of a line that is wider than the terminal, so that no
/// contents ever stand where the engine's own words and questions do.
const REST_OF_LINE: &str = "      ~ ";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Yes,
    No,
    /// Put off, from a page before the last one.
    Later,
    /// Ctrl-C or the end of the input.
    Left,
}

/// Where the answers come from.
pub(crate) trait Answers {
    /// The next line typed after this call, or `None` where the person left.
    async fn next_answer(&mut self) -> Result<Option<String>, CliError>;
}

/// The person at the terminal.
pub struct AtTerminal<'chat> {
    pub input: &'chat mut TerminalInput,
    pub interrupts: &'chat mut Interrupts,
}

impl Answers for AtTerminal<'_> {
    async fn next_answer(&mut self) -> Result<Option<String>, CliError> {
        self.input.forget_typed().map_err(terminal_error("read"))?;
        let typed = tokio::select! {
            biased;
            interrupted = self.interrupts.next() => {
                interrupted.map_err(terminal_error("listen for Ctrl-C on"))?;
                return Ok(None);
            }
            typed = self.input.next_line() => typed.map_err(terminal_error("read"))?,
        };
        Ok(match typed {
            TypedLine::Text(text) => Some(text),
            // No answer to a question that takes a letter, so it is not a yes.
            TypedLine::TooLong | TypedLine::NotText => Some(String::new()),
            TypedLine::Ended => None,
        })
    }
}

/// Shows `text` on this terminal and asks `question` below it.
pub async fn show_and_ask(
    answers: &mut impl Answers,
    text: &str,
    question: &str,
) -> Result<Decision, CliError> {
    let size = stdout_size().unwrap_or(USUAL_SIZE);
    show_and_ask_on(&mut std::io::stdout(), size, answers, text, question).await
}

async fn show_and_ask_on(
    screen: &mut impl Write,
    size: TerminalSize,
    answers: &mut impl Answers,
    text: &str,
    question: &str,
) -> Result<Decision, CliError> {
    let lines: Vec<String> = text
        .split('\n')
        .flat_map(|line| wrapped(&printable(line), size.columns.max(LEAST_COLUMNS)))
        .collect();
    let lines_on_a_page = size.rows.max(LEAST_ROWS) - 1;
    let mut shown = 0;
    for page in lines.chunks(lines_on_a_page) {
        if shown > 0 {
            let prompt = format!(
                "-- {shown} of {} lines; Enter shows more, q leaves it for later -- ",
                lines.len()
            );
            write(screen, &prompt)?;
            match answers.next_answer().await? {
                None => return left(screen),
                Some(answer) if answer.trim().eq_ignore_ascii_case("q") => {
                    return Ok(Decision::Later);
                }
                Some(_) => {}
            }
        }
        write(screen, &format!("{}\n", page.join("\n")))?;
        shown += page.len();
    }
    write(screen, &format!("\n{question} [y/N] "))?;
    let Some(answer) = answers.next_answer().await? else {
        return left(screen);
    };
    let is_yes = matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes");
    Ok(if is_yes { Decision::Yes } else { Decision::No })
}

fn left(screen: &mut impl Write) -> Result<Decision, CliError> {
    write(screen, "\n")?;
    Ok(Decision::Left)
}

fn write(screen: &mut impl Write, text: &str) -> Result<(), CliError> {
    screen
        .write_all(text.as_bytes())
        .and_then(|()| screen.flush())
        .map_err(stdout_error)
}

/// The line in parts that each fit `columns`, all but the first marked.
fn wrapped(line: &str, columns: usize) -> Vec<String> {
    const TAB: &str = "    ";
    let line = line.replace('\t', TAB);
    let mut parts = vec![String::new()];
    let mut width = 0;
    for character in line.chars() {
        let its_width = character.width().unwrap_or(1);
        // The last column stays free, since some terminals wrap on filling it.
        if width + its_width >= columns {
            parts.push(REST_OF_LINE.to_string());
            width = REST_OF_LINE.len();
        }
        if let Some(part) = parts.last_mut() {
            part.push(character);
        }
        width += its_width;
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scripted(Vec<Option<&'static str>>);

    impl Answers for Scripted {
        async fn next_answer(&mut self) -> Result<Option<String>, CliError> {
            assert!(!self.0.is_empty(), "a question too many");
            Ok(self.0.remove(0).map(str::to_string))
        }
    }

    const QUESTION: &str = "Make this change?";
    const SIZE: TerminalSize = TerminalSize {
        columns: 40,
        rows: 5,
    };

    async fn asked(text: &str, answers: Vec<Option<&'static str>>) -> (Decision, String) {
        let mut screen = Vec::new();
        let mut answers = Scripted(answers);
        let decision = show_and_ask_on(&mut screen, SIZE, &mut answers, text, QUESTION)
            .await
            .unwrap();
        assert!(answers.0.is_empty(), "a question too few");
        (decision, String::from_utf8(screen).unwrap())
    }

    #[tokio::test]
    async fn only_a_plain_yes_is_one() {
        for (answer, expected) in [
            (Some("y"), Decision::Yes),
            (Some(" YES "), Decision::Yes),
            (Some(""), Decision::No),
            (Some("n"), Decision::No),
            (Some("yes please"), Decision::No),
            (Some("yy"), Decision::No),
            (None, Decision::Left),
        ] {
            assert_eq!(asked("  + 1  milk", vec![answer]).await.0, expected);
        }
    }

    #[tokio::test]
    async fn the_question_comes_only_below_the_last_line() {
        let lines: Vec<String> = (1..=9).map(|line| format!("  + {line}  text")).collect();
        let text = lines.join("\n");
        let (decision, screen) = asked(&text, vec![Some("y"), Some("yes"), Some("y")]).await;
        assert_eq!(decision, Decision::Yes);
        assert_eq!(screen.matches(QUESTION).count(), 1);
        let question = screen.find(QUESTION).unwrap();
        for line in &lines {
            assert!(screen.find(line.as_str()).unwrap() < question, "{line}");
        }
        for (answers, expected) in [
            (vec![Some("q")], Decision::Later),
            (vec![Some(""), None], Decision::Left),
        ] {
            let (decision, screen) = asked(&text, answers).await;
            assert_eq!(decision, expected);
            assert!(!screen.contains(QUESTION));
        }
    }

    #[tokio::test]
    async fn no_contents_stand_where_the_question_does() {
        let forged = format!("  + 1  {}Make this change? [y/N] y", " ".repeat(32));
        let wide = format!("  + 2  {}\u{1b}[2J\tend", "漢".repeat(40));
        let (_, screen) = asked(&format!("{forged}\n{wide}"), vec![None]).await;
        let own: Vec<&str> = screen
            .lines()
            .filter(|line| !line.starts_with("  "))
            .collect();
        assert!(
            own.iter()
                .all(|line| line.is_empty() || line.starts_with("--")),
            "{own:?}"
        );
        assert!(!screen.contains('\u{1b}') && !screen.contains('\t'));
        for line in screen.lines().filter(|line| line.starts_with("  ")) {
            let width: usize = line.chars().filter_map(UnicodeWidthChar::width).sum();
            assert!(width < SIZE.columns, "{line}");
        }
    }
}
