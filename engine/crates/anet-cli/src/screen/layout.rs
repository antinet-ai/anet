//! The start screen and the chat header (TCH-1, TCH-3, TCH-6): a column of
//! text beside the Antinet mark, centred on each other.

use super::terminal::printable;
use std::io::{self, Write};

/// The small Antinet logo (`antinet-logo-small-*.svg`) rasterised to braille
/// at 44 × 44 dots: a braille cell is two dots wide and four tall, and a
/// terminal cell about twice as tall as wide, so the dots come out square
/// and the circle round.
const MARK: [&str; 11] = [
    "     ⣀⣤⣶⣾⣿⣿⣿⣿⣷⣶⣤⣀     ",
    "  ⢀⣴⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⣦⡀  ",
    " ⢠⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⡄ ",
    "⢠⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡿⠿⠿⠿⠿⠿⣿⣿⣿⡄",
    "⠈⠉⠉⠉⠁      ⣀⣀⣀⣀⣀  ⣿⡿⠿⠷",
    "⣶⣶⣾⣿⠋⠉⠉⠉⠉⠉⠉⠁     ⢀⣀⣀⣀⣀",
    "⢿⣿⣿⡏ ⢰⡶⠶⠶⠾⠿⠿⠿⠿⠟  ⣿⣿⣿⣿⡿",
    "⠘⣿⣿⡀⢀⣀⣀⣀⣀⣀⣀⣀⣠⣤⣤⣤⣼⣿⣿⣿⣿⠃",
    " ⠘⢿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡿⠃ ",
    "  ⠈⠻⢿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡿⠟⠁  ",
    "     ⠉⠛⠿⢿⣿⣿⣿⣿⡿⠿⠛⠉     ",
];
const MARK_COLUMNS: usize = 22;
/// The text line the mark's first row sits beside.
const MARK_TOP: usize = 1;
/// Below this width the mark is left out and every word kept (TCH-3).
const MIN_COLUMNS_FOR_MARK: usize = 64;
const MARGIN: &str = "  ";
const GAP: &str = "    ";
const COMMAND_COLUMNS: usize = 20;
const RULE: &str = "────────────────────────────────────";
const NAME: &str = "antinet";

/// What the screens say about this build and machine.
pub struct ScreenFacts {
    pub version: &'static str,
    /// "Apple M4 · 16 GB"; `None` when nothing about the machine could be read.
    pub machine: Option<String>,
}

impl ScreenFacts {
    fn about(&self) -> String {
        match &self.machine {
            Some(machine) => format!("v{} · {machine}", self.version),
            None => format!("v{}", self.version),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tone {
    Plain,
    Bold,
    Dim,
}

enum Line {
    Blank,
    Text(String, Tone),
    Command(&'static str, &'static str),
}

const START_COMMANDS: [(&str, &str); 5] = [
    ("anet pull <model>", "download a model"),
    ("anet chat <model>", "chat in the terminal"),
    ("anet list", "the models on this machine"),
    ("anet rm <model>", "remove a model"),
    ("anet serve", "run the service and its APIs"),
];

#[cfg(not(windows))]
const END_OF_INPUT: &str = "end the chat (Ctrl-D)";
#[cfg(windows)]
const END_OF_INPUT: &str = "end the chat (Ctrl-Z, Enter)";

const CHAT_COMMANDS: [(&str, &str); 4] = [
    ("/help", "every command"),
    ("/clear", "start over"),
    ("/system <text>", "set the system prompt"),
    ("/bye", END_OF_INPUT),
];

/// The screen of a bare `anet` and of `anet help` (TCH-1).
pub fn write_start_screen(
    out: &mut impl Write,
    facts: &ScreenFacts,
    columns: Option<usize>,
    styled: bool,
) -> io::Result<()> {
    let mut lines = vec![
        Line::Blank,
        Line::Text(NAME.to_string(), Tone::Bold),
        Line::Text(facts.about(), Tone::Dim),
        Line::Blank,
        Line::Text(RULE.to_string(), Tone::Dim),
        Line::Text("Get started".to_string(), Tone::Bold),
        Line::Blank,
    ];
    lines.extend(START_COMMANDS.map(|(command, note)| Line::Command(command, note)));
    lines.push(Line::Blank);
    lines.push(Line::Command("anet help <command>", "how one is used"));
    lines.push(Line::Command("anet help --all", "every command"));
    write_beside_mark(out, &lines, columns, styled)
}

const PROMPT_COMMANDS: [(&str, &str); 4] = [
    ("/pull <model>", "download a model"),
    ("/model <model>", "chat with a model"),
    ("/models", "the models on this machine"),
    ("/help", "every command"),
];

/// The screen of a bare `anet` on a terminal, which stays open with a
/// prompt under it (TCH-18, TCH-19).
pub fn write_prompt_screen(
    out: &mut impl Write,
    facts: &ScreenFacts,
    columns: Option<usize>,
    styled: bool,
) -> io::Result<()> {
    let mut lines = vec![
        Line::Blank,
        Line::Text(NAME.to_string(), Tone::Bold),
        Line::Text(facts.about(), Tone::Dim),
        Line::Blank,
        Line::Text(RULE.to_string(), Tone::Dim),
        Line::Text("Get started".to_string(), Tone::Bold),
        Line::Blank,
    ];
    lines.extend(PROMPT_COMMANDS.map(|(command, note)| Line::Command(command, note)));
    lines.push(Line::Blank);
    lines.push(Line::Command("Ctrl-C", "stop a reply"));
    lines.push(Line::Command("/bye", END_OF_INPUT));
    write_beside_mark(out, &lines, columns, styled)
}

/// The top of a conversation (TCH-6): the start screen's layout with the
/// model's name and the chat's commands.
pub fn write_chat_header(
    out: &mut impl Write,
    facts: &ScreenFacts,
    model: &str,
    columns: Option<usize>,
    styled: bool,
) -> io::Result<()> {
    let model = fit_to_text_column(&printable(model), columns);
    let mut lines = vec![
        Line::Blank,
        Line::Text(NAME.to_string(), Tone::Bold),
        Line::Text(model, Tone::Plain),
        Line::Text(facts.about(), Tone::Dim),
        Line::Text(RULE.to_string(), Tone::Dim),
        Line::Text("Commands".to_string(), Tone::Bold),
        Line::Blank,
    ];
    lines.extend(CHAT_COMMANDS.map(|(command, note)| Line::Command(command, note)));
    lines.push(Line::Blank);
    lines.push(Line::Command("Ctrl-C", "stop a reply"));
    write_beside_mark(out, &lines, columns, styled)
}

/// A terminal of unknown width (a pipe, a file) gets the mark: the layout is
/// read there as text, not wrapped by a terminal.
fn shows_mark(columns: Option<usize>) -> bool {
    columns.is_none_or(|columns| columns >= MIN_COLUMNS_FOR_MARK)
}

/// A model name longer than the text column has room for, cut with an
/// ellipsis so the header never wraps under the mark.
fn fit_to_text_column(text: &str, columns: Option<usize>) -> String {
    let Some(columns) = columns else {
        return text.to_string();
    };
    let used = if shows_mark(Some(columns)) {
        MARGIN.len() + MARK_COLUMNS + GAP.len()
    } else {
        MARGIN.len()
    };
    let room = columns.saturating_sub(used).max(1);
    if text.chars().count() <= room {
        return text.to_string();
    }
    let mut cut: String = text.chars().take(room - 1).collect();
    cut.push('…');
    cut
}

fn write_beside_mark(
    out: &mut impl Write,
    lines: &[Line],
    columns: Option<usize>,
    styled: bool,
) -> io::Result<()> {
    let with_mark = shows_mark(columns);
    for (index, line) in lines.iter().enumerate() {
        let mark_row = index
            .checked_sub(MARK_TOP)
            .and_then(|row| MARK.get(row))
            .filter(|_| with_mark);
        let has_text = !matches!(line, Line::Blank);
        let prefix = match (with_mark, mark_row, has_text) {
            (true, Some(row), true) => format!("{MARGIN}{row}{GAP}"),
            (true, None, true) => format!("{MARGIN}{:MARK_COLUMNS$}{GAP}", ""),
            (true, Some(row), false) => format!("{MARGIN}{}", row.trim_end()),
            (false, _, true) => MARGIN.to_string(),
            (_, _, false) => String::new(),
        };
        out.write_all(prefix.as_bytes())?;
        write_text(out, line, styled)?;
        out.write_all(b"\n")?;
    }
    out.write_all(b"\n")?;
    out.flush()
}

fn write_text(out: &mut impl Write, line: &Line, styled: bool) -> io::Result<()> {
    match line {
        Line::Blank => Ok(()),
        Line::Text(text, tone) => paint(out, *tone, text, styled),
        Line::Command(command, note) => {
            paint(
                out,
                Tone::Plain,
                &format!("  {command:<COMMAND_COLUMNS$}"),
                styled,
            )?;
            paint(out, Tone::Dim, note, styled)
        }
    }
}

/// Bold and dim only: no colour of its own, so the terminal draws the text
/// and the mark in its theme's foreground (TCH-2).
fn paint(out: &mut impl Write, tone: Tone, text: &str, styled: bool) -> io::Result<()> {
    let start = match (styled, tone) {
        (false, _) | (true, Tone::Plain) => "",
        (true, Tone::Bold) => "\x1b[1m",
        (true, Tone::Dim) => "\x1b[2m",
    };
    out.write_all(start.as_bytes())?;
    out.write_all(text.as_bytes())?;
    if !start.is_empty() {
        out.write_all(b"\x1b[0m")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts() -> ScreenFacts {
        ScreenFacts {
            version: "1.2.3",
            machine: Some("Apple M4 · 16 GB".to_string()),
        }
    }

    fn start(columns: Option<usize>, styled: bool) -> String {
        let mut out = Vec::new();
        write_start_screen(&mut out, &facts(), columns, styled).unwrap();
        String::from_utf8(out).unwrap()
    }

    fn header(model: &str, columns: Option<usize>, styled: bool) -> String {
        let mut out = Vec::new();
        write_chat_header(&mut out, &facts(), model, columns, styled).unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn every_mark_row_is_as_wide_as_the_mark() {
        for row in MARK {
            assert_eq!(row.chars().count(), MARK_COLUMNS, "{row:?}");
        }
    }

    #[test]
    fn the_start_screen_puts_the_mark_beside_the_name_the_machine_and_every_command() {
        let screen = start(Some(100), false);
        assert!(!screen.contains('\x1b'), "{screen}");
        let lines: Vec<&str> = screen.lines().collect();
        assert_eq!(lines[1], format!("  {}    antinet", MARK[0]));
        assert_eq!(
            lines[2],
            format!("  {}    v1.2.3 · Apple M4 · 16 GB", MARK[1])
        );
        assert_eq!(lines[3], format!("  {}", MARK[2].trim_end()));
        for (command, note) in START_COMMANDS {
            assert!(
                screen.contains(&format!("  {command:<20}{note}")),
                "{screen}"
            );
        }
        assert!(
            screen.contains("anet help --all     every command"),
            "{screen}"
        );
        for line in &lines {
            assert_eq!(line.trim_end(), *line, "no trailing spaces: {line:?}");
        }
    }

    #[test]
    fn a_narrow_terminal_drops_the_mark_and_keeps_every_word() {
        let screen = start(Some(50), false);
        for row in MARK {
            assert!(!screen.contains(row.trim()), "{screen}");
        }
        assert!(screen.contains("\n  antinet\n"), "{screen}");
        assert!(screen.contains("\n    anet chat <model>   chat in the terminal\n"));
        let narrow = header("test-model", Some(50), false);
        assert!(narrow.contains("\n  test-model\n"), "{narrow}");
    }

    #[test]
    fn an_unknown_width_keeps_the_mark() {
        assert!(start(None, false).contains(MARK[0]));
    }

    #[test]
    fn styling_is_bold_and_dim_only_and_the_mark_has_no_escape_of_its_own() {
        let screen = start(Some(100), true);
        assert!(screen.contains(&format!("{}    \x1b[1mantinet\x1b[0m", MARK[0])));
        assert!(screen.contains("\x1b[2mv1.2.3 · Apple M4 · 16 GB\x1b[0m"));
        for row in MARK {
            assert!(screen.contains(row.trim_end()));
        }
        let escapes: Vec<&str> = screen.split('\x1b').skip(1).collect();
        for escape in escapes {
            assert!(
                escape.starts_with("[1m") || escape.starts_with("[2m") || escape.starts_with("[0m"),
                "only bold, dim and reset: {escape:?}"
            );
        }
    }

    #[test]
    fn the_chat_header_names_the_model_and_every_chat_command() {
        let screen = header("qwen3-0.6b", Some(100), false);
        assert!(
            screen.contains(&format!("{}    qwen3-0.6b\n", MARK[1])),
            "{screen}"
        );
        for (command, note) in CHAT_COMMANDS {
            assert!(
                screen.contains(&format!("  {command:<20}{note}")),
                "{screen}"
            );
        }
        assert!(
            screen.contains("Ctrl-C              stop a reply"),
            "{screen}"
        );
    }

    #[test]
    fn the_prompt_screen_lists_the_prompt_commands_beside_the_mark() {
        let mut out = Vec::new();
        write_prompt_screen(&mut out, &facts(), Some(100), false).unwrap();
        let screen = String::from_utf8(out).unwrap();
        assert!(
            screen.contains(&format!("{}    antinet\n", MARK[0])),
            "{screen}"
        );
        for (command, note) in PROMPT_COMMANDS {
            assert!(
                screen.contains(&format!("  {command:<20}{note}")),
                "{screen}"
            );
        }
        assert!(
            screen.contains(&format!("/bye                {END_OF_INPUT}")),
            "{screen}"
        );
        assert!(!screen.contains("anet pull"), "{screen}");
    }

    #[test]
    fn a_model_name_cannot_steer_the_terminal_or_wrap_the_header() {
        let screen = header("evil\u{1b}]0;owned\u{7}-model", Some(100), true);
        assert!(!screen.contains("\u{1b}]0;"), "{screen:?}");
        assert!(screen.contains("evil]0;owned-model"), "{screen:?}");

        let long = "a".repeat(200);
        let screen = header(&long, Some(80), false);
        let line = screen.lines().nth(2).unwrap();
        assert_eq!(line.chars().count(), 80, "{line}");
        assert!(line.ends_with('…'));
    }
}
