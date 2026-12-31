//! The start screen and the chat header (TCH-1, TCH-3, TCH-6): a column of
//! text beside the Antinet mark, centred on each other.

use super::terminal::{Accent, printable};
use std::io::{self, Write};

/// The small Antinet logo (`antinet-logo-small-*.svg`) rasterised to braille
/// at 44 × 44 dots: a braille cell is two dots wide and four tall, and a
/// terminal cell about twice as tall as wide, so the dots come out square
/// and the circle round.
pub const MARK: [&str; 11] = [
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
/// The same mark at half the size, for a terminal too short for the whole
/// one beside a table (specs/0199, TSC-24): each square of two by two dots
/// of the mark above is one dot here, lit where at least two of the four
/// are. `records/specs/0199-terminal-screen/look/small_mark.py` makes it.
pub const SMALL_MARK: [&str; 6] = [
    " ⢀⣴⣾⣿⣿⣿⣷⣦⡀ ",
    "⣰⣿⣿⣿⣿⣿⣿⣿⣿⣿⣆",
    "⣬⣭⠤⠤⠤⠔⠒⠒ ⣛⣛",
    "⢿⡟⢐⣛⣛⣛⣛⣁⣼⣿⡿",
    "⠈⠻⣿⣿⣿⣿⣿⣿⣿⠟⠁",
    "  ⠈⠙⠛⠛⠛⠋⠁  ",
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
/// The one name beside the mark (specs/0199, TSC-24); `anet version` gives
/// the release.
const NAME: &str = "anet";
/// Between two keys of the chat header's line.
const KEY_GAP: &str = "   ";

/// What the screens say about this machine.
pub struct ScreenFacts {
    /// "Apple M4 · 16 GB"; `None` when nothing about the machine could be read.
    pub machine: Option<String>,
}

impl ScreenFacts {
    /// The machine's line, or an empty one where nothing could be read.
    fn about(&self) -> Line {
        match &self.machine {
            Some(machine) => Line::Text(machine.clone(), Tone::Dim),
            None => Line::Blank,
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
    /// Keys in the accent, each before the word that says what it does.
    Keys(&'static [(&'static str, &'static str)]),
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

/// The chat header's one line of keys (specs/0199, TSC-24); `/help` lists
/// every command.
const CHAT_KEYS: [(&str, &str); 3] = [
    ("/help", "commands"),
    ("/raw", "the answer as sent"),
    ("Ctrl-C", "stop"),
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
        facts.about(),
        Line::Blank,
        Line::Text(RULE.to_string(), Tone::Dim),
        Line::Text("Get started".to_string(), Tone::Bold),
        Line::Blank,
    ];
    lines.extend(START_COMMANDS.map(|(command, note)| Line::Command(command, note)));
    lines.push(Line::Blank);
    lines.push(Line::Command("anet help <command>", "how one is used"));
    lines.push(Line::Command("anet help --all", "every command"));
    write_beside_mark(out, &lines, columns, styled, Accent::Bold)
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
        facts.about(),
        Line::Blank,
        Line::Text(RULE.to_string(), Tone::Dim),
        Line::Text("Get started".to_string(), Tone::Bold),
        Line::Blank,
    ];
    lines.extend(PROMPT_COMMANDS.map(|(command, note)| Line::Command(command, note)));
    lines.push(Line::Blank);
    lines.push(Line::Command("Ctrl-C", "stop a reply"));
    lines.push(Line::Command("/bye", END_OF_INPUT));
    write_beside_mark(out, &lines, columns, styled, Accent::Bold)
}

/// The top of a conversation (TCH-6; specs/0199, TSC-24): the name and the
/// model beside the mark, and one line that names the chat's keys.
pub fn write_chat_header(
    out: &mut impl Write,
    model: &str,
    columns: Option<usize>,
    styled: bool,
    accent: Accent,
) -> io::Result<()> {
    let model = fit_to_text_column(&printable(model), columns);
    let lines = [
        Line::Blank,
        Line::Blank,
        Line::Text(NAME.to_string(), Tone::Bold),
        Line::Text(model, Tone::Plain),
        Line::Blank,
        Line::Keys(&CHAT_KEYS),
    ];
    write_beside_mark(out, &lines, columns, styled, accent)?;
    out.write_all(b"\n")?;
    out.flush()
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
    accent: Accent,
) -> io::Result<()> {
    let with_mark = shows_mark(columns);
    let rows = if with_mark {
        lines.len().max(MARK_TOP + MARK.len())
    } else {
        lines.len()
    };
    for index in 0..rows {
        let line = lines.get(index).unwrap_or(&Line::Blank);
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
        write_text(out, line, styled, accent)?;
        out.write_all(b"\n")?;
    }
    out.write_all(b"\n")?;
    out.flush()
}

fn write_text(out: &mut impl Write, line: &Line, styled: bool, accent: Accent) -> io::Result<()> {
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
        Line::Keys(keys) => {
            for (index, (key, word)) in keys.iter().enumerate() {
                if index > 0 {
                    out.write_all(KEY_GAP.as_bytes())?;
                }
                if styled {
                    write!(out, "{}{key}\x1b[0m {word}", accent.escape())?;
                } else {
                    write!(out, "{key} {word}")?;
                }
            }
            Ok(())
        }
    }
}

/// Bold and dim: the text and the mark stand in the terminal's own text
/// colour (TCH-2), and only a key of the chat header takes the accent.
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
        write_chat_header(&mut out, model, columns, styled, Accent::Orange).unwrap();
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
        assert_eq!(lines[1], format!("  {}    anet", MARK[0]));
        assert_eq!(lines[2], format!("  {}    Apple M4 · 16 GB", MARK[1]));
        assert_eq!(lines[3], format!("  {}", MARK[2].trim_end()));
        assert!(!screen.contains("antinet"), "{screen}");
        assert!(
            !screen.contains(env!("CARGO_PKG_VERSION")),
            "the release is not on the screen: {screen}"
        );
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
    fn a_machine_that_cannot_be_read_leaves_its_line_empty() {
        let mut out = Vec::new();
        write_start_screen(&mut out, &ScreenFacts { machine: None }, Some(100), false).unwrap();
        let screen = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = screen.lines().collect();
        assert_eq!(lines[1], format!("  {}    anet", MARK[0]));
        assert_eq!(lines[2], format!("  {}", MARK[1].trim_end()));
    }

    #[test]
    fn a_narrow_terminal_drops_the_mark_and_keeps_every_word() {
        let screen = start(Some(50), false);
        for row in MARK {
            assert!(!screen.contains(row.trim()), "{screen}");
        }
        assert!(screen.contains("\n  anet\n"), "{screen}");
        assert!(screen.contains("\n    anet chat <model>   chat in the terminal\n"));
        let narrow = header("test-model", Some(50), false);
        assert!(narrow.contains("\n  anet\n  test-model\n"), "{narrow}");
        assert!(narrow.contains("/raw the answer as sent"), "{narrow}");
    }

    #[test]
    fn an_unknown_width_keeps_the_mark() {
        assert!(start(None, false).contains(MARK[0]));
    }

    #[test]
    fn styling_is_bold_and_dim_only_and_the_mark_has_no_escape_of_its_own() {
        let screen = start(Some(100), true);
        assert!(screen.contains(&format!("{}    \x1b[1manet\x1b[0m", MARK[0])));
        assert!(screen.contains("\x1b[2mApple M4 · 16 GB\x1b[0m"));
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

    /// specs/0199, TSC-24.
    #[test]
    fn the_chat_header_names_the_model_and_its_keys_in_one_line() {
        let screen = header("qwen3-0.6b", Some(100), false);
        let lines: Vec<&str> = screen.lines().collect();
        assert_eq!(lines[0], "");
        assert_eq!(lines[1], format!("  {}", MARK[0].trim_end()));
        assert_eq!(lines[2], format!("  {}    anet", MARK[1]));
        assert_eq!(lines[3], format!("  {}    qwen3-0.6b", MARK[2]));
        assert_eq!(
            lines[5],
            format!(
                "  {}    /help commands   /raw the answer as sent   Ctrl-C stop",
                MARK[4]
            )
        );
        assert_eq!(lines[11], format!("  {}", MARK[10].trim_end()));
        assert_eq!(&lines[12..], ["", ""], "two empty lines above the prompt");
        assert!(!screen.contains(RULE), "{screen}");
        assert!(!screen.contains(env!("CARGO_PKG_VERSION")), "{screen}");
    }

    #[test]
    fn the_keys_of_the_chat_header_are_in_the_accent_and_no_mark_cell_is_coloured() {
        let screen = header("qwen3:4b", Some(100), true);
        assert!(
            screen.contains(
                "\x1b[38;5;166m/help\x1b[0m commands   \x1b[38;5;166m/raw\x1b[0m the answer as sent   \x1b[38;5;166mCtrl-C\x1b[0m stop"
            ),
            "{screen:?}"
        );
        for row in MARK {
            assert!(screen.contains(&format!("  {}", row.trim_end())), "{row}");
        }
        let mut bold = Vec::new();
        write_chat_header(&mut bold, "qwen3:4b", Some(100), true, Accent::Bold).unwrap();
        let bold = String::from_utf8(bold).unwrap();
        assert!(
            bold.contains("\x1b[1m/raw\x1b[0m the answer as sent"),
            "{bold:?}"
        );
        assert!(!bold.contains("38;5"), "{bold:?}");
    }

    #[test]
    fn the_prompt_screen_lists_the_prompt_commands_beside_the_mark() {
        let mut out = Vec::new();
        write_prompt_screen(&mut out, &facts(), Some(100), false).unwrap();
        let screen = String::from_utf8(out).unwrap();
        assert!(
            screen.contains(&format!("{}    anet\n", MARK[0])),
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
        let line = screen.lines().nth(3).unwrap();
        assert_eq!(line.chars().count(), 80, "{line}");
        assert!(line.ends_with('…'));
    }
}
