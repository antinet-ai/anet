//! What a formatted answer looks like (specs/0199, TSC-25 to TSC-27,
//! TSC-29, TSC-30, TSC-32).

use super::document;
use super::layout::Page;
use super::row::{Look, Row, Style};
use super::test_terminal::TestTerminal;
use super::writer::AnswerWriter;
use crate::screen::{Accent, TerminalSize};

pub const ORANGE: Look = Look {
    styled: true,
    accent: Accent::Orange,
};
pub const NO_ESCAPES: Look = Look {
    styled: false,
    accent: Accent::Orange,
};

pub fn page(columns: usize) -> Page {
    Page {
        columns,
        indent: 4,
        dim: false,
    }
}

/// Rows as text in which a run of styled characters stands as `{bd|text}`:
/// `b` bold, `d` dim, `i` italic, `a` the accent.
pub fn marked(rows: &[Row]) -> Vec<String> {
    rows.iter()
        .map(|row| {
            let mut text = String::new();
            let mut current = Style::PLAIN;
            for cell in &row.cells {
                if cell.style != current {
                    if current != Style::PLAIN {
                        text.push('}');
                    }
                    if cell.style != Style::PLAIN {
                        text.push('{');
                        for (set, letter) in [
                            (cell.style.bold, 'b'),
                            (cell.style.dim, 'd'),
                            (cell.style.italic, 'i'),
                            (cell.style.accent, 'a'),
                        ] {
                            if set {
                                text.push(letter);
                            }
                        }
                        text.push('|');
                    }
                    current = cell.style;
                }
                text.push(cell.character);
            }
            if current != Style::PLAIN {
                text.push('}');
            }
            text
        })
        .collect()
}

fn whole(answer: &str, columns: usize) -> Vec<String> {
    marked(&document::draw_whole(answer, &page(columns)))
}

fn arriving(answer: &str, columns: usize) -> Vec<String> {
    let mut document = document::Document::default();
    document.draw(answer, &page(columns), true);
    marked(document.rows())
}

fn plain_text(answer: &str, columns: usize) -> String {
    let rows = document::draw_whole(answer, &page(columns));
    let lines: Vec<String> = rows.iter().map(Row::text).collect();
    lines.join("\n")
}

const RULE_74: &str = "──────────────────────────────────────────────────────────────────────────";

#[test]
fn each_element_is_drawn_without_the_marks_that_asked_for_it() {
    let answer = "\
# Calling the service

Some **strong** words, some *emphasis*, and `code` in a line.

- first
- second
  - nested
  - again

1. one
2. two

> a quotation
> of two lines

---

Done.
";
    assert_eq!(
        whole(answer, 80),
        [
            "    {b|Calling the service}",
            "",
            "    Some {b|strong} words, some {i|emphasis}, and {a|code} in a line.",
            "",
            "    {d|• }first",
            "    {d|• }second",
            "      {d|• }nested",
            "      {d|• }again",
            "",
            "    {d|1. }one",
            "    {d|2. }two",
            "",
            "    {d|│ }a quotation of two lines",
            "",
            &format!("    {{d|{RULE_74}}}"),
            "",
            "    Done.",
        ]
    );
}

/// The answer in the owner's report of 2026-12-31: a numbered list whose
/// every item starts with a bold lead.
#[test]
fn a_numbered_list_with_a_bold_lead_in_each_item_shows_no_star() {
    let answer = "I can help you with a wide range of tasks:\n\n\
        1. **Answering questions**: I can provide information on a variety of topics, from science and technology to culture and history.\n\n\
        2. **Writing and creativity**: I can help you write articles, stories, scripts and more.\n\n\
        3. **Programming and coding**: I can help with writing and debugging code in various languages.\n";
    let drawn = whole(answer, 89);
    assert_eq!(
        drawn,
        [
            "    I can help you with a wide range of tasks:",
            "",
            "    {d|1. }{b|Answering questions}: I can provide information on a variety of topics, from",
            "       science and technology to culture and history.",
            "    {d|2. }{b|Writing and creativity}: I can help you write articles, stories, scripts and more.",
            "    {d|3. }{b|Programming and coding}: I can help with writing and debugging code in various",
            "       languages.",
        ]
    );
    assert!(!plain_text(answer, 89).contains('*'));
}

#[test]
fn paragraphs_are_wrapped_at_words_and_never_reach_the_last_column() {
    let answer = "one two three four five six seven eight nine ten eleven twelve";
    for columns in [20, 31, 40, 80] {
        let rows = document::draw_whole(answer, &page(columns));
        for row in &rows {
            assert!(row.cells.len() < columns, "{columns}: {:?}", row.text());
            assert_eq!(row.terminal_rows(columns), 1);
        }
        let words: Vec<String> = rows
            .iter()
            .flat_map(|row| {
                row.text()
                    .split_whitespace()
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(words.join(" "), answer);
    }
}

#[test]
fn code_stands_between_two_dim_rules_with_every_character_kept() {
    let long_line = format!("print({})", "\"a long argument\", ".repeat(12));
    let answer = format!(
        "Run this:\n\n```python\nimport antinet\n\n\tclient = antinet.connect()  \n{long_line}\n```\n"
    );
    let rows = document::draw_whole(&answer, &page(80));
    let drawn = marked(&rows);
    assert_eq!(drawn[0], "    Run this:");
    assert_eq!(drawn[2], format!("    {{d|── python {}}}", "─".repeat(64)));
    assert_eq!(drawn[3], "    import antinet");
    assert_eq!(drawn[4], "");
    assert_eq!(
        drawn[5], "            client = antinet.connect()  ",
        "a tab is drawn as the spaces to its next stop"
    );
    assert_eq!(drawn[6], format!("    {long_line}"));
    assert_eq!(drawn[7], format!("    {{d|{RULE_74}}}"));
    assert_eq!(drawn.len(), 8);
    assert!(
        rows[6].terminal_rows(80) > 1,
        "a long line is left to the terminal to wrap"
    );
    let code_as_shown: Vec<&str> = drawn[3..7]
        .iter()
        .map(|row| row.strip_prefix("    ").unwrap_or(row))
        .collect();
    assert_eq!(
        code_as_shown.join("\n"),
        format!("import antinet\n\n        client = antinet.connect()  \n{long_line}")
    );
}

#[test]
fn a_code_block_without_a_language_and_one_in_a_list_item() {
    let drawn = whole("- step:\n\n  ```\n  make\n  ```\n\n    indented code\n", 80);
    assert_eq!(
        drawn,
        [
            "    {d|• }step:",
            "",
            &format!("      {{d|{}}}", "─".repeat(73)),
            "      make",
            &format!("      {{d|{}}}", "─".repeat(73)),
            "",
            "      indented code",
        ]
    );
}

const ROUTES: &str = "\
| Route | Takes | Answers |
|:--|:--|--:|
| /v1/chat/completions | messages | text |
| /v1/embeddings | texts | one vector a text |
";

#[test]
fn a_table_is_set_like_the_tables_of_the_screen() {
    assert_eq!(
        whole(ROUTES, 100),
        [
            "    {d|Route}                    {d|Takes}                  {d|Answers}",
            "    {b|/v1/chat/completions}     messages                  text",
            "    {b|/v1/embeddings}           texts        one vector a text",
        ]
    );
}

#[test]
fn a_table_that_arrives_is_one_dim_line_that_counts_its_rows_until_it_is_whole() {
    let lines: Vec<&str> = ROUTES.split_inclusive('\n').collect();
    let mut answer = String::from("The routes:\n\n");
    let mut seen = Vec::new();
    for line in &lines {
        for character in line.chars() {
            answer.push(character);
            let drawn = arriving(&answer, 100);
            let last = drawn.last().unwrap().clone();
            if seen.last() != Some(&last) {
                seen.push(last);
            }
        }
    }
    let coming: Vec<&String> = seen.iter().filter(|line| line.contains("table")).collect();
    assert_eq!(
        coming,
        [
            "    {d|a table is coming}",
            "    {d|a table is coming · 1 row so far}",
            "    {d|a table is coming · 2 rows so far}",
        ]
    );
    assert!(
        seen.iter()
            .all(|line| !line.contains('|') || line.contains("{d|")),
        "no bar of the table is ever shown: {seen:?}"
    );
    answer.push_str("\nThat is all.");
    let drawn = arriving(&answer, 100);
    assert!(
        drawn.iter().all(|line| !line.contains("coming")),
        "{drawn:?}"
    );
    assert_eq!(
        drawn[2],
        "    {d|Route}                    {d|Takes}                  {d|Answers}"
    );
    assert_eq!(whole(&answer, 100), drawn);
}

#[test]
fn a_table_wider_than_the_terminal_is_drawn_one_record_a_row() {
    let wide = "\
| Route | Takes | Answers |
|---|---|---|
| /v1/chat/completions | messages, and the tools a model may call | text, as it is written |
| /v1/embeddings | texts | one vector a text |
";
    assert_eq!(
        whole(wide, 60),
        [
            "    {d|Route}    {b|/v1/chat/completions}",
            "    {d|Takes}    messages, and the tools a model may call",
            "    {d|Answers}  text, as it is written",
            "",
            "    {d|Route}    {b|/v1/embeddings}",
            "    {d|Takes}    texts",
            "    {d|Answers}  one vector a text",
        ]
    );
}

#[test]
fn a_mark_still_open_is_closed_while_the_answer_arrives_and_shown_as_sent_if_it_never_closes() {
    assert_eq!(arriving("1. **Answering", 80), ["    {d|1. }{b|Answering}"]);
    assert_eq!(arriving("1. **", 80), ["    {d|1.}"]);
    assert_eq!(
        arriving("Install `pip inst", 80),
        ["    Install {a|pip inst}"]
    );
    assert_eq!(arriving("> *so", 80), ["    {d|│ }{i|so}"]);
    assert_eq!(whole("1. **Answering", 80), ["    {d|1. }**Answering"]);
    assert_eq!(
        arriving("**never closed\n\nnext", 80),
        ["    **never closed", "", "    next"]
    );
    assert_eq!(whole("a * b_c `", 80), ["    a * b_c `"]);
}

#[test]
fn a_link_a_picture_and_html_are_text_with_the_address_in_sight() {
    let answer = "See [the guide](https://example.test/guide \"Guide\"), \
        ![a chart](https://example.test/c.png) and <https://example.test/>.\n\n\
        <script>alert(1)</script>\n\nUse <b>bold</b> &amp; \u{1b}]8;;https://evil.test\u{7}click\u{1b}]8;;\u{7} &#27;[2J\n";
    let drawn = whole(answer, 200);
    assert_eq!(
        drawn,
        [
            "    See the guide{d| https://example.test/guide \"Guide\"}, a chart{d| https://example.test/c.png} and https://example.test/.",
            "",
            "    <script>alert(1)</script>",
            "",
            "    Use <b>bold</b> & ]8;;https://evil.testclick]8;; [2J",
        ]
    );
}

#[test]
fn nothing_of_an_answer_is_lost_to_its_formatting() {
    let ragged = "| a | b |\n|---|---|\n| 1 | 2 | beyond |\n";
    assert!(
        plain_text(ragged, 80).contains("beyond"),
        "{}",
        plain_text(ragged, 80)
    );
    let definition = "Read [the notes].\n\n[the notes]: https://example.test/notes\n";
    let shown = plain_text(definition, 80);
    assert!(
        shown.contains("[the notes]: https://example.test/notes"),
        "{shown}"
    );
    assert!(shown.contains("Read [the notes]."), "{shown}");
}

fn written(answer: &str, look: Look, columns: usize) -> String {
    let size = TerminalSize { columns, rows: 40 };
    let mut out = Vec::new();
    let mut writer = AnswerWriter::new(look, 4, false);
    writer.piece(&mut out, answer, size).unwrap();
    writer.finish(&mut out, size).unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn without_escapes_the_layout_is_kept_and_the_marks_are_gone() {
    let answer =
        format!("# Title\n\n- **one**\n- `two`\n\n1. *three*\n\n{ROUTES}\n```sh\nmake\n```\n");
    let plain = written(&answer, NO_ESCAPES, 100);
    assert!(!plain.contains('\x1b'), "{plain:?}");
    assert_eq!(
        plain,
        format!(
            "    Title\n\n    • one\n    • two\n\n    1. three\n\n\
             \x20   Route                    Takes                  Answers\n\
             \x20   /v1/chat/completions     messages                  text\n\
             \x20   /v1/embeddings           texts        one vector a text\n\n\
             \x20   ── sh {}\n    make\n    {RULE_74}\n",
            "─".repeat(68)
        )
    );
}

#[test]
fn only_the_styles_of_the_look_are_written() {
    let answer = format!("# T\n\n**b** *i* `c` [l](http://x)\n\n> q\n\n{ROUTES}");
    let styled = written(&answer, ORANGE, 100);
    for escape in styled.split('\x1b').skip(1) {
        let end = escape
            .find(|character: char| character.is_ascii_alphabetic())
            .unwrap();
        let (parameters, kind) = (&escape[1..end], &escape[end..=end]);
        if kind == "A" || kind == "J" {
            continue;
        }
        assert_eq!(kind, "m", "{escape:?}");
        for parameter in parameters.replace("38;5;166", "accent").split(';') {
            assert!(
                ["0", "1", "2", "3", "accent"].contains(&parameter),
                "{parameters:?}"
            );
        }
    }
    let mut terminal = TestTerminal::new(100, 40);
    terminal.write(&styled);
    assert!(!terminal.text().contains('*'), "{}", terminal.text());
    let bold_accent = written(
        "`code`",
        Look {
            styled: true,
            accent: Accent::Bold,
        },
        100,
    );
    assert_eq!(bold_accent, "    \x1b[0;1mcode\x1b[0m\n");
}

/// Found by the fuzz target `formatted_answer`: a mark that takes no column
/// of its own, such as an Arabic shadda, is written with the letter before
/// it.
#[test]
fn a_character_without_a_column_of_its_own_is_kept() {
    let answer = "1.\u{651}Aw. **h\nsw";
    for look in [ORANGE, NO_ESCAPES] {
        let shown = written(answer, look, 105);
        assert!(shown.contains('\u{651}'), "{shown:?}");
    }
    let pieces = written_in_pieces(&["1.\u{651}", "Aw. **h", "\nsw"], NO_ESCAPES, 105);
    assert!(pieces.contains('\u{651}'), "{pieces:?}");
}

fn written_in_pieces(pieces: &[&str], look: Look, columns: usize) -> String {
    let size = TerminalSize { columns, rows: 40 };
    let mut out = Vec::new();
    let mut writer = AnswerWriter::new(look, 4, false);
    for piece in pieces {
        writer.piece(&mut out, piece, size).unwrap();
    }
    writer.finish(&mut out, size).unwrap();
    String::from_utf8(out).unwrap()
}

/// Found by the fuzz target `formatted_answer`: a tab in code that lands on
/// the terminal's last column had the terminal write the next character
/// over the one before it.
#[test]
fn a_tab_in_code_is_drawn_as_spaces_so_that_no_character_is_written_over() {
    let drawn = whole("```\na\tb\n\tc\n```\n", 80);
    assert_eq!(drawn[1], "    a       b");
    assert_eq!(drawn[2], "            c");
    assert!(!written("    x\td\n", ORANGE, 6).contains('\t'));
}

/// Found by the fuzz target `formatted_answer`: a numbered list whose items
/// wrote other numbers than their places lost characters on a terminal
/// without escapes.
#[test]
fn a_list_numbered_out_of_order_is_a_list_and_loses_nothing() {
    let answer = "1. one\n2. two\n2. three\n1. four\n";
    assert_eq!(
        whole(answer, 80),
        [
            "    {d|1. }one",
            "    {d|2. }two",
            "    {d|3. }three",
            "    {d|4. }four"
        ]
    );
    let pieces: Vec<String> = answer.chars().map(String::from).collect();
    let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
    let plain = written_in_pieces(&pieces, NO_ESCAPES, 80);
    assert_eq!(plain, "    1. one\n    2. two\n    3. three\n    4. four\n");
    let found = "1.                   **t1.*ving **: ItiOn*.\n2. n*.\n2. \r./ rmationh\n";
    let pieces: Vec<String> = found.chars().map(String::from).collect();
    let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
    let shown = written_in_pieces(&pieces, NO_ESCAPES, 124);
    for letter in ['n', 'h', 'O'] {
        assert!(
            shown.matches(letter).count() >= found.matches(letter).count(),
            "{letter} in {shown:?}"
        );
    }
}

/// Found by the fuzz target `formatted_answer`: a control character between
/// two blocks made the answer read differently in pieces than whole.
#[test]
fn a_control_character_never_decides_where_a_block_ends() {
    let answer = "\t\u{0}1.i\u{7}e.\n\r \u{b}|  \n\u{b}\n ";
    let whole_at_once = written(answer, NO_ESCAPES, 20);
    let pieces: Vec<String> = answer.chars().map(String::from).collect();
    let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
    assert_eq!(written_in_pieces(&pieces, NO_ESCAPES, 20), whole_at_once);
}
