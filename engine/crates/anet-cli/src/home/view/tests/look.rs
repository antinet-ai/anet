//! The look of every frame (specs/0199, TSC-6, TSC-17, TSC-19, TSC-24,
//! TSC-33): the colours, the sizes, the mark, the cards, and what text from
//! outside can do.

use super::{ORANGE, every_frame, frame, lines, pictured};
use crate::home::state::{Card, Site, View};
use crate::home::view::{Paint, Places};
use crate::screen::Accent;

/// TSC-6.
#[test]
fn only_the_accent_and_three_colours_of_state_are_written_and_none_without_colour() {
    use ratatui_core::style::{Color, Modifier};
    for state in every_frame() {
        let buffer = frame(&state, ORANGE);
        let mut selected_rows = std::collections::BTreeSet::new();
        for row in 0..buffer.area.height {
            for column in 0..buffer.area.width {
                let cell = &buffer[(column, row)];
                assert!(
                    matches!(
                        cell.fg,
                        Color::Reset
                            | Color::Indexed(166)
                            | Color::Green
                            | Color::Yellow
                            | Color::Red
                    ),
                    "{:?} at {column},{row}",
                    cell.fg
                );
                assert_eq!(cell.bg, Color::Reset, "no ground is filled");
                assert!(
                    !cell
                        .modifier
                        .intersects(Modifier::SLOW_BLINK | Modifier::RAPID_BLINK)
                );
                if cell.modifier.contains(Modifier::REVERSED) {
                    selected_rows.insert(row);
                }
                // A coloured dot always stands beside a word.
                if cell.symbol() == "●" && cell.fg != Color::Reset {
                    let word = buffer[(column + 2, row)].symbol();
                    assert!(
                        word.chars().all(char::is_alphanumeric),
                        "{word:?} at {column},{row}"
                    );
                }
            }
        }
        assert!(
            selected_rows.len() <= 1,
            "one selected row at most: {selected_rows:?}"
        );

        let without_colour = frame(
            &state,
            Paint {
                accent: Accent::Orange,
                colours: false,
            },
        );
        assert!(
            without_colour
                .content()
                .iter()
                .all(|cell| cell.fg == Color::Reset)
        );
        let sixteen = frame(
            &state,
            Paint {
                accent: Accent::Bold,
                colours: true,
            },
        );
        assert!(
            sixteen
                .content()
                .iter()
                .all(|cell| cell.fg != Color::Indexed(166))
        );
    }
    let sixteen = frame(
        &pictured(110, 26),
        Paint {
            accent: Accent::Bold,
            colours: true,
        },
    );
    let key = &sixteen[(2, 25)];
    assert_eq!(key.symbol(), "E");
    assert!(key.modifier.contains(Modifier::BOLD) && key.fg == Color::Reset);
}

/// TSC-17.
#[test]
fn nothing_from_outside_can_steer_the_terminal_from_a_cell() {
    let hostile = "evil\u{1b}[2J\u{1b}]0;t\u{7}\rname\u{9b}31m";
    let mut state = pictured(110, 26);
    state.models[0].name = hostile.to_string();
    state.models[0].kind = hostile.to_string();
    state.status.loaded[0].name = hostile.to_string();
    state.status.apps = Some((hostile.to_string(), true));
    state.catalog[0].name = hostile.to_string();
    state.pulls[0].name = hostile.to_string();
    state.activities[0].model = hostile.to_string();
    state.activities[0].detail = hostile.to_string();
    state.machine = Some(hostile.to_string());
    for view in [View::Models, View::Catalog] {
        state.view = view;
        let buffer = frame(&state, ORANGE);
        for cell in buffer.content() {
            assert!(
                cell.symbol()
                    .chars()
                    .all(|character| !character.is_control()),
                "{:?}",
                cell.symbol()
            );
        }
        assert!(lines(&buffer).join("\n").contains("evil[2J]0;tname31m"));
    }
}

/// TSC-19.
#[test]
fn the_cards_move_below_the_table_on_a_narrow_terminal_and_a_small_one_says_what_it_needs() {
    let wide = Places::of(120, 30);
    assert_eq!((wide.table.width, wide.upper_card.x), (74, 76));
    assert_eq!(
        wide.upper_card.y, wide.table.y,
        "the cards stand beside the table"
    );
    let hundred = Places::of(100, 30);
    assert_eq!(hundred.upper_card.y, hundred.table.y);
    for columns in [99, 80] {
        let narrow = Places::of(columns, 30);
        assert_eq!(narrow.table.width, columns - 2);
        assert_eq!(
            narrow.upper_card.y,
            narrow.table.bottom(),
            "the cards stand below"
        );
        assert_eq!(narrow.lower_card.y, narrow.upper_card.y);
        assert_eq!(narrow.lower_card.right(), columns - 1);
    }
    let drawn = lines(&frame(&pictured(80, 20), ORANGE));
    let cards_row = usize::from(Places::of(80, 20).upper_card.y);
    assert!(drawn[7].starts_with(" ╭─ Models ─"), "{}", drawn[7]);
    assert!(drawn[cards_row].contains("╭─ Loaded ─") && drawn[cards_row].contains("╭─ Activity ─"));

    for (columns, rows) in [(79, 30), (110, 19)] {
        let drawn = lines(&frame(&pictured(columns, rows), ORANGE));
        assert_eq!(
            drawn[0],
            format!("anet needs 80 columns and 20 rows; this terminal has {columns} and {rows}")
        );
        assert!(drawn[1..].iter().all(String::is_empty));
    }
}

/// TSC-24.
#[test]
fn the_mark_stands_in_the_terminals_own_colour_and_is_smaller_on_a_short_terminal() {
    use crate::screen::{MARK, SMALL_MARK};
    use ratatui_core::style::{Color, Modifier};
    for (rows, mark) in [
        (26, &MARK[..]),
        (25, &SMALL_MARK[..]),
        (20, &SMALL_MARK[..]),
    ] {
        let buffer = frame(&pictured(110, rows), ORANGE);
        let drawn = lines(&buffer);
        for (row, line) in mark.iter().enumerate() {
            assert!(
                drawn[row].starts_with(&format!("  {}", line.trim_end())),
                "{rows}: {}",
                drawn[row]
            );
        }
        let mark_columns = u16::try_from(mark[0].chars().count()).unwrap();
        for row in 0..u16::try_from(mark.len()).unwrap() {
            for column in 2..2 + mark_columns {
                let cell = &buffer[(column, row)];
                assert_eq!((cell.fg, cell.modifier), (Color::Reset, Modifier::empty()));
            }
        }
        assert!(drawn[1].ends_with("anet"));
        assert!(drawn[usize::from(Places::of(110, rows).table.y)].contains("╭─ Models"));
    }
    assert!(SMALL_MARK.len() <= 6);
}

/// TSC-33.
#[test]
fn every_panel_is_a_card_with_its_title_in_the_edge_and_no_rule_inside() {
    for state in every_frame() {
        if state.site != Site::Answering {
            continue;
        }
        let buffer = frame(&state, ORANGE);
        let drawn = lines(&buffer);
        let places = Places::of(state.columns, state.rows);
        let cards: Vec<_> = if state.card == Card::Keys {
            Vec::new()
        } else {
            vec![places.table, places.upper_card, places.lower_card]
        };
        for card in cards {
            let top: String = (card.x..card.right())
                .map(|column| buffer[(column, card.y)].symbol().to_string())
                .collect();
            assert!(top.starts_with("╭─ ") && top.ends_with('╮'), "{top}");
            assert!(
                top.chars().nth(3).is_some_and(char::is_alphanumeric),
                "a title: {top}"
            );
            assert_eq!(buffer[(card.x, card.bottom() - 1)].symbol(), "╰");
            for row in card.y + 1..card.bottom() - 1 {
                assert_eq!(buffer[(card.x, row)].symbol(), "│");
                assert_eq!(
                    buffer[(card.x + 1, row)].symbol(),
                    " ",
                    "one empty column inside"
                );
                for column in card.x + 1..card.right() - 1 {
                    let inside = buffer[(column, row)].symbol();
                    assert!(
                        !inside
                            .chars()
                            .any(|c| ('\u{2500}'..='\u{257f}').contains(&c)),
                        "a rule inside a card at {column},{row}: {inside:?}"
                    );
                }
            }
        }
        // Text, and besides it only the edges, the bars, the mark, and the
        // marks of a row, a state and a key.
        for character in drawn.join("").chars() {
            let allowed = character.is_ascii()
                || character.is_alphanumeric()
                || matches!(character,
                    '\u{2500}'..='\u{257f}' | '\u{2580}'..='\u{259f}' | '\u{2800}'..='\u{28ff}'
                    | '\u{2000}'..='\u{206f}' | '·' | '●' | '▸' | '↑' | '↓');
            assert!(allowed, "{character:?} is drawn");
        }
    }
}
