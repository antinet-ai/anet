//! The keys (TSC-7, TSC-23): one line at the bottom that names the keys
//! that act now, and under `?` every key with the command that does the
//! same in a script. No key acts that is not named here.

use super::Canvas;
use crate::home::state::{Card, Fit, Focus, Site, State, View};
use ratatui_core::layout::Rect;

/// A key, what it does, and the command that does the same.
pub struct KeyHelp {
    pub key: &'static str,
    /// Also the name under which `State::left_out` leaves an action out.
    pub does: &'static str,
    pub command: &'static str,
}

/// Every key the screen takes.
pub const EVERY_KEY: [KeyHelp; 18] = [
    KeyHelp {
        key: "↑ ↓ j k",
        does: "move",
        command: "",
    },
    KeyHelp {
        key: "PgUp PgDn g G",
        does: "jump",
        command: "",
    },
    KeyHelp {
        key: "Tab",
        does: "next panel",
        command: "",
    },
    KeyHelp {
        key: "/",
        does: "search",
        command: "",
    },
    KeyHelp {
        key: "s",
        does: "order by name, size, last used",
        command: "",
    },
    KeyHelp {
        key: "f",
        does: "show one kind",
        command: "",
    },
    KeyHelp {
        key: "Enter",
        does: "act on the row",
        command: "anet show <model>",
    },
    KeyHelp {
        key: "c",
        does: "chat",
        command: "anet chat <model>",
    },
    KeyHelp {
        key: "l",
        does: "load",
        command: "anet load <model>",
    },
    KeyHelp {
        key: "u",
        does: "unload",
        command: "anet stop <model>",
    },
    KeyHelp {
        key: "d",
        does: "remove",
        command: "anet rm <model>",
    },
    KeyHelp {
        key: "p",
        does: "catalog",
        command: "anet pull <model>",
    },
    KeyHelp {
        key: "y",
        does: "yes",
        command: "",
    },
    KeyHelp {
        key: "x",
        does: "stop a download",
        command: "Ctrl-C in anet pull",
    },
    KeyHelp {
        key: "n",
        does: "connections",
        command: "anet connections",
    },
    KeyHelp {
        key: "r",
        does: "read the store again",
        command: "anet list",
    },
    KeyHelp {
        key: "?",
        does: "these keys",
        command: "anet help",
    },
    KeyHelp {
        key: "q Esc",
        does: "quit, or go back",
        command: "",
    },
];

const GAP: &str = "   ";

/// The keys that act now, in the order they are named.
pub fn keys_now(state: &State) -> Vec<(&'static str, String)> {
    let word = |text: &str| text.to_string();
    if state.is_too_small() {
        return vec![("q", word("quit"))];
    }
    if state.searching {
        return vec![("Enter", word("keep")), ("Esc", word("clear"))];
    }
    match &state.card {
        Card::Keys => return vec![("Esc", word("back"))],
        Card::LeaveWhilePulling => {
            return vec![
                ("y", word("stop the download and quit")),
                ("Esc", word("stay")),
            ];
        }
        Card::Remove { .. } => return vec![("Enter", word("remove")), ("Esc", word("back"))],
        Card::Pull { .. } => {
            let mut keys = Vec::new();
            if state.may_pull_now() {
                keys.push(("y", word("pull")));
            }
            keys.push(("Esc", word("back")));
            return keys;
        }
        Card::Model { name, fit } => return model_keys(state, name, fit.as_ref()),
        Card::Resting => {}
    }
    match state.site {
        Site::None => {
            return match state.view {
                View::Catalog => vec![
                    ("Enter", word("pull")),
                    ("/", word("search")),
                    ("?", word("all keys")),
                    ("q", word("quit")),
                ],
                View::Models | View::Connections => {
                    vec![("p", word("pull a first model")), ("q", word("quit"))]
                }
            };
        }
        Site::ServiceStopped => {
            return vec![("Enter", word("start the service")), ("q", word("quit"))];
        }
        Site::NotAskedYet | Site::Failing(_) | Site::SignedOut(_) => {
            return vec![("q", word("quit"))];
        }
        Site::Answering => {}
    }
    match (state.focus, state.view) {
        (Focus::Loaded, _) => {
            let mut keys = Vec::new();
            if state.may_unload() {
                keys.push(("u", word("unload")));
            }
            keys.extend([
                ("Tab", word("next panel")),
                ("?", word("all keys")),
                ("q", word("quit")),
            ]);
            keys
        }
        (Focus::Activity, _) => vec![
            ("x", word("stop a download")),
            ("Tab", word("next panel")),
            ("?", word("all keys")),
            ("q", word("quit")),
        ],
        (Focus::Table, View::Models) => {
            let mut keys = vec![
                ("Enter", word("act")),
                ("/", word("search")),
                ("p", word("catalog")),
            ];
            if state.may_see_connections() {
                keys.push(("n", word("connections")));
            }
            keys.extend([("?", word("all keys")), ("q", word("quit"))]);
            keys
        }
        (Focus::Table, View::Catalog) => {
            let mut keys = Vec::new();
            if state.offers_a_pull() {
                keys.push(("Enter", word("pull")));
            }
            keys.extend([
                ("/", word("search")),
                ("p", word("back to models")),
                ("?", word("all keys")),
                ("q", word("quit")),
            ]);
            keys
        }
        (Focus::Table, View::Connections) => vec![
            ("n", word("back to models")),
            ("r", word("read again")),
            ("?", word("all keys")),
            ("q", word("quit")),
        ],
    }
}

/// What a model's card offers: what its kind and its state allow (TSC-9).
fn model_keys(state: &State, name: &str, fit: Option<&Fit>) -> Vec<(&'static str, String)> {
    let mut keys = Vec::new();
    let stored = state.stored(name);
    let is_loaded = state.loaded(name).is_some();
    if is_loaded {
        if state.may_unload() {
            keys.push(("u", "unload".to_string()));
        }
    } else if fit == Some(&Fit::Fits) {
        if state.may_load() {
            keys.push(("l", "load".to_string()));
        }
    } else if let (Some(Fit::Refused(_)), Some(other), true) = (
        fit,
        stored
            .and_then(|model| model.needs_bytes)
            .and_then(|needs| state.unload_that_makes_room(needs, name)),
        state.may_unload() && state.may_load(),
    ) {
        keys.push(("u", format!("unload {} and load", other.name)));
    }
    if stored.is_some_and(|model| model.chats()) && state.may_chat_with(name) {
        keys.push(("c", "chat".to_string()));
    }
    if state.may_remove(name) {
        keys.push(("d", "remove".to_string()));
    }
    keys.push(("Esc", "back".to_string()));
    keys
}

/// The bottom line: each key in the accent before its word, and nothing
/// else (TSC-7). While a search is typed it stands at the start.
pub fn draw_line(canvas: &mut Canvas<'_>, state: &State, row: u16) {
    let paint = canvas.paint;
    let until = state.columns;
    let mut column = 2;
    if state.searching || (!state.search.is_empty() && state.card == Card::Resting) {
        column = canvas.put(column, row, until, "/", paint.accent());
        column = canvas.put(column, row, until, &state.search, paint.plain());
        if state.searching {
            column = canvas.put(column, row, until, "█", paint.dim());
        }
        column = canvas.put(column, row, until, GAP, paint.plain());
    }
    for (index, (key, word)) in keys_now(state).iter().enumerate() {
        if index > 0 {
            column = canvas.put(column, row, until, GAP, paint.plain());
        }
        column = canvas.put(column, row, until, key, paint.accent());
        column = canvas.put(column, row, until, &format!(" {word}"), paint.plain());
    }
}

/// The keys `?` lists for this caller: every key but those of the actions
/// the caller is not offered (TSC-38).
pub fn keys_listed(state: &State) -> Vec<&'static KeyHelp> {
    let left_out = state.left_out();
    EVERY_KEY
        .iter()
        .filter(|help| {
            !left_out
                .iter()
                .any(|left| left.action == help.does && left.command.is_none())
        })
        .collect()
}

/// The one line of `?` that names what the caller is not offered, so that
/// a missing key is not a riddle.
pub fn left_out_line(state: &State) -> Option<String> {
    let left_out = state.left_out();
    if left_out.is_empty() {
        return None;
    }
    let named: Vec<String> = left_out
        .iter()
        .map(|left| match &left.command {
            Some(command) => format!("{} ({command})", left.action),
            None => left.action.to_string(),
        })
        .collect();
    Some(format!("not offered to you here: {}", named.join(", ")))
}

/// `?`: every key in two columns, each with the command that does the same
/// where there is one (TSC-23), and below them what is left out.
pub fn draw_every_key(canvas: &mut Canvas<'_>, state: &State, area: Rect) {
    canvas.card(area, "Keys", true);
    let paint = canvas.paint;
    let left_out = left_out_line(state);
    let kept_for_the_line = if left_out.is_some() { 3 } else { 2 };
    let rows = usize::from(area.height.saturating_sub(kept_for_the_line)).max(1);
    let column_width = (area.width - 4) / 2;
    if let Some(line) = &left_out
        && area.height > 3
    {
        canvas.put(
            area.x + 2,
            area.bottom() - 2,
            area.right() - 1,
            line,
            paint.dim(),
        );
    }
    for (index, help) in keys_listed(state).into_iter().enumerate() {
        let column = area.x + 2 + column_width * u16::try_from(index / rows).unwrap_or(0);
        let row = area.y + 1 + u16::try_from(index % rows).unwrap_or(0);
        let until = (column + column_width - 1).min(area.right() - 1);
        let last_row = area.bottom() - 1 - u16::from(left_out.is_some());
        if row >= last_row || column >= area.right() - 1 {
            continue;
        }
        let after = canvas.put(column, row, until, help.key, paint.accent());
        let after = canvas.put(
            after,
            row,
            until,
            &format!("  {}", help.does),
            paint.plain(),
        );
        if !help.command.is_empty() {
            canvas.put(
                after,
                row,
                until,
                &format!("  {}", help.command),
                paint.dim(),
            );
        }
    }
}
