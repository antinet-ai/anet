//! The frames of the screen, drawn into a buffer from the figures of the
//! approved pictures (specs/0199, TSC-3, TSC-4, TSC-6, TSC-9, TSC-11,
//! TSC-17, TSC-19, TSC-24, TSC-33).

use super::{Paint, draw};
use crate::home::state::{
    Activity, Card, CatalogModel, Connection, Fit, Focus, LoadedModel, Outcome, Pull, Site, State,
    Status, StoredModel, Verb, View,
};
use crate::screen::Accent;
use ratatui_core::buffer::Buffer;
use ratatui_core::layout::Rect;

mod look;

pub const GIB: u64 = 1 << 30;
/// What a caller who may do everything is told (TSC-36).
pub const EVERY_DECISION: [&str; 4] = [
    "LoadModel",
    "UnloadModel",
    "ImportBundle",
    "ManageConnections",
];
pub const ORANGE: Paint = Paint {
    accent: Accent::Orange,
    colours: true,
};

fn stored(name: &str, kind: &str, bytes: u64, needs: u64) -> StoredModel {
    StoredModel {
        name: name.to_string(),
        kind: kind.to_string(),
        bytes,
        needs_bytes: Some(needs),
        loaded: false,
        may_chat: true,
    }
}

fn loaded(name: &str, reserved: u64, in_flight: u64, idle_seconds: u64) -> LoadedModel {
    LoadedModel {
        name: name.to_string(),
        reserved_bytes: reserved,
        in_flight,
        idle_seconds,
        pinned: false,
        answer_tokens: 0,
    }
}

fn catalog(name: &str, bytes: u64) -> CatalogModel {
    CatalogModel {
        name: name.to_string(),
        store_name: name.replace(':', "-"),
        bytes,
    }
}

/// The state of the first approved picture.
pub fn pictured(columns: u16, rows: u16) -> State {
    let tenths = |gib_tenths: u64| gib_tenths * GIB / 10;
    let mut state = State::new(
        Some("Apple M4 · 32 GB".to_string()),
        vec![
            catalog("gemma4:e4b", 5_300_000_000),
            catalog("lfm2.5:8b-a1b", 5_000_000_000),
            catalog("gemma4:26b-a4b", 17_000_000_000),
            catalog("qwen4:35b-a3b", 35_000_000_000),
        ],
        columns,
        rows,
    );
    state.site = Site::Answering;
    state.status = Status {
        budget_bytes: 24 * GIB,
        reserved_bytes: tenths(172),
        apps: Some(("http://127.0.0.1:11434".to_string(), true)),
        allow_pull: true,
        caller_may: EVERY_DECISION.map(str::to_string).to_vec(),
        session_idle_seconds: 900,
        milliseconds_since_the_answer_before: None,
        store_free_bytes: Some(212_000_000_000),
        loaded: vec![
            loaded("gpt-oss:20b", tenths(129), 1, 0),
            loaded("qwen3:4b", tenths(29), 0, 240),
            loaded("qwen2.5-coder:1.5b", tenths(11), 0, 60),
            loaded("reranker", tenths(3), 0, 720),
        ],
    };
    state.status_at = Some(state.now);
    state.tokens_a_second = vec![("gpt-oss:20b".to_string(), 41)];
    state.models = vec![
        stored("gpt-oss:20b", "chat", 11_600_000_000, tenths(129)),
        stored("qwen3:4b", "chat", 2_500_000_000, tenths(29)),
        stored("lfm2.5-8b-a1b", "chat", 5_000_000_000, tenths(62)),
        stored("qwen2.5-coder:1.5b", "code", 1_000_000_000, tenths(11)),
        stored("reranker", "reranker", 600_000_000, tenths(3)),
        stored("embedder", "embedding", 600_000_000, tenths(3)),
    ];
    state.pulls = vec![Pull {
        name: "gemma4:26b-a4b".to_string(),
        percent: Some(62),
    }];
    state.activities = vec![
        Activity {
            verb: Verb::Load,
            model: "qwen3:4b".to_string(),
            outcome: Outcome::Done,
            detail: String::new(),
        },
        Activity {
            verb: Verb::Pull,
            model: "reranker".to_string(),
            outcome: Outcome::Done,
            detail: String::new(),
        },
    ];
    state
}

pub fn frame(state: &State, paint: Paint) -> Buffer {
    let mut buffer = Buffer::empty(Rect::new(0, 0, state.columns, state.rows));
    draw(state, paint, &mut buffer);
    buffer
}

pub fn lines(buffer: &Buffer) -> Vec<String> {
    (0..buffer.area.height)
        .map(|row| {
            let line: String = (0..buffer.area.width)
                .map(|column| buffer[(column, row)].symbol().to_string())
                .collect();
            line.trim_end().to_string()
        })
        .collect()
}

fn line_with<'frame>(frame: &'frame [String], text: &str) -> &'frame str {
    frame
        .iter()
        .find(|line| line.contains(text))
        .unwrap_or_else(|| panic!("no line holds {text:?}:\n{}", frame.join("\n")))
}

/// The states the tests draw: the first screen, a model's card, the
/// catalog, the connections, the keys, each dialog, and a site that is not
/// there.
pub fn every_frame() -> Vec<State> {
    let mut frames = vec![pictured(110, 26)];
    let mut card = pictured(110, 26);
    card.selected = 2;
    card.status.reserved_bytes = 24 * GIB - 36 * GIB / 10;
    card.card = Card::Model {
        name: "lfm2.5-8b-a1b".to_string(),
        fit: Some(Fit::Refused(
            "it needs 6.2 GB and 3.6 GB are free".to_string(),
        )),
    };
    frames.push(card);
    let mut catalog = pictured(110, 26);
    catalog.view = View::Catalog;
    catalog.status.loaded[0].in_flight = 0;
    catalog.selected = 2;
    frames.push(catalog.clone());
    catalog.card = Card::Pull {
        name: "gemma4:26b-a4b".to_string(),
    };
    catalog.status.allow_pull = false;
    frames.push(catalog);
    let mut connections = pictured(110, 26);
    connections.view = View::Connections;
    connections.connections = vec![Connection {
        name: "notes".to_string(),
        kind: "folder".to_string(),
        place: "~/notes".to_string(),
        state: "read only".to_string(),
    }];
    frames.push(connections);
    for card in [
        Card::Keys,
        Card::LeaveWhilePulling,
        Card::Remove {
            name: "embedder".to_string(),
            typed: "embed".to_string(),
        },
    ] {
        let mut state = pictured(110, 26);
        state.card = card;
        frames.push(state);
    }
    let mut failed = pictured(110, 30);
    failed.focus = Focus::Activity;
    failed.activities.insert(
        0,
        Activity {
            verb: Verb::Load,
            model: "gpt-oss:120b".to_string(),
            outcome: Outcome::Failed,
            detail: "it needs 66 GB and the site has 24 GB; anet show gpt-oss:120b says more"
                .to_string(),
        },
    );
    frames.push(failed);
    for site in [Site::None, Site::ServiceStopped, Site::NotAskedYet] {
        let mut state = State::new(Some("Apple M4 · 32 GB".to_string()), Vec::new(), 110, 26);
        state.site = site;
        frames.push(state);
    }
    frames.push(pictured(80, 20));
    frames
}

/// TSC-3.
#[test]
fn the_strip_says_what_is_known_of_the_site_and_nothing_else_of_the_product() {
    let answering = lines(&frame(&pictured(110, 26), ORANGE));
    assert_eq!(answering[1].trim_start_matches(|c: char| c != 'a'), "anet");
    assert!(
        answering[2].ends_with("Apple M4  ·  32 GB"),
        "{}",
        answering[2]
    );
    assert!(
        answering[4].ends_with(&format!(
            "memory   {}{}   17.2 of 24 GB",
            "█".repeat(20),
            "░".repeat(8)
        )),
        "{}",
        answering[4]
    );
    assert!(answering[5].ends_with("apps     http://127.0.0.1:11434  ● open"));
    let whole = answering.join("\n");
    for absent in ["antinet", env!("CARGO_PKG_VERSION"), "personal", "waiting"] {
        assert!(!whole.contains(absent), "{absent} stands on the screen");
    }

    let mut none = State::new(Some("Apple M4 · 32 GB".to_string()), Vec::new(), 110, 26);
    none.site = Site::None;
    let drawn = lines(&frame(&none, ORANGE));
    assert!(
        drawn[4].ends_with("no site on this machine yet"),
        "{}",
        drawn[4]
    );
    assert_eq!(drawn[25].trim(), "p pull a first model   q quit");
    none.site = Site::ServiceStopped;
    let drawn = lines(&frame(&none, ORANGE));
    assert!(
        drawn[4].ends_with("● the service is not running"),
        "{}",
        drawn[4]
    );
    assert_eq!(drawn[25].trim(), "Enter start the service   q quit");
    none.site = Site::NotAskedYet;
    let first = lines(&frame(&none, ORANGE));
    assert!(
        first[1].ends_with("anet") && first[4].trim_end().ends_with('⠷'),
        "{first:?}"
    );
}

/// TSC-4, and the first approved picture.
#[test]
fn the_three_panels_show_the_store_what_is_loaded_and_what_is_happening() {
    let mut state = pictured(110, 26);
    state.selected = 1;
    let drawn = lines(&frame(&state, ORANGE));
    assert_eq!(
        drawn[12],
        format!(
            " ╭─ Models {}╮ ╭─ Loaded {}╮",
            "─".repeat(53),
            "─".repeat(32)
        )
    );
    assert_eq!(
        &drawn[13..20],
        [
            " │   Name                  Kind           Size  State           │ │ ● gpt-oss:20b         12.9 GB    41 t/s │",
            " │   embedder              embedding    0.6 GB                  │ │ ● qwen3:4b             2.9 GB           │",
            " │ ▸ gpt-oss:20b           chat        11.6 GB  ● answering 1   │ │ ● qwen2.5-coder:1.5b   1.1 GB           │",
            " │   lfm2.5-8b-a1b         chat         5.0 GB                  │ │ ● reranker             0.3 GB           │",
            &format!(
                " │   qwen2.5-coder:1.5b    code         1.0 GB  ● idle 1 m      │ ╰{}╯",
                "─".repeat(41)
            ),
            &format!(
                " │   qwen3:4b              chat         2.5 GB  ● idle 4 m      │ ╭─ Activity {}╮",
                "─".repeat(30)
            ),
            " │   reranker              reranker     0.6 GB  ● idle 12 m     │ │ gemma4:26b-a4b  pulling                 │",
        ]
    );
    assert!(drawn[20].ends_with(&format!(
        "│ {}{}  62%{}│",
        "█".repeat(12),
        "░".repeat(8),
        " ".repeat(15)
    )));
    assert!(drawn[21].ends_with("│ loaded qwen3:4b                         │"));
    assert!(drawn[22].ends_with("│ pulled reranker                         │"));
    assert_eq!(
        drawn[25],
        "  Enter act   / search   p catalog   n connections   ? all keys   q quit"
    );
    assert!(
        !drawn.join("\n").contains("left"),
        "no time left of a download"
    );
}

/// TSC-9, and the second approved picture.
#[test]
fn the_card_of_a_model_says_what_a_load_takes_and_which_model_would_have_to_go() {
    let frames = every_frame();
    let drawn = lines(&frame(&frames[1], ORANGE));
    assert!(drawn[12].contains("╭─ lfm2.5-8b-a1b ─"), "{}", drawn[12]);
    assert!(drawn[13].ends_with("│ needs    6.2 GB                         │"));
    assert!(drawn[14].ends_with("│ free     3.6 GB                         │"));
    assert!(drawn[15].ends_with("│ ● does not fit beside what is loaded    │"));
    assert!(drawn[16].ends_with("│   unloading qwen3:4b frees 2.9 GB       │"));
    assert_eq!(
        drawn[25],
        "  u unload qwen3:4b and load   c chat   d remove   Esc back"
    );
    // The card covers nothing: the table stands as it did.
    assert!(drawn[13].starts_with(" │   Name                  Kind           Size  State"));

    let mut loaded = pictured(110, 26);
    loaded.selected = 1;
    loaded.card = Card::Model {
        name: "gpt-oss:20b".to_string(),
        fit: None,
    };
    let drawn = lines(&frame(&loaded, ORANGE));
    assert!(line_with(&drawn, "holds").contains("holds    12.9 GB"));
    assert_eq!(drawn[25], "  u unload   c chat   d remove   Esc back");
    loaded.card = Card::Model {
        name: "embedder".to_string(),
        fit: Some(Fit::Fits),
    };
    let drawn = lines(&frame(&loaded, ORANGE));
    assert!(line_with(&drawn, "● fits").contains("│ ● fits"));
    assert_eq!(
        drawn[25], "  l load   d remove   Esc back",
        "an embedding model has no chat"
    );
}

/// TSC-11 and TSC-12, and the third approved picture.
#[test]
fn the_catalog_has_the_layout_of_the_store_and_says_each_fit_in_a_word() {
    let frames = every_frame();
    let drawn = lines(&frame(&frames[2], ORANGE));
    assert!(drawn[12].starts_with(" ╭─ Catalog ─"), "{}", drawn[12]);
    assert_eq!(
        &drawn[13..18]
            .iter()
            .map(|line| line.split("│ ").nth(1).unwrap().trim_end())
            .collect::<Vec<_>>(),
        &[
            "  Name                  Size    Needs    Fits",
            "  gemma4:e4b          5.3 GB   4.9 GB    ● now",
            "  lfm2.5:8b-a1b       5.0 GB   6.2 GB    here",
            "▸ gemma4:26b-a4b     17.0 GB  15.8 GB    ● after an unload",
            "  qwen4:35b-a3b      35.0 GB  32.6 GB    ● no",
        ]
    );
    assert!(drawn[12].contains("╭─ gemma4:26b-a4b ─"), "{}", drawn[12]);
    assert!(drawn[13].ends_with("│ needs    15.8 GB                        │"));
    assert!(drawn[14].ends_with("│ free     6.8 GB                         │"));
    assert!(drawn[15].ends_with("│ ● fits once gpt-oss:20b is unloaded     │"));
    assert!(drawn[16].ends_with("│ disk     212.0 GB free                  │"));
    assert_eq!(
        drawn[25],
        "  Enter pull   / search   p back to models   ? all keys   q quit"
    );

    let refused = lines(&frame(&frames[3], ORANGE));
    assert!(
        line_with(&refused, "pulling models is off")
            .contains("● pulling models is off on this site")
    );
    assert!(line_with(&refused, "allow_pull").contains("serve.allow_pull, by a ConfigureAdmin"));
    assert_eq!(
        refused[25], "  Esc back",
        "no key pulls where pulls are off"
    );
}

/// TSC-14.
#[test]
fn the_connections_are_shown_read_only_with_the_command_that_changes_them() {
    let drawn = lines(&frame(&every_frame()[4], ORANGE));
    assert!(drawn[12].starts_with(" ╭─ Connections ─"));
    assert!(
        drawn[14].starts_with(" │ ▸ notes             folder    ~/notes"),
        "{}",
        drawn[14]
    );
    assert!(drawn[14].contains("read only"));
    assert_eq!(
        drawn[25],
        "  n back to models   r read again   ? all keys   q quit"
    );
    let keys = lines(&frame(&every_frame()[5], ORANGE)).join("\n");
    assert!(keys.contains("n  connections  anet connections"), "{keys}");
}

/// TSC-7 and TSC-15.
#[test]
fn an_outcome_is_shown_once_in_the_activity_card_with_the_services_reason() {
    let frames = every_frame();
    let failed = frames.iter().find(|state| state.rows == 30).unwrap();
    let drawn = lines(&frame(failed, ORANGE));
    assert!(line_with(&drawn, "could not load").contains("● could not load gpt-oss:120b"));
    assert!(line_with(&drawn, "it needs 66 GB").contains("it needs 66 GB and the site has 24 GB;"));
    assert!(line_with(&drawn, "says more").contains("anet show gpt-oss:120b says more"));
    assert_eq!(drawn.join("\n").matches("could not load").count(), 1);
    assert_eq!(
        drawn[29], "  x stop a download   Tab next panel   ? all keys   q quit",
        "the bottom line names keys and repeats no outcome"
    );
}
