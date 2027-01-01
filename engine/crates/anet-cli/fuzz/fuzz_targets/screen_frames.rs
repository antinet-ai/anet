//! Any answers of the service drawn as the screen (specs/0199, TSC-17):
//! whatever a model's name, a kind, an address, a reason or a catalog entry
//! holds, at any size of terminal and in any view, drawing ends and no cell
//! of the frame holds a character that steers a terminal.

#![no_main]
#![allow(dead_code, unused_imports)]

mod chat;
mod home;
mod screen;

use home::state::{
    Activity, Card, CatalogModel, Connection, Fit, Focus, LoadedModel, Outcome, Pull, Site, State,
    Status, StoredModel, Verb, View,
};
use home::view::{Paint, draw};
use libfuzzer_sys::fuzz_target;
use ratatui_core::buffer::Buffer;
use ratatui_core::layout::Rect;

type Model<'text> = (&'text str, &'text str, u64, Option<u64>, bool);
type Loaded<'text> = (&'text str, u64, u8, u64, bool, u64);

fuzz_target!(|input: (
    (u8, u8, u8, u8),
    Vec<Model>,
    Vec<Loaded>,
    Vec<(&str, &str, &str, &str)>,
    (&str, &str, &str),
    (u64, u64, u8, u8)
)| {
    let ((columns, rows, picks, selected), models, loaded, connections, texts, figures) = input;
    let (address, reason, typed) = texts;
    let (budget_bytes, reserved_bytes, percent, tokens) = figures;
    let (columns, rows) = (u16::from(columns) + 20, u16::from(rows) / 4 + 10);
    let catalog = models
        .iter()
        .map(|model| CatalogModel {
            name: model.0.to_string(),
            store_name: model.1.to_string(),
            bytes: model.2,
        })
        .collect();
    let mut state = State::new(Some(reason.to_string()), catalog, columns, rows);
    let first_name = models
        .first()
        .map_or(String::new(), |model| model.0.to_string());
    state.site = match picks % 6 {
        0 => Site::NotAskedYet,
        1 => Site::None,
        2 => Site::ServiceStopped,
        3 => Site::Failing(reason.to_string()),
        4 => Site::SignedOut(reason.to_string()),
        _ => Site::Answering,
    };
    if picks % 4 == 0 {
        state.signed_in_as = Some(first_name.clone());
    }
    state.status = Status {
        budget_bytes,
        reserved_bytes,
        apps: Some((address.to_string(), picks % 2 == 0)),
        allow_pull: picks % 3 == 0,
        caller_may: [
            "LoadModel",
            "UnloadModel",
            "ImportBundle",
            "ManageConnections",
        ]
        .into_iter()
        .enumerate()
        .filter(|(index, _)| (picks >> index) & 1 == 0)
        .map(|(_, action)| action.to_string())
        .collect(),
        session_idle_seconds: reserved_bytes % 2000,
        milliseconds_since_the_answer_before: Some(budget_bytes % 5000),
        store_free_bytes: Some(reserved_bytes),
        loaded: loaded
            .iter()
            .map(|model| LoadedModel {
                name: model.0.to_string(),
                reserved_bytes: model.1,
                in_flight: u64::from(model.2),
                idle_seconds: model.3,
                pinned: model.4,
                answer_tokens: model.5,
            })
            .collect(),
    };
    state.tokens_a_second = loaded
        .iter()
        .map(|model| (model.0.to_string(), u64::from(tokens)))
        .collect();
    state.models = models
        .iter()
        .map(|model| StoredModel {
            name: model.0.to_string(),
            kind: model.1.to_string(),
            bytes: model.2,
            needs_bytes: model.3,
            loaded: model.4,
            may_chat: model.4 || picks % 2 == 0,
        })
        .collect();
    state.connections = connections
        .iter()
        .map(|connection| Connection {
            name: connection.0.to_string(),
            kind: connection.1.to_string(),
            place: connection.2.to_string(),
            state: connection.3.to_string(),
        })
        .collect();
    state.pulls = vec![Pull {
        name: first_name.clone(),
        percent: Some(percent),
    }];
    state.activities = vec![Activity {
        verb: Verb::Load,
        model: first_name.clone(),
        outcome: if picks % 2 == 0 {
            Outcome::Done
        } else {
            Outcome::Failed
        },
        detail: reason.to_string(),
    }];
    state.view = match picks / 5 % 3 {
        0 => View::Models,
        1 => View::Catalog,
        _ => View::Connections,
    };
    state.focus = match picks / 15 % 3 {
        0 => Focus::Table,
        1 => Focus::Loaded,
        _ => Focus::Activity,
    };
    state.card = match picks / 45 % 6 {
        0 => Card::Resting,
        1 => Card::Model {
            name: first_name.clone(),
            fit: Some(Fit::Refused(reason.to_string())),
        },
        2 => Card::Remove {
            name: first_name.clone(),
            typed: typed.to_string(),
        },
        3 => Card::Pull { name: first_name },
        4 => Card::LeaveWhilePulling,
        _ => Card::Keys,
    };
    state.search = typed.to_string();
    state.selected = usize::from(selected);
    state.activity_selected = usize::from(selected);

    let paint = Paint {
        accent: screen::Accent::Orange,
        colours: true,
    };
    let mut buffer = Buffer::empty(Rect::new(0, 0, columns, rows));
    draw(&state, paint, &mut buffer);
    for cell in buffer.content() {
        assert!(
            cell.symbol()
                .chars()
                .all(|character| !character.is_control()),
            "a control character stands in a cell: {:?}",
            cell.symbol()
        );
    }
});
