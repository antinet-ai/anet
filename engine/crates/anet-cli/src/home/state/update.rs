//! The one function of the screen that decides (specs/0199): a key or an
//! answer goes in, the state changes, and the requests to send come out.
//! Every key handled here is named in the bottom line of its panel or in
//! `?` (TSC-7).

use super::{
    Activity, Card, CatalogFit, Event, Fit, Focus, Key, Outcome, Pull, Request, Site, Sort, State,
    Status, Verb, View,
};

/// The rows PageUp and PageDown move by.
const PAGE_ROWS: usize = 10;

pub fn update(state: &mut State, event: Event) -> Vec<Request> {
    let mut requests = take_event(state, event);
    if matches!(state.site, Site::SignedOut(_)) {
        // Nothing more is sent once the sign-in was refused or the session
        // has ended (TSC-41); leaving and stopping a download need no
        // service.
        requests.retain(|request| {
            matches!(
                request,
                Request::Leave | Request::StopPull(_) | Request::SignOut
            )
        });
    }
    requests
}

fn take_event(state: &mut State, event: Event) -> Vec<Request> {
    match event {
        Event::Key(key) => {
            state.seconds_without_a_key = 0;
            take_key(state, key)
        }
        Event::Resized { columns, rows } => {
            state.columns = columns;
            state.rows = rows;
            Vec::new()
        }
        Event::Tick => {
            state.now += std::time::Duration::from_secs(1);
            state.seconds_without_a_key += 1;
            state.sign_out_when_left_alone()
        }
        Event::Status(Ok(status)) => take_status(state, status),
        Event::Status(Err(site)) => {
            if !matches!(state.site, Site::SignedOut(_)) {
                state.site = site;
            }
            Vec::new()
        }
        Event::Models(Ok(models)) => {
            let selected = state.selected_model().map(|row| row.name);
            state.models = models;
            if let Some(selected) = selected {
                keep_selection_on(state, &selected);
            }
            clamp_selection(state);
            Vec::new()
        }
        Event::Models(Err(reason)) => {
            // A listing that does not say what the caller may do offers no
            // model at all (TSC-39).
            if reason == super::OLDER_SERVICE {
                state.models.clear();
                clamp_selection(state);
            }
            state.note(failed(Verb::List, "the models", reason));
            Vec::new()
        }
        Event::Connections(Ok(connections)) => {
            state.connections = connections;
            clamp_selection(state);
            Vec::new()
        }
        Event::Connections(Err(reason)) => {
            state.note(failed(Verb::List, "the connections", reason));
            Vec::new()
        }
        Event::Fit { model, fit } => {
            if let Card::Model { name, fit: shown } = &mut state.card
                && *name == model
            {
                *shown = Some(fit);
            }
            Vec::new()
        }
        Event::Ended(activity) => {
            state.note(activity);
            vec![Request::ListModels]
        }
        Event::PullAdvanced { model, percent } => {
            if let Some(pull) = state.pulls.iter_mut().find(|pull| pull.name == model) {
                pull.percent = Some(percent.min(100));
            }
            Vec::new()
        }
        Event::PullEnded { model, activity } => {
            state.pulls.retain(|pull| pull.name != model);
            state.activity_selected = 0;
            state.note(activity);
            vec![Request::ListModels]
        }
    }
}

fn failed(verb: Verb, model: &str, reason: String) -> Activity {
    Activity {
        verb,
        model: model.to_string(),
        outcome: Outcome::Failed,
        detail: reason,
    }
}

/// A new answer of the service: the tokens of the last second are what
/// each model's count grew by since the answer before (TSC-35).
fn take_status(state: &mut State, status: Status) -> Vec<Request> {
    if matches!(state.site, Site::SignedOut(_)) {
        return Vec::new();
    }
    // The time between two answers is the asker's own measure: the
    // screen's clock ticks beside it and is not in step with it.
    let milliseconds = status
        .milliseconds_since_the_answer_before
        .filter(|milliseconds| *milliseconds > 0);
    state.tokens_a_second = match milliseconds {
        None => Vec::new(),
        Some(milliseconds) => status
            .loaded
            .iter()
            .filter_map(|model| {
                let before = state.loaded(&model.name)?.answer_tokens;
                let written = model.answer_tokens.checked_sub(before)?;
                Some((
                    model.name.clone(),
                    written.saturating_mul(1000) / milliseconds,
                ))
            })
            .filter(|(_, rate)| *rate > 0)
            .collect(),
    };
    let first_answer = state.site != Site::Answering;
    state.site = Site::Answering;
    state.status = status;
    state.status_at = Some(state.now);
    if first_answer {
        vec![Request::ListModels]
    } else {
        Vec::new()
    }
}

fn take_key(state: &mut State, key: Key) -> Vec<Request> {
    if key == Key::Interrupt {
        return leave(state);
    }
    if state.is_too_small() {
        return match key {
            Key::Character('q') => leave(state),
            _ => Vec::new(),
        };
    }
    if state.searching {
        return take_search_key(state, key);
    }
    match state.card.clone() {
        Card::Remove { name, typed } => take_remove_key(state, key, name, typed),
        Card::Pull { name } => take_pull_key(state, key, name),
        Card::LeaveWhilePulling => match key {
            Key::Character('y') => {
                let mut requests: Vec<Request> = state
                    .pulls
                    .iter()
                    .map(|pull| Request::StopPull(pull.name.clone()))
                    .collect();
                requests.push(Request::Leave);
                requests
            }
            _ => {
                state.card = Card::Resting;
                Vec::new()
            }
        },
        Card::Keys => {
            state.card = Card::Resting;
            Vec::new()
        }
        Card::Model { name, fit } => take_model_key(state, key, name, fit),
        Card::Resting => take_resting_key(state, key),
    }
}

fn leave(state: &mut State) -> Vec<Request> {
    if state.pulls.is_empty() || state.card == Card::LeaveWhilePulling {
        let mut requests: Vec<Request> = state
            .pulls
            .iter()
            .map(|pull| Request::StopPull(pull.name.clone()))
            .collect();
        requests.push(Request::Leave);
        return requests;
    }
    state.card = Card::LeaveWhilePulling;
    Vec::new()
}

fn take_search_key(state: &mut State, key: Key) -> Vec<Request> {
    match key {
        Key::Character(character) => state.search.push(character),
        Key::Backspace => {
            state.search.pop();
        }
        Key::Enter => state.searching = false,
        Key::Escape => {
            state.searching = false;
            state.search.clear();
        }
        Key::Up | Key::Down | Key::PageUp | Key::PageDown => move_selection(state, key),
        Key::Tab | Key::Interrupt => {}
    }
    clamp_selection(state);
    Vec::new()
}

/// A model is removed only after its name was typed, and never while it
/// answers (TSC-13).
fn take_remove_key(state: &mut State, key: Key, name: String, mut typed: String) -> Vec<Request> {
    match key {
        Key::Character(character) => typed.push(character),
        Key::Backspace => {
            typed.pop();
        }
        Key::Escape => {
            state.card = Card::Resting;
            return Vec::new();
        }
        Key::Enter if typed == name => {
            state.card = Card::Resting;
            let answering = state.loaded(&name).is_some_and(|model| model.in_flight > 0);
            if answering {
                state.note(failed(
                    Verb::Remove,
                    &name,
                    format!("it is answering; stop it first with anet stop {name}"),
                ));
                return Vec::new();
            }
            return vec![Request::Remove(name)];
        }
        _ => {}
    }
    state.card = Card::Remove { name, typed };
    Vec::new()
}

fn take_pull_key(state: &mut State, key: Key, name: String) -> Vec<Request> {
    match key {
        Key::Character('y') if state.may_pull_now() => {
            state.card = Card::Resting;
            if state.pulls.iter().any(|pull| pull.name == name) {
                return Vec::new();
            }
            state.pulls.push(Pull {
                name: name.clone(),
                percent: None,
            });
            vec![Request::Pull(name)]
        }
        Key::Character('y') => Vec::new(),
        Key::Escape | Key::Character('q') => {
            state.card = Card::Resting;
            Vec::new()
        }
        _ => Vec::new(),
    }
}

/// A site that answers says whether it takes pulls; where none exists the
/// first pull makes a personal one, which does (specs/0147, TWI-1).
pub fn may_pull(state: &State) -> bool {
    match state.site {
        Site::Answering => state.status.allow_pull,
        Site::None | Site::ServiceStopped => true,
        Site::NotAskedYet | Site::Failing(_) | Site::SignedOut(_) => false,
    }
}

fn take_model_key(state: &mut State, key: Key, name: String, fit: Option<Fit>) -> Vec<Request> {
    let stored = state.stored(&name).cloned();
    let is_loaded = state.loaded(&name).is_some();
    match key {
        Key::Escape => state.card = Card::Resting,
        Key::Character('c')
            if stored.as_ref().is_some_and(|model| model.chats()) && state.may_chat_with(&name) =>
        {
            state.card = Card::Resting;
            return vec![Request::Chat(name)];
        }
        Key::Character('l') if !is_loaded && fit == Some(Fit::Fits) && state.may_load() => {
            state.card = Card::Resting;
            return vec![Request::Load(name)];
        }
        Key::Character('u') if is_loaded && state.may_unload() => {
            state.card = Card::Resting;
            return vec![Request::Unload(name)];
        }
        Key::Character('u') if !is_loaded && state.may_unload() && state.may_load() => {
            let room_from = stored
                .and_then(|model| model.needs_bytes)
                .and_then(|needs| state.unload_that_makes_room(needs, &name))
                .map(|model| model.name.clone());
            if let (Some(unload), Some(Fit::Refused(_))) = (room_from, &fit) {
                state.card = Card::Resting;
                return vec![Request::UnloadThenLoad { unload, load: name }];
            }
        }
        Key::Character('d') if state.may_remove(&name) => {
            state.card = Card::Remove {
                name,
                typed: String::new(),
            };
        }
        Key::Up
        | Key::Down
        | Key::PageUp
        | Key::PageDown
        | Key::Character('j' | 'k' | 'g' | 'G') => {
            move_selection(state, key);
            return open_selected(state);
        }
        Key::Character('q') => return leave(state),
        Key::Character('?') => state.card = Card::Keys,
        _ => {}
    }
    Vec::new()
}

fn take_resting_key(state: &mut State, key: Key) -> Vec<Request> {
    match key {
        Key::Character('q') => return leave(state),
        Key::Character('?') => state.card = Card::Keys,
        Key::Character('/') => {
            state.focus = Focus::Table;
            state.searching = true;
        }
        Key::Character('s') => {
            state.sort = match state.sort {
                Sort::Name => Sort::Size,
                Sort::Size => Sort::LastUsed,
                Sort::LastUsed => Sort::Name,
            };
        }
        Key::Character('f') => {
            let kinds = state.kinds();
            let next = match &state.kind_shown {
                None => kinds.first().cloned(),
                Some(shown) => kinds
                    .iter()
                    .position(|kind| kind == shown)
                    .and_then(|at| kinds.get(at + 1).cloned()),
            };
            state.kind_shown = next;
            clamp_selection(state);
        }
        Key::Character('p') => return show(state, View::Catalog),
        // The view is always left by the key that opened it.
        Key::Character('n') if state.view == View::Connections || state.may_see_connections() => {
            return show(state, View::Connections);
        }
        Key::Character('r') if state.may_ask_the_service() => {
            return match state.view {
                View::Connections if state.may_see_connections() => {
                    vec![Request::ListModels, Request::ListConnections]
                }
                View::Models | View::Catalog | View::Connections => vec![Request::ListModels],
            };
        }
        Key::Tab => {
            state.focus = match state.focus {
                Focus::Table => Focus::Loaded,
                Focus::Loaded => Focus::Activity,
                Focus::Activity => Focus::Table,
            };
            state.activity_selected = 0;
        }
        Key::Escape => {
            state.search.clear();
            clamp_selection(state);
        }
        Key::Enter if state.site == Site::ServiceStopped => return vec![Request::StartService],
        Key::Enter if state.focus == Focus::Table => return open_selected(state),
        Key::Character('c') if state.focus == Focus::Table => {
            let chat_model = state
                .selected_model()
                .filter(|row| row.kind == "chat" && state.may_chat_with(&row.name))
                .map(|row| row.name);
            if let Some(name) = chat_model {
                return vec![Request::Chat(name)];
            }
        }
        Key::Character('u') if state.focus == Focus::Loaded && state.may_unload() => {
            let loaded = state.status.loaded.get(state.activity_selected);
            if let Some(model) = loaded {
                return vec![Request::Unload(model.name.clone())];
            }
        }
        Key::Character('x') if state.focus == Focus::Activity => {
            if let Some(pull) = state.pulls.get(state.activity_selected) {
                return vec![Request::StopPull(pull.name.clone())];
            }
        }
        Key::Up
        | Key::Down
        | Key::PageUp
        | Key::PageDown
        | Key::Character('j' | 'k' | 'g' | 'G') => {
            move_selection(state, key);
        }
        _ => {}
    }
    Vec::new()
}

/// `p` and `n` open their view, and the same key goes back to the models.
fn show(state: &mut State, view: View) -> Vec<Request> {
    state.view = if state.view == view {
        View::Models
    } else {
        view
    };
    state.focus = Focus::Table;
    state.selected = 0;
    state.search.clear();
    match state.view {
        View::Connections => vec![Request::ListConnections],
        View::Models | View::Catalog => Vec::new(),
    }
}

/// Enter on a row: a model's card, or the question before a pull.
fn open_selected(state: &mut State) -> Vec<Request> {
    if let Some(row) = state.selected_model() {
        let asks = state.loaded(&row.name).is_none() && state.may_ask_the_fit();
        state.card = Card::Model {
            name: row.name.clone(),
            fit: asks.then_some(Fit::Asked),
        };
        return if asks {
            vec![Request::Fit(row.name)]
        } else {
            Vec::new()
        };
    }
    if let Some(row) = state.selected_catalog() {
        if row.fit == CatalogFit::Here {
            state.view = View::Models;
            state.search.clear();
            keep_selection_on(state, &row.store_name);
            return open_selected(state);
        }
        if state.offers_a_pull() {
            state.card = Card::Pull { name: row.name };
        }
    }
    Vec::new()
}

fn move_selection(state: &mut State, key: Key) {
    let count = match state.focus {
        Focus::Table => state.row_count(),
        Focus::Loaded => state.status.loaded.len(),
        Focus::Activity => state.pulls.len(),
    };
    let selected = match state.focus {
        Focus::Table => &mut state.selected,
        Focus::Loaded | Focus::Activity => &mut state.activity_selected,
    };
    let last = count.saturating_sub(1);
    *selected = match key {
        Key::Up | Key::Character('k') => selected.saturating_sub(1),
        Key::Down | Key::Character('j') => (*selected + 1).min(last),
        Key::PageUp => selected.saturating_sub(PAGE_ROWS),
        Key::PageDown => (*selected + PAGE_ROWS).min(last),
        Key::Character('g') => 0,
        Key::Character('G') => last,
        _ => *selected,
    };
}

fn clamp_selection(state: &mut State) {
    state.selected = state.selected.min(state.row_count().saturating_sub(1));
}

fn keep_selection_on(state: &mut State, name: &str) {
    if let Some(at) = state.model_rows().iter().position(|row| row.name == name) {
        state.selected = at;
    }
}
