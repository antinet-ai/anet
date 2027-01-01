//! The two cards at the right (TSC-4, TSC-9, TSC-11 to TSC-13): the upper
//! one shows the loaded models and turns into the card of the selected
//! model or of an action; the lower one shows the downloads and what was
//! done from this screen.

use super::{Canvas, file_size_parts, memory_parts};
use crate::chat::formatted::wrap_plain;
use crate::home::state::update::may_pull;
use crate::home::state::{Card, CatalogFit, Fit, Focus, Outcome, State, View};
use ratatui_core::layout::Rect;

const BAR_CELLS: usize = 20;
const LABEL_COLUMNS: u16 = 9;

/// The rows inside a card, top to bottom.
fn inner_rows(area: Rect) -> std::ops::Range<u16> {
    area.y + 1..area.bottom().saturating_sub(1)
}

pub fn draw_upper(canvas: &mut Canvas<'_>, state: &State, area: Rect) {
    match &state.card {
        Card::Resting | Card::Keys => match (state.view, state.selected_catalog()) {
            (View::Catalog, Some(row)) => {
                canvas.card(area, &row.name, false);
                draw_room(canvas, state, area, row.needs_bytes, &row.fit);
            }
            _ => draw_loaded(canvas, state, area),
        },
        Card::Model { name, fit } => {
            canvas.card(area, name, true);
            draw_model(canvas, state, area, name, fit.as_ref());
        }
        Card::Remove { name, typed } => {
            canvas.card(area, name, true);
            draw_remove(canvas, state, area, name, typed);
        }
        Card::Pull { name } => {
            canvas.card(area, name, true);
            draw_pull(canvas, state, area, name);
        }
        Card::LeaveWhilePulling => {
            canvas.card(area, "Leave", true);
            let paint = canvas.paint;
            let (left, until) = (area.x + 2, area.right() - 1);
            let mut rows = inner_rows(area);
            if let Some(row) = rows.next() {
                let after = canvas.put(left, row, until, "●", paint.yellow());
                canvas.put(after, row, until, " a download is running", paint.plain());
            }
            if let Some(row) = rows.next() {
                canvas.put(left, row, until, "what has arrived is kept", paint.dim());
            }
        }
    }
}

/// A label and a figure of memory on one row.
fn put_memory(canvas: &mut Canvas<'_>, area: Rect, row: u16, label: &str, bytes: u64) -> u16 {
    let paint = canvas.paint;
    let (left, until) = (area.x + 2, area.right() - 1);
    canvas.put(left, row, until, label, paint.dim());
    let (figure, unit) = memory_parts(bytes);
    canvas.put(
        left + LABEL_COLUMNS,
        row,
        until,
        &format!("{figure} {unit}"),
        paint.plain(),
    )
}

fn draw_loaded(canvas: &mut Canvas<'_>, state: &State, area: Rect) {
    let focused = state.focus == Focus::Loaded;
    canvas.card(area, "Loaded", focused);
    let paint = canvas.paint;
    let (left, until) = (area.x + 2, area.right() - 1);
    if state.status.loaded.is_empty() {
        if let Some(row) = inner_rows(area).next() {
            canvas.put(left, row, until, "no model is loaded", paint.dim());
        }
        return;
    }
    // The speed stands at the right edge and the memory before it.
    let memory_end = until - 11;
    for (index, (row, model)) in inner_rows(area).zip(&state.status.loaded).enumerate() {
        let after = canvas.put(left, row, until, "●", paint.green());
        canvas.put(after + 1, row, memory_end - 8, &model.name, paint.bold());
        let (figure, unit) = memory_parts(model.reserved_bytes);
        canvas.put_right(
            memory_end,
            row,
            left,
            &format!("{figure} {unit}"),
            paint.plain(),
        );
        let speed = state
            .tokens_a_second
            .iter()
            .find(|(name, _)| *name == model.name);
        if let Some((_, tokens)) = speed {
            canvas.put_right(until - 1, row, memory_end, " t/s", paint.dim());
            canvas.put_right(
                until - 5,
                row,
                memory_end,
                &tokens.to_string(),
                paint.plain(),
            );
        }
        if focused && index == state.activity_selected {
            canvas.select_row(row, area.x + 1, area.right() - 1);
        }
    }
}

/// What the selected catalog model would take, and what is free (TSC-11).
fn draw_room(
    canvas: &mut Canvas<'_>,
    state: &State,
    area: Rect,
    needs_bytes: u64,
    fit: &CatalogFit,
) {
    let paint = canvas.paint;
    let (left, until) = (area.x + 2, area.right() - 1);
    let mut rows = inner_rows(area);
    if let Some(row) = rows.next() {
        put_memory(canvas, area, row, "needs", needs_bytes);
    }
    if let (Some((_, free)), Some(row)) = (state.memory_for_loads(), rows.next()) {
        put_memory(canvas, area, row, "free", free);
    }
    if let Some(row) = rows.next() {
        match fit {
            CatalogFit::Here => {
                canvas.put(left, row, until, "it is here already", paint.dim());
            }
            CatalogFit::Now => {
                let after = canvas.put(left, row, until, "●", paint.green());
                canvas.put(after, row, until, " fits now", paint.plain());
            }
            CatalogFit::AfterAnUnload(models) => {
                let after = canvas.put(left, row, until, "●", paint.yellow());
                let after = canvas.put(after, row, until, " fits once ", paint.plain());
                let after = canvas.put(after, row, until - 12, &models.join(" and "), paint.bold());
                let ending = if models.len() == 1 {
                    " is unloaded"
                } else {
                    " are unloaded"
                };
                canvas.put(after, row, until, ending, paint.plain());
            }
            CatalogFit::No => {
                let after = canvas.put(left, row, until, "●", paint.red());
                canvas.put(
                    after,
                    row,
                    until,
                    " does not fit this machine",
                    paint.plain(),
                );
            }
            CatalogFit::NotJudged => {
                canvas.put(
                    left,
                    row,
                    until,
                    "not judged: the service does not answer",
                    paint.dim(),
                );
            }
        }
    }
    if let (Some(row), Some(free)) = (rows.next(), state.status.store_free_bytes) {
        canvas.put(left, row, until, "disk", paint.dim());
        let (figure, unit) = file_size_parts(free);
        let after = canvas.put(
            left + LABEL_COLUMNS,
            row,
            until,
            &format!("{figure} {unit}"),
            paint.plain(),
        );
        canvas.put(after, row, until, " free", paint.dim());
    }
}

/// A model of the store: what a load needs and what is free, as the
/// service judged it, and which loaded model would have to go (TSC-9).
fn draw_model(canvas: &mut Canvas<'_>, state: &State, area: Rect, name: &str, fit: Option<&Fit>) {
    let paint = canvas.paint;
    let (left, until) = (area.x + 2, area.right() - 1);
    let mut rows = inner_rows(area);
    if let Some(loaded) = state.loaded(name) {
        if let Some(row) = rows.next() {
            put_memory(canvas, area, row, "holds", loaded.reserved_bytes);
        }
        if let Some(row) = rows.next() {
            let after = canvas.put(left, row, until, "●", paint.green());
            canvas.put(after, row, until, " loaded", paint.plain());
        }
        return;
    }
    let needs = state.stored(name).and_then(|model| model.needs_bytes);
    if let Some(row) = rows.next() {
        match needs {
            Some(needs) => {
                put_memory(canvas, area, row, "needs", needs);
            }
            None => {
                canvas.put(left, row, until, "needs", paint.dim());
                canvas.put(
                    left + LABEL_COLUMNS,
                    row,
                    until,
                    "being measured",
                    paint.dim(),
                );
            }
        }
    }
    if let Some(row) = rows.next() {
        put_memory(canvas, area, row, "free", state.free_bytes());
    }
    let Some(row) = rows.next() else {
        return;
    };
    match fit {
        None | Some(Fit::Asked) => {
            canvas.put(left, row, until, "asking the service", paint.dim());
        }
        Some(Fit::Fits) => {
            let after = canvas.put(left, row, until, "●", paint.green());
            canvas.put(after, row, until, " fits", paint.plain());
        }
        Some(Fit::Refused(reason)) => {
            let makes_room = needs.and_then(|needs| state.unload_that_makes_room(needs, name));
            let after = canvas.put(left, row, until, "●", paint.yellow());
            match makes_room {
                Some(other) => {
                    canvas.put(
                        after,
                        row,
                        until,
                        " does not fit beside what is loaded",
                        paint.plain(),
                    );
                    if let Some(row) = rows.next() {
                        let after = canvas.put(left + 2, row, until, "unloading ", paint.dim());
                        let after = canvas.put(after, row, until - 14, &other.name, paint.bold());
                        let (figure, unit) = memory_parts(other.reserved_bytes);
                        canvas.put(
                            after,
                            row,
                            until,
                            &format!(" frees {figure} {unit}"),
                            paint.dim(),
                        );
                    }
                }
                None => {
                    canvas.put(after, row, until, &format!(" {reason}"), paint.plain());
                }
            }
        }
        Some(Fit::NotJudgedNow(reason) | Fit::Unknown(reason)) => {
            let after = canvas.put(left, row, until, "●", paint.yellow());
            canvas.put(after, row, until, &format!(" {reason}"), paint.plain());
        }
    }
}

/// A model is removed once its name was typed into the card (TSC-13).
fn draw_remove(canvas: &mut Canvas<'_>, state: &State, area: Rect, name: &str, typed: &str) {
    let paint = canvas.paint;
    let (left, until) = (area.x + 2, area.right() - 1);
    let mut rows = inner_rows(area);
    if let (Some(row), Some(model)) = (rows.next(), state.stored(name)) {
        canvas.put(left, row, until, "size", paint.dim());
        let (figure, unit) = file_size_parts(model.bytes);
        canvas.put(
            left + LABEL_COLUMNS,
            row,
            until,
            &format!("{figure} {unit}"),
            paint.plain(),
        );
    }
    if let Some(row) = rows.next() {
        let after = canvas.put(left, row, until, "●", paint.yellow());
        canvas.put(
            after,
            row,
            until,
            " type its name to remove it",
            paint.plain(),
        );
    }
    if let Some(row) = rows.next() {
        let after = canvas.put(left, row, until - 1, typed, paint.bold());
        canvas.put(after, row, until, "█", paint.dim());
    }
}

/// Before a pull: the model's size and the room of the store (TSC-12).
fn draw_pull(canvas: &mut Canvas<'_>, state: &State, area: Rect, name: &str) {
    let paint = canvas.paint;
    let (left, until) = (area.x + 2, area.right() - 1);
    let mut rows = inner_rows(area);
    let model = state.catalog.iter().find(|model| model.name == name);
    if let (Some(row), Some(model)) = (rows.next(), model) {
        canvas.put(left, row, until, "size", paint.dim());
        let (figure, unit) = file_size_parts(model.bytes);
        canvas.put(
            left + LABEL_COLUMNS,
            row,
            until,
            &format!("{figure} {unit}"),
            paint.plain(),
        );
    }
    if let (Some(row), Some(free)) = (rows.next(), state.status.store_free_bytes) {
        canvas.put(left, row, until, "disk", paint.dim());
        let (figure, unit) = file_size_parts(free);
        let after = canvas.put(
            left + LABEL_COLUMNS,
            row,
            until,
            &format!("{figure} {unit}"),
            paint.plain(),
        );
        canvas.put(after, row, until, " free", paint.dim());
    }
    if may_pull(state) {
        return;
    }
    if let Some(row) = rows.next() {
        let after = canvas.put(left, row, until, "●", paint.red());
        canvas.put(
            after,
            row,
            until,
            " pulling models is off on this site",
            paint.plain(),
        );
    }
    if let Some(row) = rows.next() {
        canvas.put(left + 2, row, until, PULLS_ARE_TURNED_ON_WITH, paint.dim());
    }
}

/// What turns pulls on, as `anet pull` says it.
pub const PULLS_ARE_TURNED_ON_WITH: &str = "serve.allow_pull, by a ConfigureAdmin";

/// The downloads, each with a bar and its percent and no time left, then
/// the last actions with their outcome (TSC-4, TSC-15).
pub fn draw_activity(canvas: &mut Canvas<'_>, state: &State, area: Rect) {
    let focused = state.focus == Focus::Activity;
    canvas.card(area, "Activity", focused);
    let paint = canvas.paint;
    let (left, until) = (area.x + 2, area.right() - 1);
    let mut rows = inner_rows(area);
    for (index, pull) in state.pulls.iter().enumerate() {
        let Some(row) = rows.next() else {
            return;
        };
        let after = canvas.put(left, row, until - 9, &pull.name, paint.bold());
        canvas.put(after, row, until, "  pulling", paint.dim());
        if focused && index == state.activity_selected {
            canvas.select_row(row, area.x + 1, area.right() - 1);
        }
        let Some(row) = rows.next() else {
            return;
        };
        let percent = usize::from(pull.percent.unwrap_or(0).min(100));
        let filled = (percent * BAR_CELLS + 50) / 100;
        let after = canvas.put(left, row, until, &"█".repeat(filled), paint.plain());
        let after = canvas.put(
            after,
            row,
            until,
            &"░".repeat(BAR_CELLS - filled),
            paint.dim(),
        );
        if pull.percent.is_some() {
            canvas.put(after, row, until, &format!("  {percent}%"), paint.plain());
        }
    }
    for activity in &state.activities {
        let Some(row) = rows.next() else {
            return;
        };
        match activity.outcome {
            Outcome::Done => {
                let done = format!("{} ", activity.verb.done());
                let after = canvas.put(left, row, until, &done, paint.dim());
                let after = canvas.put(after, row, until, &activity.model, paint.plain());
                if !activity.detail.is_empty() {
                    canvas.put(
                        after,
                        row,
                        until,
                        &format!("  {}", activity.detail),
                        paint.dim(),
                    );
                }
            }
            Outcome::Failed => {
                let after = canvas.put(left, row, until, "●", paint.red());
                let what = format!(" could not {} ", activity.verb.name());
                let after = canvas.put(after, row, until, &what, paint.plain());
                canvas.put(after, row, until, &activity.model, paint.plain());
                // The service's reason and the command that fixes it, on as
                // many rows as it needs and the card has (TSC-15).
                for line in wrap_plain(&activity.detail, usize::from(until - left - 2)) {
                    let Some(row) = rows.next() else {
                        return;
                    };
                    canvas.put(left + 2, row, until, &line, paint.dim());
                }
            }
        }
    }
}
