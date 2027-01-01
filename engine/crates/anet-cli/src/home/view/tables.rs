//! The table at the left (TSC-4, TSC-11, TSC-14): the models of the store,
//! the catalog, or the connections, each with one selected row, no rule
//! between rows and no line between columns (TSC-33).

use super::{Canvas, file_size_parts, memory_parts};
use crate::home::state::{CatalogFit, Focus, RowState, Sort, State};
use ratatui_core::layout::Rect;
use ratatui_core::style::Style;

/// Where the columns of the models table stand in a card 64 columns wide,
/// as in the approved pictures; a wider card gives the room to the name.
const NAME_FROM: u16 = 4;
const KIND_BEFORE_END: u16 = 37;
const SIZE_END_BEFORE_END: u16 = 18;
const STATE_BEFORE_END: u16 = 16;

/// The rows of a table that show at once, and the first of them, so that
/// the selected row is always among them.
fn window(selected: usize, count: usize, rows: u16) -> std::ops::Range<usize> {
    let rows = usize::from(rows);
    let first = (selected + 1).saturating_sub(rows);
    first..count.min(first + rows)
}

fn idle_time(seconds: u64) -> String {
    match seconds {
        0..60 => format!("{seconds} s"),
        60..3600 => format!("{} m", seconds / 60),
        _ => format!("{} h", seconds / 3600),
    }
}

/// A column's label: dim, and plain for the one the rows are ordered by or
/// narrowed to.
fn label(canvas: &Canvas<'_>, marked: bool) -> Style {
    if marked {
        canvas.paint.plain()
    } else {
        canvas.paint.dim()
    }
}

/// The selected row has its mark, and the accent as its ground while the
/// table is the panel the keys go to, so that one row of the screen at
/// most is filled.
fn mark_selected(canvas: &mut Canvas<'_>, state: &State, area: Rect, row: u16) {
    canvas.put(area.x + 2, row, area.right(), "▸", canvas.paint.plain());
    if state.focus == Focus::Table {
        canvas.select_row(row, area.x + 1, area.right() - 1);
    }
}

pub fn draw_models(canvas: &mut Canvas<'_>, state: &State, area: Rect, focused: bool) {
    canvas.card(area, "Models", focused);
    if area.height < 4 {
        return;
    }
    let paint = canvas.paint;
    let end = area.right() - 1;
    let kind_at = end - KIND_BEFORE_END;
    let size_end = end - SIZE_END_BEFORE_END;
    let state_at = end - STATE_BEFORE_END;
    let top = area.y + 1;
    let name_label = label(canvas, state.sort == Sort::Name);
    canvas.put(area.x + NAME_FROM, top, kind_at, "Name", name_label);
    let kind_label = state.kind_shown.as_deref().unwrap_or("Kind");
    let kind_style = label(canvas, state.kind_shown.is_some());
    canvas.put(kind_at, top, size_end - 8, kind_label, kind_style);
    let size_label = label(canvas, state.sort == Sort::Size);
    canvas.put_right(size_end, top, kind_at, "Size", size_label);
    let state_label = label(canvas, state.sort == Sort::LastUsed);
    canvas.put(state_at, top, end, "State", state_label);

    let rows = state.model_rows();
    if rows.is_empty() {
        let nothing = if state.models.is_empty() {
            "no models here yet"
        } else {
            "no model matches"
        };
        canvas.put(area.x + NAME_FROM, top + 1, end, nothing, paint.dim());
        return;
    }
    let shown = window(state.selected, rows.len(), area.height - 3);
    for (row, index) in (top + 1..).zip(shown) {
        let model = &rows[index];
        canvas.put(
            area.x + NAME_FROM,
            row,
            kind_at - 1,
            &model.name,
            paint.bold(),
        );
        canvas.put(kind_at, row, size_end - 8, &model.kind, paint.plain());
        let (figure, unit) = file_size_parts(model.bytes);
        canvas.put_right(
            size_end,
            row,
            kind_at,
            &format!("{figure} {unit}"),
            paint.plain(),
        );
        match &model.state {
            RowState::NotLoaded => {}
            RowState::Answering(requests) => {
                let after = canvas.put(state_at, row, end, "●", paint.green());
                canvas.put(
                    after,
                    row,
                    end,
                    &format!(" answering {requests}"),
                    paint.plain(),
                );
            }
            RowState::Pinned => {
                let after = canvas.put(state_at, row, end, "●", paint.green());
                canvas.put(after, row, end, " pinned", paint.plain());
            }
            RowState::Idle(seconds) => {
                let after = canvas.put(state_at, row, end, "●", paint.green());
                canvas.put(
                    after,
                    row,
                    end,
                    &format!(" idle {}", idle_time(*seconds)),
                    paint.dim(),
                );
            }
        }
        if index == state.selected {
            mark_selected(canvas, state, area, row);
        }
    }
}

pub fn draw_catalog(canvas: &mut Canvas<'_>, state: &State, area: Rect, focused: bool) {
    canvas.card(area, "Catalog", focused);
    if area.height < 4 {
        return;
    }
    let paint = canvas.paint;
    let end = area.right() - 1;
    let fits_at = end - 20;
    let needs_end = fits_at - 4;
    let size_end = needs_end - 9;
    let top = area.y + 1;
    canvas.put(area.x + NAME_FROM, top, size_end - 8, "Name", paint.dim());
    canvas.put_right(size_end, top, area.x, "Size", paint.dim());
    canvas.put_right(needs_end, top, size_end, "Needs", paint.dim());
    canvas.put(fits_at, top, end, "Fits", paint.dim());
    let rows = state.catalog_rows();
    if rows.is_empty() {
        canvas.put(
            area.x + NAME_FROM,
            top + 1,
            end,
            "no model matches",
            paint.dim(),
        );
        return;
    }
    let shown = window(state.selected, rows.len(), area.height - 3);
    for (row, index) in (top + 1..).zip(shown) {
        let model = &rows[index];
        canvas.put(
            area.x + NAME_FROM,
            row,
            size_end - 8,
            &model.name,
            paint.bold(),
        );
        let (size, unit) = file_size_parts(model.bytes);
        canvas.put_right(
            size_end,
            row,
            area.x,
            &format!("{size} {unit}"),
            paint.plain(),
        );
        let (needs, unit) = memory_parts(model.needs_bytes);
        canvas.put_right(
            needs_end,
            row,
            size_end,
            &format!("{needs} {unit}"),
            paint.plain(),
        );
        let (dot, word) = match &model.fit {
            CatalogFit::Here => (None, "here"),
            CatalogFit::Now => (Some(paint.green()), " now"),
            CatalogFit::AfterAnUnload(_) => (Some(paint.yellow()), " after an unload"),
            CatalogFit::No => (Some(paint.red()), " no"),
            CatalogFit::NotJudged => (None, "unknown"),
        };
        match dot {
            None => {
                canvas.put(fits_at, row, end, word, paint.dim());
            }
            Some(dot) => {
                let after = canvas.put(fits_at, row, end, "●", dot);
                canvas.put(after, row, end, word, paint.plain());
            }
        }
        if index == state.selected {
            mark_selected(canvas, state, area, row);
        }
    }
}

pub fn draw_connections(canvas: &mut Canvas<'_>, state: &State, area: Rect, focused: bool) {
    canvas.card(area, "Connections", focused);
    if area.height < 4 {
        return;
    }
    let paint = canvas.paint;
    let end = area.right() - 1;
    let top = area.y + 1;
    let name_at = area.x + NAME_FROM;
    let kind_at = name_at + 18;
    let place_at = kind_at + 10;
    let state_at = end - STATE_BEFORE_END;
    canvas.put(name_at, top, kind_at, "Name", paint.dim());
    canvas.put(kind_at, top, place_at, "Kind", paint.dim());
    canvas.put(place_at, top, state_at, "Place", paint.dim());
    canvas.put(state_at, top, end, "State", paint.dim());
    if state.connections.is_empty() {
        canvas.put(name_at, top + 1, end, "nothing is connected", paint.dim());
        return;
    }
    let shown = window(state.selected, state.connections.len(), area.height - 3);
    for (row, index) in (top + 1..).zip(shown) {
        let connection = &state.connections[index];
        canvas.put(name_at, row, kind_at - 1, &connection.name, paint.bold());
        canvas.put(kind_at, row, place_at - 1, &connection.kind, paint.plain());
        canvas.put(
            place_at,
            row,
            state_at - 1,
            &connection.place,
            paint.plain(),
        );
        canvas.put(state_at, row, end, &connection.state, paint.dim());
        if index == state.selected {
            mark_selected(canvas, state, area, row);
        }
    }
}
