//! The header (TSC-3, TSC-24): the Antinet mark in the terminal's own text
//! colour, and beside it the name, the machine, the memory and the address
//! for apps. Nothing else of the product stands here.

use super::{Canvas, memory_parts};
use crate::home::state::{Site, State};
use crate::screen::{MARK, SMALL_MARK};

const MARGIN: u16 = 2;
/// Between the mark and the text beside it.
const GAP: u16 = 6;
const LABEL_COLUMNS: u16 = 9;
const BAR_CELLS: u16 = 28;

pub fn draw(canvas: &mut Canvas<'_>, state: &State, header_rows: u16) {
    let paint = canvas.paint;
    let mark: &[&str] = if usize::from(header_rows) >= MARK.len() {
        &MARK
    } else {
        &SMALL_MARK
    };
    let until = state.columns;
    for (row, line) in (0u16..).zip(mark) {
        canvas.put(MARGIN, row, until, line, paint.plain());
    }
    let mark_columns = u16::try_from(mark[0].chars().count()).unwrap_or(0);
    let text = MARGIN + mark_columns + GAP;
    canvas.put(text, 1, until, "anet", paint.bold());
    if let Some(machine) = &state.machine {
        let mut column = text;
        for (index, part) in machine.split(" · ").enumerate() {
            if index > 0 {
                column = canvas.put(column, 2, until, "  ·  ", paint.dim());
            }
            column = canvas.put(column, 2, until, part, paint.plain());
        }
    }
    match &state.site {
        Site::NotAskedYet => {}
        Site::None => {
            canvas.put(text, 4, until, "no site on this machine yet", paint.dim());
        }
        Site::ServiceStopped => {
            let after = canvas.put(text, 4, until, "●", paint.yellow());
            canvas.put(
                after,
                4,
                until,
                " the service is not running",
                paint.plain(),
            );
        }
        Site::Failing(reason) => {
            let after = canvas.put(text, 4, until, "●", paint.red());
            canvas.put(after, 4, until, &format!(" {reason}"), paint.plain());
        }
        Site::SignedOut(reason) => {
            let after = canvas.put(text, 4, until, "●", paint.red());
            canvas.put(after, 4, until, &format!(" {reason}"), paint.plain());
            if let Some(person) = &state.signed_in_as {
                let again = format!("open the screen again: anet --as {person}");
                canvas.put(text, 5, until, &again, paint.dim());
            }
        }
        Site::Answering => draw_figures(canvas, state, text),
    }
}

fn draw_figures(canvas: &mut Canvas<'_>, state: &State, text: u16) {
    let paint = canvas.paint;
    let until = state.columns;
    let status = &state.status;
    let figures = text + LABEL_COLUMNS;
    canvas.put(text, 4, until, "memory", paint.dim());
    let filled = if status.budget_bytes == 0 {
        0
    } else {
        let share =
            status.reserved_bytes.min(status.budget_bytes) as f64 / status.budget_bytes as f64;
        (share * f64::from(BAR_CELLS)).round() as u16
    };
    let after_filled = canvas.put(
        figures,
        4,
        until,
        &"█".repeat(usize::from(filled)),
        paint.plain(),
    );
    let after_bar = canvas.put(
        after_filled,
        4,
        until,
        &"░".repeat(usize::from(BAR_CELLS - filled)),
        paint.dim(),
    );
    let (reserved, _) = memory_parts(status.reserved_bytes);
    let (budget, unit) = memory_parts(status.budget_bytes);
    let after_reserved = canvas.put(after_bar + 3, 4, until, &reserved, paint.plain());
    let after_budget = canvas.put(
        after_reserved,
        4,
        until,
        &format!(" of {budget} {unit}"),
        paint.dim(),
    );
    if let Some(age) = state.figures_age() {
        canvas.put(
            after_budget + 3,
            4,
            until,
            &format!("{} s old", age.as_secs()),
            paint.yellow(),
        );
    }
    canvas.put(text, 5, until, "apps", paint.dim());
    match &status.apps {
        Some((address, open)) => {
            let after_address = canvas.put(figures, 5, until, address, paint.plain());
            let (dot, word) = if *open {
                (paint.green(), " open")
            } else {
                (paint.yellow(), " closed")
            };
            let after_dot = canvas.put(after_address + 2, 5, until, "●", dot);
            canvas.put(after_dot, 5, until, word, paint.dim());
        }
        None => {
            canvas.put(figures, 5, until, "no address", paint.dim());
        }
    }
}
