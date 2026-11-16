//! `speed.md`, regenerated from every speed record in the results
//! directory (specs/0063, BEN-1).

use crate::speed::{Constraint, PROMPT_DEPTHS, RECORD_SUFFIX, SpeedRecord};
use crate::{CoverageError, io_error};
use std::path::Path;

fn decode_cell(record: &SpeedRecord, filler_tokens: u32, constraint: Constraint) -> String {
    record
        .decode
        .iter()
        .find(|figure| figure.filler_tokens == filler_tokens && figure.constraint == constraint)
        .map_or_else(
            || "not measured".to_string(),
            |figure| {
                format!(
                    "{:.1} ({:.1} to {:.1})",
                    figure.tokens_per_second.median,
                    figure.tokens_per_second.lowest,
                    figure.tokens_per_second.highest
                )
            },
        )
}

fn reading_cell(record: &SpeedRecord, filler_tokens: u32) -> String {
    record
        .prompt_reading
        .iter()
        .find(|figure| figure.filler_tokens == filler_tokens)
        .map_or_else(
            || "not measured".to_string(),
            |figure| {
                format!(
                    "{:.0} ({:.0} to {:.0})",
                    figure.tokens_per_second.median,
                    figure.tokens_per_second.lowest,
                    figure.tokens_per_second.highest
                )
            },
        )
}

/// Decode under the JSON schema as a share of plain decode, at the depth
/// where the share is lowest (GRD-10).
fn lowest_schema_share(record: &SpeedRecord) -> String {
    let median_at = |filler_tokens: u32, constraint: Constraint| {
        record
            .decode
            .iter()
            .find(|figure| figure.filler_tokens == filler_tokens && figure.constraint == constraint)
            .map(|figure| figure.tokens_per_second.median)
    };
    PROMPT_DEPTHS
        .iter()
        .filter_map(|depth| {
            let plain = median_at(*depth, Constraint::Plain)?;
            let schema = median_at(*depth, Constraint::JsonSchema)?;
            Some(schema / plain)
        })
        .min_by(f64::total_cmp)
        .map_or_else(
            || "not measured".to_string(),
            |share| format!("{:.0}%", share * 100.0),
        )
}

/// Aggregate decode of 1, 2 and 4 sequences computed in the same steps
/// (MEA-1).
fn shared_steps_cell(record: &SpeedRecord) -> String {
    record.shared_steps.as_ref().map_or_else(
        || "not measured".to_string(),
        |shared| {
            shared
                .figures
                .iter()
                .map(|figure| format!("{:.1}", figure.aggregate_tokens_per_second.median))
                .collect::<Vec<_>>()
                .join(" / ")
        },
    )
}

fn same_tokens_cell(record: &SpeedRecord) -> String {
    record.shared_steps.as_ref().map_or_else(
        || "not measured".to_string(),
        |shared| {
            if shared.greedy_tokens_equal_alone_and_shared {
                "yes".to_string()
            } else {
                "no".to_string()
            }
        },
    )
}

/// Aggregate decode through the engine thread with 1, 2 and 4 requests
/// at once (BEN-2).
fn engine_concurrency_cell(record: &SpeedRecord) -> String {
    record.engine.as_ref().map_or_else(
        || "not measured".to_string(),
        |engine| {
            engine
                .concurrency
                .iter()
                .map(|figure| format!("{:.1}", figure.aggregate_tokens_per_second.median))
                .collect::<Vec<_>>()
                .join(" / ")
        },
    )
}

/// Seconds to the first token on a prefix-cache miss and on a hit, and
/// the hit as a share of the miss (PCH-9).
fn cache_cell(record: &SpeedRecord) -> String {
    record.engine.as_ref().map_or_else(
        || "not measured".to_string(),
        |engine| {
            format!(
                "{:.2} s / {:.2} s ({:.0}%)",
                engine.cache.first_token_seconds_on_a_miss.median,
                engine.cache.first_token_seconds_on_a_hit.median,
                engine.cache.hit_share_of_miss * 100.0
            )
        },
    )
}

/// Decode of an answer that copies its input without and with drafts,
/// and the share of drafted tokens the model agreed with (BEN-2).
fn drafts_cell(record: &SpeedRecord) -> String {
    record
        .engine
        .as_ref()
        .and_then(|engine| engine.drafts.as_ref())
        .map_or_else(
            || "not measured".to_string(),
            |drafts| {
                format!(
                    "{:.1} / {:.1} ({:.0}% accepted, {:.2} tokens a turn)",
                    drafts.tokens_per_second_without_drafts.median,
                    drafts.tokens_per_second_with_drafts.median,
                    drafts.acceptance_rate * 100.0,
                    drafts.tokens_per_decode_turn
                )
            },
        )
}

pub(crate) fn write_table(out: &Path) -> Result<(), CoverageError> {
    let mut records = Vec::new();
    for entry in std::fs::read_dir(out).map_err(io_error("read", out))? {
        let path = entry.map_err(io_error("read", out))?.path();
        let is_speed_record = path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().ends_with(RECORD_SUFFIX));
        if is_speed_record {
            let bytes = std::fs::read(&path).map_err(io_error("read", &path))?;
            records.push(serde_json::from_slice::<SpeedRecord>(&bytes)?);
        }
    }
    records.sort_by(|left, right| {
        (&left.file, left.threads, left.repack).cmp(&(&right.file, right.threads, right.repack))
    });
    let mut table = String::from(
        "# Engine speed (specs/0063, BEN)\n\nTokens per second as the median of 5 runs, with the lowest and highest run in brackets. Decode is timed over 128 tokens after a prompt of the given depth. Regenerated by `anet-coverage speed`.\n\n| Model | Machine | Threads | Repack | Engine | Read 512 | Read 2,048 | Decode at 0 | Under schema at 0 | Decode at 512 | Under schema at 512 | Decode at 2,048 | Under schema at 2,048 | Lowest schema share | Shared steps, 1 / 2 / 4 sequences | Same greedy tokens alone and shared | Engine, 1 / 2 / 4 requests | First token, long prompt, miss / hit | Copying answer, without / with drafts |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    for record in &records {
        table.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            record.file,
            record.machine,
            record.threads,
            if record.repack { "on" } else { "off" },
            record.engine_commit,
            reading_cell(record, 512),
            reading_cell(record, 2048),
            decode_cell(record, 0, Constraint::Plain),
            decode_cell(record, 0, Constraint::JsonSchema),
            decode_cell(record, 512, Constraint::Plain),
            decode_cell(record, 512, Constraint::JsonSchema),
            decode_cell(record, 2048, Constraint::Plain),
            decode_cell(record, 2048, Constraint::JsonSchema),
            lowest_schema_share(record),
            shared_steps_cell(record),
            same_tokens_cell(record),
            engine_concurrency_cell(record),
            cache_cell(record),
            drafts_cell(record),
        ));
    }
    let path = out.join("speed.md");
    std::fs::write(&path, table).map_err(io_error("write", &path))
}
