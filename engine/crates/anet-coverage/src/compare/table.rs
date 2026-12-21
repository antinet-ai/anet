//! The comparison's table, chart and list of rows anet does not lead,
//! regenerated from the records alone (specs/0064, CMP-9 and CMP-10).

use super::CompareError;
use super::record::{Better, Cell, EngineRecord};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

pub const OUR_ENGINE: &str = "anet";

/// The rows in the order they are shown, with what each one is.
const ROWS: [(&str, &str); 19] = [
    (
        "short_prompt.first_token",
        "One request, short prompt: first token",
    ),
    (
        "short_prompt.output_rate",
        "One request, short prompt: output",
    ),
    (
        "long_prompt.first_token",
        "One request, long prompt: first token",
    ),
    (
        "long_prompt.output_rate",
        "One request, long prompt: output",
    ),
    (
        "repeated_prompt.first_token",
        "Same long prompt again: first token",
    ),
    ("schema.output_rate", "Answer under a JSON schema: output"),
    ("schema.valid_answers", "Answer under a JSON schema: valid"),
    (
        "at_once_4.total_output_rate",
        "4 requests at once: total output",
    ),
    (
        "at_once_4.first_token_median",
        "4 requests at once: first token, median",
    ),
    (
        "at_once_4.first_token_95th",
        "4 requests at once: first token, 95th percentile",
    ),
    (
        "at_once_16.total_output_rate",
        "16 requests at once: total output",
    ),
    (
        "at_once_16.first_token_median",
        "16 requests at once: first token, median",
    ),
    (
        "at_once_16.first_token_95th",
        "16 requests at once: first token, 95th percentile",
    ),
    (
        "at_once_4_deep_1000.seconds_for_all",
        "4 requests at once, each 1,000 tokens deep: all answered",
    ),
    (
        "at_once_4_deep_1000.slowest_first_token",
        "4 requests at once, each 1,000 tokens deep: slowest first token",
    ),
    (
        "at_once_4_deep_2000.seconds_for_all",
        "4 requests at once, each 2,000 tokens deep: all answered",
    ),
    (
        "at_once_4_deep_2000.slowest_first_token",
        "4 requests at once, each 2,000 tokens deep: slowest first token",
    ),
    ("start.first_answer", "Start command to first answer"),
    (
        "memory.peak",
        "Peak private memory with 16 requests (the mapped model file is not counted)",
    ),
];

/// The rows of a rerank run (specs/0149, RRK-12).
const RERANK_ROWS: [(&str, &str); 4] = [
    ("rerank_20.seconds", "One query, 20 documents: all scored"),
    ("rerank_200.seconds", "One query, 200 documents: all scored"),
    ("start.first_answer", "Start command to first answer"),
    (
        "memory.peak",
        "Peak private memory while reranking (the mapped model file is not counted)",
    ),
];

/// A model's rows: the rerank rows where its records are of a rerank run.
fn rows_of(records: &[EngineRecord]) -> &'static [(&'static str, &'static str)] {
    let reranked = records
        .iter()
        .any(|record| record.cells.contains_key(RERANK_ROWS[0].0));
    if reranked { &RERANK_ROWS } else { &ROWS }
}

pub struct Finding {
    pub model: String,
    pub row: String,
    pub leader: String,
    pub leader_figure: String,
    pub our_figure: String,
}

fn read_records(directory: &Path) -> Result<Vec<EngineRecord>, CompareError> {
    let mut records = Vec::new();
    let entries = std::fs::read_dir(directory).map_err(CompareError::Records)?;
    for entry in entries {
        let path = entry.map_err(CompareError::Records)?.path();
        if path.extension().is_none_or(|extension| extension != "json") {
            continue;
        }
        let bytes = std::fs::read(&path).map_err(CompareError::Records)?;
        records.push(serde_json::from_slice(&bytes)?);
    }
    Ok(records)
}

/// The records of one model, anet first and the others by name.
fn in_shown_order(mut records: Vec<EngineRecord>) -> Vec<EngineRecord> {
    records.sort_by(|one, other| {
        (one.engine.name != OUR_ENGINE, &one.engine.name)
            .cmp(&(other.engine.name != OUR_ENGINE, &other.engine.name))
    });
    records
}

fn figure(cell: &Cell) -> Option<(f64, Better)> {
    match cell {
        Cell::Measured { median, better, .. } => Some((*median, *better)),
        Cell::Unavailable { .. } => None,
    }
}

fn shown(cell: Option<&Cell>) -> String {
    match cell {
        Some(Cell::Measured {
            median,
            lowest,
            highest,
            unit,
            ..
        }) => {
            let digits = if *median < 10.0 { 2 } else { 0 };
            format!("{median:.digits$} {unit} ({lowest:.digits$} to {highest:.digits$})")
        }
        Some(Cell::Unavailable { reason }) => {
            let short: String = reason.chars().take(90).collect();
            format!("none: {}", short.replace('|', "/").replace('\n', " "))
        }
        None => "none: the workload was not run".to_string(),
    }
}

/// The engines of a row from best to worst, those with a figure only.
fn ranking<'records>(records: &'records [EngineRecord], row: &str) -> Vec<(&'records str, f64)> {
    let mut ranked: Vec<(&str, f64, Better)> = records
        .iter()
        .filter_map(|record| {
            let (value, better) = figure(record.cells.get(row)?)?;
            Some((record.engine.name.as_str(), value, better))
        })
        .collect();
    ranked.sort_by(|one, other| match one.2 {
        Better::Higher => other.1.total_cmp(&one.1),
        Better::Lower => one.1.total_cmp(&other.1),
    });
    ranked
        .into_iter()
        .map(|(name, value, _)| (name, value))
        .collect()
}

fn our_rank(ranked: &[(&str, f64)]) -> String {
    let Some(our_position) = ranked.iter().position(|(name, _)| *name == OUR_ENGINE) else {
        return "no figure".to_string();
    };
    let our_figure = ranked[our_position].1;
    // Engines with the same figure share a place.
    let place = 1 + ranked[..our_position]
        .iter()
        .filter(|(_, value)| *value != our_figure)
        .count();
    format!("{place} of {}", ranked.len())
}

fn model_table(
    model: &str,
    records: &[EngineRecord],
    findings: &mut Vec<Finding>,
) -> Result<String, CompareError> {
    let mut text = String::new();
    let first = &records[0];
    writeln!(
        text,
        "## {model}\n\n{}, {} threads, {} context tokens for each request, {} requests served at once, median of {} passes with the lowest and highest in brackets. Quantisation: {}. File SHA-256: `{}`.\n",
        first.machine,
        first.threads,
        first.context_tokens_per_request,
        first.requests_served_at_once,
        first.recorded_passes,
        first.model.quantisation,
        first.model.file_sha256
    )?;
    let names: Vec<&str> = records
        .iter()
        .map(|record| record.engine.name.as_str())
        .collect();
    writeln!(text, "| Workload | {} | anet's place |", names.join(" | "))?;
    writeln!(text, "|---|{}---|", "---|".repeat(names.len()))?;
    for &(row, label) in rows_of(records) {
        let cells: Vec<String> = records
            .iter()
            .map(|record| shown(record.cells.get(row)))
            .collect();
        let ranked = ranking(records, row);
        writeln!(
            text,
            "| {label} | {} | {} |",
            cells.join(" | "),
            our_rank(&ranked)
        )?;
        let ours = records
            .iter()
            .find(|record| record.engine.name == OUR_ENGINE)
            .and_then(|record| record.cells.get(row));
        if let (Some((leader, leader_value)), Some(ours)) = (ranked.first(), ours) {
            let our_value = figure(ours).map(|(value, _)| value);
            if *leader != OUR_ENGINE && our_value != Some(*leader_value) {
                let leader_cell = records
                    .iter()
                    .find(|record| record.engine.name == *leader)
                    .and_then(|record| record.cells.get(row));
                findings.push(Finding {
                    model: model.to_string(),
                    row: label.to_string(),
                    leader: (*leader).to_string(),
                    leader_figure: shown(leader_cell),
                    our_figure: shown(Some(ours)),
                });
            }
        }
    }
    writeln!(
        text,
        "\n| Engine | Version | Source revision | Runtime under it | GPU | Start command |"
    )?;
    writeln!(text, "|---|---|---|---|---|---|")?;
    for record in records {
        let engine = &record.engine;
        writeln!(
            text,
            "| {} | {} | {} | {} | {} | `{}` |",
            engine.name,
            engine.version,
            engine.source_revision,
            engine.runtime_under_it,
            engine.gpu,
            engine.start_command.replace('|', "/")
        )?;
    }
    for record in records {
        for (name, note) in &record.notes {
            writeln!(text, "\n{}: {name}: {note}.", record.engine.name)?;
        }
    }
    Ok(text)
}

/// The logos the charts embed: a `logos` folder beside the results folder.
fn logos_folder(results: &Path) -> std::path::PathBuf {
    results.parent().unwrap_or(results).join("logos")
}

/// The settings every engine of a model ran with, for the line under the
/// chart's title.
fn settings_line(records: &[EngineRecord]) -> String {
    let Some(record) = records.first() else {
        return String::new();
    };
    format!(
        "{}, {} threads, {} requests served at once, {} context tokens for each request, median of {} passes",
        record.machine,
        record.threads,
        record.requests_served_at_once,
        record.context_tokens_per_request,
        record.recorded_passes
    )
}

/// Writes `comparison.md` and one chart per model into `directory`, and
/// returns the rows anet does not lead.
pub fn write(directory: &Path) -> Result<Vec<Finding>, CompareError> {
    let mut by_model: BTreeMap<String, Vec<EngineRecord>> = BTreeMap::new();
    for record in read_records(directory)? {
        by_model
            .entry(record.model.name.clone())
            .or_default()
            .push(record);
    }
    if by_model.is_empty() {
        return Err(CompareError::NoRecords(directory.to_path_buf()));
    }
    let mut findings = Vec::new();
    let mut text = String::from(
        "# anet beside other engines (specs/0064)\n\nRegenerated by `anet-coverage compare table`. Every engine got the same requests from the same load generator, alone on the machine. A cell that starts with \"none\" names why there is no figure.\n\n",
    );
    for (model, records) in by_model {
        let records = in_shown_order(records);
        text.push_str(&model_table(&model, &records, &mut findings)?);
        let chart_name = format!("comparison.{model}.svg");
        let chart = super::chart::model_chart(
            &model,
            &settings_line(&records),
            rows_of(&records),
            &records,
            &logos_folder(directory),
        )?;
        std::fs::write(directory.join(&chart_name), chart).map_err(CompareError::Records)?;
        writeln!(text, "\n![{model}]({chart_name})\n")?;
    }
    text.push_str("## Where anet is not first\n\n");
    if findings.is_empty() {
        text.push_str("anet leads or ties every row that has a figure.\n");
    } else {
        text.push_str(
            "| Model | Row | Leader | Leader's figure | anet's figure |\n|---|---|---|---|---|\n",
        );
        for finding in &findings {
            writeln!(
                text,
                "| {} | {} | {} | {} | {} |",
                finding.model,
                finding.row,
                finding.leader,
                finding.leader_figure,
                finding.our_figure
            )?;
        }
    }
    std::fs::write(directory.join("comparison.md"), text).map_err(CompareError::Records)?;
    Ok(findings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compare::record::{EngineFacts, ModelFacts, RECORD_FORMAT, measured};

    fn record(engine: &str, output_rate: f64, first_token: Option<f64>) -> EngineRecord {
        let mut cells = BTreeMap::new();
        cells.insert(
            "short_prompt.output_rate".to_string(),
            measured(&[output_rate], "tokens/s", Better::Higher),
        );
        cells.insert(
            "short_prompt.first_token".to_string(),
            match first_token {
                Some(seconds) => measured(&[seconds], "s", Better::Lower),
                None => Cell::Unavailable {
                    reason: "the engine sent no token".to_string(),
                },
            },
        );
        EngineRecord {
            format: RECORD_FORMAT,
            engine: EngineFacts {
                name: engine.to_string(),
                version: "1".to_string(),
                source_revision: "abc".to_string(),
                start_command: "start".to_string(),
                runtime_under_it: "runtime".to_string(),
                gpu: "none".to_string(),
            },
            model: ModelFacts {
                name: "model".to_string(),
                file_sha256: "00".to_string(),
                quantisation: "Q4_K_M".to_string(),
            },
            machine: "machine".to_string(),
            threads: 4,
            context_tokens_per_request: 4096,
            requests_served_at_once: 4,
            recorded_passes: 1,
            cells,
            notes: BTreeMap::new(),
        }
    }

    fn written(records: &[EngineRecord]) -> (String, Vec<Finding>) {
        let directory = anet_test_support::private_temp_dir();
        for record in records {
            std::fs::write(
                directory
                    .path()
                    .join(format!("{}.json", record.engine.name)),
                serde_json::to_vec(record).expect("a record"),
            )
            .expect("the record is written");
        }
        let findings = write(directory.path()).expect("the table is written");
        let text = std::fs::read_to_string(directory.path().join("comparison.md"))
            .expect("the table is read");
        assert!(directory.path().join("comparison.model.svg").exists());
        (text, findings)
    }

    #[test]
    fn every_row_anet_does_not_lead_is_listed_with_its_leader() {
        let (text, findings) = written(&[
            record("anet", 90.0, Some(0.2)),
            record("other", 100.0, Some(0.3)),
        ]);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].leader, "other");
        assert_eq!(findings[0].row, "One request, short prompt: output");
        assert!(text.contains("| 2 of 2 |"), "{text}");
        assert!(text.contains("| 1 of 2 |"), "{text}");
    }

    #[test]
    fn a_cell_without_a_figure_names_its_reason_and_is_left_out_of_the_ranking() {
        let (text, findings) = written(&[
            record("anet", 100.0, Some(0.2)),
            record("other", 100.0, None),
        ]);
        assert!(findings.is_empty());
        assert!(text.contains("none: the engine sent no token"), "{text}");
        assert!(text.contains("| 1 of 1 |"), "{text}");
        assert!(text.contains("none: the workload was not run"), "{text}");
    }

    #[test]
    fn an_empty_folder_is_an_error() {
        let directory = anet_test_support::private_temp_dir();
        assert!(matches!(
            write(directory.path()),
            Err(CompareError::NoRecords(_))
        ));
    }
}
