//! The comparison's table, chart and list of rows anet does not lead,
//! regenerated from the records alone (specs/0064, CMP-9 and CMP-10).

use super::CompareError;
use super::record::{Better, Cell, EngineRecord};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

pub const OUR_ENGINE: &str = "anet";

/// The rows in the order they are shown, with what each one is.
const ROWS: [(&str, &str); 15] = [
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
    ("start.first_answer", "Start command to first answer"),
    (
        "memory.peak",
        "Peak private memory with 16 requests (the mapped model file is not counted)",
    ),
];

const BAR_COLOURS: [&str; 6] = [
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6",
];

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
    for (row, label) in ROWS {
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

/// One bar per engine and row: its figure as a share of the row's best.
fn model_chart(model: &str, records: &[EngineRecord]) -> Result<String, CompareError> {
    const LABEL_WIDTH: f64 = 330.0;
    const BAR_AREA: f64 = 420.0;
    const BAR_HEIGHT: f64 = 11.0;
    let group_height = BAR_HEIGHT * records.len() as f64 + 14.0;
    let height = 70.0 + group_height * ROWS.len() as f64;
    let mut svg = String::new();
    writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 860 {height}\" font-family=\"sans-serif\" font-size=\"12\">\n<rect width=\"860\" height=\"{height}\" fill=\"#ffffff\"/>\n<text x=\"12\" y=\"22\" font-size=\"15\" fill=\"#0b0b0b\">{model}: each engine as a share of the best in the row (longer is better)</text>"
    )?;
    for (index, record) in records.iter().enumerate() {
        let x = 12.0 + 140.0 * index as f64;
        writeln!(
            svg,
            "<rect x=\"{x}\" y=\"34\" width=\"10\" height=\"10\" fill=\"{}\"/><text x=\"{}\" y=\"43\" fill=\"#52514e\">{}</text>",
            BAR_COLOURS[index % BAR_COLOURS.len()],
            x + 14.0,
            record.engine.name
        )?;
    }
    for (row_index, (row, label)) in ROWS.iter().enumerate() {
        let top = 60.0 + group_height * row_index as f64;
        writeln!(
            svg,
            "<text x=\"12\" y=\"{}\" fill=\"#0b0b0b\">{label}</text>",
            top + group_height / 2.0
        )?;
        let ranked = ranking(records, row);
        let Some((_, best)) = ranked.first().copied() else {
            continue;
        };
        for (index, record) in records.iter().enumerate() {
            let y = top + BAR_HEIGHT * index as f64;
            let Some((value, better)) = record.cells.get(*row).and_then(figure) else {
                writeln!(
                    svg,
                    "<text x=\"{LABEL_WIDTH}\" y=\"{}\" fill=\"#898781\" font-size=\"10\">no figure</text>",
                    y + 9.0
                )?;
                continue;
            };
            let share = match better {
                Better::Higher if best > 0.0 => value / best,
                Better::Lower if value > 0.0 => best / value,
                _ => 0.0,
            };
            writeln!(
                svg,
                "<rect x=\"{LABEL_WIDTH}\" y=\"{y}\" width=\"{:.1}\" height=\"{}\" fill=\"{}\"/><text x=\"{:.1}\" y=\"{}\" fill=\"#52514e\" font-size=\"10\">{:.0}%</text>",
                BAR_AREA * share,
                BAR_HEIGHT - 2.0,
                BAR_COLOURS[index % BAR_COLOURS.len()],
                LABEL_WIDTH + BAR_AREA * share + 4.0,
                y + 9.0,
                share * 100.0
            )?;
        }
    }
    writeln!(svg, "</svg>")?;
    Ok(svg)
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
        std::fs::write(directory.join(&chart_name), model_chart(&model, &records)?)
            .map_err(CompareError::Records)?;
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
        let directory = tempfile::tempdir().expect("a directory");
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
        let directory = tempfile::tempdir().expect("a directory");
        assert!(matches!(
            write(directory.path()),
            Err(CompareError::NoRecords(_))
        ));
    }
}
